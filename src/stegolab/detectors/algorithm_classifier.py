from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from stegolab.data import list_image_files, read_image
from stegolab.stego import (
    DEFAULT_QUANTIZATION_STEP,
    DEFAULT_REPETITION,
    extract_dct_payload,
    extract_payload,
)

from .light_cnn import ClassificationRecord, LightweightStegoCNN


ALGORITHM_CLASS_NAMES = ("cover", "lsb", "dct")


@dataclass(frozen=True)
class AlgorithmGroupRecord:
    sample_id: str
    cover_path: Path
    lsb_path: Path
    dct_path: Path


@dataclass(frozen=True)
class AlgorithmClassifierBundle:
    checkpoint_path: Path
    model: LightweightStegoCNN
    device: torch.device
    image_size: int
    preprocess_mode: str
    class_names: tuple[str, ...]
    config: dict[str, object]


@dataclass(frozen=True)
class AlgorithmPredictionResult:
    predicted_index: int
    predicted_label: str
    confidence: float
    probability_map: dict[str, float]


@dataclass(frozen=True)
class AutoExtractionResult:
    predicted_label: str
    confidence: float
    should_extract: bool
    extracted_bytes: int
    extracted_text: str
    hex_preview: str
    error: str | None


def build_algorithm_group_records(
    cover_dir: str | Path,
    lsb_dir: str | Path,
    dct_dir: str | Path,
    *,
    limit: int | None = None,
) -> list[AlgorithmGroupRecord]:
    cover_files = {path.name: path for path in list_image_files(cover_dir)}
    lsb_files = {path.name: path for path in list_image_files(lsb_dir)}
    dct_files = {path.name: path for path in list_image_files(dct_dir)}

    common_names = sorted(set(cover_files) & set(lsb_files) & set(dct_files))
    if not common_names:
        raise ValueError("no matched cover/lsb/dct image triplets were found")

    if limit is not None:
        common_names = common_names[:limit]

    return [
        AlgorithmGroupRecord(
            sample_id=name,
            cover_path=cover_files[name],
            lsb_path=lsb_files[name],
            dct_path=dct_files[name],
        )
        for name in common_names
    ]


def split_algorithm_group_records(
    groups: list[AlgorithmGroupRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, list[AlgorithmGroupRecord]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    if len(groups) < 6:
        raise ValueError("at least 6 matched triplets are required to create train/val/test splits")

    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = max(1, int(total * train_ratio))
    val_end = train_end + max(1, int(total * val_ratio))

    if val_end >= total:
        val_end = total - 1
    if train_end >= val_end:
        train_end = max(1, val_end - 1)

    train_groups = shuffled[:train_end]
    val_groups = shuffled[train_end:val_end]
    test_groups = shuffled[val_end:]
    if not val_groups or not test_groups:
        raise ValueError("failed to create non-empty val/test splits; please increase triplet count")

    return {"train": train_groups, "val": val_groups, "test": test_groups}


def expand_algorithm_groups_to_records(
    split_groups: dict[str, list[AlgorithmGroupRecord]],
) -> dict[str, list[ClassificationRecord]]:
    records: dict[str, list[ClassificationRecord]] = {}
    mapping = (
        ("cover", 0, "cover_path"),
        ("lsb", 1, "lsb_path"),
        ("dct", 2, "dct_path"),
    )
    for split, groups in split_groups.items():
        split_records: list[ClassificationRecord] = []
        for group in groups:
            for source_name, label, attr_name in mapping:
                split_records.append(
                    ClassificationRecord(
                        sample_id=group.sample_id,
                        image_path=getattr(group, attr_name),
                        label=label,
                        split=split,
                        source=source_name,
                    )
                )
        records[split] = split_records
    return records


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_algorithm_classifier(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> AlgorithmClassifierBundle:
    checkpoint = Path(checkpoint_path)
    resolved_device = choose_device(device) if isinstance(device, str) else device
    payload = torch.load(checkpoint, map_location=resolved_device, weights_only=False)
    config = dict(payload.get("config", {}))
    preprocess_mode = str(config.get("preprocess_mode", "residual_lsb"))
    image_size = int(config.get("image_size", 128))
    class_names = tuple(config.get("class_names", ALGORITHM_CLASS_NAMES))
    num_classes = int(config.get("num_classes", len(class_names)))

    model = LightweightStegoCNN(preprocess_mode=preprocess_mode, num_classes=num_classes)
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return AlgorithmClassifierBundle(
        checkpoint_path=checkpoint,
        model=model,
        device=resolved_device,
        image_size=image_size,
        preprocess_mode=preprocess_mode,
        class_names=class_names,
        config=config,
    )


def image_to_tensor(image: np.ndarray, image_size: int) -> torch.Tensor:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (image_size, image_size):
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
    return tensor.unsqueeze(0)


@torch.inference_mode()
def classify_image_array(bundle: AlgorithmClassifierBundle, image: np.ndarray) -> AlgorithmPredictionResult:
    logits = bundle.model(image_to_tensor(image, bundle.image_size).to(bundle.device))
    probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    predicted_index = int(np.argmax(probabilities))
    predicted_label = bundle.class_names[predicted_index]
    confidence = float(probabilities[predicted_index])
    probability_map = {
        label: float(probabilities[idx])
        for idx, label in enumerate(bundle.class_names)
    }
    return AlgorithmPredictionResult(
        predicted_index=predicted_index,
        predicted_label=predicted_label,
        confidence=confidence,
        probability_map=probability_map,
    )


def classify_image_path(bundle: AlgorithmClassifierBundle, path: str | Path) -> AlgorithmPredictionResult:
    return classify_image_array(bundle, read_image(path, flags=cv2.IMREAD_COLOR))


def attempt_auto_extract(
    image: np.ndarray,
    prediction: AlgorithmPredictionResult,
    *,
    min_confidence: float = 0.55,
    dct_quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    dct_repetition: int = DEFAULT_REPETITION,
) -> AutoExtractionResult:
    predicted_label = prediction.predicted_label
    confidence = prediction.confidence
    if predicted_label not in {"lsb", "dct"} or confidence < min_confidence:
        return AutoExtractionResult(
            predicted_label=predicted_label,
            confidence=confidence,
            should_extract=False,
            extracted_bytes=0,
            extracted_text="",
            hex_preview="",
            error=None,
        )

    try:
        if predicted_label == "lsb":
            payload = extract_payload(image)
        else:
            payload = extract_dct_payload(
                image,
                quantization_step=dct_quantization_step,
                repetition=dct_repetition,
            )
        decoded = payload.decode("utf-8", errors="replace")
        return AutoExtractionResult(
            predicted_label=predicted_label,
            confidence=confidence,
            should_extract=True,
            extracted_bytes=len(payload),
            extracted_text=decoded,
            hex_preview=payload[:48].hex(" "),
            error=None,
        )
    except Exception as exc:
        return AutoExtractionResult(
            predicted_label=predicted_label,
            confidence=confidence,
            should_extract=True,
            extracted_bytes=0,
            extracted_text="",
            hex_preview="",
            error=str(exc),
        )
