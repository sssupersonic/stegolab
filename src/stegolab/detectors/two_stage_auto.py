from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from stegolab.data import read_image
from stegolab.stego import (
    DEFAULT_QUANTIZATION_STEP,
    DEFAULT_REPETITION,
    extract_dct_payload,
    extract_payload,
)

from .algorithm_classifier import AutoExtractionResult
from .light_cnn import LightweightStegoCNN


@dataclass(frozen=True)
class BinaryDetectorBundle:
    checkpoint_path: Path
    model: LightweightStegoCNN
    device: torch.device
    image_size: int
    preprocess_mode: str
    config: dict[str, object]


@dataclass(frozen=True)
class TwoStageAutoBundle:
    presence_detector: BinaryDetectorBundle
    family_detector: BinaryDetectorBundle
    presence_threshold: float
    family_threshold: float


@dataclass(frozen=True)
class TwoStagePredictionResult:
    predicted_label: str
    confidence: float
    presence_score: float
    family_score: float | None
    algorithm_confidence: float
    joint_confidence: float
    probability_map: dict[str, float]


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_binary_detector(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "auto",
) -> BinaryDetectorBundle:
    checkpoint = Path(checkpoint_path)
    resolved_device = choose_device(device) if isinstance(device, str) else device
    payload = torch.load(checkpoint, map_location=resolved_device, weights_only=False)
    config = dict(payload.get("config", {}))
    preprocess_mode = config.get("preprocess_mode")
    if preprocess_mode is None:
        preprocess_mode = "raw_gray" if config.get("disable_fixed_preprocess", False) else "residual_lsb"
    image_size = int(config.get("image_size", 128))

    model = LightweightStegoCNN(preprocess_mode=str(preprocess_mode))
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return BinaryDetectorBundle(
        checkpoint_path=checkpoint,
        model=model,
        device=resolved_device,
        image_size=image_size,
        preprocess_mode=str(preprocess_mode),
        config=config,
    )


def _image_to_tensor(image: np.ndarray, image_size: int) -> torch.Tensor:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (image_size, image_size):
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
    return tensor.unsqueeze(0)


@torch.inference_mode()
def predict_binary_score(bundle: BinaryDetectorBundle, image: np.ndarray) -> float:
    logits = bundle.model(_image_to_tensor(image, bundle.image_size).to(bundle.device))
    return float(torch.sigmoid(logits).item())


def load_two_stage_pipeline(
    presence_checkpoint: str | Path,
    family_checkpoint: str | Path,
    *,
    device: str | torch.device = "auto",
    presence_threshold: float = 0.92,
    family_threshold: float = 0.46,
) -> TwoStageAutoBundle:
    return TwoStageAutoBundle(
        presence_detector=load_binary_detector(presence_checkpoint, device=device),
        family_detector=load_binary_detector(family_checkpoint, device=device),
        presence_threshold=float(presence_threshold),
        family_threshold=float(family_threshold),
    )


def classify_two_stage_array(bundle: TwoStageAutoBundle, image: np.ndarray) -> TwoStagePredictionResult:
    presence_score = predict_binary_score(bundle.presence_detector, image)
    cover_probability = 1.0 - presence_score
    family_score: float | None = None
    lsb_probability = 0.0
    dct_probability = 0.0

    if presence_score >= bundle.presence_threshold:
        family_score = predict_binary_score(bundle.family_detector, image)
        lsb_probability = presence_score * (1.0 - family_score)
        dct_probability = presence_score * family_score
        predicted_label = "dct" if family_score >= bundle.family_threshold else "lsb"
        algorithm_confidence = max(1.0 - family_score, family_score)
        joint_confidence = presence_score * algorithm_confidence
    else:
        predicted_label = "cover"
        algorithm_confidence = 0.0
        joint_confidence = cover_probability

    probability_map = {
        "cover": float(max(0.0, cover_probability)),
        "lsb": float(max(0.0, lsb_probability)),
        "dct": float(max(0.0, dct_probability)),
    }
    confidence = float(probability_map[predicted_label])
    return TwoStagePredictionResult(
        predicted_label=predicted_label,
        confidence=confidence,
        presence_score=float(presence_score),
        family_score=None if family_score is None else float(family_score),
        algorithm_confidence=float(algorithm_confidence),
        joint_confidence=float(joint_confidence),
        probability_map=probability_map,
    )


def classify_two_stage_path(bundle: TwoStageAutoBundle, path: str | Path) -> TwoStagePredictionResult:
    return classify_two_stage_array(bundle, read_image(path, flags=cv2.IMREAD_COLOR))


def attempt_two_stage_auto_extract(
    image: np.ndarray,
    prediction: TwoStagePredictionResult,
    *,
    min_joint_confidence: float = 0.55,
    dct_quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    dct_repetition: int = DEFAULT_REPETITION,
) -> AutoExtractionResult:
    if prediction.predicted_label not in {"lsb", "dct"} or prediction.joint_confidence < min_joint_confidence:
        return AutoExtractionResult(
            predicted_label=prediction.predicted_label,
            confidence=prediction.joint_confidence,
            should_extract=False,
            extracted_bytes=0,
            extracted_text="",
            hex_preview="",
            error=None,
        )

    try:
        if prediction.predicted_label == "lsb":
            payload = extract_payload(image)
        else:
            payload = extract_dct_payload(
                image,
                quantization_step=dct_quantization_step,
                repetition=dct_repetition,
            )
        return AutoExtractionResult(
            predicted_label=prediction.predicted_label,
            confidence=prediction.joint_confidence,
            should_extract=True,
            extracted_bytes=len(payload),
            extracted_text=payload.decode("utf-8", errors="replace"),
            hex_preview=payload[:48].hex(" "),
            error=None,
        )
    except Exception as exc:
        return AutoExtractionResult(
            predicted_label=prediction.predicted_label,
            confidence=prediction.joint_confidence,
            should_extract=True,
            extracted_bytes=0,
            extracted_text="",
            hex_preview="",
            error=str(exc),
        )
