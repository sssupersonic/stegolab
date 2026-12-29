from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from stegolab.data import read_image


@dataclass(frozen=True)
class PairedImageRecord:
    sample_id: str
    cover_path: Path
    stego_path: Path


@dataclass(frozen=True)
class ClassificationRecord:
    sample_id: str
    image_path: Path
    label: int
    split: str
    source: str


def build_paired_records(
    cover_dir: str | Path,
    stego_dir: str | Path,
    *,
    limit: int | None = None,
) -> list[PairedImageRecord]:
    cover_folder = Path(cover_dir)
    stego_folder = Path(stego_dir)
    cover_files = {path.name: path for path in sorted(cover_folder.iterdir()) if path.is_file()}
    stego_files = {path.name: path for path in sorted(stego_folder.iterdir()) if path.is_file()}

    common_names = sorted(set(cover_files) & set(stego_files))
    if not common_names:
        raise ValueError(f"no matched image pairs found between {cover_folder} and {stego_folder}")

    if limit is not None:
        common_names = common_names[:limit]

    return [
        PairedImageRecord(sample_id=name, cover_path=cover_files[name], stego_path=stego_files[name])
        for name in common_names
    ]


def split_paired_records(
    pairs: list[PairedImageRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, list[PairedImageRecord]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    if len(pairs) < 6:
        raise ValueError("at least 6 matched pairs are required to create train/val/test splits")

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = max(1, int(total * train_ratio))
    val_end = train_end + max(1, int(total * val_ratio))

    if val_end >= total:
        val_end = total - 1
    if train_end >= val_end:
        train_end = max(1, val_end - 1)

    train_pairs = shuffled[:train_end]
    val_pairs = shuffled[train_end:val_end]
    test_pairs = shuffled[val_end:]
    if not val_pairs or not test_pairs:
        raise ValueError("failed to create non-empty val/test splits; please increase pair count")

    return {"train": train_pairs, "val": val_pairs, "test": test_pairs}


def expand_pairs_to_records(split_pairs: dict[str, list[PairedImageRecord]]) -> dict[str, list[ClassificationRecord]]:
    records: dict[str, list[ClassificationRecord]] = {}
    for split, pairs in split_pairs.items():
        split_records: list[ClassificationRecord] = []
        for pair in pairs:
            split_records.append(
                ClassificationRecord(
                    sample_id=pair.sample_id,
                    image_path=pair.cover_path,
                    label=0,
                    split=split,
                    source="cover",
                )
            )
            split_records.append(
                ClassificationRecord(
                    sample_id=pair.sample_id,
                    image_path=pair.stego_path,
                    label=1,
                    split=split,
                    source="stego",
                )
            )
        records[split] = split_records
    return records


class StegoClassificationDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        records: list[ClassificationRecord],
        *,
        image_size: int = 128,
        crop_size: int | None = None,
        augment: bool = False,
        label_dtype: str = "float",
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.crop_size = crop_size
        self.augment = augment
        self.label_dtype = label_dtype

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        record = self.records[index]
        image = read_image(record.image_path, flags=cv2.IMREAD_COLOR)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.image_size and image.shape[:2] != (self.image_size, self.image_size):
            image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

        if self.crop_size and self.crop_size < min(image.shape[0], image.shape[1]):
            max_y = image.shape[0] - self.crop_size
            max_x = image.shape[1] - self.crop_size
            if self.augment:
                top = random.randint(0, max_y)
                left = random.randint(0, max_x)
            else:
                top = max_y // 2
                left = max_x // 2
            image = image[top : top + self.crop_size, left : left + self.crop_size]

        if self.augment:
            if random.random() < 0.5:
                image = np.ascontiguousarray(np.flip(image, axis=1))
            if random.random() < 0.2:
                image = np.ascontiguousarray(np.flip(image, axis=0))

        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        if self.label_dtype == "long":
            label = torch.tensor(record.label, dtype=torch.long)
        else:
            label = torch.tensor(record.label, dtype=torch.float32)
        return tensor, label


class FixedResidualPreprocessor(nn.Module):
    def __init__(
        self,
        *,
        include_lsb_plane: bool = True,
        tlu_clip: float | None = None,
    ) -> None:
        super().__init__()
        self.include_lsb_plane = include_lsb_plane
        self.tlu_clip = tlu_clip
        kernels = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
                [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("weight", kernels.unsqueeze(1))
        self.output_channels = 4 if include_lsb_plane else 3

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.shape[1] == 3:
            inputs = inputs.mean(dim=1, keepdim=True)
        residuals = F.conv2d(inputs, self.weight, padding=1)
        if self.tlu_clip is not None:
            residuals = torch.clamp(residuals, min=-self.tlu_clip, max=self.tlu_clip)
        if not self.include_lsb_plane:
            return residuals

        quantized = torch.round(inputs * 255.0)
        lsb_plane = torch.remainder(quantized, 2.0)
        return torch.cat([residuals, lsb_plane], dim=1)


class RawInputPreprocessor(nn.Module):
    def __init__(self, *, use_grayscale: bool = True) -> None:
        super().__init__()
        self.use_grayscale = use_grayscale
        self.output_channels = 1 if use_grayscale else 3

    def forward(self, inputs: Tensor) -> Tensor:
        if self.use_grayscale and inputs.shape[1] == 3:
            return inputs.mean(dim=1, keepdim=True)
        return inputs


class HybridInputPreprocessor(nn.Module):
    def __init__(self, *, tlu_clip: float | None = None) -> None:
        super().__init__()
        self.raw = RawInputPreprocessor(use_grayscale=False)
        self.residual = FixedResidualPreprocessor(include_lsb_plane=True, tlu_clip=tlu_clip)
        self.output_channels = int(self.raw.output_channels + self.residual.output_channels)

    def forward(self, inputs: Tensor) -> Tensor:
        raw = self.raw(inputs)
        residual = self.residual(inputs)
        return torch.cat([raw, residual], dim=1)


def build_preprocessor(preprocess_mode: str) -> nn.Module:
    normalized = preprocess_mode.strip().lower()
    if normalized == "residual_lsb":
        return FixedResidualPreprocessor(include_lsb_plane=True, tlu_clip=None)
    if normalized == "residual_tlu_lsb":
        return FixedResidualPreprocessor(include_lsb_plane=True, tlu_clip=3.0)
    if normalized == "residual_only":
        return FixedResidualPreprocessor(include_lsb_plane=False, tlu_clip=None)
    if normalized == "residual_tlu":
        return FixedResidualPreprocessor(include_lsb_plane=False, tlu_clip=3.0)
    if normalized == "hybrid_rgb_residual_lsb":
        return HybridInputPreprocessor(tlu_clip=None)
    if normalized == "hybrid_rgb_residual_tlu_lsb":
        return HybridInputPreprocessor(tlu_clip=3.0)
    if normalized == "raw_gray":
        return RawInputPreprocessor(use_grayscale=True)
    if normalized == "raw_rgb":
        return RawInputPreprocessor(use_grayscale=False)
    raise ValueError(f"unsupported preprocess_mode: {preprocess_mode}")


class LightweightStegoCNN(nn.Module):
    def __init__(
        self,
        *,
        preprocess_mode: str = "residual_lsb",
        use_fixed_preprocess: bool | None = None,
        num_classes: int = 1,
    ) -> None:
        super().__init__()
        if use_fixed_preprocess is not None:
            preprocess_mode = "residual_lsb" if use_fixed_preprocess else "raw_gray"

        self.preprocess_mode = preprocess_mode
        self.num_classes = int(num_classes)
        self.preprocess = build_preprocessor(preprocess_mode)
        input_channels = int(getattr(self.preprocess, "output_channels"))

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(32, self.num_classes),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.preprocess(inputs)
        logits = self.classifier(self.features(features))
        if self.num_classes == 1:
            return logits.squeeze(1)
        return logits


@torch.inference_mode()
def predict_probabilities(model: nn.Module, dataloader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(scores)
        all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_scores, axis=0)
    targets = np.concatenate(all_labels, axis=0)
    return probabilities, targets


@torch.inference_mode()
def predict_multiclass_probabilities(
    model: nn.Module,
    dataloader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        scores = torch.softmax(logits, dim=1).cpu().numpy()
        all_scores.append(scores)
        all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_scores, axis=0)
    targets = np.concatenate(all_labels, axis=0)
    return probabilities, targets
