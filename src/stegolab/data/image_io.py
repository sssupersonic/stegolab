from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".tif", ".tiff"}


def read_image(path: str | Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    file_path = Path(path)
    data = np.fromfile(file_path, dtype=np.uint8)
    image = cv2.imdecode(data, flags)
    if image is None:
        raise ValueError(f"failed to read image: {file_path}")
    return image


def write_image(path: str | Path, image: np.ndarray, params: list[int] | None = None) -> None:
    file_path = Path(path)
    suffix = file_path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image, params or [])
    if not ok:
        raise ValueError(f"failed to encode image: {file_path}")
    file_path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(file_path)


def list_image_files(directory: str | Path) -> list[Path]:
    folder = Path(directory)
    files = [
        item
        for item in sorted(folder.iterdir())
        if item.is_file() and item.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]
    return files
