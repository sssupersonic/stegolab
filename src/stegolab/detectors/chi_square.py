from __future__ import annotations

import numpy as np
import torch

from .common import ImageDetectionResult


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.dtype != np.uint8:
        raise TypeError("Chi-square detector requires uint8 images")
    if image.ndim not in (2, 3):
        raise ValueError("Chi-square detector supports grayscale or color images only")
    return image


def _chi_square_channel(channel: np.ndarray) -> tuple[float, float]:
    histogram = np.bincount(channel.reshape(-1), minlength=256).astype(np.float64)
    even = histogram[0::2]
    odd = histogram[1::2]
    expected = (even + odd) / 2.0
    valid = expected > 0

    if valid.sum() <= 1:
        return 0.0, 1.0

    statistic = float(
        np.sum(
            ((even[valid] - expected[valid]) ** 2 + (odd[valid] - expected[valid]) ** 2)
            / expected[valid]
        )
    )
    degrees_of_freedom = float(valid.sum() - 1)
    p_value = float(
        torch.special.gammaincc(
            torch.tensor(degrees_of_freedom / 2.0, dtype=torch.float64),
            torch.tensor(statistic / 2.0, dtype=torch.float64),
        ).item()
    )
    return statistic, p_value


def detect_image(image: np.ndarray) -> ImageDetectionResult:
    image = _validate_image(image)
    if image.ndim == 2:
        channels = [image]
    else:
        channels = [image[..., index] for index in range(image.shape[2])]

    channel_statistics: list[float] = []
    channel_p_values: list[float] = []
    for channel in channels:
        statistic, p_value = _chi_square_channel(channel)
        channel_statistics.append(statistic)
        channel_p_values.append(p_value)

    score = float(np.mean(channel_p_values))
    statistic = float(np.mean(channel_statistics))
    p_value = score
    return ImageDetectionResult(
        score=score,
        statistic=statistic,
        p_value=p_value,
        channel_scores=tuple(channel_p_values),
        channel_statistics=tuple(channel_statistics),
        channel_p_values=tuple(channel_p_values),
    )
