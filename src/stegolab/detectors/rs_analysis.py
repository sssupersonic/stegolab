from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_MASK = (1, 0, 0, 1)
DEFAULT_GROUP_SHAPE = (2, 2)
_EPSILON = 1e-12


@dataclass(frozen=True)
class RSChannelResult:
    score: float
    estimated_payload_rate: float
    estimated_change_rate: float
    raw_payload_rate: float
    regular_m: float
    singular_m: float
    regular_neg_m: float
    singular_neg_m: float
    regular_m_flipped: float
    singular_m_flipped: float
    regular_neg_m_flipped: float
    singular_neg_m_flipped: float


@dataclass(frozen=True)
class RSDetectionResult:
    score: float
    estimated_payload_rate: float
    estimated_change_rate: float
    channel_scores: tuple[float, ...]
    channel_payload_rates: tuple[float, ...]
    channel_change_rates: tuple[float, ...]
    channel_raw_payload_rates: tuple[float, ...]
    channel_results: tuple[RSChannelResult, ...]


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.dtype != np.uint8:
        raise TypeError("RS analysis requires uint8 images")
    if image.ndim not in (2, 3):
        raise ValueError("RS analysis supports grayscale or color images only")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("image is too small for 2x2 RS groups")
    return image


def _validate_mask(mask: tuple[int, ...], group_shape: tuple[int, int]) -> None:
    if not mask:
        raise ValueError("mask must not be empty")
    if any(item not in (-1, 0, 1) for item in mask):
        raise ValueError("mask values must be one of -1, 0, 1")
    if len(mask) != group_shape[0] * group_shape[1]:
        raise ValueError("mask length must match group height * group width")


def _flip_positive(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.int16, copy=False)
    return np.where(values % 2 == 0, values + 1, values - 1)


def _flip_negative(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.int16, copy=False)
    return np.where(values % 2 == 0, values - 1, values + 1)


def _apply_mask(groups: np.ndarray, mask: tuple[int, ...]) -> np.ndarray:
    flipped = groups.astype(np.int16, copy=True)
    mask_array = np.asarray(mask, dtype=np.int8)
    positive = mask_array == 1
    negative = mask_array == -1

    if np.any(positive):
        flipped[:, positive] = _flip_positive(flipped[:, positive])
    if np.any(negative):
        flipped[:, negative] = _flip_negative(flipped[:, negative])
    return flipped


def _flatten_groups(channel: np.ndarray, group_shape: tuple[int, int]) -> np.ndarray:
    height, width = channel.shape
    group_height, group_width = group_shape
    usable_height = height - (height % group_height)
    usable_width = width - (width % group_width)
    cropped = channel[:usable_height, :usable_width].astype(np.int16, copy=False)
    groups = cropped.reshape(
        usable_height // group_height,
        group_height,
        usable_width // group_width,
        group_width,
    )
    groups = groups.transpose(0, 2, 1, 3).reshape(-1, group_height * group_width)
    if groups.size == 0:
        raise ValueError("no valid RS groups were formed from the image")
    return groups


def _discrimination(groups: np.ndarray) -> np.ndarray:
    return np.sum(np.abs(np.diff(groups.astype(np.int16, copy=False), axis=1)), axis=1)


def _classify_groups(groups: np.ndarray, mask: tuple[int, ...]) -> tuple[float, float]:
    original = _discrimination(groups)
    flipped = _discrimination(_apply_mask(groups, mask))
    regular = float(np.mean(flipped > original))
    singular = float(np.mean(flipped < original))
    return regular, singular


def _solve_payload_rate(d0: float, d1: float, d_neg0: float, d_neg1: float) -> float:
    a = 2.0 * (d1 + d0)
    b = d_neg0 - d_neg1 - d1 - 3.0 * d0
    c = d0 - d_neg0

    if abs(a) < _EPSILON:
        if abs(b) < _EPSILON:
            return 0.0
        x = -c / b
    else:
        discriminant = b * b - 4.0 * a * c
        if discriminant < 0.0 and abs(discriminant) < 1e-9:
            discriminant = 0.0
        if discriminant < 0.0:
            return 0.0
        sqrt_discriminant = float(np.sqrt(discriminant))
        roots = [(-b + sqrt_discriminant) / (2.0 * a), (-b - sqrt_discriminant) / (2.0 * a)]
        x = min(roots, key=lambda item: abs(item))

    denominator = x - 0.5
    if abs(denominator) < _EPSILON:
        return 0.0
    payload_rate = x / denominator
    if not np.isfinite(payload_rate):
        return 0.0
    return float(payload_rate)


def _analyze_channel(
    channel: np.ndarray,
    *,
    mask: tuple[int, ...],
    group_shape: tuple[int, int],
) -> RSChannelResult:
    groups = _flatten_groups(channel, group_shape)
    negative_mask = tuple(-value for value in mask)
    fully_flipped_channel = _flip_positive(channel.astype(np.int16, copy=False))
    flipped_groups = _flatten_groups(fully_flipped_channel.astype(np.int16), group_shape)

    regular_m, singular_m = _classify_groups(groups, mask)
    regular_neg_m, singular_neg_m = _classify_groups(groups, negative_mask)
    regular_m_flipped, singular_m_flipped = _classify_groups(flipped_groups, mask)
    regular_neg_m_flipped, singular_neg_m_flipped = _classify_groups(flipped_groups, negative_mask)

    d0 = regular_m - singular_m
    d1 = regular_m_flipped - singular_m_flipped
    d_neg0 = regular_neg_m - singular_neg_m
    d_neg1 = regular_neg_m_flipped - singular_neg_m_flipped

    raw_payload_rate = _solve_payload_rate(d0, d1, d_neg0, d_neg1)
    estimated_payload_rate = float(np.clip(raw_payload_rate, 0.0, 1.0))
    estimated_change_rate = float(np.clip(estimated_payload_rate * 0.5, 0.0, 0.5))

    return RSChannelResult(
        score=estimated_payload_rate,
        estimated_payload_rate=estimated_payload_rate,
        estimated_change_rate=estimated_change_rate,
        raw_payload_rate=raw_payload_rate,
        regular_m=regular_m,
        singular_m=singular_m,
        regular_neg_m=regular_neg_m,
        singular_neg_m=singular_neg_m,
        regular_m_flipped=regular_m_flipped,
        singular_m_flipped=singular_m_flipped,
        regular_neg_m_flipped=regular_neg_m_flipped,
        singular_neg_m_flipped=singular_neg_m_flipped,
    )


def detect_rs(
    image: np.ndarray,
    *,
    mask: tuple[int, ...] = DEFAULT_MASK,
    group_shape: tuple[int, int] = DEFAULT_GROUP_SHAPE,
) -> RSDetectionResult:
    image = _validate_image(image)
    _validate_mask(mask, group_shape)

    if image.ndim == 2:
        channels = [image]
    else:
        channels = [image[..., index] for index in range(image.shape[2])]

    channel_results = tuple(
        _analyze_channel(channel, mask=mask, group_shape=group_shape)
        for channel in channels
    )
    channel_scores = tuple(result.score for result in channel_results)
    channel_payload_rates = tuple(result.estimated_payload_rate for result in channel_results)
    channel_change_rates = tuple(result.estimated_change_rate for result in channel_results)
    channel_raw_payload_rates = tuple(result.raw_payload_rate for result in channel_results)

    estimated_payload_rate = float(np.mean(channel_payload_rates))
    estimated_change_rate = float(np.mean(channel_change_rates))
    score = estimated_payload_rate
    return RSDetectionResult(
        score=score,
        estimated_payload_rate=estimated_payload_rate,
        estimated_change_rate=estimated_change_rate,
        channel_scores=channel_scores,
        channel_payload_rates=channel_payload_rates,
        channel_change_rates=channel_change_rates,
        channel_raw_payload_rates=channel_raw_payload_rates,
        channel_results=channel_results,
    )
