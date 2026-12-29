from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageDetectionResult:
    score: float
    statistic: float
    p_value: float
    channel_scores: tuple[float, ...]
    channel_statistics: tuple[float, ...]
    channel_p_values: tuple[float, ...]
