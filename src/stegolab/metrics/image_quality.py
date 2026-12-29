from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(cover: np.ndarray, stego: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(cover, stego, data_range=255))


def compute_ssim(cover: np.ndarray, stego: np.ndarray) -> float:
    if cover.ndim == 2:
        return float(structural_similarity(cover, stego, data_range=255))
    return float(
        structural_similarity(cover, stego, data_range=255, channel_axis=-1)
    )
