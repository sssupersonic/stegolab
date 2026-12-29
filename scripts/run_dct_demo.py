from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import read_image, write_image
from stegolab.metrics import bit_error_rate, byte_accuracy, compute_psnr, compute_ssim
from stegolab.stego import (
    DEFAULT_COEFFICIENT_POSITIONS,
    DEFAULT_QUANTIZATION_STEP,
    DEFAULT_REPETITION,
    embed_dct_text,
    extract_dct_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-image DCT demo.")
    parser.add_argument("--cover", required=True, help="Path to the cover image.")
    parser.add_argument("--message", required=True, help="Message to embed.")
    parser.add_argument(
        "--output",
        default="outputs/figures/dct_demo_stego.png",
        help="Path to save the stego image.",
    )
    parser.add_argument(
        "--figure",
        default="outputs/figures/dct_demo_comparison.png",
        help="Path to save the comparison figure.",
    )
    parser.add_argument(
        "--report",
        default="outputs/tables/dct_demo_report.json",
        help="Path to save the JSON report.",
    )
    parser.add_argument(
        "--quant-step",
        type=float,
        default=DEFAULT_QUANTIZATION_STEP,
        help="Quantization step for DCT parity embedding.",
    )
    parser.add_argument(
        "--repetition",
        type=int,
        default=DEFAULT_REPETITION,
        help="Odd repetition factor used for majority-vote extraction.",
    )
    return parser.parse_args()


def build_figure(cover: np.ndarray, stego: np.ndarray, figure_path: str | Path) -> None:
    residual = np.abs(stego.astype(np.int16) - cover.astype(np.int16)).astype(np.uint8)
    if cover.ndim == 2:
        cover_view = cover
        stego_view = stego
        residual_view = residual
        kwargs = {"cmap": "gray"}
    else:
        cover_view = cover[..., ::-1]
        stego_view = stego[..., ::-1]
        residual_view = residual[..., ::-1]
        kwargs = {}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(cover_view, **kwargs)
    axes[0].set_title("Cover")
    axes[1].imshow(stego_view, **kwargs)
    axes[1].set_title("DCT Stego")
    axes[2].imshow(residual_view, **kwargs)
    axes[2].set_title("Absolute Residual")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()

    path = Path(figure_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cover = read_image(args.cover)
    result = embed_dct_text(
        cover,
        args.message,
        coefficient_positions=DEFAULT_COEFFICIENT_POSITIONS,
        quantization_step=args.quant_step,
        repetition=args.repetition,
    )
    recovered = extract_dct_text(
        result.stego_image,
        coefficient_positions=DEFAULT_COEFFICIENT_POSITIONS,
        quantization_step=args.quant_step,
        repetition=args.repetition,
    )

    write_image(args.output, result.stego_image)
    build_figure(cover, result.stego_image, args.figure)

    report = {
        "cover_path": str(Path(args.cover).resolve()),
        "stego_path": str(Path(args.output).resolve()),
        "figure_path": str(Path(args.figure).resolve()),
        "payload_bytes": result.payload_bytes,
        "embedded_bits": result.embedded_bits,
        "changed_values": result.changed_values,
        "capacity_bytes": result.capacity.usable_bytes,
        "quantization_step": result.quantization_step,
        "repetition": result.repetition,
        "coefficient_positions": [list(position) for position in result.coefficient_positions],
        "psnr": compute_psnr(cover, result.stego_image),
        "ssim": compute_ssim(cover, result.stego_image),
        "recovered_message": recovered,
        "byte_accuracy": byte_accuracy(args.message.encode("utf-8"), recovered.encode("utf-8")),
        "bit_error_rate": bit_error_rate(args.message.encode("utf-8"), recovered.encode("utf-8")),
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
