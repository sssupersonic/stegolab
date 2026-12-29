from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image, write_image
from stegolab.metrics import bit_error_rate, byte_accuracy, compute_psnr, compute_ssim
from stegolab.stego import calculate_capacity, embed_payload, extract_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch LSB experiments.")
    parser.add_argument("--input-dir", required=True, help="Directory with cover images.")
    parser.add_argument(
        "--output-dir",
        default="outputs/figures/lsb_batch_picsum",
        help="Directory for stego images.",
    )
    parser.add_argument(
        "--csv",
        default="outputs/tables/lsb_batch_picsum_results.csv",
        help="CSV report path.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Number of images to process.")
    parser.add_argument(
        "--payload-rate",
        type=float,
        default=0.1,
        help="Payload rate in [0, 1], relative to usable payload bytes.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = list_image_files(args.input_dir)
    if not images:
        raise SystemExit(f"no images found in {args.input_dir}")

    rows: list[dict[str, object]] = []
    for image_path in images[: args.limit]:
        cover = read_image(image_path)
        capacity = calculate_capacity(cover)
        payload_size = max(1, int(capacity.usable_bytes * args.payload_rate))
        payload = rng.integers(0, 256, size=payload_size, dtype=np.uint8).tobytes()

        result = embed_payload(cover, payload)
        recovered = extract_payload(result.stego_image)

        stego_path = output_dir / image_path.name
        write_image(stego_path, result.stego_image)

        rows.append(
            {
                "image_name": image_path.name,
                "payload_bytes": payload_size,
                "capacity_bytes": capacity.usable_bytes,
                "changed_values": result.changed_values,
                "psnr": compute_psnr(cover, result.stego_image),
                "ssim": compute_ssim(cover, result.stego_image),
                "exact_match": payload == recovered,
                "byte_accuracy": byte_accuracy(payload, recovered),
                "bit_error_rate": bit_error_rate(payload, recovered),
            }
        )

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_psnr = sum(float(row["psnr"]) for row in rows) / len(rows)
    avg_ssim = sum(float(row["ssim"]) for row in rows) / len(rows)
    avg_ber = sum(float(row["bit_error_rate"]) for row in rows) / len(rows)

    print(f"processed_images: {len(rows)}")
    print(f"csv_saved: {csv_path.resolve()}")
    print(f"avg_psnr: {avg_psnr:.4f}")
    print(f"avg_ssim: {avg_ssim:.6f}")
    print(f"avg_bit_error_rate: {avg_ber:.8f}")


if __name__ == "__main__":
    main()
