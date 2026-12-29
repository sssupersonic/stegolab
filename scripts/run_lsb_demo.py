from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import read_image, write_image
from stegolab.metrics import bit_error_rate, byte_accuracy, compute_psnr, compute_ssim
from stegolab.stego import embed_text, extract_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single-image LSB demo.")
    parser.add_argument("--cover", required=True, help="Path to the cover image.")
    parser.add_argument("--message", required=True, help="Message to embed.")
    parser.add_argument(
        "--output",
        default="outputs/figures/lsb_demo_picsum.png",
        help="Path to save the stego image.",
    )
    parser.add_argument(
        "--report-json",
        default="outputs/tables/lsb_demo_picsum_report.json",
        help="Path to save the report JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cover = read_image(args.cover)
    result = embed_text(cover, args.message)
    recovered = extract_text(result.stego_image)

    write_image(args.output, result.stego_image)

    original_bytes = args.message.encode("utf-8")
    recovered_bytes = recovered.encode("utf-8")

    report = {
        "cover_path": str(Path(args.cover).resolve()),
        "stego_path": str(Path(args.output).resolve()),
        "payload_bytes": len(original_bytes),
        "embedded_bits": result.embedded_bits,
        "changed_values": result.changed_values,
        "capacity_bytes": result.capacity.usable_bytes,
        "psnr": compute_psnr(cover, result.stego_image),
        "ssim": compute_ssim(cover, result.stego_image),
        "recovered_message": recovered,
        "byte_accuracy": byte_accuracy(original_bytes, recovered_bytes),
        "bit_error_rate": bit_error_rate(original_bytes, recovered_bytes),
    }

    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
