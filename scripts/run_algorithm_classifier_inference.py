from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image  # noqa: E402
from stegolab.detectors import (  # noqa: E402
    attempt_auto_extract,
    classify_image_array,
    load_algorithm_classifier,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict cover/LSB/DCT and optionally auto-extract payload.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to multiclass best_model.pt.")
    parser.add_argument("--input", type=Path, required=True, help="Image file or directory.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON/CSV output path.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device.")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.55,
        help="Only auto-extract when predicted confidence is above this threshold.",
    )
    return parser.parse_args()


def gather_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return list_image_files(input_path)
    raise SystemExit(f"input path does not exist: {input_path}")


def build_result_row(bundle, image_path: Path, min_confidence: float) -> dict[str, object]:
    image = read_image(image_path, flags=cv2.IMREAD_COLOR)
    prediction = classify_image_array(bundle, image)
    extraction = attempt_auto_extract(
        image,
        prediction,
        min_confidence=min_confidence,
    )

    row: dict[str, object] = {
        "image_path": str(image_path),
        "predicted_label": prediction.predicted_label,
        "confidence": round(prediction.confidence, 6),
        "should_extract": extraction.should_extract,
        "extracted_bytes": extraction.extracted_bytes,
        "extracted_text": extraction.extracted_text,
        "hex_preview": extraction.hex_preview,
        "extraction_error": extraction.error or "",
    }
    for label_name, value in prediction.probability_map.items():
        row[f"probability_{label_name}"] = round(float(value), 6)
    return row


def save_rows(output_path: Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    bundle = load_algorithm_classifier(args.checkpoint, device=args.device)
    files = gather_inputs(args.input)
    rows = [build_result_row(bundle, path, args.min_confidence) for path in files]

    if args.output and rows:
        save_rows(args.output, rows)

    print(json.dumps(rows[:5] if len(rows) > 5 else rows, indent=2, ensure_ascii=False))
    if len(rows) > 5:
        print(f"... total {len(rows)} results")


if __name__ == "__main__":
    main()
