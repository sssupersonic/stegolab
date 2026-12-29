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
    attempt_two_stage_auto_extract,
    classify_two_stage_array,
    load_two_stage_pipeline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run two-stage AI auto-identification and extraction on one image or a directory.")
    parser.add_argument("--presence-checkpoint", type=Path, required=True, help="Stage-1 cover-vs-stego checkpoint.")
    parser.add_argument("--family-checkpoint", type=Path, required=True, help="Stage-2 LSB-vs-DCT checkpoint.")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON/CSV output path.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device.")
    parser.add_argument("--presence-threshold", type=float, default=0.92, help="Stage-1 threshold used to decide cover/stego.")
    parser.add_argument("--family-threshold", type=float, default=0.46, help="Stage-2 threshold used to decide LSB/DCT.")
    parser.add_argument("--min-joint-confidence", type=float, default=0.55, help="Only auto-extract when joint confidence is above this value.")
    return parser.parse_args()


def gather_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return list_image_files(input_path)
    raise SystemExit(f"input path does not exist: {input_path}")


def build_result_row(bundle, image_path: Path, min_joint_confidence: float) -> dict[str, object]:
    image = read_image(image_path, flags=cv2.IMREAD_COLOR)
    prediction = classify_two_stage_array(bundle, image)
    extraction = attempt_two_stage_auto_extract(
        image,
        prediction,
        min_joint_confidence=min_joint_confidence,
    )
    return {
        "image_path": str(image_path),
        "predicted_label": prediction.predicted_label,
        "confidence": round(prediction.confidence, 6),
        "presence_score": round(prediction.presence_score, 6),
        "family_score": None if prediction.family_score is None else round(prediction.family_score, 6),
        "algorithm_confidence": round(prediction.algorithm_confidence, 6),
        "joint_confidence": round(prediction.joint_confidence, 6),
        "should_extract": extraction.should_extract,
        "extracted_bytes": extraction.extracted_bytes,
        "extracted_text": extraction.extracted_text,
        "hex_preview": extraction.hex_preview,
        "extraction_error": extraction.error or "",
        "probability_cover": round(prediction.probability_map["cover"], 6),
        "probability_lsb": round(prediction.probability_map["lsb"], 6),
        "probability_dct": round(prediction.probability_map["dct"], 6),
    }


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
    bundle = load_two_stage_pipeline(
        args.presence_checkpoint,
        args.family_checkpoint,
        device=args.device,
        presence_threshold=args.presence_threshold,
        family_threshold=args.family_threshold,
    )
    files = gather_inputs(args.input)
    rows = [build_result_row(bundle, path, args.min_joint_confidence) for path in files]

    if args.output and rows:
        save_rows(args.output, rows)

    preview = rows[:5] if len(rows) > 5 else rows
    print(json.dumps(preview, indent=2, ensure_ascii=False))
    if len(rows) > 5:
        print(f"... total {len(rows)} results")


if __name__ == "__main__":
    main()
