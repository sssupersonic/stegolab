from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image  # noqa: E402
from stegolab.service import (  # noqa: E402
    PublicReleaseConfig,
    build_public_release_bundle,
    embed_public_message,
    extract_public_message,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate public-release extraction guardrails against clean and transformed uploads."
    )
    parser.add_argument(
        "--presence-checkpoint",
        type=Path,
        default=ROOT / "outputs" / "models" / "cnn_cover_vs_stego_picsum_residual_lsb" / "best_model.pt",
        help="Stage-1 cover-vs-stego checkpoint.",
    )
    parser.add_argument(
        "--family-checkpoint",
        type=Path,
        default=ROOT / "outputs" / "models" / "cnn_lsb_vs_dct_picsum" / "best_model.pt",
        help="Stage-2 LSB-vs-DCT checkpoint.",
    )
    parser.add_argument(
        "--cover-dir",
        type=Path,
        default=ROOT / "outputs" / "datasets" / "picsum_rgb_128_100",
        help="Directory containing clean cover images.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Number of cover images to evaluate.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device.")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "outputs" / "tables" / "public_release_guardrails_results.csv",
        help="CSV file for detailed results.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "outputs" / "tables" / "public_release_guardrails_summary.json",
        help="JSON file for aggregated summary metrics.",
    )
    return parser.parse_args()


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("failed to encode JPEG transform")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("failed to decode JPEG transform")
    return decoded


def resize_roundtrip(image: np.ndarray, scale: float) -> np.ndarray:
    height, width = image.shape[:2]
    resized = cv2.resize(
        image,
        (max(8, int(width * scale)), max(8, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(resized, (width, height), interpolation=cv2.INTER_LINEAR)


def crop_resize_roundtrip(image: np.ndarray, crop_ratio: float) -> np.ndarray:
    height, width = image.shape[:2]
    crop_h = max(8, int(height * crop_ratio))
    crop_w = max(8, int(width * crop_ratio))
    top = max(0, (height - crop_h) // 2)
    left = max(0, (width - crop_w) // 2)
    cropped = image[top : top + crop_h, left : left + crop_w]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)


def build_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "cover_original": image,
        "cover_jpeg_q95": jpeg_roundtrip(image, 95),
        "cover_jpeg_q85": jpeg_roundtrip(image, 85),
        "cover_resize_75": resize_roundtrip(image, 0.75),
        "cover_crop_90": crop_resize_roundtrip(image, 0.90),
    }


def evaluate_variant(bundle, image: np.ndarray, image_id: str, variant_name: str) -> dict[str, object]:
    result = extract_public_message(bundle, image)
    return {
        "image_id": image_id,
        "variant": variant_name,
        "predicted_label": result.predicted_label,
        "joint_confidence": round(result.joint_confidence, 6),
        "can_attempt_extract": result.can_attempt_extract,
        "payload_valid": result.payload_valid,
        "payload_format": result.payload_format or "",
        "extracted_bytes": result.extracted_bytes,
        "error": result.error or "",
    }


def evaluate_positive(bundle, image: np.ndarray, image_id: str, algorithm: str, message: str) -> dict[str, object]:
    embedded = embed_public_message(image, algorithm=algorithm, message=message)
    extracted = extract_public_message(bundle, embedded.stego_image)
    return {
        "image_id": image_id,
        "variant": f"protocol_{algorithm}",
        "predicted_label": extracted.predicted_label,
        "joint_confidence": round(extracted.joint_confidence, 6),
        "can_attempt_extract": extracted.can_attempt_extract,
        "payload_valid": extracted.payload_valid,
        "payload_format": extracted.payload_format or "",
        "extracted_bytes": extracted.extracted_bytes,
        "error": extracted.error or "",
        "expected_message": message,
        "recovered_message": extracted.extracted_text,
        "message_match": extracted.extracted_text == message,
        "normalized_for_dct": embedded.normalized_for_dct,
    }


def main() -> None:
    args = parse_args()
    config = PublicReleaseConfig(allow_legacy_extract=False)
    bundle = build_public_release_bundle(
        args.presence_checkpoint,
        args.family_checkpoint,
        device=args.device,
        config=config,
    )

    files = list_image_files(args.cover_dir)[: args.limit]
    rows: list[dict[str, object]] = []

    for index, image_path in enumerate(files):
        image = read_image(image_path, flags=cv2.IMREAD_COLOR)
        image_id = image_path.stem
        for variant_name, variant_image in build_variants(image).items():
            rows.append(evaluate_variant(bundle, variant_image, image_id, variant_name))

        rows.append(
            evaluate_positive(
                bundle,
                image,
                image_id,
                "lsb",
                f"pgl{index:03d}",
            )
        )
        rows.append(
            evaluate_positive(
                bundle,
                image,
                image_id,
                "dct",
                f"pgd{index:03d}",
            )
        )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen_fields: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key in seen_fields:
                continue
            seen_fields.add(key)
            fieldnames.append(key)
    with args.output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    cover_rows = [row for row in rows if str(row["variant"]).startswith("cover_")]
    positive_rows = [row for row in rows if str(row["variant"]).startswith("protocol_")]
    false_valid_count = sum(1 for row in cover_rows if row["payload_valid"])
    false_attempt_count = sum(1 for row in cover_rows if row["can_attempt_extract"])
    positive_success_count = sum(
        1 for row in positive_rows if row["payload_valid"] and row.get("message_match")
    )

    summary = {
        "cover_variant_count": len(cover_rows),
        "positive_variant_count": len(positive_rows),
        "false_valid_count": false_valid_count,
        "false_valid_rate": false_valid_count / len(cover_rows) if cover_rows else 0.0,
        "false_attempt_count": false_attempt_count,
        "false_attempt_rate": false_attempt_count / len(cover_rows) if cover_rows else 0.0,
        "positive_success_count": positive_success_count,
        "positive_success_rate": positive_success_count / len(positive_rows) if positive_rows else 0.0,
        "presence_checkpoint": str(args.presence_checkpoint.resolve()),
        "family_checkpoint": str(args.family_checkpoint.resolve()),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
