from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image
from stegolab.detectors import detect_rs


def parse_mask(mask_text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in mask_text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("mask must be a comma-separated list of integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("mask must not be empty")
    if any(value not in (-1, 0, 1) for value in values):
        raise argparse.ArgumentTypeError("mask values must be one of -1, 0, 1")
    return values


def parse_group_shape(shape_text: str) -> tuple[int, int]:
    try:
        height_text, width_text = shape_text.split(",")
        shape = (int(height_text.strip()), int(width_text.strip()))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("group-shape must look like '2,2'") from exc
    if shape[0] <= 0 or shape[1] <= 0:
        raise argparse.ArgumentTypeError("group dimensions must be positive")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RS steganalysis on paired cover/stego images.")
    parser.add_argument("--cover-dir", required=True, help="Directory with cover images.")
    parser.add_argument("--stego-dir", required=True, help="Directory with stego images using matching filenames.")
    parser.add_argument(
        "--csv",
        default="outputs/tables/rs_scores.csv",
        help="CSV report path.",
    )
    parser.add_argument(
        "--summary",
        default="outputs/tables/rs_summary.json",
        help="JSON summary path.",
    )
    parser.add_argument(
        "--figure",
        default="outputs/figures/rs_scores.png",
        help="Histogram and ROC figure path.",
    )
    parser.add_argument("--limit", type=int, default=100, help="Maximum number of image pairs to score.")
    parser.add_argument(
        "--mask",
        type=parse_mask,
        default=(1, 0, 0, 1),
        help="Comma-separated RS mask, for example '1,0,0,1'.",
    )
    parser.add_argument(
        "--group-shape",
        type=parse_group_shape,
        default=(2, 2),
        help="Group shape as 'height,width'.",
    )
    return parser.parse_args()


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    thresholds = np.unique(scores)
    best_threshold = float(thresholds[0])
    best_accuracy = -1.0
    for threshold in thresholds:
        predictions = (scores >= threshold).astype(np.uint8)
        accuracy = float(accuracy_score(labels, predictions))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)
    return best_threshold, best_accuracy


def build_figure(
    cover_scores: np.ndarray,
    stego_scores: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    figure_path: str | Path,
) -> None:
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(cover_scores, bins=20, alpha=0.7, label="Cover", color="#4C78A8")
    axes[0].hist(stego_scores, bins=20, alpha=0.7, label="Stego", color="#E45756")
    axes[0].set_title("RS Score Distribution")
    axes[0].set_xlabel("Estimated payload rate")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].plot(fpr, tpr, color="#54A24B", linewidth=2)
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#999999")
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")

    fig.tight_layout()
    path = Path(figure_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cover_images = list_image_files(args.cover_dir)
    if not cover_images:
        raise SystemExit(f"no cover images found in {args.cover_dir}")

    rows: list[dict[str, object]] = []
    for cover_path in cover_images[: args.limit]:
        stego_path = Path(args.stego_dir) / cover_path.name
        if not stego_path.exists():
            continue

        cover_result = detect_rs(read_image(cover_path), mask=args.mask, group_shape=args.group_shape)
        stego_result = detect_rs(read_image(stego_path), mask=args.mask, group_shape=args.group_shape)
        rows.append(
            {
                "image_name": cover_path.name,
                "label": 0,
                "score": cover_result.score,
                "estimated_payload_rate": cover_result.estimated_payload_rate,
                "estimated_change_rate": cover_result.estimated_change_rate,
                "channel_scores": "|".join(f"{item:.6f}" for item in cover_result.channel_scores),
                "channel_raw_payload_rates": "|".join(
                    f"{item:.6f}" for item in cover_result.channel_raw_payload_rates
                ),
            }
        )
        rows.append(
            {
                "image_name": cover_path.name,
                "label": 1,
                "score": stego_result.score,
                "estimated_payload_rate": stego_result.estimated_payload_rate,
                "estimated_change_rate": stego_result.estimated_change_rate,
                "channel_scores": "|".join(f"{item:.6f}" for item in stego_result.channel_scores),
                "channel_raw_payload_rates": "|".join(
                    f"{item:.6f}" for item in stego_result.channel_raw_payload_rates
                ),
            }
        )

    if not rows:
        raise SystemExit("no paired cover/stego images were scored")

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    labels = np.array([int(row["label"]) for row in rows], dtype=np.uint8)
    raw_scores = np.array([float(row["score"]) for row in rows], dtype=np.float64)
    auc = float(roc_auc_score(labels, raw_scores))
    score_direction = "raw"
    effective_scores = raw_scores
    if auc < 0.5:
        effective_scores = 1.0 - raw_scores
        auc = float(roc_auc_score(labels, effective_scores))
        score_direction = "inverted"

    threshold, best_accuracy = _best_threshold(effective_scores, labels)
    predictions = (effective_scores >= threshold).astype(np.uint8)
    cover_scores = effective_scores[labels == 0]
    stego_scores = effective_scores[labels == 1]

    build_figure(cover_scores, stego_scores, labels, effective_scores, args.figure)

    summary = {
        "paired_images": len(rows) // 2,
        "mask": list(args.mask),
        "group_shape": list(args.group_shape),
        "score_direction": score_direction,
        "roc_auc": auc,
        "best_threshold": threshold,
        "best_accuracy": best_accuracy,
        "mean_cover_score": float(np.mean(cover_scores)),
        "mean_stego_score": float(np.mean(stego_scores)),
        "positive_predictions": int(predictions.sum()),
        "csv_path": str(csv_path.resolve()),
        "figure_path": str(Path(args.figure).resolve()),
    }

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
