from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import read_image  # noqa: E402
from stegolab.detectors import (  # noqa: E402
    classify_two_stage_array,
    load_two_stage_pipeline,
)


CLASS_NAMES = ("cover", "lsb", "dct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the two-stage AI auto-identification pipeline.")
    parser.add_argument("--presence-checkpoint", type=Path, required=True, help="Stage-1 cover-vs-stego checkpoint.")
    parser.add_argument("--family-checkpoint", type=Path, required=True, help="Stage-2 LSB-vs-DCT checkpoint.")
    parser.add_argument("--cover-dir", type=Path, required=True, help="Cover image directory.")
    parser.add_argument("--lsb-dir", type=Path, required=True, help="LSB stego directory.")
    parser.add_argument("--dct-dir", type=Path, required=True, help="DCT stego directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save combined reports.")
    parser.add_argument("--split-csv", type=Path, default=None, help="Optional split_records.csv used to recover val/test sample ids.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device.")
    parser.add_argument("--presence-threshold", type=float, default=None, help="Override stage-1 threshold. If omitted, tune on val.")
    parser.add_argument("--family-threshold", type=float, default=None, help="Override stage-2 threshold. If omitted, tune on val.")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Optional one-row summary CSV for the final test metrics.",
    )
    return parser.parse_args()


def load_split_ids(split_csv: Path, split_name: str) -> list[str]:
    sample_ids: list[str] = []
    seen: set[str] = set()
    with split_csv.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["split"] == split_name and row["sample_id"] not in seen:
                seen.add(row["sample_id"])
                sample_ids.append(row["sample_id"])
    return sample_ids


def build_records(split_csv: Path, split_name: str, cover_dir: Path, lsb_dir: Path, dct_dir: Path) -> list[dict[str, object]]:
    sample_ids = load_split_ids(split_csv, split_name)
    records: list[dict[str, object]] = []
    folder_map = {"cover": cover_dir, "lsb": lsb_dir, "dct": dct_dir}
    for sample_id in sample_ids:
        for class_name in CLASS_NAMES:
            image_path = folder_map[class_name] / sample_id
            records.append(
                {
                    "sample_id": sample_id,
                    "true_label": class_name,
                    "image_path": image_path,
                }
            )
    return records


def metrics_from_predictions(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
    for label, prediction in zip(labels, predictions):
        confusion[int(label), int(prediction)] += 1

    accuracy = float(np.trace(confusion) / max(confusion.sum(), 1))
    per_class_metrics: list[dict[str, object]] = []
    f1_values: list[float] = []
    for index, class_name in enumerate(CLASS_NAMES):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class_metrics.append(
            {
                "class_name": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(confusion[index, :].sum()),
            }
        )
        f1_values.append(f1)

    return {
        "accuracy": accuracy,
        "macro_f1": float(sum(f1_values) / len(f1_values)),
        "confusion_matrix": confusion,
        "per_class_metrics": per_class_metrics,
    }


def evaluate_records(records: list[dict[str, object]], pipeline, presence_threshold: float, family_threshold: float):
    rows: list[dict[str, object]] = []
    label_lookup = {name: index for index, name in enumerate(CLASS_NAMES)}
    labels: list[int] = []
    predictions: list[int] = []
    probabilities: list[list[float]] = []

    tuned_pipeline = load_two_stage_pipeline(
        pipeline.presence_detector.checkpoint_path,
        pipeline.family_detector.checkpoint_path,
        device=pipeline.presence_detector.device,
        presence_threshold=presence_threshold,
        family_threshold=family_threshold,
    )

    for record in records:
        image = read_image(record["image_path"])
        prediction = classify_two_stage_array(tuned_pipeline, image)
        true_label = str(record["true_label"])
        pred_label = prediction.predicted_label
        probability_row = [prediction.probability_map[name] for name in CLASS_NAMES]

        rows.append(
            {
                "sample_id": record["sample_id"],
                "true_label": true_label,
                "predicted_label": pred_label,
                "image_path": str(record["image_path"]),
                "presence_score": f"{prediction.presence_score:.6f}",
                "family_score": "" if prediction.family_score is None else f"{prediction.family_score:.6f}",
                "algorithm_confidence": f"{prediction.algorithm_confidence:.6f}",
                "joint_confidence": f"{prediction.joint_confidence:.6f}",
                "probability_cover": f"{prediction.probability_map['cover']:.6f}",
                "probability_lsb": f"{prediction.probability_map['lsb']:.6f}",
                "probability_dct": f"{prediction.probability_map['dct']:.6f}",
            }
        )
        labels.append(label_lookup[true_label])
        predictions.append(label_lookup[pred_label])
        probabilities.append(probability_row)

    labels_array = np.asarray(labels, dtype=np.int64)
    predictions_array = np.asarray(predictions, dtype=np.int64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)

    metrics = metrics_from_predictions(labels_array, predictions_array)
    try:
        macro_auc = float(
            roc_auc_score(
                label_binarize(labels_array, classes=list(range(len(CLASS_NAMES)))),
                probabilities_array,
                average="macro",
                multi_class="ovr",
            )
        )
    except ValueError:
        macro_auc = float("nan")

    metrics.update(
        {
            "macro_auc_ovr": macro_auc,
            "labels": labels_array,
            "predictions": predictions_array,
            "probabilities": probabilities_array,
            "rows": rows,
        }
    )
    return metrics


def tune_thresholds(val_records: list[dict[str, object]], pipeline):
    best_result = None
    for presence_threshold in np.linspace(0.50, 0.98, 49):
        for family_threshold in np.linspace(0.10, 0.90, 41):
            metrics = evaluate_records(val_records, pipeline, float(presence_threshold), float(family_threshold))
            key = (float(metrics["macro_f1"]), float(metrics["accuracy"]))
            if best_result is None or key > (best_result["metrics"]["macro_f1"], best_result["metrics"]["accuracy"]):
                best_result = {
                    "presence_threshold": float(presence_threshold),
                    "family_threshold": float(family_threshold),
                    "metrics": metrics,
                }
    return best_result


def save_predictions_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion_matrix(output_path: Path, matrix: np.ndarray, *, title: str) -> None:
    figure, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    max_value = float(matrix.max()) if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if max_value and value >= max_value * 0.5 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=11)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_multiclass_roc(output_path: Path, labels: np.ndarray, probabilities: np.ndarray, *, title: str) -> None:
    binary_targets = label_binarize(labels, classes=list(range(len(CLASS_NAMES))))
    figure, ax = plt.subplots(figsize=(5.4, 5.0))
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    for class_index, class_name in enumerate(CLASS_NAMES):
        targets = binary_targets[:, class_index]
        if len(np.unique(targets)) < 2:
            continue
        fpr, tpr, _ = roc_curve(targets, probabilities[:, class_index])
        auc_value = roc_auc_score(targets, probabilities[:, class_index])
        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=colors[class_index % len(colors)],
            label=f"{class_name} (AUC={auc_value:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    split_csv = args.split_csv or (args.presence_checkpoint.resolve().parent / "split_records.csv")
    if not split_csv.exists():
        raise SystemExit(f"split csv not found: {split_csv}")

    pipeline = load_two_stage_pipeline(
        args.presence_checkpoint,
        args.family_checkpoint,
        device=args.device,
    )

    val_records = build_records(split_csv, "val", args.cover_dir, args.lsb_dir, args.dct_dir)
    test_records = build_records(split_csv, "test", args.cover_dir, args.lsb_dir, args.dct_dir)

    if args.presence_threshold is None or args.family_threshold is None:
        tuned = tune_thresholds(val_records, pipeline)
        presence_threshold = float(tuned["presence_threshold"])
        family_threshold = float(tuned["family_threshold"])
        val_metrics = tuned["metrics"]
    else:
        presence_threshold = float(args.presence_threshold)
        family_threshold = float(args.family_threshold)
        val_metrics = evaluate_records(val_records, pipeline, presence_threshold, family_threshold)

    test_metrics = evaluate_records(test_records, pipeline, presence_threshold, family_threshold)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_csv(output_dir / "val_predictions.csv", val_metrics["rows"])
    save_predictions_csv(output_dir / "test_predictions.csv", test_metrics["rows"])
    plot_confusion_matrix(
        output_dir / "combined_confusion_matrix.png",
        test_metrics["confusion_matrix"],
        title="Two-Stage Auto Pipeline Test Confusion Matrix",
    )
    plot_multiclass_roc(
        output_dir / "combined_multiclass_roc.png",
        test_metrics["labels"],
        test_metrics["probabilities"],
        title="Two-Stage Auto Pipeline Test ROC",
    )

    summary = {
        "tag": "cnn_two_stage_auto_pipeline",
        "presence_checkpoint": str(args.presence_checkpoint),
        "family_checkpoint": str(args.family_checkpoint),
        "split_csv": str(split_csv),
        "cover_dir": str(args.cover_dir),
        "lsb_dir": str(args.lsb_dir),
        "dct_dir": str(args.dct_dir),
        "presence_threshold": presence_threshold,
        "family_threshold": family_threshold,
        "class_names": list(CLASS_NAMES),
        "val": {
            "count": len(val_records),
            "accuracy": float(val_metrics["accuracy"]),
            "macro_f1": float(val_metrics["macro_f1"]),
            "macro_auc_ovr": float(val_metrics["macro_auc_ovr"]),
            "confusion_matrix": val_metrics["confusion_matrix"].astype(int).tolist(),
            "per_class_metrics": val_metrics["per_class_metrics"],
        },
        "test": {
            "count": len(test_records),
            "accuracy": float(test_metrics["accuracy"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "macro_auc_ovr": float(test_metrics["macro_auc_ovr"]),
            "confusion_matrix": test_metrics["confusion_matrix"].astype(int).tolist(),
            "per_class_metrics": test_metrics["per_class_metrics"],
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    if args.summary_csv:
        args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "tag",
                    "presence_threshold",
                    "family_threshold",
                    "test_accuracy",
                    "test_macro_f1",
                    "test_macro_auc_ovr",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "tag": summary["tag"],
                    "presence_threshold": f"{presence_threshold:.6f}",
                    "family_threshold": f"{family_threshold:.6f}",
                    "test_accuracy": f"{summary['test']['accuracy']:.6f}",
                    "test_macro_f1": f"{summary['test']['macro_f1']:.6f}",
                    "test_macro_auc_ovr": f"{summary['test']['macro_auc_ovr']:.6f}",
                }
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
