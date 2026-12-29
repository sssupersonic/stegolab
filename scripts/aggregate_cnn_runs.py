from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate lightweight CNN experiment summaries.")
    parser.add_argument(
        "--input-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Experiment output directories that contain summary.json files.",
    )
    parser.add_argument("--per-run-csv", type=Path, required=True, help="CSV path for per-run metrics.")
    parser.add_argument("--grouped-csv", type=Path, default=None, help="Optional grouped statistics CSV path.")
    parser.add_argument(
        "--group-by",
        default="method,dataset,num_pairs,crop_size,learning_rate,preprocess_mode,batch_size,epochs",
        help="Comma-separated columns used for grouped statistics.",
    )
    return parser.parse_args()


def infer_method(summary: dict[str, object]) -> str:
    text = " ".join(
        str(summary.get(key, "")) for key in ("tag", "stego_dir", "cover_dir")
    ).lower()
    if "dct" in text:
        return "DCT"
    if "lsb" in text:
        return "LSB"
    return "unknown"


def infer_dataset(summary: dict[str, object]) -> str:
    cover_dir = str(summary.get("cover_dir", "")).lower()
    num_pairs = int(summary.get("num_pairs", 0))
    if "bossbase" in cover_dir:
        return f"BOSSBase-{num_pairs}"
    if "picsum" in cover_dir:
        return f"Picsum-{num_pairs}"
    return f"dataset-{num_pairs}"


def load_row(experiment_dir: Path) -> dict[str, object]:
    summary_path = experiment_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary.json in {experiment_dir}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    test = dict(summary["test"])
    row = {
        "experiment_dir": str(experiment_dir.resolve()),
        "tag": str(summary["tag"]),
        "method": infer_method(summary),
        "dataset": infer_dataset(summary),
        "seed": int(summary.get("seed", -1)),
        "num_pairs": int(summary["num_pairs"]),
        "epochs": int(summary["epochs"]),
        "batch_size": int(summary["batch_size"]),
        "crop_size": int(summary["crop_size"]) if summary.get("crop_size") is not None else "",
        "learning_rate": float(summary["learning_rate"]),
        "weight_decay": float(summary.get("weight_decay", 0.0)),
        "train_ratio": float(summary.get("train_ratio", 0.7)),
        "val_ratio": float(summary.get("val_ratio", 0.15)),
        "preprocess_mode": str(summary.get("preprocess_mode", "residual_lsb")),
        "best_epoch": int(summary["best_epoch"]),
        "best_val_auc": float(summary["best_val_auc"]),
        "test_auc": float(test["auc"]),
        "test_accuracy": float(test["accuracy"]),
        "best_accuracy": float(test["best_accuracy"]),
        "best_threshold": float(test["best_threshold"]),
        "cover_mean_score": float(test["cover_mean_score"]),
        "stego_mean_score": float(test["stego_mean_score"]),
        "tn": int(test["confusion_matrix"]["tn"]),
        "fp": int(test["confusion_matrix"]["fp"]),
        "fn": int(test["confusion_matrix"]["fn"]),
        "tp": int(test["confusion_matrix"]["tp"]),
    }
    return row


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_and_std(values: Iterable[float]) -> tuple[float, float]:
    items = list(values)
    mean = float(statistics.mean(items))
    std = float(statistics.pstdev(items)) if len(items) > 1 else 0.0
    return mean, std


def build_grouped_rows(rows: list[dict[str, object]], group_keys: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[column] for column in group_keys)
        grouped.setdefault(key, []).append(row)

    result: list[dict[str, object]] = []
    metric_names = [
        "best_epoch",
        "best_val_auc",
        "test_auc",
        "test_accuracy",
        "best_accuracy",
        "best_threshold",
        "cover_mean_score",
        "stego_mean_score",
    ]
    for key, group_rows in sorted(grouped.items(), key=lambda item: item[0]):
        grouped_row = {column: value for column, value in zip(group_keys, key)}
        grouped_row["runs"] = len(group_rows)
        seeds = [int(row["seed"]) for row in group_rows if int(row["seed"]) >= 0]
        grouped_row["seeds"] = ",".join(str(seed) for seed in sorted(seeds))
        for metric_name in metric_names:
            mean, std = mean_and_std(float(row[metric_name]) for row in group_rows)
            grouped_row[f"{metric_name}_mean"] = mean
            grouped_row[f"{metric_name}_std"] = std
        result.append(grouped_row)
    return result


def main() -> None:
    args = parse_args()
    rows = [load_row(path) for path in args.input_dirs]
    rows.sort(key=lambda item: (str(item["method"]), str(item["dataset"]), int(item["seed"])))

    per_run_fields = [
        "experiment_dir",
        "tag",
        "method",
        "dataset",
        "seed",
        "num_pairs",
        "epochs",
        "batch_size",
        "crop_size",
        "learning_rate",
        "weight_decay",
        "train_ratio",
        "val_ratio",
        "preprocess_mode",
        "best_epoch",
        "best_val_auc",
        "test_auc",
        "test_accuracy",
        "best_accuracy",
        "best_threshold",
        "cover_mean_score",
        "stego_mean_score",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    write_csv(args.per_run_csv, rows, per_run_fields)

    if args.grouped_csv is not None:
        group_keys = [item.strip() for item in args.group_by.split(",") if item.strip()]
        grouped_rows = build_grouped_rows(rows, group_keys)
        grouped_fields = list(group_keys) + [
            "runs",
            "seeds",
            "best_epoch_mean",
            "best_epoch_std",
            "best_val_auc_mean",
            "best_val_auc_std",
            "test_auc_mean",
            "test_auc_std",
            "test_accuracy_mean",
            "test_accuracy_std",
            "best_accuracy_mean",
            "best_accuracy_std",
            "best_threshold_mean",
            "best_threshold_std",
            "cover_mean_score_mean",
            "cover_mean_score_std",
            "stego_mean_score_mean",
            "stego_mean_score_std",
        ]
        write_csv(args.grouped_csv, grouped_rows, grouped_fields)


if __name__ == "__main__":
    main()
