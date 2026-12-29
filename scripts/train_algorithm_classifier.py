from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.detectors import (  # noqa: E402
    ALGORITHM_CLASS_NAMES,
    ClassificationRecord,
    LightweightStegoCNN,
    StegoClassificationDataset,
    build_algorithm_group_records,
    expand_algorithm_groups_to_records,
    predict_multiclass_probabilities,
    split_algorithm_group_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multiclass lightweight CNN to classify cover/LSB/DCT images.")
    parser.add_argument("--cover-dir", type=Path, required=True, help="Directory containing cover images.")
    parser.add_argument("--lsb-dir", type=Path, required=True, help="Directory containing LSB stego images.")
    parser.add_argument("--dct-dir", type=Path, required=True, help="Directory containing DCT stego images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoints and reports.")
    parser.add_argument("--tag", default="cnn_algorithm_classifier", help="Short experiment tag used in reports.")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of matched triplets to use.")
    parser.add_argument("--image-size", type=int, default=128, help="Input image size.")
    parser.add_argument("--crop-size", type=int, default=128, help="Optional crop size used after resize.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Adam weight decay.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Triplet-level train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Triplet-level val split ratio.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Training device.")
    parser.add_argument("--num-workers", type=int, default=0, help="PyTorch dataloader workers.")
    parser.add_argument(
        "--preprocess-mode",
        choices=[
            "residual_lsb",
            "residual_tlu_lsb",
            "residual_only",
            "residual_tlu",
            "hybrid_rgb_residual_lsb",
            "hybrid_rgb_residual_tlu_lsb",
            "raw_gray",
            "raw_rgb",
        ],
        default="residual_lsb",
        help="Fixed preprocessing mode used before the CNN backbone.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Optional path to save a one-row experiment summary CSV.",
    )
    parser.add_argument(
        "--per-class-csv",
        type=Path,
        default=None,
        help="Optional path to save per-class precision/recall/F1 metrics.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloaders(
    split_records: dict[str, list[ClassificationRecord]],
    *,
    image_size: int,
    crop_size: int | None,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> dict[str, DataLoader]:
    loaders: dict[str, DataLoader] = {}
    for split, records in split_records.items():
        dataset = StegoClassificationDataset(
            records,
            image_size=image_size,
            crop_size=crop_size,
            augment=(split == "train"),
            label_dtype="long",
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    return loaders


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_count += batch_size

    return total_loss / max(total_count, 1)


def compute_per_class_auc(labels: np.ndarray, probabilities: np.ndarray, class_count: int) -> dict[int, float]:
    auc_map: dict[int, float] = {}
    binary_targets = label_binarize(labels, classes=list(range(class_count)))
    for class_index in range(class_count):
        targets = binary_targets[:, class_index]
        if len(np.unique(targets)) < 2:
            auc_map[class_index] = float("nan")
            continue
        auc_map[class_index] = float(roc_auc_score(targets, probabilities[:, class_index]))
    return auc_map


def evaluate_multiclass(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...],
) -> dict[str, object]:
    probabilities, labels = predict_multiclass_probabilities(model, loader, device)
    predictions = probabilities.argmax(axis=1)

    logits = np.log(np.clip(probabilities, 1e-8, 1.0))
    logits_tensor = torch.from_numpy(logits).float()
    labels_tensor = torch.from_numpy(labels).long()
    loss = float(criterion(logits_tensor, labels_tensor).item())

    accuracy = float(accuracy_score(labels, predictions))
    macro_f1 = float(f1_score(labels, predictions, average="macro"))
    cm = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    per_class_auc = compute_per_class_auc(labels, probabilities, len(class_names))

    try:
        macro_auc = float(
            roc_auc_score(
                label_binarize(labels, classes=list(range(len(class_names)))),
                probabilities,
                average="macro",
                multi_class="ovr",
            )
        )
    except ValueError:
        macro_auc = float("nan")

    per_class_metrics: list[dict[str, object]] = []
    for class_index, class_name in enumerate(class_names):
        tp = int(cm[class_index, class_index])
        fp = int(cm[:, class_index].sum() - tp)
        fn = int(cm[class_index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1_value = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class_metrics.append(
            {
                "class_index": class_index,
                "class_name": class_name,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1_value),
                "support": int(cm[class_index, :].sum()),
                "auc_ovr": per_class_auc[class_index],
            }
        )

    return {
        "loss": loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_auc_ovr": macro_auc,
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
        "confusion_matrix": cm.astype(int),
        "per_class_metrics": per_class_metrics,
    }


def save_split_csv(output_path: Path, split_records: dict[str, list[ClassificationRecord]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "sample_id", "source", "label", "image_path"],
        )
        writer.writeheader()
        for split, records in split_records.items():
            for record in records:
                writer.writerow(
                    {
                        "split": split,
                        "sample_id": record.sample_id,
                        "source": record.source,
                        "label": record.label,
                        "image_path": str(record.image_path),
                    }
                )


def save_history_csv(output_path: Path, history: list[dict[str, float]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
                "val_macro_auc_ovr",
            ],
        )
        writer.writeheader()
        writer.writerows(history)


def save_predictions_csv(
    output_path: Path,
    records: list[ClassificationRecord],
    probabilities: np.ndarray,
    predictions: np.ndarray,
    class_names: tuple[str, ...],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "source",
        "label",
        "label_name",
        "image_path",
        "predicted_label",
        "predicted_name",
        "confidence",
    ] + [f"probability_{name}" for name in class_names]
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record, probability_row, prediction in zip(records, probabilities, predictions):
            row = {
                "sample_id": record.sample_id,
                "source": record.source,
                "label": record.label,
                "label_name": class_names[int(record.label)],
                "image_path": str(record.image_path),
                "predicted_label": int(prediction),
                "predicted_name": class_names[int(prediction)],
                "confidence": f"{float(probability_row[int(prediction)]):.6f}",
            }
            for index, class_name in enumerate(class_names):
                row[f"probability_{class_name}"] = f"{float(probability_row[index]):.6f}"
            writer.writerow(row)


def plot_training_curves(output_path: Path, history: list[dict[str, float]]) -> None:
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    val_accuracy = [item["val_accuracy"] for item in history]
    val_macro_f1 = [item["val_macro_f1"] for item in history]

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, val_accuracy, marker="o", color="#1F77B4", label="val_accuracy")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()

    axes[2].plot(epochs, val_macro_f1, marker="o", color="#C85C32", label="val_macro_f1")
    axes[2].set_title("Validation Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].legend()

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(
    output_path: Path,
    matrix: np.ndarray,
    class_names: tuple[str, ...],
    *,
    title: str,
) -> None:
    figure, ax = plt.subplots(figsize=(5.4, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    max_value = float(matrix.max()) if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            color = "white" if max_value and value >= max_value * 0.5 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_multiclass_roc(
    output_path: Path,
    labels: np.ndarray,
    probabilities: np.ndarray,
    class_names: tuple[str, ...],
) -> None:
    binary_targets = label_binarize(labels, classes=list(range(len(class_names))))
    figure, ax = plt.subplots(figsize=(5.6, 5.0))
    colors = ["#4C78A8", "#E45756", "#54A24B", "#B279A2"]
    for class_index, class_name in enumerate(class_names):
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
            label=f"{class_name} vs rest (AUC={auc_value:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Algorithm Classifier ROC")
    ax.legend(loc="lower right")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_optional_summary_csv(
    output_path: Path,
    *,
    tag: str,
    dataset_name: str,
    preprocess_mode: str,
    num_triplets: int,
    best_epoch: int,
    test_accuracy: float,
    test_macro_f1: float,
    test_macro_auc_ovr: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "tag",
                "dataset",
                "preprocess_mode",
                "num_triplets",
                "best_epoch",
                "test_accuracy",
                "test_macro_f1",
                "test_macro_auc_ovr",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "tag": tag,
                "dataset": dataset_name,
                "preprocess_mode": preprocess_mode,
                "num_triplets": num_triplets,
                "best_epoch": best_epoch,
                "test_accuracy": f"{test_accuracy:.6f}",
                "test_macro_f1": f"{test_macro_f1:.6f}",
                "test_macro_auc_ovr": f"{test_macro_auc_ovr:.6f}",
            }
        )


def write_optional_per_class_csv(output_path: Path, metrics: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["class_index", "class_name", "precision", "recall", "f1", "support", "auc_ovr"],
        )
        writer.writeheader()
        writer.writerows(metrics)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    class_names = tuple(ALGORITHM_CLASS_NAMES)

    groups = build_algorithm_group_records(
        args.cover_dir,
        args.lsb_dir,
        args.dct_dir,
        limit=args.limit,
    )
    split_groups = split_algorithm_group_records(
        groups,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    split_records = expand_algorithm_groups_to_records(split_groups)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_split_csv(output_dir / "split_records.csv", split_records)

    pin_memory = device.type == "cuda"
    loaders = build_dataloaders(
        split_records,
        image_size=args.image_size,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = LightweightStegoCNN(
        preprocess_mode=args.preprocess_mode,
        num_classes=len(class_names),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    best_state: dict[str, object] | None = None
    best_val_macro_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        val_metrics = evaluate_multiclass(model, loaders["val"], criterion, device, class_names)
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_macro_auc_ovr": float(val_metrics["macro_auc_ovr"]),
        }
        history.append(history_row)
        print(
            f"[epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_macro_auc={val_metrics['macro_auc_ovr']:.4f}"
        )

        if float(val_metrics["macro_f1"]) > best_val_macro_f1:
            best_val_macro_f1 = float(val_metrics["macro_f1"])
            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": best_val_macro_f1,
                "config": {
                    "tag": args.tag,
                    "image_size": args.image_size,
                    "crop_size": args.crop_size,
                    "preprocess_mode": args.preprocess_mode,
                    "num_classes": len(class_names),
                    "class_names": list(class_names),
                    "cover_dir": str(args.cover_dir),
                    "lsb_dir": str(args.lsb_dir),
                    "dct_dir": str(args.dct_dir),
                },
            }
            torch.save(best_state, output_dir / "best_model.pt")

    if best_state is None:
        raise SystemExit("training failed to produce a checkpoint")

    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = evaluate_multiclass(model, loaders["test"], criterion, device, class_names)

    save_history_csv(output_dir / "training_history.csv", history)
    save_predictions_csv(
        output_dir / "test_predictions.csv",
        split_records["test"],
        test_metrics["probabilities"],
        test_metrics["predictions"],
        class_names,
    )
    plot_training_curves(output_dir / "training_curves.png", history)
    plot_confusion_matrix(
        output_dir / "test_confusion_matrix.png",
        test_metrics["confusion_matrix"],
        class_names,
        title=f"{args.tag} Test Confusion Matrix",
    )
    plot_multiclass_roc(
        output_dir / "test_multiclass_roc.png",
        test_metrics["labels"],
        test_metrics["probabilities"],
        class_names,
    )

    summary = {
        "tag": args.tag,
        "dataset": "Picsum-100 cover/LSB/DCT triplets",
        "cover_dir": str(args.cover_dir),
        "lsb_dir": str(args.lsb_dir),
        "dct_dir": str(args.dct_dir),
        "device": str(device),
        "seed": args.seed,
        "num_triplets": len(groups),
        "group_split_counts": {split: len(split_groups[split]) for split in ("train", "val", "test")},
        "sample_split_counts": {split: len(split_records[split]) for split in ("train", "val", "test")},
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "crop_size": args.crop_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "preprocess_mode": args.preprocess_mode,
        "class_names": list(class_names),
        "best_epoch": int(best_state["epoch"]),
        "best_val_macro_f1": float(best_state["val_macro_f1"]),
        "test": {
            "loss": float(test_metrics["loss"]),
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
        write_optional_summary_csv(
            args.summary_csv,
            tag=args.tag,
            dataset_name=summary["dataset"],
            preprocess_mode=args.preprocess_mode,
            num_triplets=len(groups),
            best_epoch=int(best_state["epoch"]),
            test_accuracy=float(test_metrics["accuracy"]),
            test_macro_f1=float(test_metrics["macro_f1"]),
            test_macro_auc_ovr=float(test_metrics["macro_auc_ovr"]),
        )
    if args.per_class_csv:
        write_optional_per_class_csv(args.per_class_csv, test_metrics["per_class_metrics"])

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
