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
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.detectors import (  # noqa: E402
    ClassificationRecord,
    LightweightStegoCNN,
    StegoClassificationDataset,
    build_algorithm_group_records,
    predict_probabilities,
    split_algorithm_group_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a binary cover-vs-stego detector using both LSB and DCT stego images.")
    parser.add_argument("--cover-dir", type=Path, required=True, help="Directory containing cover images.")
    parser.add_argument("--lsb-dir", type=Path, required=True, help="Directory containing LSB stego images.")
    parser.add_argument("--dct-dir", type=Path, required=True, help="Directory containing DCT stego images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoints and reports.")
    parser.add_argument("--tag", default="cnn_cover_vs_stego", help="Short experiment tag used in reports.")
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
        default="raw_rgb",
        help="Fixed preprocessing mode used before the CNN backbone.",
    )
    parser.add_argument("--summary-csv", type=Path, default=None, help="Optional path to save a one-row summary CSV.")
    parser.add_argument(
        "--balanced-train-sampler",
        action="store_true",
        help="Use a weighted sampler to balance cover and stego samples during training.",
    )
    parser.add_argument(
        "--positive-weight",
        type=float,
        default=None,
        help="Optional BCE positive-class weight. Useful when mixed stego samples dominate cover samples.",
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


def expand_groups_to_presence_records(groups_by_split) -> dict[str, list[ClassificationRecord]]:
    output: dict[str, list[ClassificationRecord]] = {}
    for split, groups in groups_by_split.items():
        records: list[ClassificationRecord] = []
        for group in groups:
            records.append(
                ClassificationRecord(
                    sample_id=group.sample_id,
                    image_path=group.cover_path,
                    label=0,
                    split=split,
                    source="cover",
                )
            )
            records.append(
                ClassificationRecord(
                    sample_id=group.sample_id,
                    image_path=group.lsb_path,
                    label=1,
                    split=split,
                    source="lsb",
                )
            )
            records.append(
                ClassificationRecord(
                    sample_id=group.sample_id,
                    image_path=group.dct_path,
                    label=1,
                    split=split,
                    source="dct",
                )
            )
        output[split] = records
    return output


def build_train_sampler(records: list[ClassificationRecord]) -> WeightedRandomSampler:
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2).astype(np.float64)
    class_weights = np.zeros_like(class_counts)
    nonzero = class_counts > 0
    class_weights[nonzero] = 1.0 / class_counts[nonzero]
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(records),
        replacement=True,
    )


def build_dataloaders(
    split_records,
    *,
    image_size,
    crop_size,
    batch_size,
    num_workers,
    pin_memory,
    balanced_train_sampler: bool,
):
    loaders = {}
    for split, records in split_records.items():
        dataset = StegoClassificationDataset(
            records,
            image_size=image_size,
            crop_size=crop_size,
            augment=(split == "train"),
        )
        sampler = build_train_sampler(records) if split == "train" and balanced_train_sampler else None
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    return loaders


def train_one_epoch(model, loader, optimizer, criterion, device):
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


def best_accuracy_from_scores(labels, scores):
    thresholds = np.unique(scores)
    thresholds = np.concatenate(([0.0], thresholds, [1.0]))
    best_accuracy = -1.0
    best_threshold = 0.5
    for threshold in thresholds:
        predictions = (scores >= threshold).astype(np.int32)
        accuracy = accuracy_score(labels, predictions)
        if accuracy > best_accuracy:
            best_accuracy = float(accuracy)
            best_threshold = float(threshold)
    return best_accuracy, best_threshold


def evaluate(model, loader, criterion, device):
    probabilities, labels = predict_probabilities(model, loader, device)
    labels_tensor = torch.from_numpy(labels).float()
    probabilities_tensor = torch.from_numpy(probabilities).float()
    logits_tensor = torch.logit(probabilities_tensor.clamp(1e-6, 1 - 1e-6))
    loss = float(criterion(logits_tensor, labels_tensor).item())

    predictions = (probabilities >= 0.5).astype(np.int32)
    auc = float(roc_auc_score(labels, probabilities))
    accuracy = float(accuracy_score(labels, predictions))
    best_accuracy, best_threshold = best_accuracy_from_scores(labels, probabilities)
    cm = confusion_matrix(labels, predictions, labels=[0, 1])

    return {
        "loss": loss,
        "auc": auc,
        "accuracy": accuracy,
        "best_accuracy": best_accuracy,
        "best_threshold": best_threshold,
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
        "confusion_matrix": cm.astype(int),
    }


def save_split_csv(output_path, split_records):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "sample_id", "source", "label", "image_path"])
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


def save_history_csv(output_path, history):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "val_auc", "val_accuracy"])
        writer.writeheader()
        writer.writerows(history)


def save_predictions_csv(output_path, records, probabilities, predictions):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "source", "label", "image_path", "probability", "prediction"],
        )
        writer.writeheader()
        for record, probability, prediction in zip(records, probabilities, predictions):
            writer.writerow(
                {
                    "sample_id": record.sample_id,
                    "source": record.source,
                    "label": record.label,
                    "image_path": str(record.image_path),
                    "probability": f"{float(probability):.6f}",
                    "prediction": int(prediction),
                }
            )


def plot_training_curves(output_path, history):
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    val_auc = [item["val_auc"] for item in history]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, val_auc, marker="o", color="#C85C32", label="val_auc")
    axes[1].set_title("Validation AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_roc(output_path, labels, probabilities, *, title):
    fpr, tpr, _ = roc_curve(labels, probabilities)
    auc = roc_auc_score(labels, probabilities)

    figure, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="#1F77B4", linewidth=2, label=f"ROC (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)

    groups = build_algorithm_group_records(args.cover_dir, args.lsb_dir, args.dct_dir, limit=args.limit)
    split_groups = split_algorithm_group_records(
        groups,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    split_records = expand_groups_to_presence_records(split_groups)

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
        balanced_train_sampler=args.balanced_train_sampler,
    )

    model = LightweightStegoCNN(preprocess_mode=args.preprocess_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.positive_weight is None:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([float(args.positive_weight)], dtype=torch.float32, device=device)
        )

    history = []
    best_state = None
    best_val_auc = -1.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        val_metrics = evaluate(model, loaders["val"], criterion, device)
        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_auc": float(val_metrics["auc"]),
            "val_accuracy": float(val_metrics["accuracy"]),
        }
        history.append(history_row)
        print(
            f"[epoch {epoch:02d}] train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )
        if float(val_metrics["auc"]) > best_val_auc:
            best_val_auc = float(val_metrics["auc"])
            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auc": best_val_auc,
                "config": {
                    "tag": args.tag,
                    "image_size": args.image_size,
                    "crop_size": args.crop_size,
                    "preprocess_mode": args.preprocess_mode,
                    "task": "cover_vs_stego",
                    "cover_dir": str(args.cover_dir),
                    "lsb_dir": str(args.lsb_dir),
                    "dct_dir": str(args.dct_dir),
                    "balanced_train_sampler": bool(args.balanced_train_sampler),
                    "positive_weight": args.positive_weight,
                },
            }
            torch.save(best_state, output_dir / "best_model.pt")

    if best_state is None:
        raise SystemExit("training failed to produce a checkpoint")

    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = evaluate(model, loaders["test"], criterion, device)

    save_history_csv(output_dir / "training_history.csv", history)
    save_predictions_csv(output_dir / "test_predictions.csv", split_records["test"], test_metrics["probabilities"], test_metrics["predictions"])
    plot_training_curves(output_dir / "training_curves.png", history)
    plot_roc(output_dir / "test_roc.png", test_metrics["labels"], test_metrics["probabilities"], title=f"{args.tag} Test ROC")

    confusion = test_metrics["confusion_matrix"]
    probabilities = test_metrics["probabilities"]
    labels = test_metrics["labels"]
    cover_scores = probabilities[labels == 0]
    stego_scores = probabilities[labels == 1]
    lsb_scores = probabilities[[record.source == "lsb" for record in split_records["test"]]]
    dct_scores = probabilities[[record.source == "dct" for record in split_records["test"]]]

    summary = {
        "tag": args.tag,
        "dataset": "Picsum-100 cover vs mixed stego",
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
        "balanced_train_sampler": bool(args.balanced_train_sampler),
        "positive_weight": args.positive_weight,
        "best_epoch": int(best_state["epoch"]),
        "best_val_auc": float(best_state["val_auc"]),
        "test": {
            "loss": float(test_metrics["loss"]),
            "auc": float(test_metrics["auc"]),
            "accuracy": float(test_metrics["accuracy"]),
            "best_accuracy": float(test_metrics["best_accuracy"]),
            "best_threshold": float(test_metrics["best_threshold"]),
            "cover_mean_score": float(cover_scores.mean()),
            "stego_mean_score": float(stego_scores.mean()),
            "lsb_mean_score": float(lsb_scores.mean()) if lsb_scores.size else 0.0,
            "dct_mean_score": float(dct_scores.mean()) if dct_scores.size else 0.0,
            "confusion_matrix": {
                "tn": int(confusion[0, 0]),
                "fp": int(confusion[0, 1]),
                "fn": int(confusion[1, 0]),
                "tp": int(confusion[1, 1]),
            },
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
                    "dataset",
                    "preprocess_mode",
                    "num_triplets",
                    "best_epoch",
                    "test_auc",
                    "test_accuracy",
                    "best_accuracy",
                    "best_threshold",
                    "cover_mean_score",
                    "stego_mean_score",
                    "lsb_mean_score",
                    "dct_mean_score",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "tag": args.tag,
                    "dataset": summary["dataset"],
                    "preprocess_mode": args.preprocess_mode,
                    "num_triplets": len(groups),
                    "best_epoch": int(best_state["epoch"]),
                    "test_auc": f"{test_metrics['auc']:.6f}",
                    "test_accuracy": f"{test_metrics['accuracy']:.6f}",
                    "best_accuracy": f"{test_metrics['best_accuracy']:.6f}",
                    "best_threshold": f"{test_metrics['best_threshold']:.6f}",
                    "cover_mean_score": f"{cover_scores.mean():.6f}",
                    "stego_mean_score": f"{stego_scores.mean():.6f}",
                    "lsb_mean_score": f"{float(lsb_scores.mean()) if lsb_scores.size else 0.0:.6f}",
                    "dct_mean_score": f"{float(dct_scores.mean()) if dct_scores.size else 0.0:.6f}",
                }
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
