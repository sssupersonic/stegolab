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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.detectors import (  # noqa: E402
    ClassificationRecord,
    LightweightStegoCNN,
    StegoClassificationDataset,
    build_paired_records,
    expand_pairs_to_records,
    predict_probabilities,
    split_paired_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight CNN steganalysis detector.")
    parser.add_argument("--cover-dir", type=Path, required=True, help="Directory containing cover images.")
    parser.add_argument("--stego-dir", type=Path, required=True, help="Directory containing stego images.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoints and reports.")
    parser.add_argument("--tag", default="cnn_experiment", help="Short experiment tag used in reports.")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of matched pairs to use.")
    parser.add_argument("--image-size", type=int, default=128, help="Input image size.")
    parser.add_argument("--crop-size", type=int, default=64, help="Optional crop size used after resize.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Adam weight decay.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Pair-level train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Pair-level val split ratio.")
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
        "--disable-fixed-preprocess",
        action="store_true",
        help="Deprecated alias for --preprocess-mode raw_gray.",
    )
    return parser.parse_args()


def resolve_preprocess_mode(args: argparse.Namespace) -> str:
    if args.disable_fixed_preprocess:
        return "raw_gray"
    return str(args.preprocess_mode)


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


def best_accuracy_from_scores(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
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


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, object]:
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


def save_split_csv(output_path: Path, split_records: dict[str, list[ClassificationRecord]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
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
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "val_loss", "val_auc", "val_accuracy"],
        )
        writer.writeheader()
        writer.writerows(history)


def save_predictions_csv(
    output_path: Path,
    records: list[ClassificationRecord],
    probabilities: np.ndarray,
    predictions: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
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


def plot_training_curves(output_path: Path, history: list[dict[str, float]]) -> None:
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


def plot_roc(output_path: Path, labels: np.ndarray, probabilities: np.ndarray, *, title: str) -> None:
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


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    preprocess_mode = resolve_preprocess_mode(args)

    pairs = build_paired_records(args.cover_dir, args.stego_dir, limit=args.limit)
    split_pairs = split_paired_records(
        pairs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    split_records = expand_pairs_to_records(split_pairs)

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

    model = LightweightStegoCNN(preprocess_mode=preprocess_mode).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, float]] = []
    best_state: dict[str, object] | None = None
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
            f"[epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_auc={val_metrics['auc']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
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
                    "preprocess_mode": preprocess_mode,
                    "disable_fixed_preprocess": args.disable_fixed_preprocess,
                },
            }
            torch.save(best_state, output_dir / "best_model.pt")

    if best_state is None:
        raise SystemExit("training failed to produce a checkpoint")

    model.load_state_dict(best_state["model_state_dict"])
    test_metrics = evaluate(model, loaders["test"], criterion, device)

    save_history_csv(output_dir / "training_history.csv", history)
    save_predictions_csv(
        output_dir / "test_predictions.csv",
        split_records["test"],
        test_metrics["probabilities"],
        test_metrics["predictions"],
    )
    plot_training_curves(output_dir / "training_curves.png", history)
    plot_roc(
        output_dir / "test_roc.png",
        test_metrics["labels"],
        test_metrics["probabilities"],
        title=f"{args.tag} Test ROC",
    )

    confusion = test_metrics["confusion_matrix"]
    probabilities = test_metrics["probabilities"]
    labels = test_metrics["labels"]
    cover_scores = probabilities[labels == 0]
    stego_scores = probabilities[labels == 1]

    summary = {
        "tag": args.tag,
        "cover_dir": str(args.cover_dir),
        "stego_dir": str(args.stego_dir),
        "device": str(device),
        "seed": args.seed,
        "num_pairs": len(pairs),
        "pair_split_counts": {split: len(split_pairs[split]) for split in ("train", "val", "test")},
        "sample_split_counts": {split: len(split_records[split]) for split in ("train", "val", "test")},
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "crop_size": args.crop_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "preprocess_mode": preprocess_mode,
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

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
