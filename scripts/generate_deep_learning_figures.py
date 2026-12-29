from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import textwrap

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import read_image  # noqa: E402
from stegolab.detectors import (  # noqa: E402
    attempt_two_stage_auto_extract,
    classify_two_stage_array,
    load_two_stage_pipeline,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-ready figures for the deep learning extension.")
    parser.add_argument("--cover-dir", type=Path, required=True)
    parser.add_argument("--lsb-dir", type=Path, required=True)
    parser.add_argument("--dct-dir", type=Path, required=True)
    parser.add_argument("--presence-checkpoint", type=Path, required=True)
    parser.add_argument("--family-checkpoint", type=Path, required=True)
    parser.add_argument("--combined-summary-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--presence-threshold", type=float, default=0.90)
    parser.add_argument("--family-threshold", type=float, default=0.46)
    parser.add_argument("--min-joint-confidence", type=float, default=0.40)
    return parser.parse_args()


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image, image, image], axis=-1)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def shorten(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def generate_dataset_contact_sheet(output_path: Path, cover_dir: Path, lsb_dir: Path, dct_dir: Path) -> None:
    sample_names = sorted(path.name for path in cover_dir.glob("*.png"))[:4]
    figure, axes = plt.subplots(len(sample_names), 3, figsize=(10.5, 9.0))
    columns = [("Cover", cover_dir), ("LSB Stego", lsb_dir), ("DCT Stego", dct_dir)]

    for row_index, sample_name in enumerate(sample_names):
        for col_index, (title, folder) in enumerate(columns):
            ax = axes[row_index, col_index]
            image = to_rgb(read_image(folder / sample_name))
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_index == 0:
                ax.set_title(title)
            if col_index == 0:
                ax.set_ylabel(sample_name, rotation=90, fontsize=9)

    figure.suptitle("Picsum-100 Color Dataset and Corresponding Stego Samples", fontsize=14, fontweight="bold")
    figure.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def generate_results_board(output_path: Path, combined_summary_dir: Path, presence_ckpt: Path, family_ckpt: Path) -> None:
    presence_dir = presence_ckpt.resolve().parent
    family_dir = family_ckpt.resolve().parent
    combined_summary = json.loads((combined_summary_dir / "summary.json").read_text(encoding="utf-8"))
    presence_summary = json.loads((presence_dir / "summary.json").read_text(encoding="utf-8"))
    family_summary = json.loads((family_dir / "summary.json").read_text(encoding="utf-8"))

    panels = [
        ("Stage 1 ROC", presence_dir / "test_roc.png"),
        ("Stage 2 ROC", family_dir / "test_roc.png"),
        ("Combined Confusion Matrix", combined_summary_dir / "combined_confusion_matrix.png"),
        ("Combined Multiclass ROC", combined_summary_dir / "combined_multiclass_roc.png"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, image_path) in zip(axes.flat, panels):
        image = to_rgb(read_image(image_path))
        ax.imshow(image)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    summary_text = (
        f"Stage 1 AUC={presence_summary['test']['auc']:.4f}, Acc={presence_summary['test']['accuracy']:.4f} | "
        f"Stage 2 AUC={family_summary['test']['auc']:.4f}, Acc={family_summary['test']['accuracy']:.4f}\n"
        f"Combined Test Acc={combined_summary['test']['accuracy']:.4f}, "
        f"Macro-F1={combined_summary['test']['macro_f1']:.4f}, "
        f"Macro-AUC={combined_summary['test']['macro_auc_ovr']:.4f}\n"
        f"Thresholds: presence={combined_summary['presence_threshold']:.2f}, family={combined_summary['family_threshold']:.2f}"
    )
    figure.text(0.5, 0.03, summary_text, ha="center", va="bottom", fontsize=10)
    figure.suptitle("Two-Stage Deep Learning Pipeline Results", fontsize=14, fontweight="bold")
    figure.tight_layout(rect=[0, 0.08, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def add_probability_bar(ax, prediction) -> None:
    labels = list(prediction.probability_map.keys())
    values = [prediction.probability_map[label] for label in labels]
    colors = ["#4C78A8", "#E45756", "#54A24B"]
    ax.bar(labels, values, color=colors[: len(labels)])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Probability")
    for idx, value in enumerate(values):
        ax.text(idx, value + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=9)


def wrap_text(text: str, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=False))


def generate_auto_extract_examples(
    output_path: Path,
    pipeline,
    lsb_demo_path: Path,
    dct_demo_path: Path,
    min_joint_confidence: float,
) -> None:
    examples = [
        ("LSB Demo", lsb_demo_path),
        ("DCT Demo", dct_demo_path),
    ]

    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for row_index, (title, path) in enumerate(examples):
        image = read_image(path)
        prediction = classify_two_stage_array(pipeline, image)
        extraction = attempt_two_stage_auto_extract(image, prediction, min_joint_confidence=min_joint_confidence)

        axes[row_index, 0].imshow(to_rgb(image))
        axes[row_index, 0].set_title(title)
        axes[row_index, 0].set_xticks([])
        axes[row_index, 0].set_yticks([])

        add_probability_bar(axes[row_index, 1], prediction)
        axes[row_index, 1].set_title(f"{title} Probabilities")

        message = extraction.extracted_text if extraction.extracted_text else "(no extracted text)"
        metrics_text = (
            f"pred={prediction.predicted_label}\n"
            f"presence={prediction.presence_score:.4f}\n"
            f"family={'' if prediction.family_score is None else f'{prediction.family_score:.4f}'}\n"
            f"joint={prediction.joint_confidence:.4f}\n"
            f"extract={'yes' if extraction.should_extract else 'no'}\n\n"
            f"{wrap_text(message, width=18)}"
        )
        axes[row_index, 2].axis("off")
        axes[row_index, 2].text(
            0.0,
            1.0,
            metrics_text,
            va="top",
            ha="left",
            fontsize=10,
            family="sans-serif",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F6F6F6", "edgecolor": "#CCCCCC"},
        )

    figure.suptitle("Automatic Identification and Payload Recovery Examples", fontsize=14, fontweight="bold")
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = load_two_stage_pipeline(
        args.presence_checkpoint,
        args.family_checkpoint,
        device=args.device,
        presence_threshold=args.presence_threshold,
        family_threshold=args.family_threshold,
    )

    dataset_output = args.output_dir / "dataset_triplets_contact_sheet.png"
    results_output = args.output_dir / "two_stage_results_board.png"
    examples_output = args.output_dir / "auto_extract_examples.png"

    generate_dataset_contact_sheet(dataset_output, args.cover_dir, args.lsb_dir, args.dct_dir)
    generate_results_board(results_output, args.combined_summary_dir, args.presence_checkpoint, args.family_checkpoint)
    generate_auto_extract_examples(
        examples_output,
        pipeline,
        ROOT / "outputs" / "figures" / "lsb_demo_picsum.png",
        ROOT / "outputs" / "figures" / "dct_demo_picsum.png",
        args.min_joint_confidence,
    )

    manifest = {
        "dataset_contact_sheet": shorten(dataset_output),
        "results_board": shorten(results_output),
        "auto_extract_examples": shorten(examples_output),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
