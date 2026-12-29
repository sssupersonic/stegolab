from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import export_cifar10_subset, export_picsum_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a small public RGB dataset for midterm experiments.")
    parser.add_argument(
        "--output-dir",
        default="outputs/datasets/cifar10_rgb_128",
        help="Directory where resized PNG images will be exported.",
    )
    parser.add_argument(
        "--download-root",
        default="outputs/cache/cifar10",
        help="Directory used by torchvision to cache CIFAR-10.",
    )
    parser.add_argument("--limit", type=int, default=100, help="Number of images to export.")
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square output size. Must be divisible by 8.",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "cifar10", "picsum"),
        default="auto",
        help="Preferred public color image source.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
        help="CIFAR-10 split to export.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_source = args.source
    if args.source in ("auto", "cifar10"):
        try:
            samples = export_cifar10_subset(
                args.output_dir,
                root=args.download_root,
                limit=args.limit,
                image_size=args.image_size,
                train=args.split == "train",
            )
            dataset_source = "cifar10"
        except Exception as exc:
            if args.source == "cifar10":
                raise
            print(f"cifar10_download_failed: {exc}")
            samples = export_picsum_subset(
                args.output_dir,
                limit=args.limit,
                image_size=args.image_size,
            )
            dataset_source = "picsum"
    else:
        samples = export_picsum_subset(
            args.output_dir,
            limit=args.limit,
            image_size=args.image_size,
        )
        dataset_source = "picsum"

    manifest = Path(args.output_dir) / "manifest.csv"
    print(f"dataset_source: {dataset_source}")
    print(f"exported_images: {len(samples)}")
    print(f"dataset_dir: {Path(args.output_dir).resolve()}")
    print(f"manifest: {manifest.resolve()}")


if __name__ == "__main__":
    main()
