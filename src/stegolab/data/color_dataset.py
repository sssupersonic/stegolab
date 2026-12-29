from __future__ import annotations

import csv
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image
from torchvision.datasets import CIFAR10


@dataclass(frozen=True)
class ExportedColorSample:
    index: int
    label: int
    class_name: str
    output_path: Path


def export_cifar10_subset(
    output_dir: str | Path,
    *,
    root: str | Path,
    limit: int = 100,
    image_size: int = 128,
    train: bool = True,
) -> list[ExportedColorSample]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if image_size <= 0 or image_size % 8 != 0:
        raise ValueError("image_size must be a positive multiple of 8")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset = CIFAR10(root=str(root), train=train, download=True)
    samples: list[ExportedColorSample] = []

    for index in range(min(limit, len(dataset))):
        image, label = dataset[index]
        resized = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        class_name = dataset.classes[label].replace(" ", "_")
        filename = f"{index:05d}_{class_name}.png"
        target = output_path / filename
        resized.save(target)
        samples.append(
            ExportedColorSample(
                index=index,
                label=int(label),
                class_name=class_name,
                output_path=target,
            )
        )

    manifest_path = output_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["index", "label", "class_name", "output_path"],
        )
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "index": sample.index,
                    "label": sample.label,
                    "class_name": sample.class_name,
                    "output_path": str(sample.output_path.resolve()),
                }
            )

    return samples


def export_picsum_subset(
    output_dir: str | Path,
    *,
    limit: int = 100,
    image_size: int = 128,
    page: int = 1,
) -> list[ExportedColorSample]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if image_size <= 0 or image_size % 8 != 0:
        raise ValueError("image_size must be a positive multiple of 8")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    listing_request = Request(
        f"https://picsum.photos/v2/list?page={page}&limit={limit}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urlopen(listing_request, timeout=30) as response:
        records = json.load(response)

    samples: list[ExportedColorSample] = []
    manifest_rows: list[dict[str, object]] = []
    for index, record in enumerate(records):
        image_request = Request(
            f"https://picsum.photos/id/{record['id']}/{image_size}/{image_size}.jpg",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urlopen(image_request, timeout=30) as response:
            image = Image.open(BytesIO(response.read())).convert("RGB")

        filename = f"{index:05d}_picsum_{record['id']}.png"
        target = output_path / filename
        image.save(target)

        samples.append(
            ExportedColorSample(
                index=index,
                label=-1,
                class_name="picsum",
                output_path=target,
            )
        )
        manifest_rows.append(
            {
                "index": index,
                "label": -1,
                "class_name": "picsum",
                "author": record.get("author", ""),
                "source_id": record.get("id", ""),
                "source_url": record.get("download_url", ""),
                "output_path": str(target.resolve()),
            }
        )

    manifest_path = output_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "label",
                "class_name",
                "author",
                "source_id",
                "source_url",
                "output_path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return samples
