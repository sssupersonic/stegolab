from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image  # noqa: E402
from stegolab.detectors import LightweightStegoCNN  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight CNN steganalysis inference on one image or a directory.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pt.")
    parser.add_argument("--input", type=Path, required=True, help="Image file or directory.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON/CSV output path.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Inference device.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for stego prediction.")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> LightweightStegoCNN:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    preprocess_mode = config.get("preprocess_mode")
    if preprocess_mode is None:
        preprocess_mode = "raw_gray" if config.get("disable_fixed_preprocess", False) else "residual_lsb"
    model = LightweightStegoCNN(preprocess_mode=str(preprocess_mode))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def image_to_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = read_image(path, flags=cv2.IMREAD_COLOR)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (image_size, image_size):
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
    return tensor.unsqueeze(0)


@torch.inference_mode()
def predict_one(model: LightweightStegoCNN, tensor: torch.Tensor, device: torch.device) -> float:
    logits = model(tensor.to(device))
    probability = torch.sigmoid(logits).item()
    return float(probability)


def gather_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return list_image_files(input_path)
    raise SystemExit(f"input path does not exist: {input_path}")


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    image_size = int(checkpoint.get("config", {}).get("image_size", 128))
    model = load_model(args.checkpoint, device)

    files = gather_inputs(args.input)
    results = []
    for path in files:
        probability = predict_one(model, image_to_tensor(path, image_size), device)
        results.append(
            {
                "image_path": str(path),
                "score": probability,
                "prediction": "stego" if probability >= args.threshold else "cover",
            }
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".csv":
            with args.output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_path", "score", "prediction"])
                writer.writeheader()
                writer.writerows(results)
        else:
            with args.output.open("w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2, ensure_ascii=False)

    print(json.dumps(results[:5] if len(results) > 5 else results, indent=2, ensure_ascii=False))
    if len(results) > 5:
        print(f"... total {len(results)} results")


if __name__ == "__main__":
    main()
