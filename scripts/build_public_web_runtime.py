from __future__ import annotations

from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "deploy_public_web_runtime"
OUTPUT_ZIP = ROOT / "deploy_public_web_runtime.zip"

FILES_TO_COPY = (
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "README.md",
)

DIRS_TO_COPY = (
    "cloud_backend",
    "src",
    "webapp",
)

MODEL_DIRS = (
    "cnn_cover_vs_stego_picsum_residual_lsb",
    "cnn_lsb_vs_dct_picsum",
)


def _reset_output_dir() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _copy_file(relative_path: str) -> None:
    source = ROOT / relative_path
    target = OUTPUT_DIR / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _ignore_runtime_noise(_dir: str, names: list[str]) -> set[str]:
    ignored = {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".DS_Store",
        "Thumbs.db",
    }
    return {name for name in names if name in ignored or name.endswith((".pyc", ".pyo", ".pyd"))}


def _copy_dir(relative_path: str) -> None:
    source = ROOT / relative_path
    target = OUTPUT_DIR / relative_path
    shutil.copytree(source, target, ignore=_ignore_runtime_noise)


def _copy_models() -> None:
    for model_name in MODEL_DIRS:
        source = ROOT / "outputs" / "models" / model_name
        target = OUTPUT_DIR / "outputs" / "models" / model_name
        shutil.copytree(source, target, ignore=_ignore_runtime_noise)


def _build_zip() -> None:
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in OUTPUT_DIR.rglob("*"):
            if path.is_dir():
                continue
            archive.write(path, path.relative_to(OUTPUT_DIR).as_posix())


def main() -> None:
    _reset_output_dir()
    for relative_path in FILES_TO_COPY:
        _copy_file(relative_path)
    for relative_path in DIRS_TO_COPY:
        _copy_dir(relative_path)
    _copy_models()
    _build_zip()
    print(f"Created runtime directory: {OUTPUT_DIR}")
    print(f"Created runtime zip: {OUTPUT_ZIP}")


if __name__ == "__main__":
    main()
