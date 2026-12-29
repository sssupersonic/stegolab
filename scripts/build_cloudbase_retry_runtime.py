from __future__ import annotations

from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "deploy_cloudbase_retry_runtime"
OUTPUT_ZIP = ROOT / "deploy_cloudbase_retry_runtime.zip"

FILES_TO_COPY = (
    ".dockerignore",
    "pyproject.toml",
    "README.md",
)

DIRS_TO_COPY = (
    "cloud_backend",
    "src",
)

MODEL_FILES = (
    (
        "outputs/models/cnn_cover_vs_stego_picsum_residual_lsb/best_model.pt",
        "outputs/models/cnn_cover_vs_stego_picsum_residual_lsb/best_model.pt",
    ),
    (
        "outputs/models/cnn_lsb_vs_dct_picsum/best_model.pt",
        "outputs/models/cnn_lsb_vs_dct_picsum/best_model.pt",
    ),
)


CLOUDBASE_DOCKERFILE = """FROM docker.m.daocloud.io/library/python:3.10-slim

ENV PYTHONUNBUFFERED=1 \\
    PIP_NO_CACHE_DIR=1 \\
    PIP_DISABLE_PIP_VERSION_CHECK=1 \\
    PIP_DEFAULT_TIMEOUT=300 \\
    PYTHONPATH=/app/src

WORKDIR /app

COPY cloud_backend/requirements.txt /app/cloud_backend/requirements.txt
RUN pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple \\
    && pip config set global.trusted-host mirrors.cloud.tencent.com \\
    && pip install --upgrade pip \\
    && grep -v '^torch' /app/cloud_backend/requirements.txt > /tmp/requirements-no-torch.txt \\
    && pip install --retries 10 --timeout 300 -r /tmp/requirements-no-torch.txt \\
    && pip install --retries 10 --timeout 300 torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu

COPY src /app/src
COPY cloud_backend /app/cloud_backend
COPY outputs/models /app/outputs/models
COPY pyproject.toml README.md /app/

EXPOSE 8080

CMD ["uvicorn", "cloud_backend.app.main:app", "--host", "0.0.0.0", "--port", "8080"]
"""


def _ignore_runtime_noise(_dir: str, names: list[str]) -> set[str]:
    ignored = {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".DS_Store",
        "Thumbs.db",
    }
    return {name for name in names if name in ignored or name.endswith((".pyc", ".pyo", ".pyd"))}


def _reset_output_dir() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _copy_file(source_relative: str, target_relative: str | None = None) -> None:
    source = ROOT / source_relative
    target = OUTPUT_DIR / (target_relative or source_relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_dir(relative_path: str) -> None:
    source = ROOT / relative_path
    target = OUTPUT_DIR / relative_path
    shutil.copytree(source, target, ignore=_ignore_runtime_noise)


def _write_dockerfile() -> None:
    dockerfile = OUTPUT_DIR / "Dockerfile"
    dockerfile.write_text(CLOUDBASE_DOCKERFILE, encoding="utf-8")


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
    for source_relative, target_relative in MODEL_FILES:
        _copy_file(source_relative, target_relative)
    _write_dockerfile()
    _build_zip()
    print(f"Created retry runtime directory: {OUTPUT_DIR}")
    print(f"Created retry runtime zip: {OUTPUT_ZIP}")


if __name__ == "__main__":
    main()
