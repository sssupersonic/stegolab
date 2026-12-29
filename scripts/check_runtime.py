from __future__ import annotations

import importlib.util
import os
import sys


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def main() -> None:
    print("python_executable:", sys.executable)
    print("conda_env:", os.environ.get("CONDA_DEFAULT_ENV"))
    for name in ["torch", "cv2", "numpy", "matplotlib", "PIL", "skimage", "docx"]:
        print(f"{name}: {has_module(name)}")


if __name__ == "__main__":
    main()
