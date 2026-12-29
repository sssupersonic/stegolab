from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.stegolab_gui import StegoLabApp  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the GUI, switch to the AI tab, and capture a screenshot.")
    parser.add_argument("--output", type=Path, required=True, help="Output screenshot path.")
    parser.add_argument("--delay-ms", type=int, default=1500, help="Delay before capture.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    app = StegoLabApp(root)
    app.notebook.select(app.ai_tab)
    app.ai_tab.load_sample()
    app.ai_tab.load_model_artifacts()
    app.ai_tab.run_auto_detect()

    def capture() -> None:
        root.update_idletasks()
        root.update()
        x = root.winfo_rootx()
        y = root.winfo_rooty()
        width = root.winfo_width()
        height = root.winfo_height()
        image = ImageGrab.grab(bbox=(x, y, x + width, y + height))
        image.save(args.output)
        root.destroy()

    root.after(args.delay_ms, capture)
    root.mainloop()
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
