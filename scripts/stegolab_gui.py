from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.data import list_image_files, read_image, write_image
from stegolab.detectors import (
    DEFAULT_GROUP_SHAPE,
    DEFAULT_MASK,
    attempt_auto_extract,
    attempt_two_stage_auto_extract,
    classify_image_array,
    classify_two_stage_array,
    detect_image,
    detect_rs,
    load_algorithm_classifier,
    load_two_stage_pipeline,
)
from stegolab.metrics import bit_error_rate, byte_accuracy, compute_psnr, compute_ssim
from stegolab.stego import (
    DEFAULT_COEFFICIENT_POSITIONS,
    DEFAULT_QUANTIZATION_STEP,
    DEFAULT_REPETITION,
    calculate_capacity,
    calculate_dct_capacity,
    embed_dct_payload,
    embed_payload,
    extract_dct_payload,
    extract_payload,
)


OUTPUT_GUI_DIR = ROOT / "outputs" / "gui"
GUI_MANUAL_PATH = ROOT / "docs" / "notes" / "gui_manual.md"


def ensure_parent(path: str | Path) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def image_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image, image, image], axis=-1)
    return image[..., ::-1]


def make_photo(image: np.ndarray, size: tuple[int, int] = (320, 320)) -> ImageTk.PhotoImage:
    pil_image = Image.fromarray(image_to_rgb(image))
    pil_image.thumbnail(size)
    return ImageTk.PhotoImage(pil_image)


def build_visual_maps(cover: np.ndarray, stego: np.ndarray) -> dict[str, object]:
    diff = np.abs(stego.astype(np.int16) - cover.astype(np.int16)).astype(np.uint8)
    if diff.ndim == 2:
        residual_gray = diff
        changed_mask = diff > 0
    else:
        residual_gray = diff.max(axis=2)
        changed_mask = np.any(diff > 0, axis=2)

    max_diff = int(residual_gray.max()) if residual_gray.size else 0
    if max_diff > 0:
        enhanced_gray = np.clip(
            np.round(residual_gray.astype(np.float32) * (255.0 / max_diff)),
            0,
            255,
        ).astype(np.uint8)
        enhanced_residual = cv2.applyColorMap(enhanced_gray, cv2.COLORMAP_TURBO)
    else:
        enhanced_gray = np.zeros_like(residual_gray, dtype=np.uint8)
        enhanced_residual = np.zeros((*residual_gray.shape, 3), dtype=np.uint8)

    change_mask = (changed_mask.astype(np.uint8) * 255)
    if change_mask.any():
        kernel_size = 3 if min(change_mask.shape) < 256 else 5
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        change_mask = cv2.dilate(change_mask, kernel, iterations=1)

    return {
        "raw_residual": residual_gray,
        "enhanced_residual": enhanced_residual,
        "change_mask": change_mask,
        "changed_pixels": int(np.count_nonzero(changed_mask)),
        "pixel_count": int(changed_mask.size),
        "max_diff": max_diff,
        "mean_abs_diff": float(np.mean(residual_gray)),
        "enhancement_scale": float(255.0 / max_diff) if max_diff > 0 else 0.0,
    }


def first_existing(paths: list[Path]) -> str:
    for path in paths:
        if path.exists():
            return str(path)
    return ""


def load_manual_text() -> str:
    if GUI_MANUAL_PATH.exists():
        return GUI_MANUAL_PATH.read_text(encoding="utf-8")
    return "未找到操作说明文档。"


class StegoTab(ttk.Frame):
    def __init__(
        self,
        master: ttk.Notebook,
        *,
        name: str,
        default_cover: str,
        default_output: str,
        capacity_fn,
        embed_fn,
        extract_fn,
        extra_config: str = "",
        supports_dct: bool = False,
    ) -> None:
        super().__init__(master, padding=12)
        self.name = name
        self.sample_cover = default_cover
        self.capacity_fn = capacity_fn
        self.embed_fn = embed_fn
        self.extract_fn = extract_fn
        self.supports_dct = supports_dct
        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        control = ttk.Frame(self)
        control.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        control.columnconfigure(1, weight=1)

        preview = ttk.Frame(self)
        preview.grid(row=0, column=1, sticky="nsew")
        preview.columnconfigure(0, weight=1)
        preview.columnconfigure(1, weight=1)
        preview.columnconfigure(2, weight=1)
        preview.columnconfigure(3, weight=1)
        preview.rowconfigure(1, weight=1)

        ttk.Label(control, text=f"{name} 实操面板", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(control, text="载体图像").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.cover_var = tk.StringVar(value=default_cover)
        ttk.Entry(control, textvariable=self.cover_var, width=42).grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_cover).grid(row=2, column=2, padx=(6, 0))

        ttk.Label(control, text="输出载密图").grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.output_var = tk.StringVar(value=default_output)
        ttk.Entry(control, textvariable=self.output_var, width=42).grid(row=4, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="另存为", command=self.browse_output).grid(row=4, column=2, padx=(6, 0))

        ttk.Label(control, text="待嵌入消息").grid(row=5, column=0, sticky="w", pady=(10, 0))
        self.message_text = scrolledtext.ScrolledText(control, width=40, height=6, wrap=tk.WORD)
        self.message_text.grid(row=6, column=0, columnspan=3, sticky="ew")
        self.message_text.insert("1.0", f"{name} GUI demo message.")

        current_row = 7
        if supports_dct:
            ttk.Label(control, text="quant_step").grid(row=current_row, column=0, sticky="w", pady=(10, 0))
            self.quant_var = tk.StringVar(value=str(int(DEFAULT_QUANTIZATION_STEP)))
            ttk.Entry(control, textvariable=self.quant_var, width=12).grid(row=current_row, column=1, sticky="w", pady=(10, 0))

            ttk.Label(control, text="repetition").grid(row=current_row + 1, column=0, sticky="w", pady=(6, 0))
            self.repetition_var = tk.StringVar(value=str(DEFAULT_REPETITION))
            ttk.Entry(control, textvariable=self.repetition_var, width=12).grid(row=current_row + 1, column=1, sticky="w", pady=(6, 0))
            current_row += 2
        else:
            self.quant_var = tk.StringVar(value="")
            self.repetition_var = tk.StringVar(value="")

        if extra_config:
            ttk.Label(control, text=extra_config, foreground="#555555", wraplength=320).grid(
                row=current_row + 1, column=0, columnspan=3, sticky="w", pady=(10, 0)
            )
            current_row += 1

        button_row = ttk.Frame(control)
        button_row.grid(row=current_row + 2, column=0, columnspan=3, sticky="ew", pady=(14, 0))
        button_row.columnconfigure(0, weight=1)
        button_row.columnconfigure(1, weight=1)
        button_row.columnconfigure(2, weight=1)
        ttk.Button(button_row, text="使用样例", command=self.load_sample).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(button_row, text="执行嵌入", command=self.run_embed).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(button_row, text="提取输出图消息", command=self.run_extract).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        self.summary_var = tk.StringVar(value="运行后将在这里显示关键指标摘要。")
        ttk.Label(
            control,
            textvariable=self.summary_var,
            foreground="#1F4E79",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=current_row + 3, column=0, columnspan=3, sticky="w", pady=(12, 0))

        ttk.Label(control, text="结果与指标详情").grid(row=current_row + 4, column=0, sticky="w", pady=(8, 0))
        self.result_text = scrolledtext.ScrolledText(control, width=40, height=16, wrap=tk.WORD)
        self.result_text.grid(row=current_row + 5, column=0, columnspan=3, sticky="nsew")
        control.rowconfigure(current_row + 5, weight=1)

        ttk.Label(preview, text="原图").grid(row=0, column=0, sticky="w")
        ttk.Label(preview, text="载密图").grid(row=0, column=1, sticky="w")
        ttk.Label(preview, text="增强残差图").grid(row=0, column=2, sticky="w")
        ttk.Label(preview, text="变化掩码").grid(row=0, column=3, sticky="w")

        self.cover_label = ttk.Label(preview, relief="solid", anchor="center")
        self.cover_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.stego_label = ttk.Label(preview, relief="solid", anchor="center")
        self.stego_label.grid(row=1, column=1, sticky="nsew", padx=6)
        self.residual_label = ttk.Label(preview, relief="solid", anchor="center")
        self.residual_label.grid(row=1, column=2, sticky="nsew", padx=6)
        self.mask_label = ttk.Label(preview, relief="solid", anchor="center")
        self.mask_label.grid(row=1, column=3, sticky="nsew", padx=(6, 0))

        if default_cover:
            self.try_show_cover()

    def browse_cover(self) -> None:
        path = filedialog.askopenfilename(
            title="选择载体图像",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.pgm *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.cover_var.set(path)
            self.try_show_cover()

    def browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="选择输出载密图",
            defaultextension=".png",
            initialfile=Path(self.output_var.get()).name or f"{self.name.lower()}_gui_stego.png",
            filetypes=[("PNG", "*.png"), ("BMP", "*.bmp"), ("JPEG", "*.jpg")],
        )
        if path:
            self.output_var.set(path)

    def set_preview(self, key: str, label: ttk.Label, image: np.ndarray) -> None:
        photo = make_photo(image)
        label.configure(image=photo)
        self.preview_refs[key] = photo

    def try_show_cover(self) -> None:
        cover_path = self.cover_var.get().strip()
        if not cover_path:
            return
        try:
            image = read_image(cover_path)
        except Exception as exc:
            self.write_result(f"无法读取图像：{exc}")
            return
        self.set_preview("cover", self.cover_label, image)
        try:
            params = self.get_extra_params()
            capacity = self.capacity_fn(image, **params)
            self.write_result(
                f"[{self.name}] 当前图像容量：{capacity.usable_bytes} bytes，像素/系数总位数：{capacity.total_bits}"
            )
        except Exception as exc:
            self.write_result(f"[{self.name}] 容量计算失败：{exc}")

    def get_extra_params(self) -> dict[str, object]:
        if not self.supports_dct:
            return {}
        try:
            quant_step = float(self.quant_var.get().strip())
            repetition = int(self.repetition_var.get().strip())
        except ValueError as exc:
            raise ValueError("DCT 参数需要是数字") from exc
        return {
            "coefficient_positions": DEFAULT_COEFFICIENT_POSITIONS,
            "quantization_step": quant_step,
            "repetition": repetition,
        }

    def run_embed(self) -> None:
        cover_path = self.cover_var.get().strip()
        output_path = self.output_var.get().strip()
        message = self.message_text.get("1.0", tk.END).strip()
        if not cover_path or not output_path:
            messagebox.showwarning("缺少路径", "请先选择载体图像和输出图像路径。")
            return
        if not message:
            messagebox.showwarning("缺少消息", "请输入待嵌入的消息。")
            return

        try:
            cover = read_image(cover_path)
            payload = message.encode("utf-8")
            params = self.get_extra_params()
            result = self.embed_fn(cover, payload, **params)
            recovered = self.extract_fn(result.stego_image, **params)
            write_image(ensure_parent(output_path), result.stego_image)

            visuals = build_visual_maps(cover, result.stego_image)
            self.set_preview("cover", self.cover_label, cover)
            self.set_preview("stego", self.stego_label, result.stego_image)
            self.set_preview("residual", self.residual_label, visuals["enhanced_residual"])
            self.set_preview("mask", self.mask_label, visuals["change_mask"])

            recovered_text = recovered.decode("utf-8", errors="replace")
            payload_rate = len(payload) / result.capacity.usable_bytes if result.capacity.usable_bytes else 0.0
            changed_pixel_ratio = visuals["changed_pixels"] / visuals["pixel_count"] if visuals["pixel_count"] else 0.0
            changed_channel_ratio = result.changed_values / cover.size if cover.size else 0.0
            self.summary_var.set(
                " | ".join(
                    [
                        f"PSNR {compute_psnr(cover, result.stego_image):.2f} dB",
                        f"SSIM {compute_ssim(cover, result.stego_image):.6f}",
                        f"BER {bit_error_rate(payload, recovered):.6f}",
                        f"负载率 {payload_rate:.2%}",
                        f"像素变化率 {changed_pixel_ratio:.2%}",
                    ]
                )
            )
            metrics = [
                f"算法：{self.name}",
                f"cover：{Path(cover_path).resolve()}",
                f"output：{Path(output_path).resolve()}",
                f"payload_bytes：{len(payload)}",
                f"embedded_bits：{result.embedded_bits}",
                f"capacity_bytes：{result.capacity.usable_bytes}",
                f"changed_values：{result.changed_values}",
                f"PSNR：{compute_psnr(cover, result.stego_image):.4f}",
                f"SSIM：{compute_ssim(cover, result.stego_image):.6f}",
                f"byte_accuracy：{byte_accuracy(payload, recovered):.6f}",
                f"bit_error_rate：{bit_error_rate(payload, recovered):.8f}",
                f"payload_rate：{payload_rate:.6f}",
                f"changed_pixel_ratio：{changed_pixel_ratio:.6f}",
                f"changed_channel_ratio：{changed_channel_ratio:.6f}",
                f"mean_abs_diff：{visuals['mean_abs_diff']:.6f}",
                f"max_abs_diff：{visuals['max_diff']}",
                f"residual_enhancement_scale：{visuals['enhancement_scale']:.2f}",
                "说明：增强残差图已按当前样本的最大差值自动拉伸到 0~255，变化掩码对白色区域做了膨胀显示，便于肉眼观察嵌入位置。",
                f"recovered_message：{recovered_text}",
            ]
            if self.supports_dct:
                metrics.append(f"quantization_step：{params['quantization_step']}")
                metrics.append(f"repetition：{params['repetition']}")
            self.replace_result("\n".join(metrics))
        except Exception as exc:
            messagebox.showerror(f"{self.name} 运行失败", str(exc))

    def run_extract(self) -> None:
        stego_path = self.output_var.get().strip()
        if not stego_path:
            messagebox.showwarning("缺少路径", "请先指定或生成载密图路径。")
            return
        try:
            image = read_image(stego_path)
            recovered = self.extract_fn(image, **self.get_extra_params())
            recovered_text = recovered.decode("utf-8", errors="replace")
            cover_path = self.cover_var.get().strip()
            if cover_path:
                try:
                    cover = read_image(cover_path)
                    if cover.shape == image.shape:
                        visuals = build_visual_maps(cover, image)
                        self.set_preview("cover", self.cover_label, cover)
                        self.set_preview("residual", self.residual_label, visuals["enhanced_residual"])
                        self.set_preview("mask", self.mask_label, visuals["change_mask"])
                except Exception:
                    pass
            self.write_result(
                f"\n[{self.name}] 从 {Path(stego_path).resolve()} 提取到的消息：\n{recovered_text}\n"
            )
            self.set_preview("stego", self.stego_label, image)
        except Exception as exc:
            messagebox.showerror(f"{self.name} 提取失败", str(exc))

    def load_sample(self) -> None:
        if self.sample_cover:
            self.cover_var.set(self.sample_cover)
        self.try_show_cover()

    def replace_result(self, text: str) -> None:
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)

    def write_result(self, text: str) -> None:
        self.result_text.insert(tk.END, text + "\n")
        self.result_text.see(tk.END)


class DetectionTab(ttk.Frame):
    def __init__(self, master: ttk.Notebook, *, default_image: str, default_cover_dir: str, default_stego_dir: str) -> None:
        super().__init__(master, padding=12)
        self.sample_image = default_image
        self.sample_cover_dir = default_cover_dir
        self.sample_stego_dir = default_stego_dir
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self.figure_canvas: FigureCanvasTkAgg | None = None
        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self.summary_var = tk.StringVar(value="单图或批量检测完成后，会在这里显示最重要的检测指标。")

        control = ttk.Frame(self)
        control.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        control.columnconfigure(1, weight=1)

        display = ttk.Frame(self)
        display.grid(row=0, column=1, rowspan=2, sticky="nsew")
        display.columnconfigure(0, weight=1)
        display.columnconfigure(1, weight=1)
        display.rowconfigure(1, weight=1)
        display.rowconfigure(3, weight=1)

        ttk.Label(control, text="Chi-square 检测面板", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(control, text="单图检测").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.image_var = tk.StringVar(value=default_image)
        ttk.Entry(control, textvariable=self.image_var, width=42).grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_image).grid(row=2, column=2, padx=(6, 0))
        ttk.Button(control, text="分析单图", command=self.run_single_detect).grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 0))

        ttk.Label(control, text="批量对比").grid(row=4, column=0, sticky="w", pady=(14, 0))
        self.cover_dir_var = tk.StringVar(value=default_cover_dir)
        ttk.Label(control, text="cover 目录").grid(row=5, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(control, textvariable=self.cover_dir_var, width=42).grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_dir(self.cover_dir_var)).grid(row=6, column=2, padx=(6, 0))

        self.stego_dir_var = tk.StringVar(value=default_stego_dir)
        ttk.Label(control, text="stego 目录").grid(row=7, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(control, textvariable=self.stego_dir_var, width=42).grid(row=8, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_dir(self.stego_dir_var)).grid(row=8, column=2, padx=(6, 0))

        ttk.Label(control, text="limit").grid(row=9, column=0, sticky="w", pady=(6, 0))
        self.limit_var = tk.StringVar(value="100")
        ttk.Entry(control, textvariable=self.limit_var, width=12).grid(row=9, column=1, sticky="w", pady=(6, 0))

        action_row = ttk.Frame(control)
        action_row.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        ttk.Button(action_row, text="使用样例", command=self.load_sample).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(action_row, text="批量检测", command=self.run_batch_detect).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        ttk.Label(
            control,
            textvariable=self.summary_var,
            foreground="#1F4E79",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=11, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Label(control, text="检测输出").grid(row=12, column=0, sticky="w", pady=(8, 0))
        self.result_text = scrolledtext.ScrolledText(control, width=42, height=18, wrap=tk.WORD)
        self.result_text.grid(row=13, column=0, columnspan=3, sticky="nsew")
        control.rowconfigure(13, weight=1)

        ttk.Label(display, text="检测图像预览").grid(row=0, column=0, sticky="w")
        ttk.Label(display, text="单图统计图").grid(row=0, column=1, sticky="w")
        self.preview_label = ttk.Label(display, relief="solid", anchor="center")
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.single_canvas_host = ttk.Frame(display)
        self.single_canvas_host.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        ttk.Label(display, text="批量分数分布 / ROC").grid(row=2, column=0, columnspan=2, sticky="w", pady=(12, 0))
        self.batch_canvas_host = ttk.Frame(display)
        self.batch_canvas_host.grid(row=3, column=0, columnspan=2, sticky="nsew")

        self.single_canvas: FigureCanvasTkAgg | None = None
        self.batch_canvas: FigureCanvasTkAgg | None = None

        if default_image:
            self.run_single_detect()

    def browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择检测图像",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.pgm *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.image_var.set(path)

    def browse_dir(self, variable: tk.StringVar) -> None:
        path = filedialog.askdirectory(title="选择目录")
        if path:
            variable.set(path)

    def load_sample(self) -> None:
        if self.sample_image:
            self.image_var.set(self.sample_image)
        if self.sample_cover_dir:
            self.cover_dir_var.set(self.sample_cover_dir)
        if self.sample_stego_dir:
            self.stego_dir_var.set(self.sample_stego_dir)
        self.run_single_detect()

    def set_preview(self, key: str, label: ttk.Label, image: np.ndarray) -> None:
        photo = make_photo(image)
        label.configure(image=photo)
        self.preview_refs[key] = photo

    def show_figure(self, host: ttk.Frame, canvas_attr: str, figure: Figure) -> None:
        old_canvas = getattr(self, canvas_attr)
        if old_canvas is not None:
            old_canvas.get_tk_widget().destroy()
        canvas = FigureCanvasTkAgg(figure, master=host)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        setattr(self, canvas_attr, canvas)

    def run_single_detect(self) -> None:
        image_path = self.image_var.get().strip()
        if not image_path:
            return
        try:
            image = read_image(image_path)
            result = detect_image(image)
            self.set_preview("single", self.preview_label, image)

            figure = self.build_single_figure(image)
            self.show_figure(self.single_canvas_host, "single_canvas", figure)

            lines = [
                f"图像：{Path(image_path).resolve()}",
                f"score：{result.score:.8f}",
                f"statistic：{result.statistic:.6f}",
                f"p_value：{result.p_value:.8f}",
                f"channel_scores：{', '.join(f'{item:.8f}' for item in result.channel_scores)}",
                f"channel_statistics：{', '.join(f'{item:.4f}' for item in result.channel_statistics)}",
                "说明：score 越高表示图像越可疑；单图统计图左侧是像素直方图，右侧是奇偶值对不平衡程度。",
            ]
            self.summary_var.set(
                f"单图检测：score={result.score:.6f} | statistic={result.statistic:.4f} | p-value={result.p_value:.6f}"
            )
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("单图检测失败", str(exc))

    def build_single_figure(self, image: np.ndarray) -> Figure:
        figure = Figure(figsize=(7, 3.8), dpi=100)
        ax1 = figure.add_subplot(1, 2, 1)
        ax2 = figure.add_subplot(1, 2, 2)

        if image.ndim == 2:
            channels = [image]
            colors = ["#4C78A8"]
            names = ["Gray"]
        else:
            channels = [image[..., 2], image[..., 1], image[..., 0]]
            colors = ["#E45756", "#54A24B", "#4C78A8"]
            names = ["R", "G", "B"]

        for channel, color, name in zip(channels, colors, names):
            hist = np.bincount(channel.reshape(-1), minlength=256)
            ax1.plot(hist, color=color, label=name)
            imbalance = np.abs(hist[0::2] - hist[1::2])
            ax2.plot(imbalance, color=color, label=name)

        ax1.set_title("Pixel Histogram")
        ax1.set_xlabel("Value")
        ax1.set_ylabel("Count")
        ax1.legend()
        ax2.set_title("Even/Odd Pair Imbalance")
        ax2.set_xlabel("Pair Index")
        ax2.set_ylabel("|even-odd|")
        ax2.legend()
        figure.tight_layout()
        return figure

    def run_batch_detect(self) -> None:
        cover_dir = self.cover_dir_var.get().strip()
        stego_dir = self.stego_dir_var.get().strip()
        if not cover_dir or not stego_dir:
            messagebox.showwarning("缺少目录", "请先选择 cover 目录和 stego 目录。")
            return
        try:
            limit = int(self.limit_var.get().strip())
        except ValueError:
            messagebox.showwarning("参数错误", "limit 需要是整数。")
            return

        try:
            summary, figure = self.compute_batch_summary(cover_dir, stego_dir, limit)
            self.show_figure(self.batch_canvas_host, "batch_canvas", figure)
            self.write_batch_outputs(summary)
            lines = [
                f"paired_images：{summary['paired_images']}",
                f"roc_auc：{summary['roc_auc']:.6f}",
                f"best_accuracy：{summary['best_accuracy']:.6f}",
                f"best_threshold：{summary['best_threshold']:.8f}",
                f"mean_cover_score：{summary['mean_cover_score']:.8f}",
                f"mean_stego_score：{summary['mean_stego_score']:.8f}",
                f"csv_path：{summary['csv_path']}",
                f"json_path：{summary['json_path']}",
                f"figure_path：{summary['figure_path']}",
            ]
            self.summary_var.set(
                f"批量检测：AUC={summary['roc_auc']:.4f} | 最佳准确率={summary['best_accuracy']:.4f} | cover均值={summary['mean_cover_score']:.6f} | stego均值={summary['mean_stego_score']:.6f}"
            )
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("批量检测失败", str(exc))

    def compute_batch_summary(self, cover_dir: str, stego_dir: str, limit: int) -> tuple[dict[str, object], Figure]:
        cover_images = list_image_files(cover_dir)
        rows: list[dict[str, object]] = []
        for cover_path in cover_images[:limit]:
            stego_path = Path(stego_dir) / cover_path.name
            if not stego_path.exists():
                continue
            cover_result = detect_image(read_image(cover_path))
            stego_result = detect_image(read_image(stego_path))
            rows.append(
                {
                    "image_name": cover_path.name,
                    "label": 0,
                    "score": cover_result.score,
                    "statistic": cover_result.statistic,
                    "p_value": cover_result.p_value,
                }
            )
            rows.append(
                {
                    "image_name": cover_path.name,
                    "label": 1,
                    "score": stego_result.score,
                    "statistic": stego_result.statistic,
                    "p_value": stego_result.p_value,
                }
            )

        if not rows:
            raise ValueError("没有找到同名的 cover/stego 图像对。")

        labels = np.array([int(row["label"]) for row in rows], dtype=np.uint8)
        raw_scores = np.array([float(row["score"]) for row in rows], dtype=np.float64)
        auc = float(roc_auc_score(labels, raw_scores))
        score_direction = "raw"
        effective_scores = raw_scores
        if auc < 0.5:
            effective_scores = 1.0 - raw_scores
            auc = float(roc_auc_score(labels, effective_scores))
            score_direction = "inverted"

        threshold, best_accuracy = self.best_threshold(effective_scores, labels)
        cover_scores = effective_scores[labels == 0]
        stego_scores = effective_scores[labels == 1]

        figure = self.build_batch_figure(labels, effective_scores, cover_scores, stego_scores)
        summary = {
            "paired_images": len(rows) // 2,
            "score_direction": score_direction,
            "roc_auc": auc,
            "best_threshold": threshold,
            "best_accuracy": best_accuracy,
            "mean_cover_score": float(np.mean(cover_scores)),
            "mean_stego_score": float(np.mean(stego_scores)),
            "rows": rows,
        }
        return summary, figure

    @staticmethod
    def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        thresholds = np.unique(scores)
        best_threshold = float(thresholds[0])
        best_accuracy = -1.0
        for threshold in thresholds:
            predictions = (scores >= threshold).astype(np.uint8)
            accuracy = float(accuracy_score(labels, predictions))
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = float(threshold)
        return best_threshold, best_accuracy

    @staticmethod
    def build_batch_figure(
        labels: np.ndarray,
        scores: np.ndarray,
        cover_scores: np.ndarray,
        stego_scores: np.ndarray,
    ) -> Figure:
        fpr, tpr, _ = roc_curve(labels, scores)
        figure = Figure(figsize=(8, 3.8), dpi=100)
        ax1 = figure.add_subplot(1, 2, 1)
        ax2 = figure.add_subplot(1, 2, 2)
        ax1.hist(cover_scores, bins=20, alpha=0.7, label="Cover", color="#4C78A8")
        ax1.hist(stego_scores, bins=20, alpha=0.7, label="Stego", color="#F58518")
        ax1.set_title("Score Distribution")
        ax1.set_xlabel("Suspicion score")
        ax1.set_ylabel("Count")
        ax1.legend()
        ax2.plot(fpr, tpr, color="#54A24B", linewidth=2)
        ax2.plot([0, 1], [0, 1], linestyle="--", color="#999999")
        ax2.set_title("ROC Curve")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        figure.tight_layout()
        return figure

    def write_batch_outputs(self, summary: dict[str, object]) -> None:
        OUTPUT_GUI_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = OUTPUT_GUI_DIR / "chi_square_gui_scores.csv"
        json_path = OUTPUT_GUI_DIR / "chi_square_gui_summary.json"
        figure_path = OUTPUT_GUI_DIR / "chi_square_gui_figure.png"

        rows = summary["rows"]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        export_summary = {key: value for key, value in summary.items() if key != "rows"}
        export_summary["csv_path"] = str(csv_path.resolve())
        export_summary["json_path"] = str(json_path.resolve())
        export_summary["figure_path"] = str(figure_path.resolve())
        json_path.write_text(json.dumps(export_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        if self.batch_canvas is not None:
            self.batch_canvas.figure.savefig(figure_path, dpi=180, bbox_inches="tight")

        summary["csv_path"] = str(csv_path.resolve())
        summary["json_path"] = str(json_path.resolve())
        summary["figure_path"] = str(figure_path.resolve())

    def replace_result(self, text: str) -> None:
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)


class TraditionalDetectionTab(ttk.Frame):
    def __init__(self, master: ttk.Notebook, *, default_image: str, default_cover_dir: str, default_stego_dir: str) -> None:
        super().__init__(master, padding=12)
        self.sample_image = default_image
        self.sample_cover_dir = default_cover_dir
        self.sample_stego_dir = default_stego_dir
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self.detector_var = tk.StringVar(value="chi_square")
        self.panel_title_var = tk.StringVar()
        self.detector_note_var = tk.StringVar()
        self.single_title_var = tk.StringVar()
        self.batch_title_var = tk.StringVar()
        self.summary_var = tk.StringVar(value="切换算法并完成单图或批量检测后，会在这里显示最重要的检测指标。")

        control = ttk.Frame(self)
        control.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        control.columnconfigure(1, weight=1)

        display = ttk.Frame(self)
        display.grid(row=0, column=1, rowspan=2, sticky="nsew")
        display.columnconfigure(0, weight=1)
        display.columnconfigure(1, weight=1)
        display.rowconfigure(1, weight=1)
        display.rowconfigure(3, weight=1)

        ttk.Label(control, textvariable=self.panel_title_var, font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(control, text="检测算法").grid(row=1, column=0, sticky="w", pady=(10, 0))
        selector = ttk.Frame(control)
        selector.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        selector.columnconfigure(0, weight=1)
        selector.columnconfigure(1, weight=1)
        ttk.Radiobutton(
            selector,
            text="Chi-square",
            variable=self.detector_var,
            value="chi_square",
            command=self.on_detector_change,
        ).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(
            selector,
            text="RS",
            variable=self.detector_var,
            value="rs",
            command=self.on_detector_change,
        ).grid(row=0, column=1, sticky="w")
        ttk.Label(
            control,
            textvariable=self.detector_note_var,
            foreground="#555555",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))

        ttk.Label(control, text="单图检测").grid(row=4, column=0, sticky="w", pady=(14, 0))
        self.image_var = tk.StringVar(value=default_image)
        ttk.Entry(control, textvariable=self.image_var, width=42).grid(row=5, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_image).grid(row=5, column=2, padx=(6, 0))
        ttk.Button(control, text="分析单图", command=self.run_single_detect).grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 0))

        ttk.Label(control, text="批量对比").grid(row=7, column=0, sticky="w", pady=(14, 0))
        self.cover_dir_var = tk.StringVar(value=default_cover_dir)
        ttk.Label(control, text="cover 目录").grid(row=8, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(control, textvariable=self.cover_dir_var, width=42).grid(row=9, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_dir(self.cover_dir_var)).grid(row=9, column=2, padx=(6, 0))

        self.stego_dir_var = tk.StringVar(value=default_stego_dir)
        ttk.Label(control, text="stego 目录").grid(row=10, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(control, textvariable=self.stego_dir_var, width=42).grid(row=11, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_dir(self.stego_dir_var)).grid(row=11, column=2, padx=(6, 0))

        ttk.Label(control, text="limit").grid(row=12, column=0, sticky="w", pady=(6, 0))
        self.limit_var = tk.StringVar(value="100")
        ttk.Entry(control, textvariable=self.limit_var, width=12).grid(row=12, column=1, sticky="w", pady=(6, 0))

        action_row = ttk.Frame(control)
        action_row.grid(row=13, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        ttk.Button(action_row, text="使用样例", command=self.load_sample).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(action_row, text="批量检测", command=self.run_batch_detect).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        ttk.Label(
            control,
            textvariable=self.summary_var,
            foreground="#1F4E79",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=14, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Label(control, text="检测输出").grid(row=15, column=0, sticky="w", pady=(8, 0))
        self.result_text = scrolledtext.ScrolledText(control, width=42, height=18, wrap=tk.WORD)
        self.result_text.grid(row=16, column=0, columnspan=3, sticky="nsew")
        control.rowconfigure(16, weight=1)

        ttk.Label(display, text="检测图像预览").grid(row=0, column=0, sticky="w")
        ttk.Label(display, textvariable=self.single_title_var).grid(row=0, column=1, sticky="w")
        self.preview_label = ttk.Label(display, relief="solid", anchor="center")
        self.preview_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.single_canvas_host = ttk.Frame(display)
        self.single_canvas_host.grid(row=1, column=1, sticky="nsew", padx=(6, 0))

        ttk.Label(display, textvariable=self.batch_title_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=(12, 0))
        self.batch_canvas_host = ttk.Frame(display)
        self.batch_canvas_host.grid(row=3, column=0, columnspan=2, sticky="nsew")

        self.single_canvas: FigureCanvasTkAgg | None = None
        self.batch_canvas: FigureCanvasTkAgg | None = None

        self.on_detector_change(refresh_single=False)
        if default_image:
            self.run_single_detect()

    def current_detector_key(self) -> str:
        key = self.detector_var.get().strip().lower()
        return "rs" if key == "rs" else "chi_square"

    def current_detector_name(self) -> str:
        return "RS" if self.current_detector_key() == "rs" else "Chi-square"

    def on_detector_change(self, refresh_single: bool = True) -> None:
        detector_key = self.current_detector_key()
        detector_name = self.current_detector_name()
        self.panel_title_var.set(f"传统检测面板（当前：{detector_name}）")
        if detector_key == "chi_square":
            self.detector_note_var.set(
                "Chi-square 通过像素奇偶值对的统计平衡变化来打分，更适合观察高负载 LSB 的显著痕迹。"
            )
            self.single_title_var.set("Chi-square 单图统计图")
            self.batch_title_var.set("Chi-square 批量分数分布 / ROC")
        else:
            self.detector_note_var.set(
                "RS 采用 2x2 分组和掩码 [1,0,0,1] 估计载荷率与改动率，能更直观展示 Regular/Singular 组比例变化。"
            )
            self.single_title_var.set("RS 单图统计图")
            self.batch_title_var.set("RS 批量分数分布 / ROC")
        if refresh_single and self.image_var.get().strip():
            self.run_single_detect()

    @staticmethod
    def display_channel_names(image: np.ndarray) -> list[str]:
        if image.ndim == 2:
            return ["Gray"]
        return ["R", "G", "B"]

    @staticmethod
    def display_channel_colors(image: np.ndarray) -> list[str]:
        if image.ndim == 2:
            return ["#4C78A8"]
        return ["#E45756", "#54A24B", "#4C78A8"]

    @staticmethod
    def values_for_display(image: np.ndarray, values: tuple[float, ...] | list[float]) -> list[float]:
        items = [float(value) for value in values]
        if image.ndim == 3 and len(items) == 3:
            return [items[2], items[1], items[0]]
        return items

    @staticmethod
    def rows_for_display(image: np.ndarray, values: tuple[object, ...] | list[object]) -> list[object]:
        items = list(values)
        if image.ndim == 3 and len(items) == 3:
            return [items[2], items[1], items[0]]
        return items

    @staticmethod
    def format_named_values(names: list[str], values: list[float], precision: int = 6) -> str:
        return ", ".join(f"{name}={value:.{precision}f}" for name, value in zip(names, values))

    def browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择检测图像",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.pgm *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.image_var.set(path)

    def browse_dir(self, variable: tk.StringVar) -> None:
        path = filedialog.askdirectory(title="选择目录")
        if path:
            variable.set(path)

    def load_sample(self) -> None:
        if self.sample_image:
            self.image_var.set(self.sample_image)
        if self.sample_cover_dir:
            self.cover_dir_var.set(self.sample_cover_dir)
        if self.sample_stego_dir:
            self.stego_dir_var.set(self.sample_stego_dir)
        self.run_single_detect()

    def set_preview(self, key: str, label: ttk.Label, image: np.ndarray) -> None:
        photo = make_photo(image)
        label.configure(image=photo)
        self.preview_refs[key] = photo

    def show_figure(self, host: ttk.Frame, canvas_attr: str, figure: Figure) -> None:
        old_canvas = getattr(self, canvas_attr)
        if old_canvas is not None:
            old_canvas.get_tk_widget().destroy()
        canvas = FigureCanvasTkAgg(figure, master=host)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        setattr(self, canvas_attr, canvas)

    def run_single_detect(self) -> None:
        image_path = self.image_var.get().strip()
        if not image_path:
            return
        try:
            image = read_image(image_path)
            self.set_preview("single", self.preview_label, image)
            if self.current_detector_key() == "rs":
                result = detect_rs(image)
                figure = self.build_rs_single_figure(image, result)
                lines = self.describe_rs_single(image_path, image, result)
                self.summary_var.set(
                    f"单图检测（RS）：score={result.score:.6f} | 估计载荷率={result.estimated_payload_rate:.4f} | 估计改动率={result.estimated_change_rate:.4f}"
                )
            else:
                result = detect_image(image)
                figure = self.build_chi_square_single_figure(image)
                lines = self.describe_chi_square_single(image_path, image, result)
                self.summary_var.set(
                    f"单图检测（Chi-square）：score={result.score:.6f} | statistic={result.statistic:.4f} | p-value={result.p_value:.6f}"
                )
            self.show_figure(self.single_canvas_host, "single_canvas", figure)
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("单图检测失败", str(exc))

    def describe_chi_square_single(self, image_path: str, image: np.ndarray, result) -> list[str]:
        channel_names = self.display_channel_names(image)
        channel_scores = self.values_for_display(image, result.channel_scores)
        channel_statistics = self.values_for_display(image, result.channel_statistics)
        return [
            "算法：Chi-square",
            f"图像：{Path(image_path).resolve()}",
            f"score：{result.score:.8f}",
            f"statistic：{result.statistic:.6f}",
            f"p_value：{result.p_value:.8f}",
            f"channel_scores：{self.format_named_values(channel_names, channel_scores, precision=8)}",
            f"channel_statistics：{self.format_named_values(channel_names, channel_statistics, precision=4)}",
            "判读：当前 GUI 里分数越高表示图像越可疑；右侧单图统计图左边是像素直方图，右边是奇偶值对不平衡程度。",
        ]

    def describe_rs_single(self, image_path: str, image: np.ndarray, result) -> list[str]:
        channel_names = self.display_channel_names(image)
        channel_scores = self.values_for_display(image, result.channel_scores)
        channel_payload_rates = self.values_for_display(image, result.channel_payload_rates)
        channel_change_rates = self.values_for_display(image, result.channel_change_rates)
        channel_raw_payload_rates = self.values_for_display(image, result.channel_raw_payload_rates)
        channel_results = self.rows_for_display(image, result.channel_results)

        lines = [
            "算法：RS",
            f"图像：{Path(image_path).resolve()}",
            f"score：{result.score:.8f}",
            f"estimated_payload_rate：{result.estimated_payload_rate:.6f}",
            f"estimated_change_rate：{result.estimated_change_rate:.6f}",
            f"mask：{list(DEFAULT_MASK)}",
            f"group_shape：{list(DEFAULT_GROUP_SHAPE)}",
            f"channel_scores：{self.format_named_values(channel_names, channel_scores, precision=8)}",
            f"channel_payload_rates：{self.format_named_values(channel_names, channel_payload_rates, precision=6)}",
            f"channel_change_rates：{self.format_named_values(channel_names, channel_change_rates, precision=6)}",
            f"channel_raw_payload_rates：{self.format_named_values(channel_names, channel_raw_payload_rates, precision=6)}",
        ]
        for channel_name, channel_result in zip(channel_names, channel_results):
            lines.append(
                f"{channel_name}：RM={channel_result.regular_m:.4f} | SM={channel_result.singular_m:.4f} | "
                f"R-M={channel_result.regular_neg_m:.4f} | S-M={channel_result.singular_neg_m:.4f}"
            )
        lines.append(
            "判读：RS 分数本质上是估计载荷率，越高通常表示图像越可疑；右侧单图统计图左边展示载荷率/改动率估计，右边展示 Regular 与 Singular 组比例。"
        )
        return lines

    def build_chi_square_single_figure(self, image: np.ndarray) -> Figure:
        figure = Figure(figsize=(7, 3.8), dpi=100)
        ax1 = figure.add_subplot(1, 2, 1)
        ax2 = figure.add_subplot(1, 2, 2)
        if image.ndim == 2:
            channels = [image]
            colors = ["#4C78A8"]
            names = ["Gray"]
        else:
            channels = [image[..., 2], image[..., 1], image[..., 0]]
            colors = ["#E45756", "#54A24B", "#4C78A8"]
            names = ["R", "G", "B"]
        for channel, color, name in zip(channels, colors, names):
            hist = np.bincount(channel.reshape(-1), minlength=256)
            ax1.plot(hist, color=color, label=name)
            imbalance = np.abs(hist[0::2] - hist[1::2])
            ax2.plot(imbalance, color=color, label=name)
        ax1.set_title("Pixel Histogram")
        ax1.set_xlabel("Value")
        ax1.set_ylabel("Count")
        ax1.legend()
        ax2.set_title("Even/Odd Pair Imbalance")
        ax2.set_xlabel("Pair Index")
        ax2.set_ylabel("|even-odd|")
        ax2.legend()
        figure.tight_layout()
        return figure

    def build_rs_single_figure(self, image: np.ndarray, result) -> Figure:
        figure = Figure(figsize=(7, 3.8), dpi=100)
        ax1 = figure.add_subplot(1, 2, 1)
        ax2 = figure.add_subplot(1, 2, 2)

        channel_names = self.display_channel_names(image)
        colors = self.display_channel_colors(image)
        channel_payload_rates = self.values_for_display(image, result.channel_payload_rates)
        channel_change_rates = self.values_for_display(image, result.channel_change_rates)
        channel_raw_payload_rates = self.values_for_display(image, result.channel_raw_payload_rates)
        channel_results = self.rows_for_display(image, result.channel_results)

        positions = np.arange(len(channel_names), dtype=np.float64)
        width = 0.24
        ax1.bar(positions - width, channel_payload_rates, width=width, color="#E45756", label="Payload")
        ax1.bar(positions, channel_change_rates, width=width, color="#54A24B", label="Change")
        ax1.bar(positions + width, channel_raw_payload_rates, width=width, color="#4C78A8", label="Raw payload")
        ax1.set_title("RS Payload Estimate")
        ax1.set_xlabel("Channel")
        ax1.set_ylabel("Rate")
        ax1.set_xticks(positions)
        ax1.set_xticklabels(channel_names)
        bar_values = channel_payload_rates + channel_change_rates + channel_raw_payload_rates
        y_min = min(0.0, min(bar_values) * 1.15) if bar_values else 0.0
        y_max = max(0.5, max(bar_values) * 1.15) if bar_values else 0.5
        if abs(y_max - y_min) < 1e-6:
            y_max = y_min + 0.5
        ax1.set_ylim(y_min, y_max)
        ax1.legend()

        categories = ["RM", "SM", "R-M", "S-M"]
        for channel_name, color, channel_result in zip(channel_names, colors, channel_results):
            values = [
                channel_result.regular_m,
                channel_result.singular_m,
                channel_result.regular_neg_m,
                channel_result.singular_neg_m,
            ]
            ax2.plot(categories, values, marker="o", linewidth=2, color=color, label=channel_name)
        ax2.set_title("RS Group Ratios")
        ax2.set_xlabel("Group Class")
        ax2.set_ylabel("Rate")
        ax2.set_ylim(0.0, 1.0)
        ax2.legend()
        figure.tight_layout()
        return figure

    def run_batch_detect(self) -> None:
        cover_dir = self.cover_dir_var.get().strip()
        stego_dir = self.stego_dir_var.get().strip()
        if not cover_dir or not stego_dir:
            messagebox.showwarning("缺少目录", "请先选择 cover 目录和 stego 目录。")
            return
        try:
            limit = int(self.limit_var.get().strip())
        except ValueError:
            messagebox.showwarning("参数错误", "limit 需要是整数。")
            return

        try:
            summary, figure = self.compute_batch_summary(cover_dir, stego_dir, limit)
            self.show_figure(self.batch_canvas_host, "batch_canvas", figure)
            self.write_batch_outputs(summary)

            lines = [
                f"算法：{summary['detector_name']}",
                f"paired_images：{summary['paired_images']}",
                f"score_direction：{summary['score_direction']}",
                f"roc_auc：{summary['roc_auc']:.6f}",
                f"best_accuracy：{summary['best_accuracy']:.6f}",
                f"best_threshold：{summary['best_threshold']:.8f}",
                f"mean_cover_score：{summary['mean_cover_score']:.8f}",
                f"mean_stego_score：{summary['mean_stego_score']:.8f}",
            ]
            if "mean_cover_payload_rate" in summary:
                lines.extend(
                    [
                        f"mask：{summary['mask']}",
                        f"group_shape：{summary['group_shape']}",
                        f"mean_cover_payload_rate：{summary['mean_cover_payload_rate']:.8f}",
                        f"mean_stego_payload_rate：{summary['mean_stego_payload_rate']:.8f}",
                        f"mean_cover_change_rate：{summary['mean_cover_change_rate']:.8f}",
                        f"mean_stego_change_rate：{summary['mean_stego_change_rate']:.8f}",
                    ]
                )
            lines.extend(
                [
                    f"csv_path：{summary['csv_path']}",
                    f"json_path：{summary['json_path']}",
                    f"figure_path：{summary['figure_path']}",
                ]
            )

            self.summary_var.set(
                f"批量检测（{summary['detector_name']}）：AUC={summary['roc_auc']:.4f} | 最佳准确率={summary['best_accuracy']:.4f} | "
                f"cover均值={summary['mean_cover_score']:.6f} | stego均值={summary['mean_stego_score']:.6f}"
            )
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("批量检测失败", str(exc))

    def batch_row_for_result(self, image_name: str, label: int, image: np.ndarray) -> dict[str, object]:
        detector_key = self.current_detector_key()
        if detector_key == "rs":
            result = detect_rs(image)
            channel_names = self.display_channel_names(image)
            channel_scores = self.values_for_display(image, result.channel_scores)
            channel_payload_rates = self.values_for_display(image, result.channel_payload_rates)
            channel_change_rates = self.values_for_display(image, result.channel_change_rates)
            channel_raw_payload_rates = self.values_for_display(image, result.channel_raw_payload_rates)
            return {
                "image_name": image_name,
                "label": label,
                "score": result.score,
                "estimated_payload_rate": result.estimated_payload_rate,
                "estimated_change_rate": result.estimated_change_rate,
                "channel_scores": self.format_named_values(channel_names, channel_scores, precision=6),
                "channel_payload_rates": self.format_named_values(channel_names, channel_payload_rates, precision=6),
                "channel_change_rates": self.format_named_values(channel_names, channel_change_rates, precision=6),
                "channel_raw_payload_rates": self.format_named_values(channel_names, channel_raw_payload_rates, precision=6),
            }

        result = detect_image(image)
        channel_names = self.display_channel_names(image)
        channel_scores = self.values_for_display(image, result.channel_scores)
        channel_statistics = self.values_for_display(image, result.channel_statistics)
        return {
            "image_name": image_name,
            "label": label,
            "score": result.score,
            "statistic": result.statistic,
            "p_value": result.p_value,
            "channel_scores": self.format_named_values(channel_names, channel_scores, precision=6),
            "channel_statistics": self.format_named_values(channel_names, channel_statistics, precision=4),
        }

    def compute_batch_summary(self, cover_dir: str, stego_dir: str, limit: int) -> tuple[dict[str, object], Figure]:
        detector_key = self.current_detector_key()
        detector_name = self.current_detector_name()
        cover_images = list_image_files(cover_dir)
        rows: list[dict[str, object]] = []
        for cover_path in cover_images[:limit]:
            stego_path = Path(stego_dir) / cover_path.name
            if not stego_path.exists():
                continue
            rows.append(self.batch_row_for_result(cover_path.name, 0, read_image(cover_path)))
            rows.append(self.batch_row_for_result(cover_path.name, 1, read_image(stego_path)))

        if not rows:
            raise ValueError("没有找到同名的 cover/stego 图像对。")

        labels = np.array([int(row["label"]) for row in rows], dtype=np.uint8)
        raw_scores = np.array([float(row["score"]) for row in rows], dtype=np.float64)
        auc = float(roc_auc_score(labels, raw_scores))
        score_direction = "raw"
        effective_scores = raw_scores
        if auc < 0.5:
            effective_scores = 1.0 - raw_scores
            auc = float(roc_auc_score(labels, effective_scores))
            score_direction = "inverted"

        threshold, best_accuracy = self.best_threshold(effective_scores, labels)
        cover_scores = effective_scores[labels == 0]
        stego_scores = effective_scores[labels == 1]

        figure = self.build_batch_figure(labels, effective_scores, cover_scores, stego_scores, detector_name)
        summary = {
            "detector_key": detector_key,
            "detector_name": detector_name,
            "paired_images": len(rows) // 2,
            "score_direction": score_direction,
            "roc_auc": auc,
            "best_threshold": threshold,
            "best_accuracy": best_accuracy,
            "mean_cover_score": float(np.mean(cover_scores)),
            "mean_stego_score": float(np.mean(stego_scores)),
            "rows": rows,
        }
        if detector_key == "rs":
            payload_rates = np.array([float(row["estimated_payload_rate"]) for row in rows], dtype=np.float64)
            change_rates = np.array([float(row["estimated_change_rate"]) for row in rows], dtype=np.float64)
            summary.update(
                {
                    "mask": list(DEFAULT_MASK),
                    "group_shape": list(DEFAULT_GROUP_SHAPE),
                    "mean_cover_payload_rate": float(np.mean(payload_rates[labels == 0])),
                    "mean_stego_payload_rate": float(np.mean(payload_rates[labels == 1])),
                    "mean_cover_change_rate": float(np.mean(change_rates[labels == 0])),
                    "mean_stego_change_rate": float(np.mean(change_rates[labels == 1])),
                }
            )
        return summary, figure

    @staticmethod
    def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
        thresholds = np.unique(scores)
        best_threshold = float(thresholds[0])
        best_accuracy = -1.0
        for threshold in thresholds:
            predictions = (scores >= threshold).astype(np.uint8)
            accuracy = float(accuracy_score(labels, predictions))
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = float(threshold)
        return best_threshold, best_accuracy

    @staticmethod
    def build_batch_figure(
        labels: np.ndarray,
        scores: np.ndarray,
        cover_scores: np.ndarray,
        stego_scores: np.ndarray,
        detector_name: str,
    ) -> Figure:
        fpr, tpr, _ = roc_curve(labels, scores)
        figure = Figure(figsize=(8, 3.8), dpi=100)
        ax1 = figure.add_subplot(1, 2, 1)
        ax2 = figure.add_subplot(1, 2, 2)
        ax1.hist(cover_scores, bins=20, alpha=0.7, label="Cover", color="#4C78A8")
        ax1.hist(stego_scores, bins=20, alpha=0.7, label="Stego", color="#F58518")
        ax1.set_title(f"{detector_name} Score Distribution")
        ax1.set_xlabel("Suspicion score")
        ax1.set_ylabel("Count")
        ax1.legend()
        ax2.plot(fpr, tpr, color="#54A24B", linewidth=2)
        ax2.plot([0, 1], [0, 1], linestyle="--", color="#999999")
        ax2.set_title(f"{detector_name} ROC Curve")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        figure.tight_layout()
        return figure

    def write_batch_outputs(self, summary: dict[str, object]) -> None:
        OUTPUT_GUI_DIR.mkdir(parents=True, exist_ok=True)
        detector_key = str(summary["detector_key"])
        csv_path = OUTPUT_GUI_DIR / f"{detector_key}_gui_scores.csv"
        json_path = OUTPUT_GUI_DIR / f"{detector_key}_gui_summary.json"
        figure_path = OUTPUT_GUI_DIR / f"{detector_key}_gui_figure.png"

        rows = summary["rows"]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        export_summary = {key: value for key, value in summary.items() if key != "rows"}
        export_summary["csv_path"] = str(csv_path.resolve())
        export_summary["json_path"] = str(json_path.resolve())
        export_summary["figure_path"] = str(figure_path.resolve())
        json_path.write_text(json.dumps(export_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        if self.batch_canvas is not None:
            self.batch_canvas.figure.savefig(figure_path, dpi=180, bbox_inches="tight")

        summary["csv_path"] = str(csv_path.resolve())
        summary["json_path"] = str(json_path.resolve())
        summary["figure_path"] = str(figure_path.resolve())

    def replace_result(self, text: str) -> None:
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)


class AIAutoExtractTab(ttk.Frame):
    def __init__(
        self,
        master: ttk.Notebook,
        *,
        default_checkpoint: str,
        default_image: str,
    ) -> None:
        super().__init__(master, padding=12)
        self.default_checkpoint = default_checkpoint
        self.default_image = default_image
        self.bundle = None
        self.loaded_checkpoint = ""
        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self.probability_canvas: FigureCanvasTkAgg | None = None
        self.summary_var = tk.StringVar(value="加载多分类模型后，可以自动判断图像属于 cover / LSB / DCT，并尝试联动提取内容。")

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        control = ttk.Frame(self)
        control.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        control.columnconfigure(1, weight=1)

        display = ttk.Frame(self)
        display.grid(row=0, column=1, sticky="nsew")
        for column in range(3):
            display.columnconfigure(column, weight=1)
        display.rowconfigure(1, weight=1)
        display.rowconfigure(3, weight=1)

        ttk.Label(control, text="深度学习自动识别与提取", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(control, text="模型 checkpoint").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.checkpoint_var = tk.StringVar(value=default_checkpoint)
        ttk.Entry(control, textvariable=self.checkpoint_var, width=42).grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_checkpoint).grid(row=2, column=2, padx=(6, 0))

        ttk.Label(control, text="待测图像").grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.image_var = tk.StringVar(value=default_image)
        ttk.Entry(control, textvariable=self.image_var, width=42).grid(row=4, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_image).grid(row=4, column=2, padx=(6, 0))

        ttk.Label(control, text="最小自动提取置信度").grid(row=5, column=0, sticky="w", pady=(10, 0))
        self.confidence_var = tk.StringVar(value="0.55")
        ttk.Entry(control, textvariable=self.confidence_var, width=12).grid(row=5, column=1, sticky="w", pady=(10, 0))

        action_row = ttk.Frame(control)
        action_row.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        action_row.columnconfigure(2, weight=1)
        ttk.Button(action_row, text="使用样例", command=self.load_sample).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(action_row, text="加载模型成果", command=self.load_model_artifacts).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(action_row, text="自动识别并提取", command=self.run_auto_detect).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        ttk.Label(
            control,
            textvariable=self.summary_var,
            foreground="#1F4E79",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(12, 0))
        ttk.Label(control, text="模型与提取输出").grid(row=8, column=0, sticky="w", pady=(8, 0))
        self.result_text = scrolledtext.ScrolledText(control, width=42, height=20, wrap=tk.WORD)
        self.result_text.grid(row=9, column=0, columnspan=3, sticky="nsew")
        control.rowconfigure(9, weight=1)

        ttk.Label(display, text="待测图像").grid(row=0, column=0, sticky="w")
        ttk.Label(display, text="类别概率").grid(row=0, column=1, columnspan=2, sticky="w")
        self.image_preview_label = ttk.Label(display, relief="solid", anchor="center")
        self.image_preview_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.probability_canvas_host = ttk.Frame(display)
        self.probability_canvas_host.grid(row=1, column=1, columnspan=2, sticky="nsew", padx=(6, 0))

        ttk.Label(display, text="训练曲线").grid(row=2, column=0, sticky="w", pady=(12, 0))
        ttk.Label(display, text="混淆矩阵").grid(row=2, column=1, sticky="w", pady=(12, 0))
        ttk.Label(display, text="多分类 ROC").grid(row=2, column=2, sticky="w", pady=(12, 0))
        self.training_label = ttk.Label(display, relief="solid", anchor="center")
        self.training_label.grid(row=3, column=0, sticky="nsew", padx=(0, 6))
        self.confusion_label = ttk.Label(display, relief="solid", anchor="center")
        self.confusion_label.grid(row=3, column=1, sticky="nsew", padx=6)
        self.roc_label = ttk.Label(display, relief="solid", anchor="center")
        self.roc_label.grid(row=3, column=2, sticky="nsew", padx=(6, 0))

        if default_checkpoint:
            self.load_model_artifacts()
        if default_image:
            self.set_preview("ai_input", self.image_preview_label, read_image(default_image), size=(300, 300))

    def browse_checkpoint(self) -> None:
        path = filedialog.askopenfilename(
            title="选择多分类模型 checkpoint",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.checkpoint_var.set(path)

    def browse_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择待测图像",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.pgm *.tif *.tiff"), ("All files", "*.*")],
        )
        if path:
            self.image_var.set(path)

    def set_preview(
        self,
        key: str,
        label: ttk.Label,
        image: np.ndarray,
        *,
        size: tuple[int, int] = (360, 220),
    ) -> None:
        photo = make_photo(image, size=size)
        label.configure(image=photo)
        self.preview_refs[key] = photo

    def show_probability_figure(self, figure: Figure) -> None:
        if self.probability_canvas is not None:
            self.probability_canvas.get_tk_widget().destroy()
        canvas = FigureCanvasTkAgg(figure, master=self.probability_canvas_host)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.probability_canvas = canvas

    def load_sample(self) -> None:
        if self.default_checkpoint:
            self.checkpoint_var.set(self.default_checkpoint)
        if self.default_image:
            self.image_var.set(self.default_image)
        self.load_model_artifacts()
        self.run_auto_detect()

    def ensure_bundle(self) -> None:
        checkpoint = self.checkpoint_var.get().strip()
        if not checkpoint:
            raise ValueError("请先选择多分类模型 checkpoint。")
        if self.bundle is None or self.loaded_checkpoint != checkpoint:
            self.bundle = load_algorithm_classifier(checkpoint, device="cpu")
            self.loaded_checkpoint = checkpoint

    def load_model_artifacts(self) -> None:
        try:
            self.ensure_bundle()
            checkpoint_dir = Path(self.loaded_checkpoint).resolve().parent
            summary_path = checkpoint_dir / "summary.json"
            summary = {}
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.load_artifact_preview("ai_training", self.training_label, checkpoint_dir / "training_curves.png")
            self.load_artifact_preview("ai_confusion", self.confusion_label, checkpoint_dir / "test_confusion_matrix.png")
            self.load_artifact_preview("ai_roc", self.roc_label, checkpoint_dir / "test_multiclass_roc.png")

            lines = [
                f"checkpoint：{Path(self.loaded_checkpoint).resolve()}",
                f"preprocess_mode：{self.bundle.preprocess_mode}",
                f"image_size：{self.bundle.image_size}",
                f"class_names：{list(self.bundle.class_names)}",
            ]
            if summary:
                test_block = summary.get("test", {})
                lines.extend(
                    [
                        f"best_epoch：{summary.get('best_epoch', '')}",
                        f"num_triplets：{summary.get('num_triplets', '')}",
                        f"test_accuracy：{test_block.get('accuracy', 0.0):.6f}",
                        f"test_macro_f1：{test_block.get('macro_f1', 0.0):.6f}",
                        f"test_macro_auc_ovr：{test_block.get('macro_auc_ovr', 0.0):.6f}",
                    ]
                )
                confusion = test_block.get("confusion_matrix", [])
                if confusion:
                    lines.append(f"confusion_matrix：{confusion}")
                self.summary_var.set(
                    f"已加载多分类模型：accuracy={test_block.get('accuracy', 0.0):.4f} | "
                    f"macro-F1={test_block.get('macro_f1', 0.0):.4f} | "
                    f"macro-AUC={test_block.get('macro_auc_ovr', 0.0):.4f}"
                )
            else:
                self.summary_var.set("已加载多分类模型 checkpoint，可以继续执行单图自动识别与提取。")
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("加载模型失败", str(exc))

    def load_artifact_preview(self, key: str, label: ttk.Label, image_path: Path) -> None:
        if image_path.exists():
            self.set_preview(key, label, read_image(image_path), size=(360, 220))
        else:
            label.configure(image="", text="未找到图像")

    def build_probability_figure(self, prediction) -> Figure:
        figure = Figure(figsize=(6.6, 3.2), dpi=100)
        ax = figure.add_subplot(1, 1, 1)
        labels = list(prediction.probability_map.keys())
        values = [prediction.probability_map[label] for label in labels]
        colors = ["#4C78A8", "#E45756", "#54A24B"]
        ax.bar(labels, values, color=colors[: len(labels)])
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Probability")
        ax.set_title("Algorithm Classification Probabilities")
        for idx, value in enumerate(values):
            ax.text(idx, value + 0.02, f"{value:.3f}", ha="center", va="bottom")
        figure.tight_layout()
        return figure

    def run_auto_detect(self) -> None:
        image_path = self.image_var.get().strip()
        if not image_path:
            messagebox.showwarning("缺少图像", "请先选择待测图像。")
            return
        try:
            min_confidence = float(self.confidence_var.get().strip())
        except ValueError:
            messagebox.showwarning("参数错误", "最小自动提取置信度需要是数字。")
            return

        try:
            self.ensure_bundle()
            image = read_image(image_path, flags=cv2.IMREAD_COLOR)
            prediction = classify_image_array(self.bundle, image)
            extraction = attempt_auto_extract(image, prediction, min_confidence=min_confidence)

            self.set_preview("ai_input", self.image_preview_label, image, size=(300, 300))
            self.show_probability_figure(self.build_probability_figure(prediction))

            lines = [
                f"checkpoint：{Path(self.loaded_checkpoint).resolve()}",
                f"image：{Path(image_path).resolve()}",
                f"predicted_label：{prediction.predicted_label}",
                f"confidence：{prediction.confidence:.6f}",
            ]
            for label_name, value in prediction.probability_map.items():
                lines.append(f"probability_{label_name}：{value:.6f}")
            lines.append(f"should_extract：{extraction.should_extract}")
            lines.append(f"extracted_bytes：{extraction.extracted_bytes}")
            if extraction.extracted_text:
                lines.append(f"extracted_text：{extraction.extracted_text}")
            if extraction.hex_preview:
                lines.append(f"hex_preview：{extraction.hex_preview}")
            if extraction.error:
                lines.append(f"extraction_error：{extraction.error}")
            if not extraction.should_extract:
                lines.append("说明：当前预测为 cover，或置信度低于阈值，因此未自动调用提取器。")
            elif extraction.error:
                lines.append("说明：模型已判断为某种隐写类型，但提取器没有成功恢复有效 payload。")
            else:
                lines.append("说明：模型先完成算法识别，再调用对应的 LSB / DCT 提取器恢复内容。")

            self.summary_var.set(
                f"AI 自动识别：{prediction.predicted_label} | confidence={prediction.confidence:.4f} | "
                f"auto_extract={'yes' if extraction.should_extract else 'no'}"
            )
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("自动识别失败", str(exc))

    def replace_result(self, text: str) -> None:
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)


class AITwoStageTab(ttk.Frame):
    def __init__(
        self,
        master: ttk.Notebook,
        *,
        default_presence_checkpoint: str,
        default_family_checkpoint: str,
        default_summary_dir: str,
        default_image: str,
    ) -> None:
        super().__init__(master, padding=12)
        self.default_presence_checkpoint = default_presence_checkpoint
        self.default_family_checkpoint = default_family_checkpoint
        self.default_summary_dir = default_summary_dir
        self.default_image = default_image
        self.pipeline = None
        self.preview_refs: dict[str, ImageTk.PhotoImage] = {}
        self.probability_canvas: FigureCanvasTkAgg | None = None
        self.loaded_signature = ""
        self.summary_var = tk.StringVar(
            value="两阶段 AI 流程：阶段一判断 cover / stego，阶段二判断 LSB / DCT，再自动联动提取器恢复内容。"
        )

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        control = ttk.Frame(self)
        control.grid(row=0, column=0, sticky="nsw", padx=(0, 12))
        control.columnconfigure(1, weight=1)

        display = ttk.Frame(self)
        display.grid(row=0, column=1, sticky="nsew")
        for column in range(3):
            display.columnconfigure(column, weight=1)
        display.rowconfigure(1, weight=1)
        display.rowconfigure(3, weight=1)

        ttk.Label(control, text="深度学习两阶段自动识别与提取", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w"
        )

        ttk.Label(control, text="阶段一 checkpoint").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.presence_var = tk.StringVar(value=default_presence_checkpoint)
        ttk.Entry(control, textvariable=self.presence_var, width=42).grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_file(self.presence_var, "选择阶段一模型")).grid(row=2, column=2, padx=(6, 0))

        ttk.Label(control, text="阶段二 checkpoint").grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.family_var = tk.StringVar(value=default_family_checkpoint)
        ttk.Entry(control, textvariable=self.family_var, width=42).grid(row=4, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_file(self.family_var, "选择阶段二模型")).grid(row=4, column=2, padx=(6, 0))

        ttk.Label(control, text="组合结果目录").grid(row=5, column=0, sticky="w", pady=(10, 0))
        self.summary_dir_var = tk.StringVar(value=default_summary_dir)
        ttk.Entry(control, textvariable=self.summary_dir_var, width=42).grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=self.browse_summary_dir).grid(row=6, column=2, padx=(6, 0))

        ttk.Label(control, text="待测图像").grid(row=7, column=0, sticky="w", pady=(10, 0))
        self.image_var = tk.StringVar(value=default_image)
        ttk.Entry(control, textvariable=self.image_var, width=42).grid(row=8, column=0, columnspan=2, sticky="ew")
        ttk.Button(control, text="浏览", command=lambda: self.browse_file(self.image_var, "选择待测图像", images=True)).grid(row=8, column=2, padx=(6, 0))

        ttk.Label(control, text="阶段一阈值").grid(row=9, column=0, sticky="w", pady=(10, 0))
        self.presence_threshold_var = tk.StringVar(value="0.90")
        ttk.Entry(control, textvariable=self.presence_threshold_var, width=10).grid(row=9, column=1, sticky="w", pady=(10, 0))

        ttk.Label(control, text="阶段二阈值").grid(row=10, column=0, sticky="w", pady=(6, 0))
        self.family_threshold_var = tk.StringVar(value="0.46")
        ttk.Entry(control, textvariable=self.family_threshold_var, width=10).grid(row=10, column=1, sticky="w", pady=(6, 0))

        ttk.Label(control, text="最小联合置信度").grid(row=11, column=0, sticky="w", pady=(6, 0))
        self.joint_confidence_var = tk.StringVar(value="0.40")
        ttk.Entry(control, textvariable=self.joint_confidence_var, width=10).grid(row=11, column=1, sticky="w", pady=(6, 0))

        action_row = ttk.Frame(control)
        action_row.grid(row=12, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        action_row.columnconfigure(0, weight=1)
        action_row.columnconfigure(1, weight=1)
        action_row.columnconfigure(2, weight=1)
        ttk.Button(action_row, text="使用样例", command=self.load_sample).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(action_row, text="加载模型成果", command=self.load_model_artifacts).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(action_row, text="自动识别并提取", command=self.run_auto_detect).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        ttk.Label(
            control,
            textvariable=self.summary_var,
            foreground="#1F4E79",
            wraplength=330,
            justify=tk.LEFT,
        ).grid(row=13, column=0, columnspan=3, sticky="w", pady=(12, 0))

        ttk.Label(control, text="模型与提取输出").grid(row=14, column=0, sticky="w", pady=(8, 0))
        self.result_text = scrolledtext.ScrolledText(control, width=42, height=18, wrap=tk.WORD)
        self.result_text.grid(row=15, column=0, columnspan=3, sticky="nsew")
        control.rowconfigure(15, weight=1)

        ttk.Label(display, text="待测图像").grid(row=0, column=0, sticky="w")
        ttk.Label(display, text="三类概率").grid(row=0, column=1, columnspan=2, sticky="w")
        self.image_preview_label = ttk.Label(display, relief="solid", anchor="center")
        self.image_preview_label.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.probability_canvas_host = ttk.Frame(display)
        self.probability_canvas_host.grid(row=1, column=1, columnspan=2, sticky="nsew", padx=(6, 0))

        ttk.Label(display, text="阶段一 ROC").grid(row=2, column=0, sticky="w", pady=(12, 0))
        ttk.Label(display, text="阶段二 ROC").grid(row=2, column=1, sticky="w", pady=(12, 0))
        ttk.Label(display, text="组合混淆矩阵").grid(row=2, column=2, sticky="w", pady=(12, 0))
        self.stage1_label = ttk.Label(display, relief="solid", anchor="center")
        self.stage1_label.grid(row=3, column=0, sticky="nsew", padx=(0, 6))
        self.stage2_label = ttk.Label(display, relief="solid", anchor="center")
        self.stage2_label.grid(row=3, column=1, sticky="nsew", padx=6)
        self.combined_label = ttk.Label(display, relief="solid", anchor="center")
        self.combined_label.grid(row=3, column=2, sticky="nsew", padx=(6, 0))

        if default_presence_checkpoint and default_family_checkpoint and default_summary_dir:
            self.load_model_artifacts()
        if default_image:
            self.set_preview("ai2_input", self.image_preview_label, read_image(default_image), size=(300, 300))

    def browse_file(self, variable: tk.StringVar, title: str, *, images: bool = False) -> None:
        filetypes = [("Images", "*.png *.jpg *.jpeg *.bmp *.pgm *.tif *.tiff"), ("All files", "*.*")] if images else [
            ("PyTorch checkpoint", "*.pt"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title=title, filetypes=filetypes)
        if path:
            variable.set(path)

    def browse_summary_dir(self) -> None:
        path = filedialog.askdirectory(title="选择组合结果目录")
        if path:
            self.summary_dir_var.set(path)

    def set_preview(
        self,
        key: str,
        label: ttk.Label,
        image: np.ndarray,
        *,
        size: tuple[int, int] = (360, 220),
    ) -> None:
        photo = make_photo(image, size=size)
        label.configure(image=photo, text="")
        self.preview_refs[key] = photo

    def load_sample(self) -> None:
        self.presence_var.set(self.default_presence_checkpoint)
        self.family_var.set(self.default_family_checkpoint)
        self.summary_dir_var.set(self.default_summary_dir)
        self.image_var.set(self.default_image)
        if self.default_image:
            self.set_preview("ai2_input", self.image_preview_label, read_image(self.default_image), size=(300, 300))

    def ensure_pipeline(self) -> None:
        signature = "|".join(
            [
                self.presence_var.get().strip(),
                self.family_var.get().strip(),
                self.presence_threshold_var.get().strip(),
                self.family_threshold_var.get().strip(),
            ]
        )
        if self.pipeline is not None and signature == self.loaded_signature:
            return
        self.pipeline = load_two_stage_pipeline(
            self.presence_var.get().strip(),
            self.family_var.get().strip(),
            presence_threshold=float(self.presence_threshold_var.get().strip()),
            family_threshold=float(self.family_threshold_var.get().strip()),
        )
        self.loaded_signature = signature

    def load_artifact_preview(self, key: str, label: ttk.Label, image_path: Path) -> None:
        if image_path.exists():
            self.set_preview(key, label, read_image(image_path), size=(360, 220))
        else:
            label.configure(image="", text="未找到图像")

    def show_probability_figure(self, prediction) -> None:
        figure = Figure(figsize=(6.6, 3.2), dpi=100)
        ax = figure.add_subplot(1, 1, 1)
        labels = list(prediction.probability_map.keys())
        values = [prediction.probability_map[label] for label in labels]
        colors = ["#4C78A8", "#E45756", "#54A24B"]
        ax.bar(labels, values, color=colors[: len(labels)])
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Probability")
        ax.set_title("Two-Stage Auto Identification Probabilities")
        for idx, value in enumerate(values):
            ax.text(idx, value + 0.02, f"{value:.3f}", ha="center", va="bottom")
        figure.tight_layout()

        if self.probability_canvas is not None:
            self.probability_canvas.get_tk_widget().destroy()
        self.probability_canvas = FigureCanvasTkAgg(figure, master=self.probability_canvas_host)
        self.probability_canvas.draw()
        self.probability_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load_model_artifacts(self) -> None:
        try:
            self.ensure_pipeline()
            presence_dir = Path(self.presence_var.get().strip()).resolve().parent
            family_dir = Path(self.family_var.get().strip()).resolve().parent
            summary_dir = Path(self.summary_dir_var.get().strip()).resolve()

            presence_summary = {}
            family_summary = {}
            combined_summary = {}
            if (presence_dir / "summary.json").exists():
                presence_summary = json.loads((presence_dir / "summary.json").read_text(encoding="utf-8"))
            if (family_dir / "summary.json").exists():
                family_summary = json.loads((family_dir / "summary.json").read_text(encoding="utf-8"))
            if (summary_dir / "summary.json").exists():
                combined_summary = json.loads((summary_dir / "summary.json").read_text(encoding="utf-8"))

            self.load_artifact_preview("ai2_stage1", self.stage1_label, presence_dir / "test_roc.png")
            self.load_artifact_preview("ai2_stage2", self.stage2_label, family_dir / "test_roc.png")
            self.load_artifact_preview("ai2_combined", self.combined_label, summary_dir / "combined_confusion_matrix.png")

            lines = [
                f"stage1_checkpoint：{presence_dir / 'best_model.pt'}",
                f"stage2_checkpoint：{family_dir / 'best_model.pt'}",
                f"combined_summary_dir：{summary_dir}",
                f"presence_threshold：{self.presence_threshold_var.get().strip()}",
                f"family_threshold：{self.family_threshold_var.get().strip()}",
            ]
            if presence_summary:
                lines.extend(
                    [
                        f"stage1_preprocess：{presence_summary.get('preprocess_mode', '')}",
                        f"stage1_test_auc：{presence_summary.get('test', {}).get('auc', 0.0):.6f}",
                        f"stage1_test_accuracy：{presence_summary.get('test', {}).get('accuracy', 0.0):.6f}",
                    ]
                )
            if family_summary:
                lines.extend(
                    [
                        f"stage2_preprocess：{family_summary.get('preprocess_mode', '')}",
                        f"stage2_test_auc：{family_summary.get('test', {}).get('auc', 0.0):.6f}",
                        f"stage2_test_accuracy：{family_summary.get('test', {}).get('accuracy', 0.0):.6f}",
                    ]
                )
            if combined_summary:
                lines.extend(
                    [
                        f"combined_test_accuracy：{combined_summary.get('test', {}).get('accuracy', 0.0):.6f}",
                        f"combined_test_macro_f1：{combined_summary.get('test', {}).get('macro_f1', 0.0):.6f}",
                        f"combined_test_macro_auc：{combined_summary.get('test', {}).get('macro_auc_ovr', 0.0):.6f}",
                    ]
                )
                self.summary_var.set(
                    f"已加载两阶段模型：test-acc={combined_summary.get('test', {}).get('accuracy', 0.0):.4f} | "
                    f"macro-F1={combined_summary.get('test', {}).get('macro_f1', 0.0):.4f} | "
                    f"macro-AUC={combined_summary.get('test', {}).get('macro_auc_ovr', 0.0):.4f}"
                )
            else:
                self.summary_var.set("已加载两阶段模型，可执行单图自动识别与联动提取。")
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("加载模型失败", str(exc))

    def run_auto_detect(self) -> None:
        image_path = self.image_var.get().strip()
        if not image_path:
            messagebox.showwarning("缺少图像", "请先选择待测图像。")
            return
        try:
            min_joint_confidence = float(self.joint_confidence_var.get().strip())
            self.ensure_pipeline()
            image = read_image(image_path, flags=cv2.IMREAD_COLOR)
            prediction = classify_two_stage_array(self.pipeline, image)
            extraction = attempt_two_stage_auto_extract(
                image,
                prediction,
                min_joint_confidence=min_joint_confidence,
            )

            self.set_preview("ai2_input", self.image_preview_label, image, size=(300, 300))
            self.show_probability_figure(prediction)

            lines = [
                f"stage1_checkpoint：{Path(self.presence_var.get().strip()).resolve()}",
                f"stage2_checkpoint：{Path(self.family_var.get().strip()).resolve()}",
                f"image：{Path(image_path).resolve()}",
                f"predicted_label：{prediction.predicted_label}",
                f"confidence：{prediction.confidence:.6f}",
                f"presence_score：{prediction.presence_score:.6f}",
                f"family_score：{'' if prediction.family_score is None else f'{prediction.family_score:.6f}'}",
                f"algorithm_confidence：{prediction.algorithm_confidence:.6f}",
                f"joint_confidence：{prediction.joint_confidence:.6f}",
            ]
            for label_name, value in prediction.probability_map.items():
                lines.append(f"probability_{label_name}：{value:.6f}")
            lines.append(f"should_extract：{extraction.should_extract}")
            lines.append(f"extracted_bytes：{extraction.extracted_bytes}")
            if extraction.extracted_text:
                lines.append(f"extracted_text：{extraction.extracted_text}")
            if extraction.hex_preview:
                lines.append(f"hex_preview：{extraction.hex_preview}")
            if extraction.error:
                lines.append(f"extraction_error：{extraction.error}")
            if not extraction.should_extract:
                lines.append("说明：阶段一未通过阈值，或联合置信度低于阈值，因此暂不自动提取。")
            elif extraction.error:
                lines.append("说明：模型已完成自动识别，但对应提取器没有恢复出有效 payload。")
            else:
                lines.append("说明：AI 先判断是否隐写与算法类型，再联动传统提取器恢复消息内容。")

            self.summary_var.set(
                f"两阶段自动识别：{prediction.predicted_label} | presence={prediction.presence_score:.4f} | "
                f"joint={prediction.joint_confidence:.4f} | auto_extract={'yes' if extraction.should_extract else 'no'}"
            )
            self.replace_result("\n".join(lines))
        except Exception as exc:
            messagebox.showerror("自动识别失败", str(exc))

    def replace_result(self, text: str) -> None:
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)


class StegoLabApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("StegoLab 图形化演示程序")
        self.root.geometry("1520x920")
        self.root.minsize(1280, 760)

        container = ttk.Frame(root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        header = ttk.Frame(container)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        header.columnconfigure(1, weight=1)

        title = ttk.Label(
            header,
            text="StegoLab 图像隐写与检测图形化演示程序",
            font=("Microsoft YaHei UI", 14, "bold"),
        )
        title.grid(row=0, column=0, sticky="w")

        self.status_var = tk.StringVar(
            value="建议先用 Picsum 彩色样例路径跑通：LSB、DCT 和传统检测都已统一到同一批彩色公开图像。"
        )
        ttk.Label(header, textvariable=self.status_var, foreground="#555555").grid(
            row=0, column=1, sticky="e"
        )

        notebook = ttk.Notebook(container)
        notebook.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.notebook = notebook

        sample_lsb = first_existing(
            [
                ROOT / "outputs" / "datasets" / "picsum_rgb_128_100" / "00000_picsum_0.png",
            ]
        )
        sample_dct = first_existing(
            [
                ROOT / "outputs" / "datasets" / "picsum_rgb_128_100" / "00001_picsum_1.png",
            ]
        )
        sample_detect_image = first_existing(
            [
                ROOT / "outputs" / "figures" / "lsb_demo_picsum.png",
                ROOT / "outputs" / "datasets" / "picsum_rgb_128_100" / "00000_picsum_0.png",
            ]
        )
        sample_cover_dir = first_existing([ROOT / "outputs" / "datasets" / "picsum_rgb_128_100"])
        sample_stego_dir = first_existing([ROOT / "outputs" / "figures" / "lsb_batch_picsum_detect"])
        sample_ai_image = first_existing(
            [
                ROOT / "outputs" / "figures" / "lsb_demo_picsum.png",
                ROOT / "outputs" / "figures" / "dct_demo_picsum.png",
                ROOT / "outputs" / "datasets" / "picsum_rgb_128_100" / "00000_picsum_0.png",
            ]
        )
        sample_ai_presence_checkpoint = first_existing(
            [
                ROOT / "outputs" / "models" / "cnn_cover_vs_stego_picsum_residual_lsb" / "best_model.pt",
            ]
        )
        sample_ai_family_checkpoint = first_existing(
            [
                ROOT / "outputs" / "models" / "cnn_lsb_vs_dct_picsum" / "best_model.pt",
            ]
        )
        sample_ai_summary_dir = first_existing([ROOT / "outputs" / "models" / "cnn_two_stage_auto_pipeline_picsum"])

        self.lsb_tab = StegoTab(
            notebook,
            name="LSB",
            default_cover=sample_lsb,
            default_output=str(OUTPUT_GUI_DIR / "lsb_gui_stego.png"),
            capacity_fn=calculate_capacity,
            embed_fn=embed_payload,
            extract_fn=extract_payload,
            extra_config="LSB 使用 4 字节长度头 + payload，适合演示空间域高容量嵌入。",
            supports_dct=False,
        )
        notebook.add(self.lsb_tab, text="LSB 实操")

        self.dct_tab = StegoTab(
            notebook,
            name="DCT",
            default_cover=sample_dct,
            default_output=str(OUTPUT_GUI_DIR / "dct_gui_stego.png"),
            capacity_fn=calculate_dct_capacity,
            embed_fn=embed_dct_payload,
            extract_fn=extract_dct_payload,
            extra_config="DCT 当前采用 8x8 分块、固定中频系数、quant_step=32、repetition=3。",
            supports_dct=True,
        )
        notebook.add(self.dct_tab, text="DCT 实操")

        self.detect_tab = TraditionalDetectionTab(
            notebook,
            default_image=sample_detect_image,
            default_cover_dir=sample_cover_dir,
            default_stego_dir=sample_stego_dir,
        )
        notebook.add(self.detect_tab, text="传统检测")

        self.ai_tab = AITwoStageTab(
            notebook,
            default_presence_checkpoint=sample_ai_presence_checkpoint,
            default_family_checkpoint=sample_ai_family_checkpoint,
            default_summary_dir=sample_ai_summary_dir,
            default_image=sample_ai_image,
        )
        notebook.add(self.ai_tab, text="AI 自动识别")

        self.help_tab = HelpTab(notebook)
        notebook.add(self.help_tab, text="使用说明")


class HelpTab(ttk.Frame):
    def __init__(self, master: ttk.Notebook) -> None:
        super().__init__(master, padding=12)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        ttk.Label(self, text="StegoLab 操作说明", font=("Microsoft YaHei UI", 12, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            self,
            text="这份说明同时保存在 docs/notes/gui_manual.md，适合直接作为答辩演示时的操作提纲。",
            foreground="#555555",
        ).grid(row=1, column=0, sticky="w", pady=(6, 10))

        text = scrolledtext.ScrolledText(self, wrap=tk.WORD)
        text.grid(row=2, column=0, sticky="nsew")
        text.insert("1.0", load_manual_text())
        text.configure(state=tk.DISABLED)


def main() -> None:
    OUTPUT_GUI_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    StegoLabApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
