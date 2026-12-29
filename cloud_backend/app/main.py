from __future__ import annotations

import base64
import os
from pathlib import Path
import uuid
import sys

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from stegolab.service import (  # noqa: E402
    PublicReleaseConfig,
    as_png_bytes,
    build_public_release_bundle,
    decode_uploaded_image,
    download_remote_image,
    embed_public_message,
    extract_public_message,
)
from stegolab.service.public_release import analyze_public_image  # noqa: E402


DEFAULT_PRESENCE_CHECKPOINT = (
    ROOT / "outputs" / "models" / "cnn_cover_vs_stego_picsum_residual_lsb" / "best_model.pt"
)
DEFAULT_FAMILY_CHECKPOINT = (
    ROOT / "outputs" / "models" / "cnn_lsb_vs_dct_picsum" / "best_model.pt"
)
WEBAPP_DIR = ROOT / "webapp"
WEBAPP_STATIC_DIR = WEBAPP_DIR / "static"
WEBAPP_INDEX = WEBAPP_DIR / "index.html"


class ImageSourceRequest(BaseModel):
    temp_url: str | None = Field(
        default=None,
        description="Temporary HTTPS URL resolved from a WeChat cloud fileID.",
    )
    image_base64: str | None = Field(
        default=None,
        description="Fallback image payload when a temp URL is not available.",
    )
    filename: str | None = Field(
        default=None,
        description="Optional original filename used for upload whitelist checks.",
    )
    client_request_id: str | None = Field(
        default=None,
        description="Optional client-side request id echoed for troubleshooting.",
    )


class AnalyzeRequest(ImageSourceRequest):
    pass


class ExtractRequest(ImageSourceRequest):
    pass


class EmbedRequest(ImageSourceRequest):
    algorithm: str = Field(description="Target stego algorithm: lsb or dct.")
    message: str = Field(description="UTF-8 message to embed in the image.")
    quantization_step: float = Field(
        default=40.0,
        description="DCT quantization step; ignored for LSB requests.",
    )
    repetition: int = Field(
        default=7,
        description="Odd DCT repetition factor used for majority-vote extraction.",
    )


app = FastAPI(
    title="StegoLab Public Release API",
    version="1.0.0",
    description="Public web analyze/extract/embed API, reusable by the phase-two WeChat mini-program.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEBAPP_STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEBAPP_STATIC_DIR)), name="static")

_bundle = None


def _read_env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _build_runtime_bundle():
    config = PublicReleaseConfig(
        presence_threshold=float(os.getenv("STEGO_PRESENCE_THRESHOLD", "0.92")),
        family_threshold=float(os.getenv("STEGO_FAMILY_THRESHOLD", "0.46")),
        min_joint_confidence=float(os.getenv("STEGO_MIN_JOINT_CONFIDENCE", "0.55")),
        max_upload_bytes=int(os.getenv("STEGO_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        max_image_pixels=int(os.getenv("STEGO_MAX_IMAGE_PIXELS", str(4096 * 4096))),
        max_inline_embed_base64_bytes=int(
            os.getenv("STEGO_MAX_INLINE_EMBED_BASE64_BYTES", "900000")
        ),
        allow_legacy_extract=os.getenv("STEGO_ALLOW_LEGACY_EXTRACT", "false").lower() == "true",
        require_protocol_for_stego_label=os.getenv(
            "STEGO_REQUIRE_PROTOCOL_FOR_STEGO_LABEL", "true"
        ).lower()
        == "true",
        dct_quantization_step=float(os.getenv("STEGO_DCT_QUANTIZATION_STEP", "40.0")),
        dct_repetition=int(os.getenv("STEGO_DCT_REPETITION", "7")),
        traditional_lsb_support_threshold=float(
            os.getenv("STEGO_TRADITIONAL_LSB_SUPPORT_THRESHOLD", "0.25")
        ),
        traditional_lsb_rs_weight=float(
            os.getenv("STEGO_TRADITIONAL_LSB_RS_WEIGHT", "0.75")
        ),
        traditional_lsb_chi_square_weight=float(
            os.getenv("STEGO_TRADITIONAL_LSB_CHI_SQUARE_WEIGHT", "0.25")
        ),
        max_traditional_analysis_pixels=int(
            os.getenv("STEGO_MAX_TRADITIONAL_ANALYSIS_PIXELS", str(512 * 512))
        ),
    )
    return build_public_release_bundle(
        _read_env_path("STEGO_PRESENCE_CHECKPOINT", DEFAULT_PRESENCE_CHECKPOINT),
        _read_env_path("STEGO_FAMILY_CHECKPOINT", DEFAULT_FAMILY_CHECKPOINT),
        device=os.getenv("STEGO_DEVICE", "auto"),
        config=config,
    )


@app.on_event("startup")
def startup_event() -> None:
    global _bundle
    _bundle = _build_runtime_bundle()


def _require_bundle():
    global _bundle
    if _bundle is None:
        _bundle = _build_runtime_bundle()
    return _bundle


def _decode_request_bytes(request: ImageSourceRequest) -> bytes:
    if request.temp_url:
        return download_remote_image(request.temp_url)
    if request.image_base64:
        payload = request.image_base64.strip()
        if "," in payload:
            payload = payload.split(",", 1)[1]
        return base64.b64decode(payload)
    raise HTTPException(
        status_code=400,
        detail="either temp_url or image_base64 must be provided",
    )


def _decode_request_image(request: ImageSourceRequest):
    bundle = _require_bundle()
    try:
        image_bytes = _decode_request_bytes(request)
        return decode_uploaded_image(
            image_bytes,
            filename=request.filename,
            max_upload_bytes=bundle.config.max_upload_bytes,
            max_image_pixels=bundle.config.max_image_pixels,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _encode_inline_png_base64(image) -> tuple[str, int]:
    png_bytes = as_png_bytes(image)
    return base64.b64encode(png_bytes).decode("ascii"), len(png_bytes)


def _resize_preserving_aspect(image, max_dimension: int):
    height, width = image.shape[:2]
    current_max = max(height, width)
    if current_max <= max_dimension:
        return image.copy()
    scale = max_dimension / float(current_max)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _embed_for_inline_response(
    image,
    *,
    algorithm: str,
    message: str,
    quantization_step: float,
    repetition: int,
    max_inline_base64_bytes: int,
):
    if algorithm.strip().lower() == "dct":
        max_dimensions = (1024, 896, 768, 640, 512, 384, 320, 256)
    else:
        max_dimensions = (None, 1280, 1024, 896, 768, 640, 512, 384, 320, 256)
    last_base64_len = None
    original_shape = tuple(image.shape)

    for max_dimension in max_dimensions:
        candidate_image = image if max_dimension is None else _resize_preserving_aspect(image, max_dimension)
        result = embed_public_message(
            candidate_image,
            algorithm=algorithm,
            message=message,
            dct_quantization_step=quantization_step,
            dct_repetition=repetition,
        )
        stego_png_base64, _ = _encode_inline_png_base64(result.stego_image)
        last_base64_len = len(stego_png_base64)
        if last_base64_len <= max_inline_base64_bytes:
            warnings = list(result.warnings)
            if tuple(candidate_image.shape) != original_shape:
                warnings.append(
                    "The image was auto-resized to stay within the WeChat 1MB callContainer response limit."
                )
            return result, stego_png_base64, warnings

    raise HTTPException(
        status_code=413,
        detail=(
            "embedded image is too large to return through WeChat callContainer even after auto-resize. "
            f"last_base64_bytes={last_base64_len}. Try a smaller or simpler image, or use the web/desktop build."
        ),
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    if not WEBAPP_INDEX.is_file():
        raise HTTPException(status_code=404, detail="web index not found")
    return FileResponse(WEBAPP_INDEX)


@app.get("/api/health")
def health() -> dict[str, object]:
    bundle = _require_bundle()
    return {
        "status": "ok",
        "models_loaded": True,
        "presence_checkpoint": str(bundle.pipeline.presence_detector.checkpoint_path),
        "family_checkpoint": str(bundle.pipeline.family_detector.checkpoint_path),
        "presence_threshold": bundle.config.presence_threshold,
        "family_threshold": bundle.config.family_threshold,
        "min_joint_confidence": bundle.config.min_joint_confidence,
        "allow_legacy_extract": bundle.config.allow_legacy_extract,
        "require_protocol_for_stego_label": bundle.config.require_protocol_for_stego_label,
    }


def _response_with_request_id(request: ImageSourceRequest, payload: dict[str, object]) -> dict[str, object]:
    response = dict(payload)
    response["request_id"] = request.client_request_id or uuid.uuid4().hex
    return response


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest) -> dict[str, object]:
    bundle = _require_bundle()
    image = _decode_request_image(request)
    result = analyze_public_image(bundle, image)
    return _response_with_request_id(request, result.to_dict())


@app.post("/api/extract")
def extract(request: ExtractRequest) -> dict[str, object]:
    bundle = _require_bundle()
    image = _decode_request_image(request)
    result = extract_public_message(bundle, image)
    return _response_with_request_id(request, result.to_dict())


@app.post("/api/embed")
def embed(request: EmbedRequest) -> dict[str, object]:
    bundle = _require_bundle()
    image = _decode_request_image(request)
    try:
        result, stego_png_base64, warnings = _embed_for_inline_response(
            image,
            algorithm=request.algorithm,
            message=request.message,
            quantization_step=request.quantization_step,
            repetition=request.repetition,
            max_inline_base64_bytes=bundle.config.max_inline_embed_base64_bytes,
        )
        response_original_shape = list(image.shape)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _response_with_request_id(request, {
        "algorithm": result.algorithm,
        "payload_bytes": result.payload_bytes,
        "stored_payload_bytes": result.stored_payload_bytes,
        "embedded_bits": result.embedded_bits,
        "changed_values": result.changed_values,
        "capacity_bytes": result.capacity_bytes,
        "message_capacity_bytes": result.message_capacity_bytes,
        "quantization_step": result.quantization_step,
        "repetition": result.repetition,
        "psnr": result.psnr,
        "ssim": result.ssim,
        "normalized_for_dct": result.normalized_for_dct,
        "original_shape": response_original_shape,
        "output_shape": list(result.output_shape),
        "recovered_text": result.recovered_text,
        "warnings": warnings,
        "stego_image_base64": stego_png_base64,
        "stego_mime_type": "image/png",
        "stego_filename": f"stegolab_{result.algorithm}_stego.png",
    })
