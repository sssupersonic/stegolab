from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from stegolab.detectors import (
    TwoStageAutoBundle,
    classify_two_stage_array,
    detect_image as detect_chi_square,
    detect_rs,
    load_two_stage_pipeline,
)
from stegolab.metrics import compute_psnr, compute_ssim
from stegolab.stego import (
    DEFAULT_QUANTIZATION_STEP,
    DEFAULT_REPETITION,
    build_hex_preview,
    calculate_dct_protocol_capacity,
    calculate_protocol_capacity,
    extract_dct_payload,
    extract_dct_protocol_payload,
    extract_payload,
    extract_protocol_payload,
    embed_dct_protocol_text,
    embed_protocol_text,
)


SUPPORTED_UPLOAD_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PUBLIC_DCT_PROTOCOL_PRESETS = (
    (40.0, 7),
    (40.0, 9),
    (40.0, 5),
    (40.0, 3),
    (32.0, 3),
)

RS_LSB_MEAN_COVER_SCORE = 0.06625089605096558
RS_LSB_MEAN_STEGO_SCORE = 0.39281860959605075
CHI_SQUARE_LSB_MEAN_COVER_SCORE = 0.05056079907783015
CHI_SQUARE_LSB_MEAN_STEGO_SCORE = 0.10550912683479803


@dataclass(frozen=True)
class PublicReleaseConfig:
    presence_threshold: float = 0.92
    family_threshold: float = 0.46
    min_joint_confidence: float = 0.55
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 4096 * 4096
    max_inline_embed_base64_bytes: int = 900_000
    allow_legacy_extract: bool = False
    require_protocol_for_stego_label: bool = True
    dct_quantization_step: float = 40.0
    dct_repetition: int = 7
    traditional_lsb_support_threshold: float = 0.25
    traditional_lsb_rs_weight: float = 0.75
    traditional_lsb_chi_square_weight: float = 0.25
    max_traditional_analysis_pixels: int = 512 * 512


@dataclass(frozen=True)
class PublicReleaseBundle:
    pipeline: TwoStageAutoBundle
    config: PublicReleaseConfig


@dataclass(frozen=True)
class PublicAnalysisResult:
    predicted_label: str
    model_predicted_label: str
    confidence: float
    presence_score: float
    family_score: float | None
    algorithm_confidence: float
    joint_confidence: float
    probability_map: dict[str, float]
    model_probability_map: dict[str, float]
    validated_algorithm: str | None
    validation_source: str | None
    rs_lsb_score: float | None
    chi_square_lsb_score: float | None
    traditional_lsb_support: float | None
    can_attempt_extract: bool
    gate_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PublicExtractionResult:
    predicted_label: str
    model_predicted_label: str
    confidence: float
    presence_score: float
    family_score: float | None
    algorithm_confidence: float
    joint_confidence: float
    probability_map: dict[str, float]
    model_probability_map: dict[str, float]
    rs_lsb_score: float | None
    chi_square_lsb_score: float | None
    traditional_lsb_support: float | None
    can_attempt_extract: bool
    gate_reason: str | None
    extraction_attempted: bool
    payload_valid: bool
    payload_format: str | None
    validated_algorithm: str | None
    validation_source: str | None
    extracted_bytes: int
    extracted_text: str
    hex_preview: str
    error: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PublicEmbeddingResult:
    algorithm: str
    stego_image: np.ndarray
    payload_bytes: int
    stored_payload_bytes: int
    embedded_bits: int
    changed_values: int
    capacity_bytes: int
    message_capacity_bytes: int
    quantization_step: float | None
    repetition: int | None
    psnr: float
    ssim: float
    normalized_for_dct: bool
    original_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    recovered_text: str
    warnings: tuple[str, ...]


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _normalize_probability_map(
    cover_probability: float,
    lsb_probability: float,
    dct_probability: float,
) -> dict[str, float]:
    cover_probability = max(0.0, float(cover_probability))
    lsb_probability = max(0.0, float(lsb_probability))
    dct_probability = max(0.0, float(dct_probability))
    total = cover_probability + lsb_probability + dct_probability
    if total <= 0.0:
        return {"cover": 1.0, "lsb": 0.0, "dct": 0.0}
    return {
        "cover": cover_probability / total,
        "lsb": lsb_probability / total,
        "dct": dct_probability / total,
    }


def _gate_reason(predicted_label: str, joint_confidence: float, min_joint_confidence: float) -> str | None:
    if predicted_label == "cover":
        return "model_predicted_cover"
    if joint_confidence < min_joint_confidence:
        return "joint_confidence_below_threshold"
    return None


def _build_dct_parameter_candidates(
    primary_quantization_step: float,
    primary_repetition: int,
) -> tuple[tuple[float, int], ...]:
    seen: set[tuple[float, int]] = set()
    candidates: list[tuple[float, int]] = []
    raw_candidates = (
        (float(primary_quantization_step), int(primary_repetition)),
        *PUBLIC_DCT_PROTOCOL_PRESETS,
        (float(DEFAULT_QUANTIZATION_STEP), int(DEFAULT_REPETITION)),
    )
    for quantization_step, repetition in raw_candidates:
        normalized = (float(quantization_step), int(repetition))
        if normalized in seen:
            continue
        if normalized[1] <= 0 or normalized[1] % 2 == 0:
            continue
        seen.add(normalized)
        candidates.append(normalized)
    return tuple(candidates)


def _scaled_support(score: float, cover_mean: float, stego_mean: float) -> float:
    denominator = stego_mean - cover_mean
    if abs(denominator) < 1e-12:
        return 0.0
    return _clamp01((score - cover_mean) / denominator)


def _compute_traditional_lsb_support(
    image: np.ndarray,
    *,
    config: PublicReleaseConfig,
) -> tuple[float, float, float]:
    analysis_image = _resize_for_analysis(
        image,
        max_pixels=config.max_traditional_analysis_pixels,
    )
    rs_result = detect_rs(analysis_image)
    chi_square_result = detect_chi_square(analysis_image)

    rs_support = _scaled_support(
        rs_result.score,
        RS_LSB_MEAN_COVER_SCORE,
        RS_LSB_MEAN_STEGO_SCORE,
    )
    chi_square_support = _scaled_support(
        chi_square_result.score,
        CHI_SQUARE_LSB_MEAN_COVER_SCORE,
        CHI_SQUARE_LSB_MEAN_STEGO_SCORE,
    )

    weight_sum = config.traditional_lsb_rs_weight + config.traditional_lsb_chi_square_weight
    if weight_sum <= 0.0:
        combined_support = rs_support
    else:
        combined_support = (
            rs_support * config.traditional_lsb_rs_weight
            + chi_square_support * config.traditional_lsb_chi_square_weight
        ) / weight_sum

    return float(rs_result.score), float(chi_square_result.score), float(combined_support)


def _protocol_validate_algorithm(
    image: np.ndarray,
    *,
    predicted_label: str,
    dct_quantization_step: float,
    dct_repetition: int,
) -> tuple[str | None, str | None]:
    candidate_algorithms = ["lsb", "dct"]
    if predicted_label in {"lsb", "dct"}:
        candidate_algorithms = [
            predicted_label,
            *[name for name in candidate_algorithms if name != predicted_label],
        ]

    for algorithm in candidate_algorithms:
        try:
            parsed, _ = _attempt_protocol_extract_for_algorithm(
                image,
                algorithm=algorithm,
                dct_quantization_step=dct_quantization_step,
                dct_repetition=dct_repetition,
            )
            validation_source = (
                "model_routed" if predicted_label == parsed.algorithm else "protocol_fallback"
            )
            return parsed.algorithm, validation_source
        except Exception:
            continue
    return None, None


def build_public_release_bundle(
    presence_checkpoint: str | Path,
    family_checkpoint: str | Path,
    *,
    device: str = "auto",
    config: PublicReleaseConfig | None = None,
) -> PublicReleaseBundle:
    resolved_config = config or PublicReleaseConfig()
    pipeline = load_two_stage_pipeline(
        presence_checkpoint,
        family_checkpoint,
        device=device,
        presence_threshold=resolved_config.presence_threshold,
        family_threshold=resolved_config.family_threshold,
    )
    return PublicReleaseBundle(pipeline=pipeline, config=resolved_config)


def as_png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, 9],
    )
    if not ok:
        raise ValueError("failed to encode image as PNG")
    return encoded.tobytes()


def decode_uploaded_image(
    image_bytes: bytes,
    *,
    filename: str | None = None,
    max_upload_bytes: int = 10 * 1024 * 1024,
    max_image_pixels: int = 4096 * 4096,
) -> np.ndarray:
    if not image_bytes:
        raise ValueError("uploaded image is empty")
    if len(image_bytes) > max_upload_bytes:
        raise ValueError(
            f"uploaded image exceeds the {max_upload_bytes} byte limit"
        )

    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
            raise ValueError(
                f"unsupported image suffix: {suffix}. Allowed: {sorted(SUPPORTED_UPLOAD_EXTENSIONS)}"
            )

    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode uploaded image")

    pixels = int(image.shape[0] * image.shape[1])
    if pixels > max_image_pixels:
        raise ValueError(
            f"image pixel count exceeds the {max_image_pixels} pixel limit"
        )
    return image


def download_remote_image(url: str, *, timeout_seconds: int = 15) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": "stegolab-public-release/1.0",
            "Accept": "image/*,application/octet-stream",
        },
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            return response.read()
    except URLError as exc:
        raise ValueError(f"failed to download remote image: {exc}") from exc


def analyze_public_image(
    bundle: PublicReleaseBundle,
    image: np.ndarray,
) -> PublicAnalysisResult:
    prediction = classify_two_stage_array(bundle.pipeline, image)
    model_probability_map = dict(prediction.probability_map)
    rs_lsb_score, chi_square_lsb_score, traditional_lsb_support = _compute_traditional_lsb_support(
        image,
        config=bundle.config,
    )
    validated_algorithm = None
    validation_source = None
    validated_algorithm, validation_source = _protocol_validate_algorithm(
        image,
        predicted_label=prediction.predicted_label,
        dct_quantization_step=bundle.config.dct_quantization_step,
        dct_repetition=bundle.config.dct_repetition,
    )

    probability_map = dict(model_probability_map)
    predicted_label = prediction.predicted_label
    gate_reason: str | None

    if validated_algorithm in {"lsb", "dct"}:
        predicted_label = validated_algorithm
        if validated_algorithm == "lsb":
            probability_map = _normalize_probability_map(0.01, 0.98, 0.01)
        else:
            probability_map = _normalize_probability_map(0.01, 0.01, 0.98)
        gate_reason = None
    elif bundle.config.require_protocol_for_stego_label:
        predicted_label = "cover"
        probability_map = _normalize_probability_map(0.98, 0.01, 0.01)
        gate_reason = (
            "model_predicted_cover"
            if prediction.predicted_label == "cover"
            else "protocol_validation_failed"
        )
    else:
        if prediction.predicted_label == "lsb":
            shifted_mass = model_probability_map["lsb"] * (1.0 - traditional_lsb_support)
            probability_map = _normalize_probability_map(
                model_probability_map["cover"] + shifted_mass,
                model_probability_map["lsb"] * traditional_lsb_support,
                model_probability_map["dct"],
            )

        predicted_label = max(probability_map, key=probability_map.get)
        if (
            prediction.predicted_label == "lsb"
            and predicted_label == "cover"
            and traditional_lsb_support < bundle.config.traditional_lsb_support_threshold
        ):
            gate_reason = "traditional_lsb_support_below_threshold"
        else:
            gate_reason = _gate_reason(
                predicted_label,
                prediction.joint_confidence,
                bundle.config.min_joint_confidence,
            )

    confidence = float(probability_map[predicted_label])
    return PublicAnalysisResult(
        predicted_label=predicted_label,
        model_predicted_label=prediction.predicted_label,
        confidence=confidence,
        presence_score=prediction.presence_score,
        family_score=prediction.family_score,
        algorithm_confidence=prediction.algorithm_confidence,
        joint_confidence=prediction.joint_confidence,
        probability_map=probability_map,
        model_probability_map=model_probability_map,
        validated_algorithm=validated_algorithm,
        validation_source=validation_source,
        rs_lsb_score=rs_lsb_score,
        chi_square_lsb_score=chi_square_lsb_score,
        traditional_lsb_support=traditional_lsb_support,
        can_attempt_extract=validated_algorithm is not None or gate_reason is None,
        gate_reason=gate_reason,
    )


def _legacy_extract_text(
    image: np.ndarray,
    *,
    algorithm: str,
    dct_quantization_step: float,
    dct_repetition: int,
) -> tuple[bytes, str]:
    if algorithm == "lsb":
        payload = extract_payload(image)
    else:
        payload = extract_dct_payload(
            image,
            quantization_step=dct_quantization_step,
            repetition=dct_repetition,
        )
    return payload, payload.decode("utf-8", errors="replace")


def _protocol_extract_attempt(
    image: np.ndarray,
    *,
    algorithm: str,
    dct_quantization_step: float,
    dct_repetition: int,
):
    if algorithm == "lsb":
        return extract_protocol_payload(
            image,
            expected_algorithm="lsb",
        )
    return extract_dct_protocol_payload(
        image,
        expected_algorithm="dct",
        quantization_step=dct_quantization_step,
        repetition=dct_repetition,
    )


def _attempt_protocol_extract_for_algorithm(
    image: np.ndarray,
    *,
    algorithm: str,
    dct_quantization_step: float,
    dct_repetition: int,
):
    if algorithm == "lsb":
        return _protocol_extract_attempt(
            image,
            algorithm="lsb",
            dct_quantization_step=dct_quantization_step,
            dct_repetition=dct_repetition,
        ), []

    errors: list[str] = []
    for quantization_step, repetition in _build_dct_parameter_candidates(
        dct_quantization_step,
        dct_repetition,
    ):
        try:
            return _protocol_extract_attempt(
                image,
                algorithm="dct",
                dct_quantization_step=quantization_step,
                dct_repetition=repetition,
            ), errors
        except Exception as exc:
            errors.append(
                f"dct(q={quantization_step:g},r={repetition}): {exc}"
            )
    raise ValueError("; ".join(errors) if errors else "dct protocol extraction failed")


def _attempt_legacy_extract_for_algorithm(
    image: np.ndarray,
    *,
    algorithm: str,
    dct_quantization_step: float,
    dct_repetition: int,
) -> tuple[tuple[bytes, str], list[str]]:
    if algorithm == "lsb":
        return (
            _legacy_extract_text(
                image,
                algorithm="lsb",
                dct_quantization_step=dct_quantization_step,
                dct_repetition=dct_repetition,
            ),
            [],
        )

    errors: list[str] = []
    for quantization_step, repetition in _build_dct_parameter_candidates(
        dct_quantization_step,
        dct_repetition,
    ):
        try:
            return (
                _legacy_extract_text(
                    image,
                    algorithm="dct",
                    dct_quantization_step=quantization_step,
                    dct_repetition=repetition,
                ),
                errors,
            )
        except Exception as exc:
            errors.append(
                f"dct legacy(q={quantization_step:g},r={repetition}): {exc}"
            )
    raise ValueError("; ".join(errors) if errors else "dct legacy extraction failed")


def extract_public_message(
    bundle: PublicReleaseBundle,
    image: np.ndarray,
) -> PublicExtractionResult:
    analysis = analyze_public_image(bundle, image)
    candidate_algorithms = ["lsb", "dct"]
    if analysis.predicted_label in {"lsb", "dct"}:
        candidate_algorithms = [
            analysis.predicted_label,
            *[name for name in candidate_algorithms if name != analysis.predicted_label],
        ]

    protocol_errors: list[str] = []
    for algorithm in candidate_algorithms:
        try:
            parsed, attempt_errors = _attempt_protocol_extract_for_algorithm(
                image,
                algorithm=algorithm,
                dct_quantization_step=bundle.config.dct_quantization_step,
                dct_repetition=bundle.config.dct_repetition,
            )
            protocol_errors.extend(attempt_errors)
            validation_source = (
                "model_routed" if analysis.predicted_label == parsed.algorithm else "protocol_fallback"
            )
            return PublicExtractionResult(
                predicted_label=analysis.predicted_label,
                model_predicted_label=analysis.model_predicted_label,
                confidence=analysis.confidence,
                presence_score=analysis.presence_score,
                family_score=analysis.family_score,
                algorithm_confidence=analysis.algorithm_confidence,
                joint_confidence=analysis.joint_confidence,
                probability_map=analysis.probability_map,
                model_probability_map=analysis.model_probability_map,
                rs_lsb_score=analysis.rs_lsb_score,
                chi_square_lsb_score=analysis.chi_square_lsb_score,
                traditional_lsb_support=analysis.traditional_lsb_support,
                can_attempt_extract=analysis.can_attempt_extract,
                gate_reason=analysis.gate_reason,
                extraction_attempted=True,
                payload_valid=True,
                payload_format="stegolab_v1",
                validated_algorithm=parsed.algorithm,
                validation_source=validation_source,
                extracted_bytes=parsed.message_bytes,
                extracted_text=parsed.decode_text(errors="replace")
                if parsed.encoding == "utf-8"
                else "",
                hex_preview=build_hex_preview(parsed.payload),
                error=None,
            )
        except Exception as exc:
            protocol_errors.append(f"{algorithm}: {exc}")

    if bundle.config.allow_legacy_extract:
        for algorithm in candidate_algorithms:
            try:
                (payload, legacy_text), attempt_errors = _attempt_legacy_extract_for_algorithm(
                    image,
                    algorithm=algorithm,
                    dct_quantization_step=bundle.config.dct_quantization_step,
                    dct_repetition=bundle.config.dct_repetition,
                )
                protocol_errors.extend(attempt_errors)
                return PublicExtractionResult(
                    predicted_label=analysis.predicted_label,
                    model_predicted_label=analysis.model_predicted_label,
                    confidence=analysis.confidence,
                    presence_score=analysis.presence_score,
                    family_score=analysis.family_score,
                    algorithm_confidence=analysis.algorithm_confidence,
                    joint_confidence=analysis.joint_confidence,
                    probability_map=analysis.probability_map,
                    model_probability_map=analysis.model_probability_map,
                    rs_lsb_score=analysis.rs_lsb_score,
                    chi_square_lsb_score=analysis.chi_square_lsb_score,
                    traditional_lsb_support=analysis.traditional_lsb_support,
                    can_attempt_extract=analysis.can_attempt_extract,
                    gate_reason=analysis.gate_reason,
                    extraction_attempted=True,
                    payload_valid=False,
                    payload_format="legacy_compatible",
                    validated_algorithm=algorithm,
                    validation_source=(
                        "model_routed"
                        if analysis.predicted_label == algorithm
                        else "protocol_fallback"
                    ),
                    extracted_bytes=len(payload),
                    extracted_text=legacy_text,
                    hex_preview=build_hex_preview(payload),
                    error="; ".join(protocol_errors) if protocol_errors else None,
                )
            except Exception as exc:
                protocol_errors.append(f"{algorithm} legacy: {exc}")

    return PublicExtractionResult(
        predicted_label=analysis.predicted_label,
        model_predicted_label=analysis.model_predicted_label,
        confidence=analysis.confidence,
        presence_score=analysis.presence_score,
        family_score=analysis.family_score,
        algorithm_confidence=analysis.algorithm_confidence,
        joint_confidence=analysis.joint_confidence,
        probability_map=analysis.probability_map,
        model_probability_map=analysis.model_probability_map,
        rs_lsb_score=analysis.rs_lsb_score,
        chi_square_lsb_score=analysis.chi_square_lsb_score,
        traditional_lsb_support=analysis.traditional_lsb_support,
        can_attempt_extract=analysis.can_attempt_extract,
        gate_reason=analysis.gate_reason,
        extraction_attempted=True,
        payload_valid=False,
        payload_format=None,
        validated_algorithm=None,
        validation_source=None,
        extracted_bytes=0,
        extracted_text="",
        hex_preview="",
        error="; ".join(protocol_errors) if protocol_errors else analysis.gate_reason,
    )


def _normalize_for_dct(image: np.ndarray) -> tuple[np.ndarray, bool]:
    height, width = image.shape[:2]
    normalized_height = height - (height % 8)
    normalized_width = width - (width % 8)
    if normalized_height < 8 or normalized_width < 8:
        raise ValueError("image is too small for DCT embedding after 8x8 normalization")
    if normalized_height == height and normalized_width == width:
        return image, False
    return image[:normalized_height, :normalized_width].copy(), True


def _avoid_dct_upper_clipping(image: np.ndarray) -> tuple[np.ndarray, bool]:
    if not np.any(image == 255):
        return image, False
    adjusted = image.copy()
    adjusted[adjusted == 255] = 254
    return adjusted, True


def _resize_for_analysis(image: np.ndarray, *, max_pixels: int) -> np.ndarray:
    if max_pixels <= 0:
        return image
    height, width = image.shape[:2]
    pixels = int(height * width)
    if pixels <= max_pixels:
        return image
    scale = (max_pixels / float(pixels)) ** 0.5
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def embed_public_message(
    image: np.ndarray,
    *,
    algorithm: str,
    message: str,
    dct_quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    dct_repetition: int = DEFAULT_REPETITION,
) -> PublicEmbeddingResult:
    normalized_algorithm = algorithm.strip().lower()
    if normalized_algorithm not in {"lsb", "dct"}:
        raise ValueError("algorithm must be one of: lsb, dct")

    cover = image.copy()
    warnings: list[str] = []
    normalized_for_dct = False

    if normalized_algorithm == "lsb":
        capacity_bytes = calculate_protocol_capacity(cover)
        result = embed_protocol_text(
            cover,
            message,
            algorithm="lsb",
        )
        recovered_text = extract_protocol_payload(
            result.stego_image,
            expected_algorithm="lsb",
        ).decode_text(errors="replace")
        stego_image = result.stego_image
        effective_quantization_step = None
        effective_repetition = None
    else:
        dct_cover, normalized_for_dct = _normalize_for_dct(cover)
        if normalized_for_dct:
            warnings.append("DCT embedding cropped the image to the nearest 8x8-compatible size.")
        dct_cover, adjusted_for_dct = _avoid_dct_upper_clipping(dct_cover)
        if adjusted_for_dct:
            warnings.append(
                "DCT embedding nudged pure-white pixels inward to avoid coefficient loss from 255 clipping."
            )
        attempt_errors: list[str] = []
        result = None
        recovered_text = ""
        stego_image = None
        capacity_bytes = 0
        effective_quantization_step = None
        effective_repetition = None
        for quantization_step, repetition in _build_dct_parameter_candidates(
            dct_quantization_step,
            dct_repetition,
        ):
            try:
                current_capacity = calculate_dct_protocol_capacity(
                    dct_cover,
                    repetition=repetition,
                )
                current_result = embed_dct_protocol_text(
                    dct_cover,
                    message,
                    algorithm="dct",
                    quantization_step=quantization_step,
                    repetition=repetition,
                )
                recovered_text = extract_dct_protocol_payload(
                    current_result.stego_image,
                    expected_algorithm="dct",
                    quantization_step=quantization_step,
                    repetition=repetition,
                ).decode_text(errors="replace")
                result = current_result
                stego_image = current_result.stego_image
                capacity_bytes = current_capacity
                effective_quantization_step = quantization_step
                effective_repetition = repetition
                if (
                    quantization_step != float(dct_quantization_step)
                    or repetition != int(dct_repetition)
                ):
                    warnings.append(
                        "DCT embedding used a fallback public-release parameter preset for reliable self-validation."
                    )
                break
            except Exception as exc:
                attempt_errors.append(
                    f"dct(q={quantization_step:g},r={repetition}): {exc}"
                )
        if result is None or stego_image is None or effective_quantization_step is None or effective_repetition is None:
            raise ValueError(
                "DCT embedding failed to produce a self-validating payload. "
                + "; ".join(attempt_errors)
            )
        cover = dct_cover

    return PublicEmbeddingResult(
        algorithm=normalized_algorithm,
        stego_image=stego_image,
        payload_bytes=result.payload_bytes,
        stored_payload_bytes=result.stored_payload_bytes,
        embedded_bits=result.embedded_bits,
        changed_values=result.changed_values,
        capacity_bytes=result.capacity.usable_bytes,
        message_capacity_bytes=capacity_bytes,
        quantization_step=effective_quantization_step,
        repetition=effective_repetition,
        psnr=compute_psnr(cover, stego_image),
        ssim=compute_ssim(cover, stego_image),
        normalized_for_dct=normalized_for_dct,
        original_shape=tuple(image.shape),
        output_shape=tuple(stego_image.shape),
        recovered_text=recovered_text,
        warnings=tuple(warnings),
    )
