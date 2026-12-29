from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .lsb import CapacityInfo
from .payloads import (
    ParsedPayload,
    pack_payload as pack_protocol_payload,
    parse_payload as parse_protocol_payload,
    protocol_message_capacity,
)


HEADER_BYTES = 4
HEADER_BITS = HEADER_BYTES * 8
DEFAULT_QUANTIZATION_STEP = 32.0
DEFAULT_COEFFICIENT_POSITIONS = ((2, 3), (3, 2), (3, 3), (1, 4))
DEFAULT_REPETITION = 3


@dataclass(frozen=True)
class DCTEmbedResult:
    stego_image: np.ndarray
    payload_bytes: int
    embedded_bits: int
    changed_values: int
    capacity: CapacityInfo
    quantization_step: float
    coefficient_positions: tuple[tuple[int, int], ...]
    repetition: int
    stored_payload_bytes: int = 0
    protocol_enabled: bool = False


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.dtype != np.uint8:
        raise TypeError("DCT embedding requires uint8 images")
    if image.ndim not in (2, 3):
        raise ValueError("DCT embedding supports grayscale or color images only")
    if image.shape[0] < 8 or image.shape[1] < 8:
        raise ValueError("image is too small for 8x8 DCT blocks")
    if image.shape[0] % 8 != 0 or image.shape[1] % 8 != 0:
        raise ValueError("image height and width must be divisible by 8")
    return image


def _validate_parameters(
    coefficient_positions: tuple[tuple[int, int], ...],
    quantization_step: float,
    repetition: int,
) -> None:
    if quantization_step <= 0:
        raise ValueError("quantization_step must be positive")
    if repetition <= 0 or repetition % 2 == 0:
        raise ValueError("repetition must be a positive odd integer")
    if not coefficient_positions:
        raise ValueError("coefficient_positions must not be empty")
    for row, col in coefficient_positions:
        if not (0 <= row < 8 and 0 <= col < 8):
            raise ValueError("coefficient positions must be inside an 8x8 block")
        if row == 0 and col == 0:
            raise ValueError("DC coefficient (0, 0) is not allowed for embedding")


def _bytes_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    if bits.size == 0:
        return b""
    if bits.size % 8 != 0:
        raise ValueError("bit length must be a multiple of 8")
    return np.packbits(bits.astype(np.uint8)).tobytes()


def _normalize_image(image: np.ndarray) -> tuple[np.ndarray, bool]:
    if image.ndim == 2:
        return image[..., None], True
    return image, False


def _denormalize_image(image: np.ndarray, grayscale: bool) -> np.ndarray:
    if grayscale:
        return image[..., 0]
    return image


def _iter_blocks(image: np.ndarray):
    height, width, channels = image.shape
    for row in range(0, height, 8):
        for col in range(0, width, 8):
            for channel in range(channels):
                yield row, col, channel


def calculate_capacity(
    image: np.ndarray,
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    repetition: int = DEFAULT_REPETITION,
) -> CapacityInfo:
    image = _validate_image(image)
    _validate_parameters(coefficient_positions, DEFAULT_QUANTIZATION_STEP, repetition)

    normalized, _ = _normalize_image(image)
    height, width, channels = normalized.shape
    block_count = (height // 8) * (width // 8) * channels
    raw_slots = block_count * len(coefficient_positions)
    total_bits = raw_slots // repetition
    if total_bits <= HEADER_BITS:
        raise ValueError("image is too small to store payload with the selected DCT settings")

    usable_bits = total_bits - HEADER_BITS
    return CapacityInfo(
        total_bits=total_bits,
        header_bits=HEADER_BITS,
        usable_bits=usable_bits,
        usable_bytes=usable_bits // 8,
    )


def calculate_protocol_capacity(
    image: np.ndarray,
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    repetition: int = DEFAULT_REPETITION,
) -> int:
    return protocol_message_capacity(
        calculate_capacity(
            image,
            coefficient_positions=coefficient_positions,
            repetition=repetition,
        ).usable_bytes
    )


def _embed_bit(value: float, bit: int, quantization_step: float) -> float:
    quantized = int(np.round(value / quantization_step))
    if quantized % 2 != bit:
        quantized += 1 if value >= 0 else -1
    return float(quantized * quantization_step)


def _majority_vote(bits: np.ndarray, repetition: int) -> np.ndarray:
    if bits.size % repetition != 0:
        raise ValueError("raw bit stream length must be divisible by repetition")
    grouped = bits.reshape(-1, repetition)
    votes = np.sum(grouped, axis=1)
    return (votes >= (repetition // 2 + 1)).astype(np.uint8)


def _iter_embedded_bits(
    image: np.ndarray,
    *,
    coefficient_positions: tuple[tuple[int, int], ...],
    quantization_step: float,
):
    normalized, _ = _normalize_image(image)
    working = normalized.astype(np.float32)

    for row, col, channel in _iter_blocks(working):
        block = working[row : row + 8, col : col + 8, channel] - 128.0
        coeffs = cv2.dct(block)
        for coeff_row, coeff_col in coefficient_positions:
            quantized = int(np.round(coeffs[coeff_row, coeff_col] / quantization_step))
            yield quantized % 2


def _collect_bits(iterator, target_count: int) -> list[int]:
    bits: list[int] = []
    for bit in iterator:
        bits.append(int(bit))
        if len(bits) >= target_count:
            break
    if len(bits) < target_count:
        raise ValueError(
            f"embedded payload is truncated: required {target_count} raw bits, got {len(bits)}"
        )
    return bits


def embed_payload(
    image: np.ndarray,
    payload: bytes,
    *,
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
    wrap_payload: bool = False,
    protocol_algorithm: str = "dct",
    protocol_encoding: str = "binary",
) -> DCTEmbedResult:
    image = _validate_image(image)
    _validate_parameters(coefficient_positions, quantization_step, repetition)
    capacity = calculate_capacity(
        image,
        coefficient_positions=coefficient_positions,
        repetition=repetition,
    )
    stored_payload = (
        pack_protocol_payload(
            payload,
            algorithm=protocol_algorithm,
            encoding=protocol_encoding,
        )
        if wrap_payload
        else bytes(payload)
    )

    if len(stored_payload) > capacity.usable_bytes:
        raise ValueError(
            f"payload is too large: {len(stored_payload)} bytes > {capacity.usable_bytes} bytes"
        )

    header = len(stored_payload).to_bytes(HEADER_BYTES, byteorder="big", signed=False)
    logical_bits = _bytes_to_bits(header + stored_payload)
    payload_bits = np.repeat(logical_bits, repetition)

    normalized, grayscale = _normalize_image(image)
    working = normalized.astype(np.float32).copy()

    bit_index = 0
    for row, col, channel in _iter_blocks(working):
        if bit_index >= payload_bits.size:
            break

        block = working[row : row + 8, col : col + 8, channel] - 128.0
        coeffs = cv2.dct(block)

        modified = False
        for coeff_row, coeff_col in coefficient_positions:
            if bit_index >= payload_bits.size:
                break
            coeffs[coeff_row, coeff_col] = _embed_bit(
                float(coeffs[coeff_row, coeff_col]),
                int(payload_bits[bit_index]),
                quantization_step,
            )
            bit_index += 1
            modified = True

        if modified:
            restored = cv2.idct(coeffs) + 128.0
            working[row : row + 8, col : col + 8, channel] = np.clip(
                np.round(restored), 0, 255
            )

    stego = _denormalize_image(working.astype(np.uint8), grayscale)
    changed_values = int(np.count_nonzero(image != stego))
    return DCTEmbedResult(
        stego_image=stego,
        payload_bytes=len(payload),
        embedded_bits=int(payload_bits.size),
        changed_values=changed_values,
        capacity=capacity,
        quantization_step=float(quantization_step),
        coefficient_positions=coefficient_positions,
        repetition=repetition,
        stored_payload_bytes=len(stored_payload),
        protocol_enabled=wrap_payload,
    )


def extract_payload(
    image: np.ndarray,
    *,
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> bytes:
    image = _validate_image(image)
    _validate_parameters(coefficient_positions, quantization_step, repetition)

    capacity = calculate_capacity(
        image,
        coefficient_positions=coefficient_positions,
        repetition=repetition,
    )
    bit_iterator = _iter_embedded_bits(
        image,
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
    )

    required_raw_header_bits = HEADER_BITS * repetition
    bits = _collect_bits(bit_iterator, required_raw_header_bits)
    header_raw_bits = np.array(bits, dtype=np.uint8)
    header_bits = _majority_vote(header_raw_bits, repetition)
    payload_size = int.from_bytes(_bits_to_bytes(header_bits), byteorder="big", signed=False)
    required_bits = HEADER_BITS + payload_size * 8

    if required_bits > capacity.total_bits:
        raise ValueError(
            f"embedded payload exceeds image capacity: required {required_bits} bits"
        )

    required_raw_bits = required_bits * repetition
    if len(bits) < required_raw_bits:
        bits.extend(_collect_bits(bit_iterator, required_raw_bits - len(bits)))

    raw_bits = np.array(bits[:required_raw_bits], dtype=np.uint8)
    logical_bits = _majority_vote(raw_bits, repetition)
    payload_bits = logical_bits[HEADER_BITS:required_bits]
    return _bits_to_bytes(payload_bits)


def embed_text(
    image: np.ndarray,
    message: str,
    *,
    encoding: str = "utf-8",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> DCTEmbedResult:
    payload = message.encode(encoding)
    return embed_payload(
        image,
        payload,
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
        repetition=repetition,
    )


def extract_text(
    image: np.ndarray,
    *,
    encoding: str = "utf-8",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> str:
    return extract_payload(
        image,
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
        repetition=repetition,
    ).decode(encoding)


def embed_protocol_payload(
    image: np.ndarray,
    payload: bytes,
    *,
    algorithm: str = "dct",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> DCTEmbedResult:
    return embed_payload(
        image,
        payload,
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
        repetition=repetition,
        wrap_payload=True,
        protocol_algorithm=algorithm,
    )


def embed_protocol_text(
    image: np.ndarray,
    message: str,
    *,
    algorithm: str = "dct",
    encoding: str = "utf-8",
    errors: str = "strict",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> DCTEmbedResult:
    return embed_payload(
        image,
        message.encode(encoding, errors=errors),
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
        repetition=repetition,
        wrap_payload=True,
        protocol_algorithm=algorithm,
        protocol_encoding=encoding,
    )


def extract_protocol_payload(
    image: np.ndarray,
    *,
    expected_algorithm: str | None = "dct",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> ParsedPayload:
    return parse_protocol_payload(
        extract_payload(
            image,
            coefficient_positions=coefficient_positions,
            quantization_step=quantization_step,
            repetition=repetition,
        ),
        expected_algorithm=expected_algorithm,
    )


def extract_protocol_text(
    image: np.ndarray,
    *,
    expected_algorithm: str | None = "dct",
    errors: str = "strict",
    coefficient_positions: tuple[tuple[int, int], ...] = DEFAULT_COEFFICIENT_POSITIONS,
    quantization_step: float = DEFAULT_QUANTIZATION_STEP,
    repetition: int = DEFAULT_REPETITION,
) -> str:
    return extract_protocol_payload(
        image,
        expected_algorithm=expected_algorithm,
        coefficient_positions=coefficient_positions,
        quantization_step=quantization_step,
        repetition=repetition,
    ).decode_text(errors=errors)
