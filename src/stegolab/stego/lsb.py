from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .payloads import (
    ParsedPayload,
    pack_payload as pack_protocol_payload,
    parse_payload as parse_protocol_payload,
    protocol_message_capacity,
)


HEADER_BYTES = 4
HEADER_BITS = HEADER_BYTES * 8


@dataclass(frozen=True)
class CapacityInfo:
    total_bits: int
    header_bits: int
    usable_bits: int
    usable_bytes: int


@dataclass(frozen=True)
class LSBEmbedResult:
    stego_image: np.ndarray
    payload_bytes: int
    embedded_bits: int
    changed_values: int
    capacity: CapacityInfo
    stored_payload_bytes: int = 0
    protocol_enabled: bool = False


def _validate_image(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.dtype != np.uint8:
        raise TypeError("LSB embedding requires uint8 images")
    if image.size <= HEADER_BITS:
        raise ValueError("image is too small to store payload")
    return image


def _bytes_to_bits(payload: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    if bits.size == 0:
        return b""
    if bits.size % 8 != 0:
        raise ValueError("bit length must be a multiple of 8")
    return np.packbits(bits.astype(np.uint8)).tobytes()


def calculate_capacity(image: np.ndarray) -> CapacityInfo:
    image = _validate_image(image)
    total_bits = int(image.size)
    usable_bits = total_bits - HEADER_BITS
    return CapacityInfo(
        total_bits=total_bits,
        header_bits=HEADER_BITS,
        usable_bits=usable_bits,
        usable_bytes=usable_bits // 8,
    )


def calculate_protocol_capacity(image: np.ndarray) -> int:
    return protocol_message_capacity(calculate_capacity(image).usable_bytes)


def embed_payload(
    image: np.ndarray,
    payload: bytes,
    *,
    wrap_payload: bool = False,
    protocol_algorithm: str = "lsb",
    protocol_encoding: str = "binary",
) -> LSBEmbedResult:
    image = _validate_image(image)
    capacity = calculate_capacity(image)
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
    payload_bits = _bytes_to_bits(header + stored_payload)

    flat = image.reshape(-1).copy()
    target = flat[: payload_bits.size]
    updated = (target & 0xFE) | payload_bits
    changed_values = int(np.count_nonzero(target != updated))
    flat[: payload_bits.size] = updated

    stego = flat.reshape(image.shape)
    return LSBEmbedResult(
        stego_image=stego,
        payload_bytes=len(payload),
        embedded_bits=int(payload_bits.size),
        changed_values=changed_values,
        capacity=capacity,
        stored_payload_bytes=len(stored_payload),
        protocol_enabled=wrap_payload,
    )


def extract_payload(image: np.ndarray) -> bytes:
    image = _validate_image(image)
    flat = image.reshape(-1)

    header_bits = (flat[:HEADER_BITS] & 1).astype(np.uint8)
    payload_size = int.from_bytes(_bits_to_bytes(header_bits), byteorder="big", signed=False)
    required_bits = HEADER_BITS + payload_size * 8

    if required_bits > flat.size:
        raise ValueError(
            f"embedded payload exceeds image capacity: required {required_bits} bits"
        )

    payload_bits = (flat[HEADER_BITS:required_bits] & 1).astype(np.uint8)
    return _bits_to_bytes(payload_bits)


def embed_text(image: np.ndarray, message: str, encoding: str = "utf-8") -> LSBEmbedResult:
    payload = message.encode(encoding)
    return embed_payload(image, payload)


def extract_text(image: np.ndarray, encoding: str = "utf-8") -> str:
    return extract_payload(image).decode(encoding)


def embed_protocol_payload(
    image: np.ndarray,
    payload: bytes,
    *,
    algorithm: str = "lsb",
) -> LSBEmbedResult:
    return embed_payload(
        image,
        payload,
        wrap_payload=True,
        protocol_algorithm=algorithm,
    )


def embed_protocol_text(
    image: np.ndarray,
    message: str,
    *,
    algorithm: str = "lsb",
    encoding: str = "utf-8",
    errors: str = "strict",
) -> LSBEmbedResult:
    return embed_payload(
        image,
        message.encode(encoding, errors=errors),
        wrap_payload=True,
        protocol_algorithm=algorithm,
        protocol_encoding=encoding,
    )


def extract_protocol_payload(
    image: np.ndarray,
    *,
    expected_algorithm: str | None = "lsb",
) -> ParsedPayload:
    return parse_protocol_payload(
        extract_payload(image),
        expected_algorithm=expected_algorithm,
    )


def extract_protocol_text(
    image: np.ndarray,
    *,
    expected_algorithm: str | None = "lsb",
    errors: str = "strict",
) -> str:
    return extract_protocol_payload(
        image,
        expected_algorithm=expected_algorithm,
    ).decode_text(errors=errors)
