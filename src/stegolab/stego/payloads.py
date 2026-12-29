from __future__ import annotations

from dataclasses import dataclass
import binascii
import struct


PROTOCOL_MAGIC = b"STGL"
PROTOCOL_VERSION = 1
PROTOCOL_HEADER = struct.Struct(">4sBBBBII")
PROTOCOL_HEADER_BYTES = PROTOCOL_HEADER.size

ALGORITHM_TO_ID = {"unknown": 0, "lsb": 1, "dct": 2}
ID_TO_ALGORITHM = {value: key for key, value in ALGORITHM_TO_ID.items()}
ENCODING_TO_ID = {"binary": 0, "utf-8": 1}
ID_TO_ENCODING = {value: key for key, value in ENCODING_TO_ID.items()}


class PayloadProtocolError(ValueError):
    """Base class for public-release payload protocol errors."""


class PayloadMagicError(PayloadProtocolError):
    """Raised when a payload does not contain the expected magic header."""


class PayloadVersionError(PayloadProtocolError):
    """Raised when a payload uses an unsupported protocol version."""


class PayloadAlgorithmMismatchError(PayloadProtocolError):
    """Raised when the embedded payload algorithm does not match the caller expectation."""


class PayloadCRCMismatchError(PayloadProtocolError):
    """Raised when the embedded payload checksum is invalid."""


@dataclass(frozen=True)
class ParsedPayload:
    version: int
    algorithm: str
    encoding: str
    payload: bytes
    crc32: int
    wrapped_bytes: int
    message_bytes: int

    def decode_text(self, *, errors: str = "strict") -> str:
        if self.encoding != "utf-8":
            raise PayloadProtocolError(
                f"payload encoding {self.encoding!r} is not text-compatible"
            )
        return self.payload.decode("utf-8", errors=errors)


def _normalize_algorithm(name: str) -> str:
    normalized = name.strip().lower()
    if normalized not in ALGORITHM_TO_ID or normalized == "unknown":
        raise PayloadProtocolError(f"unsupported payload algorithm: {name!r}")
    return normalized


def _normalize_encoding(name: str) -> str:
    normalized = name.strip().lower()
    if normalized in {"utf8", "utf-8"}:
        return "utf-8"
    if normalized in {"binary", "bytes"}:
        return "binary"
    raise PayloadProtocolError(f"unsupported payload encoding: {name!r}")


def protocol_message_capacity(total_payload_capacity_bytes: int) -> int:
    return max(0, int(total_payload_capacity_bytes) - PROTOCOL_HEADER_BYTES)


def pack_payload(
    payload: bytes,
    *,
    algorithm: str,
    encoding: str = "binary",
    version: int = PROTOCOL_VERSION,
) -> bytes:
    normalized_algorithm = _normalize_algorithm(algorithm)
    normalized_encoding = _normalize_encoding(encoding)
    payload = bytes(payload)

    if version != PROTOCOL_VERSION:
        raise PayloadVersionError(
            f"unsupported payload protocol version: {version}"
        )

    crc32 = binascii.crc32(payload) & 0xFFFFFFFF
    header = PROTOCOL_HEADER.pack(
        PROTOCOL_MAGIC,
        version,
        ALGORITHM_TO_ID[normalized_algorithm],
        ENCODING_TO_ID[normalized_encoding],
        0,
        len(payload),
        crc32,
    )
    return header + payload


def pack_text_payload(
    message: str,
    *,
    algorithm: str,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> bytes:
    normalized_encoding = _normalize_encoding(encoding)
    if normalized_encoding != "utf-8":
        raise PayloadProtocolError("text payloads only support utf-8 encoding")
    return pack_payload(
        message.encode("utf-8", errors=errors),
        algorithm=algorithm,
        encoding=normalized_encoding,
    )


def has_protocol_header(payload: bytes) -> bool:
    return len(payload) >= PROTOCOL_HEADER_BYTES and payload[:4] == PROTOCOL_MAGIC


def parse_payload(
    payload: bytes,
    *,
    expected_algorithm: str | None = None,
) -> ParsedPayload:
    payload = bytes(payload)
    if len(payload) < PROTOCOL_HEADER_BYTES:
        raise PayloadProtocolError("payload is shorter than the protocol header")

    magic, version, algorithm_id, encoding_id, _, message_bytes, crc32 = PROTOCOL_HEADER.unpack(
        payload[:PROTOCOL_HEADER_BYTES]
    )
    if magic != PROTOCOL_MAGIC:
        raise PayloadMagicError("payload magic header mismatch")
    if version != PROTOCOL_VERSION:
        raise PayloadVersionError(f"unsupported payload protocol version: {version}")

    algorithm = ID_TO_ALGORITHM.get(algorithm_id)
    if algorithm is None or algorithm == "unknown":
        raise PayloadProtocolError(f"unknown payload algorithm id: {algorithm_id}")

    encoding = ID_TO_ENCODING.get(encoding_id)
    if encoding is None:
        raise PayloadProtocolError(f"unknown payload encoding id: {encoding_id}")

    wrapped_bytes = PROTOCOL_HEADER_BYTES + message_bytes
    if wrapped_bytes != len(payload):
        raise PayloadProtocolError(
            "payload length header does not match the extracted byte stream size"
        )

    if expected_algorithm is not None and algorithm != _normalize_algorithm(expected_algorithm):
        raise PayloadAlgorithmMismatchError(
            f"payload algorithm mismatch: expected {expected_algorithm}, got {algorithm}"
        )

    message = payload[PROTOCOL_HEADER_BYTES:]
    actual_crc32 = binascii.crc32(message) & 0xFFFFFFFF
    if actual_crc32 != crc32:
        raise PayloadCRCMismatchError(
            f"payload CRC mismatch: expected {crc32:#010x}, got {actual_crc32:#010x}"
        )

    return ParsedPayload(
        version=version,
        algorithm=algorithm,
        encoding=encoding,
        payload=message,
        crc32=crc32,
        wrapped_bytes=wrapped_bytes,
        message_bytes=message_bytes,
    )


def try_parse_payload(
    payload: bytes,
    *,
    expected_algorithm: str | None = None,
) -> tuple[ParsedPayload | None, str | None]:
    try:
        return parse_payload(payload, expected_algorithm=expected_algorithm), None
    except PayloadProtocolError as exc:
        return None, str(exc)


def build_hex_preview(payload: bytes, *, limit: int = 48) -> str:
    return bytes(payload[:limit]).hex(" ")
