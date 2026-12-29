from __future__ import annotations


def payload_exact_match(original: bytes, recovered: bytes) -> bool:
    return original == recovered


def byte_accuracy(original: bytes, recovered: bytes) -> float:
    if not original and not recovered:
        return 1.0
    max_len = max(len(original), len(recovered))
    if max_len == 0:
        return 1.0

    padded_original = original.ljust(max_len, b"\x00")
    padded_recovered = recovered.ljust(max_len, b"\x00")
    matches = sum(a == b for a, b in zip(padded_original, padded_recovered))
    return matches / max_len


def bit_error_rate(original: bytes, recovered: bytes) -> float:
    if not original and not recovered:
        return 0.0

    max_len = max(len(original), len(recovered))
    padded_original = original.ljust(max_len, b"\x00")
    padded_recovered = recovered.ljust(max_len, b"\x00")

    total_bits = max_len * 8
    if total_bits == 0:
        return 0.0

    error_bits = 0
    for left, right in zip(padded_original, padded_recovered):
        error_bits += (left ^ right).bit_count()
    return error_bits / total_bits
