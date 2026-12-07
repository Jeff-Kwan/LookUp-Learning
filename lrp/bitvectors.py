"""Encoding and validation for packed Boolean signals."""

from collections.abc import Iterable


def _require_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")


def _require_bit(value: int, name: str) -> None:
    if not isinstance(value, int):
        raise TypeError(f"{name} must be a Boolean or integer bit")
    if value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1")


def batch_mask(batch_size: int) -> int:
    """Return a mask of batch_size low bits for a positive batch size."""
    _require_int(batch_size, "batch_size")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return (1 << batch_size) - 1


def _validate_full_mask(full_mask: int) -> None:
    _require_int(full_mask, "full_mask")
    if full_mask <= 0 or full_mask & (full_mask + 1):
        raise ValueError("full_mask must contain a positive number of contiguous low bits")


def _validate_signal(signal: int, full_mask: int, name: str) -> None:
    _require_int(signal, name)
    if not 0 <= signal <= full_mask:
        raise ValueError(f"{name} must be nonnegative and fit within the batch")


def pack(bits: Iterable[int]) -> int:
    """Pack bits in example order, with the first bit at position zero."""
    data = bytearray()
    for index, bit in enumerate(bits):
        _require_bit(bit, "bit")
        byte_index, offset = divmod(index, 8)
        if offset == 0:
            data.append(0)
        data[byte_index] |= bit << offset
    return int.from_bytes(data, "little")


def unpack(signal: int, batch_size: int) -> tuple[int, ...]:
    """Unpack exactly batch_size bits in example order."""
    full_mask = batch_mask(batch_size)
    _validate_signal(signal, full_mask, "signal")
    data = signal.to_bytes((batch_size + 7) // 8, "little")
    return tuple((data[index // 8] >> (index % 8)) & 1 for index in range(batch_size))
