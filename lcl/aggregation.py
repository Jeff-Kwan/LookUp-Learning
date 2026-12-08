"""Exact integer counting for packed Boolean contributions."""

from collections.abc import Iterable, Sequence


# Spread a byte into eight byte lanes to decode eight example counts at once.
_SPREAD = tuple(
    sum(((byte >> index) & 1) << (8 * index) for index in range(8))
    for byte in range(256)
)


def count_planes(signals: Iterable[int]) -> tuple[int, ...]:
    """Count batch-aligned votes in packed binary planes, least significant first.

    The caller supplies validated nonnegative signals. A zero count can use
    no planes. Each carry advances only on rows where both summands are one.
    """
    planes: list[int] = []
    for carry in signals:
        place = 0
        while carry and place < len(planes):
            carry, planes[place] = carry & planes[place], carry ^ planes[place]
            place += 1
        if carry:
            planes.append(carry)
    return tuple(planes)


def decode_counts(planes: Sequence[int], batch_size: int) -> tuple[int, ...]:
    """Decode packed count planes into one integer score per example."""
    if not planes:
        return (0,) * batch_size
    byte_count = (batch_size + 7) // 8
    decoded = []
    for first in range(0, len(planes), 8):
        blocks = [bits.to_bytes(byte_count, "little") for bits in planes[first:first + 8]]
        values = bytearray()
        for block in zip(*blocks):
            lanes = 0
            for shift, byte in enumerate(block):
                lanes |= _SPREAD[byte] << shift
            values.extend(lanes.to_bytes(8, "little"))
        if first == 0:
            decoded = list(values[:batch_size])
        else:
            for row, value in enumerate(values[:batch_size]):
                decoded[row] |= value << first
    return tuple(decoded)
