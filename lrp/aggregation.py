"""Packed vote counts, fixed encodings, and local sensitivity."""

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


def threshold_mask(planes: Sequence[int], threshold: int, full_mask: int) -> int:
    """Return the packed rows whose count is at least the fixed threshold."""
    if threshold <= 0:
        return full_mask
    if threshold.bit_length() > len(planes):
        return 0
    reached = full_mask
    # Each higher bit can settle the comparison or defer to lower bits.
    for plane in planes:
        reached = reached & plane if threshold & 1 else reached | plane
        threshold >>= 1
    return reached


def _score_mask(planes: Sequence[int], score: int, full_mask: int) -> int:
    if score < 0 or score.bit_length() > len(planes):
        return 0
    match = full_mask
    for plane in planes:
        match &= plane if score & 1 else ~plane
        score >>= 1
    return match


def threshold_boundary(
    planes: Sequence[int], threshold: int, full_mask: int,
) -> tuple[int, int]:
    """Return masks for counts just below and exactly at the threshold."""
    return _score_mask(planes, threshold - 1, full_mask), _score_mask(planes, threshold, full_mask)


def pivotal_mask(vote: int, boundary: tuple[int, int]) -> int:
    """Return rows where the threshold outputs under vote zero and one differ."""
    below, at = boundary
    return (below & ~vote) | (at & vote)


def count_bit(planes: Sequence[int], bit: int, encoding: str) -> int:
    """Return one packed binary or reflected Gray coordinate of a count."""
    value = planes[bit] if bit < len(planes) else 0
    if encoding == "gray" and bit + 1 < len(planes):
        value ^= planes[bit + 1]
    return value


def count_bit_pivots(
    planes: Sequence[int], bit: int, encoding: str, full_mask: int,
) -> tuple[int, int]:
    """Return the rows that change this bit when forcing a vote to its opposite.

    The two masks apply to votes with frozen values zero and one, respectively.
    Increment reaches this bit when all lower binary bits are one. Decrement
    reaches it when they are all zero. A Gray bit toggles only if the next
    binary bit does not toggle along with it.
    """
    increment = decrement = full_mask
    for lower in range(bit):
        plane = planes[lower] if lower < len(planes) else 0
        increment &= plane
        decrement &= ~plane
    if encoding == "gray":
        plane = planes[bit] if bit < len(planes) else 0
        increment &= ~plane
        decrement &= plane
    return increment, decrement
