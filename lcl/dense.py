"""Packed representation of the unary mixer and count-indexed receiving LUT."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, repeat

from .aggregation import count_planes
from .bitvectors import _require_int
from .count_quant import count_quant


@dataclass(frozen=True)
class DenseReceiver:
    """A unary LUT per input source and a LUT addressed by their count."""

    sources: tuple[int, ...]
    mixer: int
    activation: int
    train_mixer: bool = True
    train_activation: bool = True
    shortcut: int | None = None
    shortcut_kind: str | None = None
    receiving_entries: int | None = None

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("dense receivers require distinct input sources")
        for source in sources:
            _require_int(source, "source index")
            if source < 0:
                raise ValueError("dense sources must be nonnegative")
        object.__setattr__(self, "sources", sources)
        if self.shortcut_kind not in (None, "xor", "count_additive"):
            raise ValueError("unknown receiver shortcut")
        if self.shortcut_kind is None:
            if self.shortcut is not None:
                raise ValueError("a shortcut source requires a shortcut operation")
        else:
            _require_int(self.shortcut, "shortcut source")
            if self.shortcut < 0:
                raise ValueError("shortcut sources must be nonnegative")
            if self.shortcut_kind == "count_additive" and self.shortcut not in sources:
                raise ValueError("the fixed count shortcut must share a mixer source")
        if not isinstance(self.train_mixer, bool) or not isinstance(self.train_activation, bool):
            raise TypeError("dense family flags must be Boolean")
        if self.receiving_entries is not None:
            _require_int(self.receiving_entries, "receiving entries")
            if self.receiving_entries < 1 or self.shortcut_kind is not None:
                raise ValueError("fixed-resolution receivers require positive resolution and an ordinary mixer")
            if self.receiving_entries == len(sources) + 1:
                object.__setattr__(self, "receiving_entries", None)
        for word, width in ((self.mixer, self.mixer_bits), (self.activation, self.activation_bits)):
            _require_int(word, "LUT word")
            if word < 0 or word.bit_length() > width:
                raise ValueError(f"LUT word must fit in {width} bits")

    @property
    def mixer_bits(self) -> int:
        """Two entries per unary LUT, in source order."""
        return 2 * len(self.sources)

    @property
    def activation_bits(self) -> int:
        if self.receiving_entries is not None:
            return self.receiving_entries
        return len(self.sources) + 1 + (self.shortcut_kind == "count_additive")

    @property
    def stored_bits(self) -> int:
        return self.mixer_bits + self.activation_bits

    @property
    def adjustable_bits(self) -> int:
        return self.mixer_bits * self.train_mixer + self.activation_bits * self.train_activation

    @property
    def table(self) -> int:
        """The adjustable bits, ordered mixer first then receiving LUT."""
        mixer = self.mixer if self.train_mixer else 0
        shift = self.mixer_bits if self.train_mixer else 0
        return mixer | (self.activation << shift if self.train_activation else 0)

    @cached_property
    def source_groups(self) -> tuple[tuple[int, ...], ...]:
        """Group sources by constant zero, complement, identity and constant one."""
        groups = [[], [], [], []]
        for index, source in enumerate(self.sources):
            groups[(self.mixer >> (2 * index)) & 3].append(source)
        return tuple(map(tuple, groups))


def _occupied_addresses(planes: Sequence[int], full_mask: int) -> tuple[tuple[int, int], ...]:
    occupied = [(0, full_mask)]
    for place, ones in reversed(tuple(enumerate(planes))):
        bit = 1 << place
        partitioned = []
        for count, rows in occupied:
            zeros = rows & ~ones
            one_rows = rows & ones
            if zeros:
                partitioned.append((count, zeros))
            if one_rows:
                partitioned.append((count | bit, one_rows))
        occupied = partitioned
    return tuple(occupied)


def packed_receive(cell: DenseReceiver, signals: Sequence[int], full_mask: int) -> int:
    """Execute one packed receiver using integer count planes."""
    _, complement, identity, constant = cell.source_groups
    shortcut = () if cell.shortcut_kind != "count_additive" else (signals[cell.shortcut],)
    votes = chain((signals[source] for source in identity),
                  (signals[source] ^ full_mask for source in complement),
                  repeat(full_mask, len(constant)), shortcut)
    occupied = _occupied_addresses(count_planes(votes), full_mask)
    if cell.receiving_entries is not None:
        occupied = ((count_quant(count, len(cell.sources), cell.receiving_entries), rows)
                    for count, rows in occupied)
    result = sum(rows for address, rows in occupied if (cell.activation >> address) & 1)
    return result ^ signals[cell.shortcut] if cell.shortcut_kind == "xor" else result
