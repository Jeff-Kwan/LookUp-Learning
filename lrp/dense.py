"""Packed unary contributions and programmable count-indexed receivers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import chain
from time import process_time
from typing import ClassVar

from .aggregation import count_planes
from .bitvectors import _require_int


_UNARY_GROUPS = tuple(bytes((byte >> place) & 3 for place in range(0, 8, 2)) for byte in range(256))


@dataclass(frozen=True)
class DenseReceiver:
    """A unary LUT per source and an activation indexed by the aggregate.

    Each connection uses adjacent mixer bits in source order, first for input
    zero and then for input one. The optimizer word omits frozen families and
    places mixer bits before activation bits when both families are trained.
    Ordinary counts have n + 1 addresses. A centered fixed activation uses
    2n + 1 addresses, with the operating offset folded into its threshold.
    """

    sources: tuple[int, ...]
    mixer: int
    activation: int
    train_mixer: bool = True
    train_activation: bool = True
    centered_offset: int | None = None

    routing_ports: ClassVar[tuple[int, ...]] = ()
    routing_bits: ClassVar[int] = 0
    selectors: ClassVar[int] = 0

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if not sources or len(set(sources)) != len(sources):
            raise ValueError("dense receivers need a nonempty collection of distinct sources")
        for source in sources:
            _require_int(source, "dense source index")
            if source < 0:
                raise ValueError("dense sources must be nonnegative")
        object.__setattr__(self, "sources", sources)
        self._check_word(self.mixer, self.mixer_bits, "dense mixer")
        if not isinstance(self.train_mixer, bool) or not isinstance(self.train_activation, bool):
            raise TypeError("dense family flags must be Boolean")
        if self.centered_offset is not None:
            _require_int(self.centered_offset, "centered receiver offset")
            if not -len(sources) <= self.centered_offset <= len(sources):
                raise ValueError("centered receiver offset must fit the initial bipolar count range")
            if self.train_activation:
                raise ValueError("centered receivers require a fixed activation")
        self._check_word(self.activation, self.activation_bits, "count activation")

    @staticmethod
    def _check_word(word: int, width: int, name: str) -> None:
        _require_int(word, name)
        if word < 0 or word.bit_length() > width:
            raise ValueError(f"{name} must fit in {width} bits")

    @property
    def mixer_bits(self) -> int:
        return 2 * len(self.sources)

    @property
    def activation_bits(self) -> int:
        multiplier = 1 if self.centered_offset is None else 2
        return multiplier * len(self.sources) + 1

    @property
    def stored_bits(self) -> int:
        return self.mixer_bits + self.activation_bits

    @property
    def parameter_bits(self) -> int:
        return self.adjustable_bits

    @property
    def adjustable_bits(self) -> int:
        return self.mixer_bits * self.train_mixer + self.activation_bits * self.train_activation

    @property
    def table(self) -> int:
        mixer = self.mixer if self.train_mixer else 0
        activation = self.activation << (self.mixer_bits if self.train_mixer else 0) if self.train_activation else 0
        return mixer | activation

    def with_table(self, table: int) -> DenseReceiver:
        """Replace the adjustable word while retaining every frozen bit."""
        self._check_word(table, self.adjustable_bits, "adjustable dense table")
        if self.train_mixer:
            mixer = table & ((1 << self.mixer_bits) - 1)
            table >>= self.mixer_bits
        else:
            mixer = self.mixer
        activation = table if self.train_activation else self.activation
        if (mixer, activation) == (self.mixer, self.activation):
            return self
        return DenseReceiver(
            self.sources, mixer, activation, self.train_mixer, self.train_activation, self.centered_offset,
        )

    @cached_property
    def mixer_codes(self) -> bytes:
        """Unary LUT codes in source order, materialized once per executable receiver."""
        word = self.mixer.to_bytes((len(self.sources) + 3) // 4, "little")
        return b"".join(_UNARY_GROUPS[byte] for byte in word)[:len(self.sources)]

    @cached_property
    def _source_groups(self) -> tuple[tuple[int, ...], ...]:
        groups = [[], [], [], []]
        for source, code in zip(self.sources, self.mixer_codes, strict=True):
            groups[code].append(source)
        return tuple(map(tuple, groups))


@dataclass
class DenseMetrics:
    """Optional receiver-level kernel work and CPU counters."""

    unary_cpu_seconds: float = 0.0
    count_cpu_seconds: float = 0.0
    address_cpu_seconds: float = 0.0
    lookup_cpu_seconds: float = 0.0
    sensitivity_cpu_seconds: float = 0.0
    source_masking_cpu_seconds: float = 0.0
    contribution_cpu_seconds: float = 0.0
    activation_cpu_seconds: float = 0.0
    forwards: int = 0
    shared_sensitivities: int = 0
    sensitivity_requests: int = 0
    source_connections: int = 0
    contribution_entries: int = 0
    count_planes: int = 0
    occupied_masks: int = 0
    peak_count_planes: int = 0
    peak_occupied_masks: int = 0


@dataclass(frozen=True)
class DenseTrace:
    """Frozen aggregate state shared by execution, sensitivities, and fitting."""

    planes: tuple[int, ...]
    occupied: tuple[tuple[int, int], ...]
    output: int
    activation: int
    fan_in: int
    count_multiplier: int = 1

    @property
    def count_limit(self) -> int:
        return self.count_multiplier * self.fan_in

    @property
    def addresses(self) -> tuple[tuple[int, int], ...]:
        return self.occupied

    @cached_property
    def adjacent(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return negative and positive masks for single-coordinate count changes."""
        return self._transitions(1)

    @cached_property
    def source_adjacent(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return sensitivity pairs at the stride of an active source change."""
        return self.adjacent if self.count_multiplier == 1 else self._transitions(self.count_multiplier)

    def _transitions(self, step: int) -> tuple[tuple[int, int], tuple[int, int]]:
        negative_zero = positive_zero = negative_one = positive_one = 0
        limit = self.count_limit
        for count, rows in self.occupied:
            here = (self.activation >> count) & 1
            if count + step <= limit:
                above = (self.activation >> (count + step)) & 1
                if here and not above:
                    negative_zero |= rows
                elif above and not here:
                    positive_zero |= rows
            if count >= step:
                below = (self.activation >> (count - step)) & 1
                if below and not here:
                    negative_one |= rows
                elif here and not below:
                    positive_one |= rows
        return (negative_zero, positive_zero), (negative_one, positive_one)


def _add_offset(planes: tuple[int, ...], offset: int, full_mask: int) -> tuple[int, ...]:
    if not offset:
        return planes
    rounded = list(planes)
    carry = 0
    width = max(len(planes), offset.bit_length())
    rounded.extend((0,) * (width - len(planes)))
    for place in range(width):
        term = full_mask if (offset >> place) & 1 else 0
        previous = rounded[place]
        unequal = previous ^ term
        rounded[place] = unequal ^ carry
        carry = (previous & term) | (carry & unequal)
    if carry:
        rounded.append(carry)
    return tuple(rounded)


def occupied_addresses(planes: Sequence[int], full_mask: int) -> tuple[tuple[int, int], ...]:
    """Partition the packed batch into occupied count addresses only."""
    frontier = [(0, full_mask)]
    for place in range(len(planes) - 1, -1, -1):
        one_rows = planes[place]
        if not one_rows:
            continue
        address_bit = 1 << place
        next_frontier = []
        for base, members in frontier:
            zero = members & ~one_rows
            one = members & one_rows
            if zero:
                next_frontier.append((base, zero))
            if one:
                next_frontier.append((base | address_bit, one))
        frontier = next_frontier
    return tuple(frontier)


def dense_trace(
    cell: DenseReceiver, signals: Sequence[int], full_mask: int, *, metrics: DenseMetrics | None = None,
) -> DenseTrace:
    """Execute one receiver without materializing every intermediate unary signal."""
    constant_zeros, negations, identities, constant_ones = cell._source_groups
    if metrics is None:
        votes = chain(
            (signals[source] for source in identities),
            (signals[source] ^ full_mask for source in negations),
        )
    else:
        stamp = process_time()
        # Separate evaluation and reduction only in the instrumented probe.
        votes = tuple(signals[source] for source in identities) + tuple(
            signals[source] ^ full_mask for source in negations
        )
        after_unary = process_time()
        metrics.unary_cpu_seconds += after_unary - stamp
    planes = count_planes(votes)
    offset = len(constant_ones)
    multiplier = 1
    if cell.centered_offset is not None:
        # The index is n + sum_j w_j(2x_j-1), independent of the fixed
        # operating offset already absorbed into the activation address.
        offset += len(constant_zeros)
        planes = (0, *planes)
        multiplier = 2
    planes = _add_offset(planes, offset, full_mask)
    if metrics is not None:
        stamp = process_time()
        metrics.count_cpu_seconds += stamp - after_unary
    occupied = occupied_addresses(planes, full_mask)
    if metrics is not None:
        after_addresses = process_time()
        metrics.address_cpu_seconds += after_addresses - stamp
    table = cell.activation
    output = sum(rows for score, rows in occupied if (table >> score) & 1)
    if metrics is not None:
        metrics.lookup_cpu_seconds += process_time() - after_addresses
        metrics.forwards += 1
        metrics.count_planes += len(planes)
        metrics.occupied_masks += len(occupied)
        metrics.peak_count_planes = max(metrics.peak_count_planes, len(planes))
        metrics.peak_occupied_masks = max(metrics.peak_occupied_masks, len(occupied))
    return DenseTrace(planes, occupied, output, table, len(cell.sources), multiplier)


def _shared_sensitivity(
    frozen: DenseTrace, metrics: DenseMetrics | None, *, source: bool = False,
) -> tuple[tuple[int, int], tuple[int, int]]:
    if metrics is None:
        return frozen.source_adjacent if source and frozen.count_multiplier != 1 else frozen.adjacent
    key = "source_adjacent" if source and frozen.count_multiplier != 1 else "adjacent"
    metrics.sensitivity_requests += 1
    if key not in frozen.__dict__:
        stamp = process_time()
        masks = getattr(frozen, key)
        metrics.sensitivity_cpu_seconds += process_time() - stamp
        metrics.shared_sensitivities += 1
        return masks
    return getattr(frozen, key)


def dense_sensitivities(
    cell: DenseReceiver, signals: Sequence[int], frozen: DenseTrace, full_mask: int,
    *, metrics: DenseMetrics | None = None,
) -> Iterator[tuple[int, int, int]]:
    """Feed credit through active source-signal dependencies only."""
    (n_zero, p_zero), (n_one, p_one) = _shared_sensitivity(frozen, metrics, source=True)
    if not (n_zero or p_zero or n_one or p_one):
        return
    _, negations, identities, _ = cell._source_groups
    if metrics is None:
        for source in identities:
            value = signals[source]
            complement = value ^ full_mask
            yield source, (n_zero & complement) | (n_one & value), (p_zero & complement) | (p_one & value)
        for source in negations:
            value = signals[source]
            complement = value ^ full_mask
            yield source, (p_zero & value) | (p_one & complement), (n_zero & value) | (n_one & complement)
    else:
        stamp = process_time()
        sensitivities = tuple(dense_sensitivities(cell, signals, frozen, full_mask))
        metrics.source_masking_cpu_seconds += process_time() - stamp
        metrics.source_connections += len(sensitivities)
        yield from sensitivities


def masked_hamming(cell: DenseReceiver, input_word: int) -> int:
    """Reference inference for one row packed across absolute source indices."""
    _require_int(input_word, "input word")
    if input_word < 0:
        raise ValueError("input word must be nonnegative")
    _, negations, identities, constant_ones = cell._source_groups
    active = sum(1 << source for source in chain(identities, negations))
    prototype = sum(1 << source for source in identities)
    matches = (active & ~(input_word ^ prototype)).bit_count()
    if cell.centered_offset is None:
        count = len(constant_ones) + matches
    else:
        count = len(cell.sources) - active.bit_count() + 2 * matches
    return (cell.activation >> count) & 1
