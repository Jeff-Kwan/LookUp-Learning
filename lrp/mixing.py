"""Fixed-partition programmable mixing and count-encoded hidden blocks."""

from collections.abc import Sequence
from math import isqrt
from random import Random

from .architecture import Model, _balanced_routes, _check_arity, _check_dimensions
from .bitvectors import _require_int
from .program import Cell, Program, Threshold


def _contributions(inputs: range, arity: int, rng: Random) -> list[Cell]:
    coordinates = list(inputs)
    rng.shuffle(coordinates)
    result = []
    for start in range(0, len(coordinates), arity):
        sources = tuple(coordinates[start:start + arity])
        table = rng.randrange(1 << (1 << len(sources)))
        result.append(Cell(table, sources))
    return result


def build_direct_dense(input_bits: int, classes: int, arity: int, seed: int) -> Model:
    """Use one independently partitioned set of raw pixel contributions per class."""
    _check_dimensions(input_bits, classes, 1, seed)
    _check_arity(arity)
    rng = Random(seed)
    cells = tuple(
        cell
        for _ in range(classes)
        for cell in _contributions(range(input_bits), arity, rng)
    )
    outputs = tuple(range(input_bits, input_bits + len(cells)))
    votes_per_class = (input_bits + arity - 1) // arity
    return Model(
        Program(input_bits, cells, outputs), classes, votes_per_class,
        layer_labels=("direct_votes",),
    )


def _thresholds(votes: int, count: int, placement: str) -> tuple[int, ...]:
    """Place distinct integer cuts in the nominal or central score range."""
    _require_int(count, "threshold count")
    if not 1 <= count <= votes:
        raise ValueError("threshold count must be between one and the number of votes")
    if placement not in ("midpoint", "central"):
        raise ValueError("threshold placement must be midpoint or central")
    midpoint = (votes + 1) // 2
    if count == 1:
        return (midpoint,)
    if placement == "midpoint":
        return tuple((votes + 1) * rank // (count + 1) for rank in range(1, count + 1))

    # A binomial count at initialization has standard deviation near sqrt(G)/2.
    # Use a central interval about two such deviations wide, with enough
    # integer levels for the requested number of distinct cuts.
    span = min(votes, max(count, isqrt(votes) + 1))
    low = max(1, min(votes - span + 1, midpoint - (span - 1) // 2))
    return tuple(low + rank * (span - 1) // (count - 1) for rank in range(count))


def _per_block(value, widths: tuple[int, ...], name: str) -> tuple:
    values = tuple(value) if isinstance(value, Sequence) and not isinstance(value, str) else (value,) * len(widths)
    if len(values) != len(widths):
        raise ValueError(f"provide one {name} per dense block")
    return values


def build_hidden_dense(
    input_bits: int,
    widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    arity: int | Sequence[int] = 3,
    thresholds: int | Sequence[int] = 1,
    placement: str | Sequence[str] = "midpoint",
    head_arity: int = 3,
) -> Model:
    """Compose partitioned LUT sums and fixed threshold bits with a sparse LUT head.

    Threshold placement consumes no random numbers. At the same seed and
    first-block width and arity, the initial contributions are paired even
    when the number of threshold bits changes the subsequent wiring.
    """
    _check_dimensions(input_bits, classes, votes_per_class, seed)
    _check_arity(head_arity)
    widths = tuple(widths)
    if not widths:
        raise ValueError("at least one dense hidden block is required")
    for width in widths:
        _require_int(width, "dense block width")
        if width < 1:
            raise ValueError("dense block widths must be positive")

    rng = Random(seed)
    cells: list[Cell | Threshold] = []
    hidden_widths = []
    labels = []
    inputs = range(input_bits)
    for index, (width, k, q, scheme) in enumerate(zip(
        widths, _per_block(arity, widths, "arity"),
        _per_block(thresholds, widths, "threshold count"),
        _per_block(placement, widths, "placement"), strict=True,
    ), 1):
        _check_arity(k)
        votes = (len(inputs) + k - 1) // k
        cuts = _thresholds(votes, q, scheme)
        vote_start = input_bits + len(cells)
        for _ in range(width):
            cells.extend(_contributions(inputs, k, rng))
        encoded_start = input_bits + len(cells)
        for start in range(vote_start, encoded_start, votes):
            group = tuple(range(start, start + votes))
            cells.extend(Threshold(group, cut) for cut in cuts)
        inputs = range(encoded_start, input_bits + len(cells))
        hidden_widths.extend((width * votes, len(inputs)))
        labels.extend((f"mix_{index}_votes", f"mix_{index}_thresholds"))

    for sources in _balanced_routes(inputs, classes * votes_per_class, rng, head_arity):
        cells.append(Cell(rng.randrange(1 << (1 << head_arity)), sources))
    outputs = tuple(range(inputs.stop, input_bits + len(cells)))
    return Model(
        Program(input_bits, tuple(cells), outputs), classes, votes_per_class,
        tuple(hidden_widths), layer_labels=(*labels, "output"),
    )
