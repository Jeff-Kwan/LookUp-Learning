"""Read-only integer classification scores for packed executables."""

from collections.abc import Sequence

from .aggregation import count_planes, decode_counts
from .architecture import Model
from .bitvectors import _validate_signal, batch_mask


def classification_scores(
    model: Model, trace: Sequence[int], batch_size: int
) -> tuple[tuple[int, ...], ...]:
    """Count one votes for each class and example from a frozen trace."""
    program = model.program
    full_mask = batch_mask(batch_size)
    if len(trace) != program.n_inputs + len(program.cells):
        raise ValueError("trace must contain every program signal")
    result = []
    for population in model.populations:
        votes = tuple(trace[index] for index in population)
        for signal in votes:
            _validate_signal(signal, full_mask, "output vote")
        result.append(decode_counts(count_planes(votes), batch_size))
    return tuple(result)


def predict_classes(scores: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Decode the largest score, breaking ties toward the lowest class index."""
    if len(scores) < 2 or any(len(column) != len(scores[0]) for column in scores):
        raise ValueError("scores must contain equally sized columns for at least two classes")
    return tuple(max(range(len(row)), key=row.__getitem__) for row in zip(*scores, strict=True))
