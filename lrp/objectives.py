"""Integer vote scores and exact direct credit for classification."""

from collections.abc import Sequence
from dataclasses import dataclass

from .architecture import Model
from .bitvectors import _require_int, _validate_signal, batch_mask
from .credit import _positions
from .loss import _observed_bits


# Spread the bits of an input byte into eight byte lanes. For populations
# with up to 255 votes, the lanes hold eight example counts at once.
_SPREAD = tuple(
    sum(((byte >> index) & 1) << (8 * index) for index in range(8))
    for byte in range(256)
)


def _population_count(signals: Sequence[int], batch_size: int) -> tuple[int, ...]:
    planes: list[int] = []
    for carry in signals:
        place = 0
        # Carry propagates only on examples where both bits are currently set.
        while carry and place < len(planes):
            carry, planes[place] = carry & planes[place], carry ^ planes[place]
            place += 1
        if carry:
            planes.append(carry)

    byte_count = (batch_size + 7) // 8
    decoded = [0] * batch_size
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
        result.append(_population_count(votes, batch_size))
    return tuple(result)


def _required_margin(objective: str, margin: int | None, votes_per_class: int) -> int:
    if objective not in ("multiclass", "one_vs_all"):
        raise ValueError("objective must be multiclass or one_vs_all")
    if margin is None:
        return (votes_per_class + 3) // 4 if objective == "multiclass" else (3 * votes_per_class + 3) // 4
    _require_int(margin, "margin")
    if not 1 <= margin <= votes_per_class:
        raise ValueError("margin must be between one and the population size")
    return margin


def _check_labels_and_scores(
    scores: Sequence[Sequence[int]], labels: Sequence[int], classes: int, size: int
) -> None:
    if len(labels) != size or len(scores) != classes or any(len(column) != size for column in scores):
        raise ValueError("scores and labels must match the class count and batch size")
    for label in labels:
        _require_int(label, "class label")
        if not 0 <= label < classes:
            raise ValueError("class label is outside the class range")


def _rivals(
    scores: Sequence[Sequence[int]], row: int, label: int
) -> tuple[int, int, int]:
    """Return largest rival score, its class, and largest score excluding that class."""
    maximum, winner, second = -1, -1, -1
    for index, column in enumerate(scores):
        if index == label:
            continue
        value = column[row]
        if value > maximum:
            maximum, winner, second = value, index, maximum
        elif value > second:
            second = value
    return maximum, winner, second


def classification_credit(
    model: Model,
    trace: Sequence[int],
    labels: Sequence[int],
    batch_size: int,
    *,
    objective: str = "multiclass",
    margin: int | None = None,
    observation_mask: int | None = None,
    scores: Sequence[Sequence[int]] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return per-vote target and observation masks for packed consensus.

    Cached scores must come from the same frozen trace. Each informative
    direct preference is the exact sign of the single-vote loss difference.
    """
    full = batch_mask(batch_size)
    observed = _observed_bits(observation_mask, full)
    required = _required_margin(objective, margin, model.votes_per_class)
    if scores is None:
        scores = classification_scores(model, trace, batch_size)
    _check_labels_and_scores(scores, labels, model.classes, batch_size)
    if len(trace) != model.program.n_inputs + len(model.program.cells):
        raise ValueError("trace must contain every program signal")

    targets = [0] * model.classes
    always = [0] * model.classes
    boundary = [0] * model.classes
    for row in _positions(observed):
        label = labels[row]
        bit = 1 << row
        targets[label] |= bit
        if objective == "one_vs_all":
            for index, column in enumerate(scores):
                score = column[row]
                correct = score if index == label else model.votes_per_class - score
                if correct < required:
                    always[index] |= bit
                elif correct == required:
                    boundary[index] |= bit
            continue

        rival, winner, second = _rivals(scores, row, label)
        target_score = scores[label][row]
        if target_score < required + rival:
            always[label] |= bit
        elif target_score == required + rival:
            boundary[label] |= bit
        for index, column in enumerate(scores):
            if index == label:
                continue
            rival_without = second if index == winner else rival
            limit = max(rival_without, target_score - required)
            if column[row] > limit:
                always[index] |= bit
            elif column[row] == limit:
                boundary[index] |= bit

    labels_out = []
    masks = []
    for index, population in enumerate(model.populations):
        target = targets[index]
        for signal in population:
            labels_out.append(target)
            # The boundary needs a current 1 for the target class and a
            # current 0 for a rival. These are exactly the matching votes.
            matching = ~(trace[signal] ^ target)
            masks.append(always[index] | (boundary[index] & matching))
    return tuple(labels_out), tuple(masks)


def predict_classes(scores: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Decode the largest score, breaking ties toward the lowest class index."""
    if len(scores) < 2 or any(len(column) != len(scores[0]) for column in scores):
        raise ValueError("scores must contain equally sized columns for at least two classes")
    return tuple(max(range(len(row)), key=row.__getitem__) for row in zip(*scores, strict=True))


@dataclass(frozen=True)
class ClassificationMetrics:
    """Prediction statistics. Score and margin samples contain observed rows only."""

    correct: int
    observed: int
    loss: int
    ties: int
    predictions: tuple[int, ...]
    confusion: tuple[tuple[int, ...], ...]
    target_scores: tuple[int, ...]
    competitor_scores: tuple[int, ...]
    margins: tuple[int, ...]


def evaluate_predictions(
    scores: Sequence[Sequence[int]],
    labels: Sequence[int],
    *,
    votes_per_class: int,
    objective: str = "multiclass",
    margin: int | None = None,
    observation_mask: int | None = None,
) -> ClassificationMetrics:
    """Evaluate integer loss, decoded accuracy, ties, and score margins."""
    _require_int(votes_per_class, "votes_per_class")
    if votes_per_class < 1:
        raise ValueError("votes_per_class must be positive")
    size = len(labels)
    full = batch_mask(size)
    observed = _observed_bits(observation_mask, full)
    classes = len(scores)
    required = _required_margin(objective, margin, votes_per_class)
    _check_labels_and_scores(scores, labels, classes, size)
    predictions = predict_classes(scores)

    correct = ties = loss = 0
    confusion = [[0] * classes for _ in scores]
    targets = []
    competitors = []
    margins = []
    for row in _positions(observed):
        prediction, label = predictions[row], labels[row]
        best = scores[prediction][row]
        equal = sum(column[row] == best for column in scores)
        ties += equal > 1
        confusion[label][prediction] += 1
        correct += label == prediction
        target = scores[label][row]
        rival, _, _ = _rivals(scores, row, label)
        targets.append(target)
        competitors.append(rival)
        margins.append(target - rival)
        if objective == "multiclass":
            loss += max(0, required + rival - target)
        else:
            for index, column in enumerate(scores):
                votes = column[row]
                agreements = votes if index == label else votes_per_class - votes
                loss += max(0, required - agreements)
    return ClassificationMetrics(
        correct, observed.bit_count(), loss, ties, predictions,
        tuple(tuple(row) for row in confusion),
        tuple(targets), tuple(competitors), tuple(margins)
    )
