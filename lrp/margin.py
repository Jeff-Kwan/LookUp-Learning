"""Integer objectives and direct consensus credit for flat vote populations."""

from collections.abc import Sequence
from dataclasses import dataclass

from .bitvectors import _require_int, _validate_signal, batch_mask
from .dag_credit import ObservationMask, _positions
from .loss import _observed_bits
from .overparameterization import ReplicaArchitecture, _counts, population_counts


def _check_replicas(replicas: int) -> None:
    _require_int(replicas, "replicas")
    if replicas < 1 or replicas % 2 == 0:
        raise ValueError("replicas must be positive and odd")


def _check_margin(margin: int | None, replicas: int) -> None:
    if margin is not None:
        _require_int(margin, "margin")
        if not 1 <= margin <= replicas:
            raise ValueError("margin must be between one and the population size")


def margin_thresholds(replicas: int) -> tuple[int, ...]:
    """Return distinct minimal-majority, robust-majority, and full thresholds."""
    _check_replicas(replicas)
    return tuple(dict.fromkeys((replicas // 2 + 1, (3 * replicas + 3) // 4, replicas)))


@dataclass(frozen=True)
class MarginScore:
    """Packed predictions and raw integer losses on the observed output pairs."""

    predictions: tuple[int, ...]
    hard_loss: int
    population_loss: int
    objective_loss: int
    counts: tuple[tuple[int, ...], ...] | None
    correct_vote_histogram: tuple[int, ...]

    def loss_for(self, margin: int | None) -> int:
        """Score another margin on the same observed examples and votes."""
        replicas = len(self.correct_vote_histogram) - 1
        _check_margin(margin, replicas)
        if margin is None:
            return self.hard_loss
        return sum((margin - correct) * frequency
                   for correct, frequency in enumerate(self.correct_vote_histogram[:margin]))


def _labels_and_masks(
    architecture: ReplicaArchitecture,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask,
    margin: int | None,
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    k = architecture.replicas
    _check_margin(margin, k)
    if k > 1 and architecture.aggregation == "tree":
        raise ValueError("flat objectives require a flat or population architecture")
    if k > 1 and any(len(set(group)) != k for group in architecture.populations):
        raise ValueError("each logical population must consist of distinct signals")
    program = architecture.template
    if len(trace) != program.n_inputs + len(program.cells):
        raise ValueError("trace must contain all external and cell signals")

    full_mask = batch_mask(batch_size)
    labels = tuple(targets)
    if len(labels) != len(architecture.populations):
        raise ValueError("targets must contain one packed signal per logical output")
    for label in labels:
        _validate_signal(label, full_mask, "target")
    if observation_mask is None or isinstance(observation_mask, int):
        masks = (_observed_bits(observation_mask, full_mask),) * len(labels)
    else:
        masks = tuple(observation_mask)
        if len(masks) != len(labels):
            raise ValueError("observation masks must contain one mask per logical output")
        for mask in masks:
            _validate_signal(mask, full_mask, "observation mask")
    return full_mask, labels, masks


def score_margin(
    architecture: ReplicaArchitecture,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    margin: int | None = None,
) -> MarginScore:
    """Score hard loss and vote deficits, decoding flat majority on every row.

    A margin of None selects hard Hamming. One counts can be reused in the
    direct credit pass. Single-member populations use packed Hamming instead
    of materializing scalar counts.
    """
    _, labels, observed = _labels_and_masks(
        architecture, trace, targets, batch_size, observation_mask, margin
    )
    k = architecture.replicas
    if k == 1:
        predictions = architecture.predict(trace, batch_size)
        hard = sum(((prediction ^ target) & mask).bit_count()
                   for prediction, target, mask in zip(predictions, labels, observed, strict=True))
        pairs = sum(mask.bit_count() for mask in observed)
        return MarginScore(predictions, hard, hard, hard, None, (hard, pairs - hard))

    counts = population_counts(architecture, trace, batch_size)
    predictions = architecture.predict(trace, batch_size, counts=counts)
    histogram = [0] * (k + 1)
    for group, target, mask in zip(counts, labels, observed, strict=True):
        for row in _positions(mask):
            votes = group[row]
            correct = votes if target & (1 << row) else k - votes
            histogram[correct] += 1

    hard = sum(histogram[:k // 2 + 1])
    population = sum((k - correct) * frequency for correct, frequency in enumerate(histogram))
    objective = hard if margin is None else sum(
        (margin - correct) * frequency for correct, frequency in enumerate(histogram[:margin])
    )
    return MarginScore(predictions, hard, population, objective, counts, tuple(histogram))


def margin_supervision(
    architecture: ReplicaArchitecture,
    trace: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    margin: int | None = None,
    counts: Sequence[Sequence[int]] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return per-member labels and informative masks for packed consensus.

    Supplied one counts must describe this same predictive trace. Repeated
    population member signals are rejected because a one-signal intervention
    changes their multiple votes together.
    """
    full_mask, labels, observed = _labels_and_masks(
        architecture, trace, targets, batch_size, observation_mask, margin
    )
    k = architecture.replicas
    if k == 1:
        return labels, observed

    repeated_labels = tuple(label for label in labels for _ in range(k))
    if margin == k:
        return repeated_labels, tuple(mask for mask in observed for _ in range(k))

    pivotal = k // 2
    masks = []
    one_counts = _counts(architecture, trace, batch_size, counts)
    for population, votes, label, mask in zip(
        architecture.populations, one_counts, labels, observed, strict=True
    ):
        low, boundary = 0, 0
        for row in _positions(mask):
            example = 1 << row
            correct = votes[row] if label & example else k - votes[row]
            if margin is None:
                if correct == pivotal:
                    low |= example
                elif correct == pivotal + 1:
                    boundary |= example
            else:
                if correct < margin:
                    low |= example
                elif correct == margin:
                    boundary |= example

        for index in population:
            member = trace[index]
            _validate_signal(member, full_mask, "population member")
            incorrect = member ^ label
            correct = full_mask ^ incorrect
            if margin is None:
                masks.append((low & incorrect) | (boundary & correct))
            else:
                masks.append(low | (boundary & correct))

    return repeated_labels, tuple(masks)
