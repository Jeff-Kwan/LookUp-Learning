"""Exact finite classification interventions over fixed-scale integer votes."""

from collections import Counter
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass, field
from math import exp, expm1, log, log1p

from .bitvectors import _require_int, _validate_signal, batch_mask
from .credit import _positions
from .graded_credit import AGREEMENT_SCALE, PackedWeight
from .loss import _observed_bits
from .objectives import _check_labels_and_scores, classification_credit, classification_scores


BETA = 1 / 32
OBJECTIVES = ("multiclass", "cross_entropy", "all_rival")
_POSITIVE_STEP = expm1(BETA)
_NEGATIVE_STEP = expm1(-BETA)
_PLANE_COUNT = AGREEMENT_SCALE.bit_length()
_EXP_SCORE_GAPS = tuple(exp(-gap * BETA) for gap in range(129))


def _check_objective(objective: str, margin: int) -> None:
    if objective not in OBJECTIVES:
        raise ValueError(f"unsupported graded objective {objective!r}")
    _require_int(margin, "margin")
    if margin < 1:
        raise ValueError("margin must be positive")


def _check_scores(scores, labels, size):
    if len(scores) < 2:
        raise ValueError("at least two class score columns are required")
    _check_labels_and_scores(scores, labels, len(scores), size)


def _exponents(row: Sequence[int], maximum: int) -> tuple[float, ...]:
    """Shift by the largest score before exponentiation."""
    return tuple(
        _EXP_SCORE_GAPS[gap] if 0 <= gap < len(_EXP_SCORE_GAPS) else exp(-BETA * gap)
        for gap in (maximum - score for score in row)
    )


def _rounded_magnitude(value: float) -> int:
    scaled = abs(value) * AGREEMENT_SCALE
    whole = int(scaled)
    return whole + (scaled - whole >= 0.5)


def quantize_credit(value: float) -> int:
    """Round bounded credit to the Q16 evidence scale, with ties away from zero."""
    if not -1 <= value <= 1:
        raise ValueError("direct credit must be finite and within [-1, 1]")
    magnitude = _rounded_magnitude(value)
    return -magnitude if value < 0 else magnitude


def _add_planes(planes: list[int], magnitude: int, row: int) -> None:
    """Set the row in the occupied magnitude planes."""
    while magnitude:
        bit = magnitude & -magnitude
        planes[bit.bit_length() - 1] |= row
        magnitude ^= bit


def _trim_planes(planes: Sequence[int]) -> tuple[int, ...]:
    stop = len(planes)
    while stop and not planes[stop - 1]:
        stop -= 1
    return tuple(planes[:stop])


def pack_direct_weights(encoded: Sequence[int]) -> PackedWeight:
    """Pack a scalar reference row of Q16 integers into signed magnitude planes."""
    negative, positive = [0] * _PLANE_COUNT, [0] * _PLANE_COUNT
    for row, value in enumerate(encoded):
        _require_int(value, "encoded direct credit")
        if abs(value) > AGREEMENT_SCALE:
            raise ValueError("encoded direct credit must be within [-16, 16]")
        _add_planes(negative if value < 0 else positive, abs(value), 1 << row)
    return PackedWeight(_trim_planes(negative), _trim_planes(positive))


def _ce_cases(row: Sequence[int], label: int) -> tuple[tuple[float, float], ...]:
    """Return exact scaled finite credit for each class and current bit value.

    The current probabilities suffice to evaluate both interventions. The
    correct-class forms use the complement probability to retain small
    positive credits without subtracting two nearly equal losses.
    """
    exponents = _exponents(row, max(row))
    normalizer = sum(exponents)
    pairs = []
    for index, numerator in enumerate(exponents):
        if index == label:
            other = normalizer - numerator
            if other == 0:
                other = sum(value for i, value in enumerate(exponents) if i != index)
            p_other = other / normalizer
            pairs.append((
                -log1p(p_other * _NEGATIVE_STEP) / BETA,
                log1p(p_other * _POSITIVE_STEP) / BETA,
            ))
        else:
            p_class = numerator / normalizer
            pairs.append((
                -log1p(p_class * _POSITIVE_STEP) / BETA,
                log1p(p_class * _NEGATIVE_STEP) / BETA,
            ))
    return tuple(pairs)


def _all_rival_cases(row: Sequence[int], label: int, margin: int) -> tuple[tuple[float, float], ...]:
    divisor = len(row) - 1
    deficits = tuple(margin + score - row[label] for score in row)
    correct = (
        sum(value > 0 for index, value in enumerate(deficits) if index != label) / divisor,
        sum(value >= 0 for index, value in enumerate(deficits) if index != label) / divisor,
    )
    return tuple(
        correct if index == label else (-int(value >= 0) / divisor, -int(value > 0) / divisor)
        for index, value in enumerate(deficits)
    )


def _maximum_rival_cases(row: Sequence[int], label: int, margin: int) -> tuple[tuple[float, float], ...]:
    rivals = tuple(sorted((score, index) for index, score in enumerate(row) if index != label))
    rival_score, rival_class = rivals[-1]
    second = rivals[-2][0] if len(rivals) > 1 else rival_score - 1
    target_score = row[label]
    gap = margin + rival_score - target_score
    pairs = []
    for index, score in enumerate(row):
        if index == label:
            pairs.append((float(gap > 0), float(gap >= 0)))
        else:
            other = second if index == rival_class else rival_score
            bound = max(other, target_score - margin)
            pairs.append((-float(score >= bound), -float(score > bound)))
    return tuple(pairs)


def vote_credit_cases(
    scores: Sequence[int], label: int, *, objective: str, margin: int = 32,
) -> tuple[tuple[float, float], ...]:
    """Return the two shared single-vote interventions per class on one row."""
    _check_objective(objective, margin)
    if len(scores) < 2:
        raise ValueError("at least two classes are required")
    _require_int(label, "class label")
    if not 0 <= label < len(scores):
        raise ValueError("class label is outside the class range")
    if objective == "cross_entropy":
        return _ce_cases(scores, label)
    if objective == "all_rival":
        return _all_rival_cases(scores, label, margin)
    return _maximum_rival_cases(scores, label, margin)


def objective_losses(
    scores: Sequence[Sequence[int]], labels: Sequence[int], *, objective: str, margin: int = 32,
) -> tuple[float, ...]:
    """Return per-example optimized loss in training units (scaled for cross-entropy)."""
    _check_objective(objective, margin)
    _check_scores(scores, labels, len(labels))
    losses = []
    for row, label in zip(zip(*scores, strict=True), labels, strict=True):
        target = row[label]
        if objective == "cross_entropy":
            biggest = max(row)
            losses.append(biggest - target + log(sum(_exponents(row, biggest))) / BETA)
        elif objective == "multiclass":
            rival = max(score for index, score in enumerate(row) if index != label)
            losses.append(max(0, margin + rival - target))
        else:
            penalties = sum(
                max(0, margin + score - target) for index, score in enumerate(row) if index != label
            )
            losses.append(penalties / (len(row) - 1))
    return tuple(losses)


def common_scores(
    scores: Sequence[Sequence[int]], labels: Sequence[int], *, margin: int = 32,
) -> dict[str, float]:
    """Return batch totals of comparable losses and within-example class score variance."""
    _check_objective("multiclass", margin)
    _check_scores(scores, labels, len(labels))
    ce_total = maximum_hinge = all_hinge = variance = 0.0
    classes = len(scores)
    for row, label in zip(zip(*scores, strict=True), labels, strict=True):
        target, biggest = row[label], max(row)
        ce_total += (biggest - target) * BETA + log(sum(_exponents(row, biggest)))
        rival, penalty, total, square = min(row), 0, 0, 0
        for index, score in enumerate(row):
            total += score
            square += score * score
            if index != label:
                rival = max(rival, score)
                penalty += max(0, margin + score - target)
        maximum_hinge += max(0, margin + rival - target)
        all_hinge += penalty / (classes - 1)
        variance += (classes * square - total * total) / (classes * classes)
    return {
        "cross_entropy": ce_total,
        "scaled_cross_entropy": ce_total / BETA,
        "max_hinge": maximum_hinge,
        "all_rival_hinge": all_hinge,
        "score_variance": variance,
    }


def direct_supervision(
    model, trace: Sequence[int], labels: Sequence[int], size: int, *,
    objective: str, margin: int = 32, scores: Sequence[Sequence[int]] | None = None,
    observation_mask: int | None = None, diagnostics: MutableMapping | None = None,
) -> tuple[tuple[PackedWeight, ...], tuple[int, ...]]:
    """Return shared-case Q16 direct weights and their independent unit-mass masks.

    Exact zero hinge differences carry no mass. Cross-entropy supplies one
    mass unit per observed vote, even when quantization removes its credit.
    """
    _check_objective(objective, margin)
    full = batch_mask(size)
    observed = _observed_bits(observation_mask, full)
    if scores is None:
        scores = classification_scores(model, trace, size)
    _check_labels_and_scores(scores, labels, model.classes, size)
    if len(trace) != model.program.n_inputs + len(model.program.cells):
        raise ValueError("trace must contain every program signal")
    if diagnostics is not None:
        diagnostics.update(direct_credit_diagnostics(
            scores, labels, votes_per_class=model.votes_per_class, objective=objective,
            margin=margin, observation_mask=observed,
        ))
    if objective == "multiclass":
        targets, masses = classification_credit(
            model, trace, labels, size, objective=objective, margin=margin,
            scores=scores, observation_mask=observed,
        )
        empty_low_planes = (0,) * (_PLANE_COUNT - 1)
        weights = []
        for target, mass in zip(targets, masses, strict=True):
            positive, negative = target & mass, mass & ~target
            weights.append(PackedWeight(
                (*empty_low_planes, negative) if negative else (),
                (*empty_low_planes, positive) if positive else (),
            ))
        return tuple(weights), masses

    # [class][current vote][sign][magnitude plane]. These planes are packed
    # once. A vote simply selects between its class's two precomputed cases.
    planes = [[[[0] * _PLANE_COUNT for _ in range(2)] for _ in range(2)]
              for _ in range(model.classes)]
    masses_by_case = [[0, 0] for _ in range(model.classes)]
    cases = _ce_cases if objective == "cross_entropy" else _all_rival_cases
    for index in _positions(observed):
        row = tuple(column[index] for column in scores)
        label, mask = labels[index], 1 << index
        pairs = cases(row, label) if objective == "cross_entropy" else cases(row, label, margin)
        for class_index, pair in enumerate(pairs):
            sign_index = int(class_index == label)
            for current, value in enumerate(pair):
                _add_planes(planes[class_index][current][sign_index], _rounded_magnitude(value), mask)
                if value and objective == "all_rival":
                    masses_by_case[class_index][current] |= mask

    weights, masses = [], []
    for k, population in enumerate(model.populations):
        zero, one = planes[k]
        mass_zero, mass_one = masses_by_case[k]
        by_vote = {}
        for signal in population:
            _validate_signal(trace[signal], full, "output vote")
            active = trace[signal] & observed
            if active not in by_vote:
                inactive = observed ^ active
                negative, positive = (
                    _trim_planes([(left & inactive) | (right & active)
                                  for left, right in zip(a, b, strict=True)])
                    for a, b in zip(zero, one, strict=True)
                )
                mass = observed if objective == "cross_entropy" else (mass_zero & inactive) | (mass_one & active)
                by_vote[active] = (PackedWeight(negative, positive), mass)
            weight, mass = by_vote[active]
            weights.append(weight)
            masses.append(mass)
    return tuple(weights), tuple(masses)


@dataclass
class _CreditSummary:
    votes: int = 0
    informative: int = 0
    quantized_away: int = 0
    sum_credit: float = 0.0
    sum_absolute_credit: float = 0.0
    sum_quantization_error: float = 0.0
    encoded: Counter = field(default_factory=Counter)

    def add(self, count: int, credit: float, *, informative: bool) -> None:
        encoded = quantize_credit(credit)
        self.votes += count
        self.informative += count if informative else 0
        self.quantized_away += count if informative and not encoded else 0
        self.sum_credit += count * credit
        self.sum_absolute_credit += count * abs(credit)
        self.sum_quantization_error += count * abs(credit - encoded / AGREEMENT_SCALE)
        self.encoded[encoded] += count

    def report(self) -> dict:
        denominator = self.votes
        return {
            "votes": self.votes, "nonzero_direct_credit": self.informative,
            "nonzero_rounded_to_zero": self.quantized_away,
            "rounded_to_zero_given_nonzero": self.quantized_away / self.informative if self.informative else None,
            "total_signed_credit": self.sum_credit, "total_absolute_credit": self.sum_absolute_credit,
            "mean_signed_credit": self.sum_credit / denominator if denominator else None,
            "mean_absolute_credit": self.sum_absolute_credit / denominator if denominator else None,
            "mean_absolute_quantization_error": self.sum_quantization_error / denominator if denominator else None,
            "encoded_histogram": dict(sorted(self.encoded.items())),
        }


def direct_credit_diagnostics(
    scores: Sequence[Sequence[int]], labels: Sequence[int], *, votes_per_class: int,
    objective: str, margin: int = 32, observation_mask: int | None = None,
) -> dict:
    """Summarize actual vote cases by target role and target–rival margin."""
    _check_objective(objective, margin)
    _check_scores(scores, labels, len(labels))
    observed = _observed_bits(observation_mask, batch_mask(len(labels)))
    roles = ("correct_class", "rival_class")
    groups = {kind: _CreditSummary() for kind in roles}
    current_vote_groups = tuple({kind: _CreditSummary() for kind in roles} for _ in range(2))
    confidence = {}
    row_counts = Counter()
    for index in _positions(observed):
        row = tuple(column[index] for column in scores)
        label = labels[index]
        gap = row[label] - max(value for k, value in enumerate(row) if k != label)
        stratum = (
            "strongly_incorrect" if gap <= -margin else
            "weakly_incorrect" if gap < 0 else
            "tied" if gap == 0 else
            "weakly_correct" if gap < margin else "strongly_correct"
        )
        row_counts[stratum] += 1
        if stratum not in confidence:
            confidence[stratum] = {kind: _CreditSummary() for kind in roles}
        for k, (q_zero, q_one) in enumerate(vote_credit_cases(row, label, objective=objective, margin=margin)):
            role = roles[k != label]
            score = row[k]
            if not 0 <= score <= votes_per_class:
                raise ValueError("class scores must fit the vote populations")
            for value, (count, credit) in enumerate(((votes_per_class - score, q_zero), (score, q_one))):
                if count:
                    informative = bool(credit) or objective == "cross_entropy"
                    groups[role].add(count, credit, informative=informative)
                    current_vote_groups[value][role].add(count, credit, informative=informative)
                    confidence[stratum][role].add(count, credit, informative=informative)
    return {
        "examples": observed.bit_count(),
        "objective": objective,
        "beta": BETA if objective == "cross_entropy" else None,
        "unit_scale": AGREEMENT_SCALE,
        "by_role": {role: summary.report() for role, summary in groups.items()},
        "by_current_vote": {
            value: {role: summary.report() for role, summary in group.items()}
            for value, group in enumerate(current_vote_groups)
        },
        "by_confidence": {
            name: {"examples": row_counts[name], **{k: summary.report() for k, summary in group.items()}}
            for name, group in confidence.items()
        },
    }
