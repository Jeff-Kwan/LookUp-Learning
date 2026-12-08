"""Cross-entropy and finite-intervention evidence from exact class counts."""

import numpy as np

from .kernels import exact_matmul

_UP = np.expm1(np.float32(1))
_DOWN = np.expm1(np.float32(-1))


def _score_matrix(scores):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] < 2 or scores.dtype.kind not in "iu":
        raise ValueError("cross-entropy requires two or more integer class counts per example")
    if np.any(scores < 0) or int(scores.max(initial=0)) > np.iinfo(np.int64).max:
        raise ValueError("class counts must be nonnegative int64 values")
    return scores.astype(np.int64, copy=False)


def _score_arrays(scores, labels):
    scores = _score_matrix(scores)
    labels = np.frombuffer(labels, dtype=np.uint8) if isinstance(labels, bytes) else np.asarray(labels)
    if labels.shape != (len(scores),) or labels.dtype.kind not in "iu":
        raise ValueError("cross-entropy requires one integer label per example")
    if np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("class label is outside the class range")
    return scores, labels.astype(np.intp, copy=False)


def _shifted_exponents(scores):
    best = scores.max(axis=1)
    gaps = scores - best[:, None]
    with np.errstate(under="ignore"):
        return best, np.exp(gaps.astype(np.float32))


def _smoothed_counts(scores):
    # Bound each smoothed count and the sum, including one added contribution
    # for the exact forced-one comparison. int64 never wraps inside this domain.
    maximum = (int(scores.max(initial=0)) + 1) * scores.shape[1]
    limit = np.iinfo(np.int64).max
    if maximum >= limit and any(sum(map(int, row)) + scores.shape[1] >= limit for row in scores):
        raise OverflowError("smoothed class count totals must fit int64")
    masses = scores + 1
    return masses, masses.sum(axis=1, dtype=np.int64)


def class_probabilities(scores, objective="raw"):
    """Return FP32 probabilities from softmax logits or smoothed counts."""
    scores = _score_matrix(scores)
    if objective == "count":
        masses, totals = _smoothed_counts(scores)
        return np.divide(masses, totals[:, None], dtype=np.float32)
    if objective == "raw":
        _, exponents = _shifted_exponents(scores)
        with np.errstate(under="ignore"):
            return exponents / exponents.sum(axis=1, keepdims=True)
    raise ValueError("unknown class-count objective")


def cross_entropy(scores, labels, objective="raw"):
    """Return a loss per row in either of the two probability mappings."""
    scores, labels = _score_arrays(scores, labels)
    rows = np.arange(len(labels))
    if objective == "count":
        masses, totals = _smoothed_counts(scores)
        correct = masses[rows, labels]
        return np.log1p(np.divide(totals - correct, correct, dtype=np.float32))
    if objective != "raw":
        raise ValueError("unknown class-count objective")
    best, exponents = _shifted_exponents(scores)
    correct_gap = best - scores[rows, labels]
    correct_mass = exponents[rows, labels]
    exponents[rows, labels] = 0
    rivals = exponents.sum(axis=1, dtype=np.float32)
    loss = np.empty(len(labels), dtype=np.float32)
    winning = correct_gap == 0
    with np.errstate(under="ignore"):
        loss[winning] = np.log1p(rivals[winning])
        loss[~winning] = correct_gap[~winning].astype(np.float32) + np.log(
            correct_mass[~winning] + rivals[~winning]
        )
    return loss


def contribution_credit(scores, labels, objective="raw"):
    """Shared CE cases for a current zero or one contribution in each class."""
    scores, labels = _score_arrays(scores, labels)
    rows = np.arange(len(labels))
    if objective == "count":
        masses, totals = _smoothed_counts(scores)
        correct = masses[rows, labels]
        rivals = totals - correct
        zero = np.broadcast_to(-np.log1p(np.reciprocal(totals.astype(np.float32)))[:, None], scores.shape).copy()
        one = np.where(scores > 0, -np.log1p(np.reciprocal((totals - 1).astype(np.float32)))[:, None], 0)
        zero[rows, labels] = np.log1p(np.divide(rivals, correct, dtype=np.float32) / (totals + 1).astype(np.float32))
        # A class with zero score has no current-one contributions.
        present = correct > 1
        one[rows[present], labels[present]] = np.log1p(
            np.divide(rivals[present], correct[present] - 1, dtype=np.float32) / totals[present].astype(np.float32)
        )
        return np.divide(masses, totals[:, None], dtype=np.float32), labels, zero, one
    if objective != "raw":
        raise ValueError("unknown class-count objective")
    _, exponents = _shifted_exponents(scores)
    totals = exponents.sum(axis=1, keepdims=True)
    with np.errstate(under="ignore"):
        probabilities = exponents / totals
    # Lower a correct class score in the rival-relative coordinate system.
    # Summing the rivals directly preserves evidence far below 1 ulp of p(y).
    exponents[rows, labels] = 0
    with np.errstate(under="ignore"):
        rival_mass = exponents.sum(axis=1) / totals[:, 0]
        zero = -np.log1p(probabilities * _UP)
        one = np.log1p(probabilities * _DOWN)
        zero[rows, labels] = -np.log1p(rival_mass * _DOWN)
        one[rows, labels] = np.log1p(rival_mass * _UP)
    np.clip(zero, -1, 1, out=zero)
    np.clip(one, -1, 1, out=one)
    return probabilities, labels, zero, one


def fit_credit(numerator, mass) -> np.ndarray:
    """Normalize one supported signal in FP32, leaving zero mass rows neutral."""
    if numerator.shape != mass.shape:
        raise ValueError("credit and mass must have the same shape")
    return np.divide(numerator, mass, out=np.zeros(numerator.shape, dtype=np.float32),
                     where=mass > 0, dtype=np.float32)


def dense_backward(layer, outgoing, *, sensitive_counts=True) -> tuple[np.ndarray, np.ndarray | None]:
    """Propagate additive local evidence and optionally count sensitive edges."""
    if outgoing.shape != layer.d0.shape:
        raise ValueError("outgoing credit must match the dense receiver bank")
    identity = ((layer.u0 == 0) & (layer.u1 != 0)).astype(np.int8)
    negation = ((layer.u0 != 0) & (layer.u1 == 0)).astype(np.int8)
    d0, d1 = layer.d0, layer.d1
    a0, a1 = outgoing * d0, outgoing * d1
    num0 = a0 @ identity - a1 @ negation
    num1 = a1 @ identity - a0 @ negation
    numerator = np.where(layer.inputs, num1, num0)
    if not sensitive_counts:
        return numerator, None
    k0, k1 = np.abs(d0), np.abs(d1)
    count0 = exact_matmul(k0, identity) + exact_matmul(k1, negation)
    count1 = exact_matmul(k1, identity) + exact_matmul(k0, negation)
    return numerator, np.where(layer.inputs, count1, count0)
