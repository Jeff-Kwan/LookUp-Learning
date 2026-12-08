"""Stable raw-count cross-entropy and finite-intervention evidence."""

import numpy as np

from .kernels import exact_matmul

_UP = np.expm1(np.float32(1))
_DOWN = np.expm1(np.float32(-1))


def _score_arrays(scores, labels):
    scores = np.asarray(scores)
    labels = np.frombuffer(labels, dtype=np.uint8) if isinstance(labels, bytes) else np.asarray(labels)
    if (scores.ndim != 2 or scores.shape[1] < 2 or scores.dtype.kind not in "iu"
            or labels.shape != (len(scores),) or labels.dtype.kind not in "iu"):
        raise ValueError("cross-entropy requires integer class counts and one integer label per example")
    if np.any(scores < 0) or int(scores.max(initial=0)) > np.iinfo(np.int64).max:
        raise ValueError("class counts must be nonnegative int64 values")
    if np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("class label is outside the class range")
    return scores.astype(np.int64, copy=False), labels.astype(np.intp, copy=False)


def _shifted_exponents(scores):
    best = scores.max(axis=1)
    gaps = scores - best[:, None]
    with np.errstate(under="ignore"):
        return best, np.exp(gaps.astype(np.float32))


def cross_entropy(scores, labels):
    """Return unscaled FP32 losses while preserving small confident-label tails."""
    scores, labels = _score_arrays(scores, labels)
    best, exponents = _shifted_exponents(scores)
    rows = np.arange(len(labels))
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


def contribution_credit(scores, labels):
    """Shared raw CE cases for a current zero or one contribution in each class."""
    scores, labels = _score_arrays(scores, labels)
    _, exponents = _shifted_exponents(scores)
    totals = exponents.sum(axis=1, keepdims=True)
    with np.errstate(under="ignore"):
        probabilities = exponents / totals
    rows = np.arange(len(labels))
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


def dense_backward(layer, outgoing) -> tuple[np.ndarray, np.ndarray]:
    """Propagate fitted evidence and count all locally sensitive dense edges."""
    if outgoing.shape != layer.d0.shape:
        raise ValueError("outgoing credit must match the dense receiver bank")
    identity = ((layer.u0 == 0) & (layer.u1 != 0)).astype(np.int8)
    negation = ((layer.u0 != 0) & (layer.u1 == 0)).astype(np.int8)
    d0, d1 = layer.d0, layer.d1
    a0, a1 = outgoing * d0, outgoing * d1
    num0 = a0 @ identity - a1 @ negation
    num1 = a1 @ identity - a0 @ negation
    k0, k1 = np.abs(d0), np.abs(d1)
    count0 = exact_matmul(k0, identity) + exact_matmul(k1, negation)
    count1 = exact_matmul(k1, identity) + exact_matmul(k0, negation)
    return np.where(layer.inputs, num1, num0), np.where(layer.inputs, count1, count0)
