"""Count cross-entropy, finite intervention gains, and evaluation metrics."""

import numpy as np


def log_count_ratios(numerator, denominator):
    delta = numerator - denominator
    # Evaluate the larger-to-smaller ratio so log1p's argument stays away
    # from -1 and swapping executables negates the result exactly.
    return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(numerator, denominator))


def objective_gains(before, after, labels):
    """Per-example loss gain for scores with an optional intervention axis."""
    previous, revised = before + 1, after + 1
    numerator = previous.sum(axis=-1, keepdims=True) * revised
    denominator = revised.sum(axis=-1, keepdims=True) * previous
    if labels.ndim == 1:
        target = labels if before.ndim == 2 else labels[:, None]
        target = np.broadcast_to(target[..., None], (*before.shape[:-1], 1))
        numerator = np.take_along_axis(numerator, target, axis=-1)[..., 0]
        denominator = np.take_along_axis(denominator, target, axis=-1)[..., 0]
        return log_count_ratios(numerator, denominator)
    weights = labels if before.ndim == 2 else labels[:, None, :]
    return (log_count_ratios(numerator, denominator) * weights).sum(axis=-1)


def transition_gains(scores, vote_delta, labels):
    """Per-example loss gain of independently replacing each reference."""
    if np.ndim(labels) == 2:
        before = np.broadcast_to(scores[:, None, :], vote_delta.shape)
        return objective_gains(before, before + vote_delta, labels)
    labels = np.asarray(labels, dtype=np.intp)
    a = scores[np.arange(len(scores)), labels].astype(np.int64)[:, None] + 1
    total = scores.sum(axis=1, dtype=np.int64)[:, None] + scores.shape[1]
    new_total = total + vote_delta.sum(axis=2)
    new_true = a + vote_delta[np.arange(len(scores)), :, labels]
    return log_count_ratios(total * new_true, new_total * a)


def candidate_feature_gains(scores, features, coefficients, labels):
    """Count-loss gain of forcing each candidate receiver to one instead of zero."""
    if labels.ndim == 1 and scores.dtype == np.int64:
        # Integer count shifts commute with summing the class axis.
        rows = np.arange(len(labels))
        total = scores.sum(axis=-1) + scores.shape[-1]
        true = scores[rows, :, labels] + 1
        total_shift = coefficients.sum(axis=-1)
        true_shift = coefficients[:, labels].T
        total_zero = total - features * total_shift
        true_zero = true - features * true_shift
        return log_count_ratios(total_zero * (true_zero + true_shift), (total_zero + total_shift) * true_zero)
    off = scores - features[:, :, None] * coefficients
    return objective_gains(off, off + coefficients, labels)


def single_vote_gains(scores, labels, *, dtype=None):
    """Actual loss gains of adding and removing one vote in each class."""
    if labels.ndim == 2:
        a = scores + 1
        n = a.sum(axis=-1, keepdims=True)
        target = labels[:, None, :]
        rivals = n - a
        plus = target * np.log1p(rivals / (a * (n + 1))) - (1 - target) * np.log1p(1 / n)
        minus = (-target * np.log1p(rivals / (np.maximum(a - 1, 1) * n))
                 - (1 - target) * np.log1p(-1 / n))
        return np.asarray(plus, dtype=dtype), np.asarray(minus, dtype=dtype)
    rows = np.arange(len(scores))
    a = scores[rows, :, labels] + 1
    n = scores.sum(axis=-1) + scores.shape[-1]
    rivals = n - a
    plus_rival, minus_rival = -np.log1p(1 / n), -np.log1p(-1 / n)
    plus = np.broadcast_to(np.asarray(plus_rival, dtype=dtype)[:, :, None], scores.shape).copy()
    minus = np.broadcast_to(np.asarray(minus_rival, dtype=dtype)[:, :, None], scores.shape).copy()
    plus[rows, :, labels] = np.log1p(rivals / (a * (n + 1)))
    minus[rows, :, labels] = -np.log1p(rivals / (np.maximum(a - 1, 1) * n))
    return plus, minus


def count_feature_wish(scores, features, coefficients, targets):
    """Return the FP32 gain of forcing one feature to one instead of zero."""
    classes = scores.shape[1]
    # Forcing a prospective feature can add votes to an existing score context.
    if 2 * classes * (int(scores.max(initial=0)) + 2) ** 2 > np.iinfo(np.int64).max:
        raise OverflowError("feature intervention products must fit int64")
    total_shift = coefficients.sum(axis=0, dtype=np.int64)
    n0 = scores.sum(axis=1, dtype=np.int64)[:, None] + classes - features * total_shift
    if targets.ndim == 1:
        true_shift = coefficients[targets]
        a0 = scores[np.arange(len(targets)), targets][:, None] + 1 - features * true_shift
        numerator = n0 * true_shift - a0 * total_shift
        denominator = a0 * (n0 + total_shift)
        return np.log1p(np.divide(numerator, denominator, dtype=np.float32))
    shifts = coefficients[None, :, :]
    a0 = scores[:, :, None] + 1 - features[:, None, :] * shifts
    numerator = n0[:, None, :] * shifts - a0 * total_shift
    denominator = a0 * (n0 + total_shift)[:, None, :]
    gains = np.log1p(np.divide(numerator, denominator, dtype=np.float32))
    return (targets[:, :, None] * gains).sum(axis=1, dtype=np.float32)


def metrics(scores, targets):
    true = scores[np.arange(len(targets)), targets]
    differences = scores - true[:, None]
    differences[np.arange(len(targets)), targets] = np.iinfo(differences.dtype).min
    margin = -differences.max(axis=1)
    ce = np.log1p((scores.sum(axis=1) + scores.shape[1] - (true + 1)) / (true + 1))
    predicted = scores.argmax(axis=1)
    return {"accuracy": float(np.mean(predicted == targets)), "ce": float(np.mean(ce)),
            "margin": float(np.mean(margin)), "mean_score_mass": float(np.mean(scores.sum(axis=1))),
            "ties": int((margin == 0).sum()), "max_logit_span": int(np.ptp(scores, axis=1).max(initial=0)),
            "p_true_at_least_0999": float(np.mean(ce <= -np.log(.999)))}
