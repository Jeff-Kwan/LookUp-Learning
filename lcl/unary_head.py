"""Exact count-loss credit for the constructive classifier."""


import numpy as np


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
