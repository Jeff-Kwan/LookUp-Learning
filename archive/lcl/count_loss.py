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
