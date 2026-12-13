"""Shared support for constructive LCL experiments."""

import numpy as np

def numerical_floor(task, width):
    """Relaxed attainable score lattice with independent scores for each input code."""
    _, codes = np.unique(task.inputs, axis=0, return_inverse=True)
    counts = np.bincount(codes)
    values = task.targets[:, 1]
    means = np.bincount(codes, weights=values) / counts
    votes = np.arange(width + 1)
    positive = votes[:, None] + 1
    lattice = np.unique(positive / (positive + votes[None, :] + 1))
    losses = -means[:, None] * np.log(lattice) - (1 - means[:, None]) * np.log1p(-lattice)
    best = lattice[losses.argmin(axis=1)]
    def entropy(p):
        h = np.zeros_like(p)
        interior = (p > 0) & (p < 1)
        q = p[interior]
        h[interior] = -q * np.log(q) - (1 - q) * np.log1p(-q)
        return h
    chosen = best[codes]
    error = chosen - values
    unconstrained = means[codes]
    lower_encoding = float(entropy(unconstrained).mean())
    lower_lattice = float(losses.min(axis=1) @ counts / len(values))
    target_entropy = float(entropy(values).mean())
    return {
        "width": width, "encoded_levels": len(counts), "examples_per_level": counts.tolist(),
        "distinct_per_code_attainable_probabilities": len(lattice),
        "probability_range": [float(lattice[0]), float(lattice[-1])],
        "target_entropy": target_entropy, "encoding_only_minimum_ce": lower_encoding,
        "encoding_only_excess_ce": lower_encoding - target_entropy,
        "encoding_and_lattice_minimum_ce": lower_lattice,
        "score_lattice_ce_penalty": lower_lattice - lower_encoding,
        "encoding_and_lattice_excess_ce": lower_lattice - target_entropy,
        "ce_minimizer_mae": float(np.abs(error).mean()),
        "ce_minimizer_rmse": float(np.sqrt(np.square(error).mean())),
        "ce_minimizer_max_absolute_error": float(np.abs(error).max()),
        "encoding_only_minimum_rmse": float(np.sqrt(np.mean(np.square(unconstrained - values)))),
        "per_code_ce_optimal_probability": best.tolist(),
    }
