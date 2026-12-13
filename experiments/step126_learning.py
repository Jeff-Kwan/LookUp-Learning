"""Shared support for constructive LCL experiments."""

import numpy as np
from lcl.learner import ArrayTrainer

def trainer_for(model, threshold=2, *, state=None, adaptation=None, seed=42):
    """Build the unchanged deterministic magnitude learner with count CE."""
    return ArrayTrainer(model, state=state, optimizer_state=adaptation, seed=seed, backward="additive",
                        policy="statistical", threshold=threshold, eta=1, objective="count")

def class_probabilities(scores):
    shifted = np.asarray(scores, dtype=np.float64) + 1
    return shifted / shifted.sum(axis=1, keepdims=True)

def _loss_rows(probabilities, targets):
    if targets.ndim == 1:
        return -np.log(probabilities[np.arange(len(targets)), targets])
    return -(targets * np.log(probabilities)).sum(axis=1)

def losses(scores, targets):
    """Per-example count CE in FP64 for read-only diagnostics."""
    return _loss_rows(class_probabilities(scores), targets)

def evaluate(scores, targets):
    """Evaluate a complete synthetic partition without entering the learner."""
    probabilities = class_probabilities(scores)
    losses_by_example = _loss_rows(probabilities, targets)
    row = {"examples": len(targets), "count_ce": float(losses_by_example.mean()),
           "mean_score_mass": float(scores.sum(axis=1).mean())}
    if targets.ndim == 1:
        predictions = scores.argmax(axis=1)
        target_scores = scores[np.arange(len(scores)), targets]
        other_scores = scores[np.arange(len(scores)), 1 - targets]
        row.update(accuracy=float(np.mean(predictions == targets)),
                   margin=float(np.mean(target_scores - other_scores)),
                   tie_fraction=float(np.mean(scores[:, 0] == scores[:, 1])))
    else:
        error = np.abs(probabilities[:, 1] - targets[:, 1])
        logs = np.log(targets, where=targets > 0, out=np.zeros_like(targets))
        entropy = float(-(targets * logs).sum(axis=1).mean())
        row.update(mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                   max_absolute_error=float(error.max()), target_entropy=entropy,
                   excess_ce=row["count_ce"] - entropy)
    return row
