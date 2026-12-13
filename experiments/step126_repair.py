"""Shared support for constructive LCL experiments."""

import numpy as np
from .step126_geometry import probability

def _score_outcome(scores, labels):
    probabilities = probability(scores)
    true = np.take_along_axis(probabilities, np.broadcast_to(labels, scores.shape[:-1])[..., None], axis=-1)
    return probabilities, -np.log(true[..., 0]), scores.argmax(axis=-1)

def _measurement(after, base, labels, region):
    p, loss, pred = after
    baseline_p, baseline_loss, baseline_pred = base
    improvement = baseline_loss - loss
    restored = pred == labels
    preserved = ~region
    preserved_prior_correct = preserved & (baseline_pred == labels)
    displacement = np.abs(p - baseline_p).sum(axis=-1) / 2
    return {
        "count_ce": float(loss.mean()),
        "accuracy": float(restored.mean()),
        "gain": float(improvement.mean()),
        "improvement": float(np.maximum(improvement, 0).mean()),
        "harm": float(np.maximum(-improvement, 0).mean()),
        "repair_gain": float(improvement[region].mean()),
        "repair_accuracy": float(restored[region].mean()),
        "repair_errors": int((~restored[region]).sum()),
        "preservation_tv": float(displacement[preserved].mean()),
        "preservation_loss_regression": float(np.maximum(-improvement[preserved], 0).mean()),
        "preservation_max_regression": float(np.maximum(-improvement[preserved], 0).max()),
        "preservation_predictions_changed": int((pred[preserved] != baseline_pred[preserved]).sum()),
        "preservation_new_errors": int((preserved_prior_correct & ~restored).sum()),
    }
