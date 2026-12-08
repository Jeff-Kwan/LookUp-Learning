"""Read-only CE and executable-change measurements for the active learner."""

from dataclasses import replace
from time import perf_counter, process_time

import numpy as np


def loss_vector(scores, labels):
    rows = np.arange(len(labels))
    best = scores.max(axis=1)
    return (best - scores[rows, labels]) / 32 + np.log(np.exp((scores - best[:, None]) / 32).sum(axis=1))


def evaluate(trainer, batches, *, banks=None):
    started, wall = process_time(), perf_counter()
    scores, labels = zip(*((trainer.forward(inputs, banks=banks).head.scores, labels)
                           for inputs, labels in batches), strict=True)
    scores, labels = np.concatenate(scores), np.concatenate(labels).astype(np.intp, copy=False)
    rows, classes = np.arange(len(labels)), scores.shape[1]
    actual = scores[rows, labels]
    opponents = scores.copy()
    opponents[rows, labels] = -1
    margins = actual - opponents.max(axis=1)
    predictions = scores.argmax(axis=1)
    confusion = np.bincount(labels * classes + predictions, minlength=classes**2).reshape(classes, classes)
    support = confusion.sum(axis=1).tolist()
    correct = np.trace(confusion).item()
    cross_entropy = loss_vector(scores, labels).mean().item()
    positions, count = np.unique(margins, return_counts=True)
    return {
        "examples": len(labels), "correct": correct, "accuracy": correct / len(labels),
        "mean_cross_entropy": cross_entropy, "mean_optimized_loss": cross_entropy * 32,
        "mean_correct_minus_competitor": margins.mean().item(),
        "tie_rate": np.mean((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1).item(),
        "predicted_class_counts": confusion.sum(axis=0).tolist(),
        "recall_by_class": [int(confusion[i, i]) / n if n else None for i, n in enumerate(support)],
        "confusion": confusion.tolist(),
        "correct_minus_competitor_histogram": dict(zip(positions.tolist(), count.tolist(), strict=True)),
        "cpu_seconds": process_time() - started, "wall_seconds": perf_counter() - wall,
    }


class Turnover:
    """Track actual executable transitions and repeated bit edits within each epoch."""

    def __init__(self, trainer):
        shapes = [x.mixer.shape for x in trainer.banks]
        self.previous = [np.zeros(shape, dtype=np.bool_) for shape in (*shapes, trainer.head_bits.shape)]

    def record(self, update):
        proposals = update.dense_results
        head = update.head_result
        masks = [fit.mixer_edits for fit in proposals] + [head.accepted]
        reversals = 0
        for i, edits in enumerate(masks):
            if edits is not None:
                reversals += int(np.count_nonzero(edits & self.previous[i]))
                self.previous[i] = edits

        metrics = {"head": head.metrics}
        for family in ("mixer", "activation"):
            keys = {key for fit in proposals for key in fit.metrics.get(family, {})}
            metrics[family] = {
                key: (max if key in ("pressure_max", "peak_working_bytes") else sum)(
                    fit.metrics.get(family, {}).get(key, 0) for fit in proposals)
                for key in sorted(keys)
            }
        statistics = {key for fit in proposals for key in fit.metrics if key not in ("mixer", "activation")}
        metrics.update({
            key: (max if "peak" in key or key.endswith("_max") else sum)(
                fit.metrics.get(key, 0) for fit in proposals if isinstance(fit.metrics.get(key, 0), (int, float)))
            for key in sorted(statistics)
        })
        return metrics, reversals


def _decode_threshold(table):
    occupied = np.flatnonzero(table)
    return int(occupied[0]) if len(occupied) else len(table)


def snapshot(trainer, batch, initial_banks):
    forward = trainer.forward(batch[0])
    representations = getattr(forward, "effective_banks", tuple(bank.outputs for bank in forward.banks))
    rows = []
    for state, original, trace, outputs in zip(trainer.banks, initial_banks, forward.banks, representations, strict=True):
        p = outputs.mean(axis=0)
        active = (p > 0) & (p < 1)
        q = p[active]
        old = original.mixer[:, :, 0] != original.mixer[:, :, 1]
        new = state.mixer[:, :, 0] != state.mixer[:, :, 1]
        start = np.array([_decode_threshold(table) for table in original.activation])
        tau = np.array([_decode_threshold(table) for table in state.activation])
        distance = np.minimum(np.abs(trace.counts - tau), np.abs(trace.counts - tau + 1))
        rows.append({
            "distinct_examples": len(np.unique(outputs, axis=0)),
            "constant_features": int((~active).sum()),
            "mean_bit_entropy": float((-q * np.log2(q) - (1 - q) * np.log2(1 - q)).sum() / outputs.shape[1]),
            "activated_dependencies": int((new & ~old).sum()), "removed_dependencies": int((old & ~new).sum()),
            "mean_count_variance": trace.counts.var(axis=0).mean().item(),
            "mean_distance_to_switch": distance.mean().item(),
            "boundary_visit_fraction": (distance == 0).mean().item(),
            "mean_absolute_threshold_change": np.abs(tau - start).mean().item(),
            "changed_thresholds": int((tau != start).sum()),
        })
    return {"examples": len(batch[1]), "banks": rows}


def observe(trainer, before, update, batch):
    """Evaluate frozen local replacements and their exact classifier effects."""
    from lrp.kernels import trace_bank

    inputs, labels = batch
    old_banks, old_head = before
    new_banks = trainer.banks
    frozen = update.forward
    prior = loss_vector(frozen.head.scores, labels).sum().item()
    complete = trainer.forward(inputs)
    posterior = loss_vector(complete.head.scores, labels).sum().item()

    def effect(banks, head):
        view = trainer.forward(inputs, banks=banks, head_bits=head)
        return prior - loss_vector(view.head.scores, labels).sum().item()

    body = effect(new_banks, old_head)
    head = effect(old_banks, trainer.head_bits)
    mixer = effect([replace(a, mixer=b.mixer) for a, b in zip(old_banks, new_banks, strict=True)], old_head)
    operating_point = effect([replace(a, activation=b.activation) for a, b in
                              zip(old_banks, new_banks, strict=True)], old_head)
    local, candidates = [], []
    for bank_index, (a, b, f, q) in enumerate(zip(old_banks, new_banks, frozen.banks, update.fitting[:-1], strict=True)):
        new = trace_bank(f.inputs, b.mixer, b.activation)
        changed = new.outputs.astype(np.int8) - f.outputs.astype(np.int8)
        g = q * changed
        rows = np.count_nonzero(changed, axis=0)
        local.append({
            "available_disagreement": np.maximum(-q * (2 * f.outputs.astype(np.int8) - 1), 0).sum().item(),
            "absolute_evidence": np.abs(q).sum().item(), "mean_absolute_evidence": np.abs(q).mean().item(),
            "evidence_coverage": np.count_nonzero(q) / q.size,
            "local_gain": g.sum().item(), "benefit": np.maximum(g, 0).sum().item(),
            "harm": np.maximum(-g, 0).sum().item(), "functional_movement": np.abs(g).sum().item(),
            "local_output_changes": int(rows.sum()),
            "changed_mixer_bits": int((a.mixer != b.mixer).sum()),
            "mean_absolute_count_change": np.abs(new.counts.astype(np.int32) - f.counts).mean().item(),
        })
        candidates.extend((int(n), bank_index, i) for i, n in enumerate(rows) if n)
    singles = []
    for _, bank_index, i in sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))[:3]:
        a, b = old_banks[bank_index], new_banks[bank_index]
        mixed = a.mixer.copy()
        activation = a.activation.copy()
        mixed[i], activation[i] = b.mixer[i], b.activation[i]
        banks = list(old_banks)
        banks[bank_index] = replace(a, mixer=mixed, activation=activation)
        singles.append({"bank": bank_index, "receiver": i, "global_gain": effect(banks, old_head)})
    return {
        "before_loss": prior, "after_loss": posterior, "complete_global_gain": prior - posterior,
        "body_global_gain": body, "head_global_gain": head, "mixer_global_gain": mixer,
        "threshold_global_gain": operating_point, "mixer_threshold_interaction": body - mixer - operating_point,
        "body_head_interaction": prior - posterior - body - head,
        "changed_output_vote_fraction": np.mean(complete.head.votes != frozen.head.votes).item(),
        "changed_class_scores": np.count_nonzero(complete.head.scores != frozen.head.scores).item(),
        "sampled_receivers": singles, "banks": local,
    }
