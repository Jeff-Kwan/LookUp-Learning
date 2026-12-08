"""Matched score, turnover, and intervention measurements for the array learner."""

from dataclasses import replace
from time import perf_counter, process_time

import numpy as np

from lrp.credit106 import direct_ce
from lrp.kernels106 import mixer_evidence, trace_bank


def loss_vector(scores, labels):
    rows = np.arange(len(labels))
    best = scores.max(axis=1)
    actual = scores[rows, labels]
    return (best - actual) / 32 + np.log(np.exp((scores - best[:, None]) / 32).sum(axis=1))


def scores_report(scores, labels):
    size, classes = scores.shape
    rows = np.arange(size)
    target = scores[rows, labels]
    rival_scores = scores.copy()
    rival_scores[rows, labels] = -1
    strongest = rival_scores.max(axis=1)
    margins = target - strongest
    predicted = scores.argmax(axis=1)
    ce = loss_vector(scores, labels).mean().item()
    table = np.bincount(labels * classes + predicted, minlength=classes * classes).reshape(classes, classes)
    totals = table.sum(axis=0)
    support = table.sum(axis=1)
    correct = np.trace(table).item()
    hinge = np.maximum(0, 32 - margins).mean().item()
    rival_losses = np.maximum(0, 32 + scores - target[:, None])
    rival_losses[rows, labels] = 0

    def hist(values):
        items, counts = np.unique(values, return_counts=True)
        return dict(zip(items.tolist(), counts.tolist(), strict=True))

    class_matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(class_matrix, labels, scores)
    return {
        "examples": size, "correct": correct, "accuracy": correct / size,
        "mean_optimized_loss": ce * 32, "mean_cross_entropy": ce, "mean_scaled_cross_entropy": ce * 32,
        "mean_max_hinge": hinge, "mean_all_rival_hinge": rival_losses.sum().item() / (size * (classes - 1)),
        "mean_score_variance": scores.var(axis=1).mean().item(),
        "mean_correct_minus_competitor": margins.mean().item(),
        "tie_rate": np.mean((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1).item(),
        "predicted_class_counts": totals.tolist(),
        "classes_never_predicted": np.flatnonzero(totals == 0).tolist(),
        "precision_by_class": [int(table[i, i]) / n if n else None for i, n in enumerate(totals.tolist())],
        "recall_by_class": [int(table[i, i]) / n if n else None for i, n in enumerate(support.tolist())],
        "class_conditional_score_means": [(class_matrix[i] / n).tolist() if n else None
                                          for i, n in enumerate(support.tolist())],
        "confusion": table.tolist(),
        "correct_class_score_histogram": hist(target), "competitor_score_histogram": hist(strongest),
        "correct_minus_competitor_histogram": hist(margins), "mean_class_scores": scores.mean(axis=0).tolist(),
    }


def evaluate(trainer, batches):
    started, wall = process_time(), perf_counter()
    raw = [(trainer.forward(inputs).head.scores, labels) for inputs, labels in batches]
    result = scores_report(np.concatenate([scores for scores, _ in raw]), np.concatenate([labels for _, labels in raw]))
    result.update(cpu_seconds=process_time() - started, wall_seconds=perf_counter() - wall)
    return result


def _mask(values):
    return np.packbits(values, bitorder="little").tobytes().hex()


def _decode(encoded, shape):
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded), dtype=np.uint8),
                         count=int(np.prod(shape)), bitorder="little").astype(bool).reshape(shape)


class Turnover:
    def __init__(self, trainer, history=None):
        pressure = (
            [bank.mixer_pressure for bank in trainer.banks],
            [bank.activation_pressure for bank in trainer.banks],
            [trainer.head_pressure],
        )
        self.shapes = [[a.shape if a is not None else None for a in family] for family in pressure]
        self.seen, self.previous, self.repeated, self.ever_deferred = (
            [[None if shape is None else _decode(history[key][i][j], shape)
              if history and key in history else np.zeros(shape, dtype=bool)
              for j, shape in enumerate(family)] for i, family in enumerate(self.shapes)]
            for key in ("seen", "previous", "repeated", "ever_deferred")
        )
        self.deferred = [[None if shape is None else np.zeros(shape, dtype=bool) for shape in family]
                         for family in self.shapes]

    def record(self, update):
        metrics = {
            "head": update.head_result.metrics.copy(),
            "mixer": {}, "activation": {},
        }
        for family in ("mixer", "activation"):
            keys = update.dense_results[0].metrics[family]
            metrics[family] = {
                key: (max if key == "pressure_max" else sum)(r.metrics[family][key] for r in update.dense_results)
                for key in keys
            }
        optimizer = {key: (max if key in ("sequential_edits_max", "prefix_peak_working_bytes") else sum)(
                         fit.metrics[key] for fit in update.dense_results)
                     for key in update.dense_results[0].metrics if key not in ("mixer", "activation")}
        families = (
            ("mixer", [(r.mixer_edits, r.mixer_eligible) for r in update.dense_results]),
            ("activation", [(r.activation_edits, r.activation_eligible) for r in update.dense_results]),
            ("head", [(update.head_result.accepted, update.head_result.eligible)]),
        )
        for i, (name, pairs) in enumerate(families):
            repeat = consecutive = 0
            for j, (edits, eligible) in enumerate(pairs):
                if edits is None:
                    continue
                old = self.seen[i][j]
                repeated = edits & old
                repeat += np.count_nonzero(repeated)
                consecutive += np.count_nonzero(edits & self.previous[i][j])
                self.repeated[i][j] |= repeated
                self.seen[i][j] |= edits
                self.previous[i][j] = edits
                deferred = eligible & ~edits
                self.deferred[i][j] |= deferred
                self.ever_deferred[i][j] |= deferred
            metrics[name].update(reversals=int(repeat), consecutive_reversals=int(consecutive),
                                 distinct_deferred=int(sum(np.count_nonzero(d) for d in self.deferred[i] if d is not None)),
                                 cumulative_distinct_deferred=int(sum(
                                     np.count_nonzero(d) for d in self.ever_deferred[i] if d is not None)))
        return {**metrics, **optimizer}

    def history(self):
        return {key: [[_mask(rows) if rows is not None else None for rows in family] for family in getattr(self, key)]
                for key in ("seen", "previous", "repeated", "ever_deferred")}


def snapshot(trainer, batch, initial_banks):
    trace = trainer.forward(batch[0])
    banks = []
    for state, original, frozen in zip(trainer.banks, initial_banks, trace.banks, strict=True):
        outputs = frozen.outputs
        frequencies = outputs.mean(axis=0)
        varied = (frequencies > 0) & (frequencies < 1)
        p = frequencies[varied]
        entropy = (-p * np.log2(p) - (1 - p) * np.log2(1 - p)).sum() / outputs.shape[1]
        old = original.mixer[:, :, 0] != original.mixer[:, :, 1]
        now = state.mixer[:, :, 0] != state.mixer[:, :, 1]
        banks.append({
            "distinct_examples": len(np.unique(outputs, axis=0)),
            "constant_features": int((~varied).sum()), "mean_entropy_bits": float(entropy),
            "active_dependencies": int(now.sum()), "new_dependencies": int((now & ~old).sum()),
            "removed_dependencies": int((old & ~now).sum()),
            "visited_addresses_mean": float(np.mean([len(np.unique(column)) for column in frozen.counts.T])),
            "mean_sensitive_row_fraction": np.mean((frozen.d0 != 0) | (frozen.d1 != 0)).item(),
        })
    return {"examples": len(batch[1]), "banks": banks}


def observe(trainer, before, update, batch):
    inputs, labels = batch
    old_banks, old_head = before
    new_banks = trainer.banks
    frozen = update.forward
    final = trainer.forward(inputs)
    old_scores = frozen.head.scores
    base = loss_vector(old_scores, labels).sum().item()

    def delta(banks, head):
        view = trainer.forward(inputs, banks=banks, head_bits=head)
        return loss_vector(view.head.scores, labels).sum().item() - base

    body = delta(new_banks, old_head)
    head = delta(old_banks, trainer.head_bits)
    mixer = delta([replace(old, mixer=new.mixer) for old, new in zip(old_banks, new_banks, strict=True)], old_head)
    activation = delta([replace(old, activation=new.activation) for old, new in zip(old_banks, new_banks, strict=True)], old_head)
    globally_recomputed, _, _ = trainer.backward_credit(
        final, direct_ce(final.head.scores, labels, final.head.votes, fixed=trainer.fixed, dtype=trainer.dtype))
    audits = []
    for old, new, f0, f1, result, fitting, new_fitting in zip(
        old_banks, new_banks, frozen.banks, final.banks, update.dense_results, update.fitting[:-1], globally_recomputed, strict=True,
    ):
        if result.audit is None:
            continue
        audit = result.audit
        local = trace_bank(f0.inputs, new.mixer, new.activation)
        g = mixer_evidence(f1.inputs, f1.u0, f1.u1, f1.d0, f1.d1, new_fitting)
        global_opposition = np.where(new.mixer, -g, g)
        kept = ~audit.accepted
        changed = audit.receiver_changed[:, None, None] & kept
        supported = changed & (audit.pre_opposition > 0)
        obsolete = supported & (audit.residual_opposition <= 0)
        old_p = audit.reference_retained_pressure
        high = old_p >= 0.75 * trainer.threshold
        solo = audit.pre_opposition[audit.accepted].sum().item() / trainer.scale
        mixer_local = trace_bank(f0.inputs, new.mixer, old.activation)
        joint = (fitting * (mixer_local.outputs - f0.outputs)).sum().item() / trainer.scale
        audits.append({
            "isolated_mixer_gain_sum": solo, "joint_mixer_gain": joint, "redundancy": solo - joint,
            "changed_count_rows_fraction": np.mean(local.counts != f0.counts).item(),
            "mean_absolute_count_shift": np.mean(np.abs(local.counts - f0.counts)).item(),
            "relative_boundary_crossings": np.mean(local.outputs != f0.outputs).item(),
            "retained_pressure": old_p[kept].sum().item() / trainer.scale,
            "retained_changed_receiver_pressure": old_p[changed].sum().item() / trainer.scale,
            "supported_old_pressure": old_p[supported].sum().item() / trainer.scale,
            "obsolete_pressure": old_p[obsolete].sum().item() / trainer.scale,
            "obsolete_high_pressure_entries": int((obsolete & high).sum()),
            "zero_current_high_pressure_entries": int((changed & high & (audit.pre_opposition == 0)).sum()),
            "zero_residual": int((obsolete & (audit.residual_opposition == 0)).sum()),
            "reversed_residual": int((obsolete & (audit.residual_opposition < 0)).sum()),
            "obsolete_global_positive": int((obsolete & (global_opposition > 0)).sum()),
            "still_locally_positive": int((supported & (audit.residual_opposition > 0)).sum()),
            "deferred": int((audit.eligible & kept).sum()),
        })
    after = loss_vector(final.head.scores, labels).sum().item()
    return {
        "before_loss": base, "after_loss": after, "delta": after - base,
        "body_delta": body, "head_delta": head, "mixer_delta": mixer, "activation_delta": activation,
        "mixer_activation_interaction": body - mixer - activation,
        "body_head_interaction": after - base - body - head,
        "changed_signal_fractions": {"output": np.mean(frozen.head.votes != final.head.votes).item()},
        "changed_predictions": int(np.count_nonzero(old_scores.argmax(axis=1) != final.head.scores.argmax(axis=1))),
        "mixer_audit": audits,
    }
