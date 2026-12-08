"""Measurements of observed LUT repairs on fixed and separate examples."""

from dataclasses import replace

import numpy as np

from .step11_metrics import Turnover, loss_vector, observe as observe_dense


class ActivationObservations:
    """Aggregate visited addresses and signed evidence by receiver and address."""

    def __init__(self, shape):
        self.addresses = shape[1]
        self.offsets = (self.addresses * np.arange(shape[0], dtype=np.intp))[None, :]
        self.visiting_batches = np.zeros(shape, dtype=np.int32)
        self.visiting_examples = np.zeros(shape, dtype=np.int32)
        self.nonzero = np.zeros(shape, dtype=np.int32)
        self.positive = np.zeros(shape, dtype=np.int32)
        self.negative = np.zeros(shape, dtype=np.int32)
        self.commits = np.zeros(shape, dtype=np.int32)
        self.signed = np.zeros(shape, dtype=np.float64)
        self.squared = np.zeros(shape, dtype=np.float64)

    def record(self, counts, evidence, old_bits, edits):
        addressed = (counts + self.offsets).ravel()
        visits = np.bincount(addressed, minlength=evidence.size).reshape(evidence.shape)
        opposing = np.where(old_bits, -evidence, evidence)
        self.visiting_batches += visits > 0
        self.visiting_examples += visits
        self.nonzero += opposing != 0
        self.positive += opposing > 0
        self.negative += opposing < 0
        self.commits += edits
        self.signed += opposing
        self.squared += np.square(opposing, dtype=np.float64)

    def payload(self):
        visited = np.flatnonzero(self.visiting_batches)
        return {
            "shape": list(self.visiting_batches.shape),
            "flat_indices": visited.tolist(),
            **{
                name: getattr(self, name).ravel()[visited].tolist()
                for name in ("visiting_batches", "visiting_examples", "nonzero", "positive",
                             "negative", "commits", "signed", "squared")
            },
        }


class ProgrammableTurnover(Turnover):
    """Record mixer, receiving-LUT, and output reversals and observation histories."""

    def __init__(self, trainer):
        super().__init__(trainer)
        self.addresses = [
            ActivationObservations(bank.activation.shape) if bank.activation_pressure is not None else None
            for bank in trainer.banks
        ]
        self.previous_activation = [np.zeros_like(bank.activation, dtype=np.bool_) for bank in trainer.banks]

    def record(self, update):
        parent, other_reversals = super().record(update)
        activation_reversals = 0
        bank_rows = []
        for index, (fit, observations) in enumerate(zip(update.dense_results, self.addresses, strict=True)):
            metrics = {}
            if observations is not None:
                edits = fit.activation_edits
                old = fit.activation ^ edits
                activation_reversals += int(np.count_nonzero(edits & self.previous_activation[index]))
                self.previous_activation[index] = edits
                observations.record(fit.activation_counts, fit.activation_evidence, old, edits)
                metrics = fit.metrics.get("statistical", {})
            bank_rows.append({"mixer": fit.metrics["mixer"], "activation": fit.metrics["activation"],
                              "statistical": metrics})
        parent["activation_consecutive_reversals"] = activation_reversals
        parent["banks"] = bank_rows
        return parent, other_reversals + activation_reversals

    def epoch_summary(self):
        return [item.payload() if item is not None else None for item in self.addresses]


def _activation_effect(trainer, old_banks, old_head, batch):
    inputs, labels = batch
    new_banks = trainer.banks
    mixer_only_banks = [
        replace(old, mixer=new.mixer) for old, new in zip(old_banks, new_banks, strict=True)
    ]
    replay = trainer.forward(inputs, banks=mixer_only_banks, head_bits=old_head)
    both = trainer.forward(inputs, head_bits=old_head)
    direct = trainer.head_direct(replay, labels)
    wishes, _, _ = trainer.backward_credit(replay, direct)
    movement = []
    for a, b, credit in zip(replay.banks, both.banks, wishes, strict=True):
        delta = b.outputs.astype(np.int8) - a.outputs
        movement.append({
            "output_changes": int(np.count_nonzero(delta)),
            "bounded_local_gain": (credit * delta).sum().item(),
        })
    ce_gain = loss_vector(replay.head.scores, labels) - loss_vector(both.head.scores, labels)
    return {"mean_fixed_head_ce_gain": ce_gain.mean().item(), "banks": movement}


def observe(trainer, before, update, batch, independent):
    """Sample exact global effects and replay selected activation edits on a separate batch."""
    from .step12_diagnostics import head_edit_effect

    old_banks, old_head = before
    measurements = observe_dense(trainer, before, update, batch)
    measurements["output_edits"] = head_edit_effect(trainer, old_banks, update.forward, update.fitting[-1], batch)
    if any(fit.activation_edits is not None and fit.activation_edits.any() for fit in update.dense_results):
        measurements["receiving_repairs"] = {
            "update_batch": _activation_effect(trainer, old_banks, old_head, batch),
            "separate_training_batch": _activation_effect(trainer, old_banks, old_head, independent),
        }
    return measurements
