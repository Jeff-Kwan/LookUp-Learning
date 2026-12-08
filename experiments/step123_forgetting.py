"""Compare one exposure-weighted statistical history with its archived control."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.adaptation import (
    _FORMAT as _STATISTICAL_FORMAT, _ZERO, GlobalAdaptation, ScaledMoments, deterministic_eligibility,
    mixer_moments, output_moments, receiving_moments,
)
from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_learning import _prepared_window, run, trainer_for as control_trainer_for
from .step123_diagnostics import _adaptation_fingerprint
from .step123_interference import _frozen_families, _probe_edits
from .step123_learning import Condition, build_for, catalog

HALF_LIFE_EXAMPLES = 55_000
_FORMAT = "lcl-example-forgetting-v1"


@dataclass(frozen=True)
class ForgettingCondition(Condition):
    half_life_examples: int = HALF_LIFE_EXAMPLES


def exposure_weights(size):
    """Give the most recent example unit weight at the end of a batch."""
    ages = np.arange(size - 1, -1, -1, dtype=np.float64)
    return np.exp2(-ages / HALF_LIFE_EXAMPLES).astype(np.float32)


def decay_history(previous, size):
    """Bring all retained entries forward by the number of new examples."""
    if previous is None:
        return None
    decay = 2 ** (-size / HALF_LIFE_EXAMPLES)
    with np.errstate(under="ignore"):
        signed = previous.signed * np.float32(decay)
        squared = previous.squared * np.float32(decay**2)
    powers = previous.exponent
    lost = (squared == 0) & (powers != _ZERO)
    if lost.any():
        # Keep serialized zero history internally consistent at the FP32 floor.
        signed[lost] = 0
        powers = powers.copy()
        powers[lost] = _ZERO
    return ScaledMoments(signed, squared, powers)


class ExposureAdaptation(GlobalAdaptation):
    """Commit deterministically using decayed history and the raw current gate."""

    def __init__(self, memory="statistical", threshold=4, eta=1, seed=42, *, commitment="fixed"):
        if (memory, eta, commitment) != ("statistical", 1, "fixed"):
            raise ValueError("exposure weighting requires deterministic statistical adaptation")
        super().__init__(memory, threshold, eta, seed, commitment=commitment)
        self.examples_processed = 0

    def _propose(self, bits, batch, previous, probability):
        raw, weighted, size = batch
        fit, retained = super()._propose(bits, raw, decay_history(previous, size), probability, observation=weighted)
        fit.metrics["negative_history_with_positive_current"] = int(np.count_nonzero(
            (retained.signed < 0) & (fit.opposing > 0)
        ))
        chosen = fit.accepted
        alone = ScaledMoments(fit.opposing[chosen], raw.squared[chosen], raw.exponent[chosen])
        eligible_alone = deterministic_eligibility(alone, self.threshold, alone.signed > 0)
        fit.metrics["committed_below_current_only_threshold"] = int(chosen.sum() - eligible_alone.sum())
        return fit, retained

    def step(self, families, *, eta=None):
        sizes = {size for _, (_, _, size) in families.values()}
        if len(sizes) != 1 or min(sizes) < 1 or (eta is not None and eta != 1):
            raise ValueError("the exposure clock requires one nonempty batch and deterministic commitment")
        result = super().step(families, eta=eta)
        self.examples_processed += sizes.pop()
        return result

    def to_payload(self, *, arrays=False):
        return {**super().to_payload(arrays=arrays), "format": _FORMAT, "half_life_examples": HALF_LIFE_EXAMPLES,
                "examples_processed": self.examples_processed}

    @classmethod
    def from_payload(cls, payload):
        size = payload.get("examples_processed")
        if (payload.get("format") != _FORMAT or payload.get("half_life_examples") != HALF_LIFE_EXAMPLES
                or type(size) is not int or size < 0):
            raise ValueError("invalid exposure-forgetting checkpoint")
        adapter = super().from_payload({**payload, "format": _STATISTICAL_FORMAT})
        adapter.examples_processed = size
        return adapter

    @classmethod
    def from_reference(cls, payload, examples_processed):
        """Start weighting future evidence while retaining the entire branch-point history."""
        if payload.get("format") != _STATISTICAL_FORMAT:
            raise ValueError("exposure weighting requires a statistical reference checkpoint")
        return cls.from_payload({**payload, "format": _FORMAT, "half_life_examples": HALF_LIFE_EXAMPLES,
                                 "examples_processed": examples_processed})


class ForgettingTrainer(ArrayTrainer):
    def _history_inputs(self, frozen, fitting, direct, families):
        size = len(direct.labels)
        weighted = weighted_moments(self, frozen, fitting, direct)
        return {key: (bits, (raw, weighted[key], size)) for key, (bits, raw) in families.items()}


def weighted_moments(trainer, frozen, fitting, direct):
    weights = exposure_weights(len(direct.labels))[:, None]
    result = {}
    for index, (trace, fitted, bank) in enumerate(zip(frozen.banks, fitting, trainer.banks, strict=True)):
        q = fitted * weights
        if bank.mixer_pressure is not None:
            result[f"bank{index}.mixer"] = mixer_moments(trace, q)
        if bank.activation_pressure is not None:
            result[f"bank{index}.receiving"] = receiving_moments(trace, q, bank.activation.shape[1])
    direct = replace(direct, zero=direct.zero * weights, one=direct.one * weights)
    result["head"] = output_moments(frozen.head, direct)
    return result


def trainer_for(condition, model, *, state=None, adaptation=None):
    if (condition.connectivity != "sequential" or condition.objective != "count"
            or condition.half_life_examples != HALF_LIFE_EXAMPLES or condition.match_opportunities):
        raise ValueError("this study uses count supervision on the sequential deterministic control")
    learner = ForgettingTrainer(
        model, state=state, objective=condition.objective, backward=condition.backward, policy=condition.policy,
        threshold=condition.threshold, eta=condition.eta, seed=condition.rng_seed,
    )
    if learner.policy != "statistical" or learner.threshold != 4 or condition.eta != 1:
        raise ValueError("the forgetting study requires H=4 and deterministic statistical adaptation")
    learner.adaptation = (ExposureAdaptation(seed=condition.rng_seed) if adaptation is None
                          else ExposureAdaptation.from_payload(adaptation))
    return learner


def study_summary(history):
    summary = []
    for epoch in history:
        totals = {}
        keys = ("committed", "consecutive_reversals", "positive_evidence", "historical_negative",
                "negative_history_with_positive_current", "committed_below_current_only_threshold")
        for batch in epoch["batches"]:
            for name, metrics in batch["families"].items():
                family = totals.setdefault(name, {})
                for key in keys:
                    if key in metrics:
                        family[key] = family.get(key, 0) + metrics[key]
        summary.append({"epoch": epoch["epoch"], "training_cpu_seconds": epoch["training_cpu_seconds"],
                        "validation": epoch["validation"], "totals_by_family": totals})
    return summary


def frozen_forecast(trainer, batches, holdout, *, detailed=False):
    """Replay two future history laws on a single frozen reference executable."""
    fingerprint = trainer.snapshot(), _adaptation_fingerprint(trainer)
    initial = trainer.adaptation.states
    retained, decayed = dict(initial), dict(initial)
    totals, by_family, samples = Counter(), {}, []
    exposures = 0
    for number, batch in enumerate(batches, 1):
        frozen = trainer.forward(batch[0])
        direct = trainer.head.direct(frozen.head, batch[1], trainer.objective)
        terminal = trainer.head.backward(frozen.head, direct)
        weighted = weighted_moments(trainer, frozen, trainer.backward_credit(frozen, terminal), direct)
        size = len(batch[1])
        exposures += size
        groups = {"gained": {}, "lost": {}}
        for family, bits, raw in _frozen_families(trainer, batch):
            direction = 1 - 2 * bits.astype(np.int8, copy=False)
            current = ScaledMoments(raw.signed * direction, raw.squared, raw.exponent)
            observation = weighted[family]
            history_input = ScaledMoments(observation.signed * direction, observation.squared, observation.exponent)
            retained[family] = retained[family].merged(current)
            decayed[family] = decay_history(decayed[family], size).merged(history_input)
            gate = current.signed > 0
            old = deterministic_eligibility(retained[family], trainer.threshold, gate)
            new = deterministic_eligibility(decayed[family], trainer.threshold, gate)
            gains, losses = new & ~old, old & ~new
            counts = {"gained_eligible": gains, "lost_eligible": losses,
                      "gained_with_initial_negative_history": gains & (initial[family].signed < 0),
                      "lost_with_initial_positive_history": losses & (initial[family].signed > 0),
                      "retained_eligible": old & new}
            if detailed:
                current_only = deterministic_eligibility(current, trainer.threshold, gate)
                counts["lost_enabled_by_retained_history"] = losses & ~current_only
                counts["gained_enabled_by_weighted_history"] = gains & ~current_only
                counts["retained_eligibility_over_current_only"] = old & ~current_only
                counts["initial_negative_history_with_positive_current"] = (initial[family].signed < 0) & gate
            counts = {key: int(np.count_nonzero(mask)) for key, mask in counts.items()}
            totals.update(counts)
            if detailed:
                by_family.setdefault(family, Counter()).update(counts)
            groups["gained"][family], groups["lost"][family] = gains, losses
        if number in (1, 8, 16, 32, 64):
            for kind, family, index, gains in _probe_edits(trainer, batch, holdout, groups, limit=6):
                samples.append({"batch": number, "group": kind, "family": family, "index": index, "gains": gains})
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != fingerprint:
        raise AssertionError("frozen forecasting changed the reference executable or history")
    result = {"exposures": exposures, "batches": len(batches), "optimizer_updates": 0,
              "pooled_eligibility_events": totals, "isolated_loss_changes": samples}
    if detailed:
        result["eligibility_events_by_family"] = by_family
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--reference-checkpoint", type=Path, required=True)
    parser.add_argument("--frozen-checkpoint", type=Path, help="optional first-epoch checkpoint for frozen replay")
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    control = replace(catalog()["four-identity"], name="four-identity-42")
    data = prepare_epochs(args.data_dir, batch_size=control.batch, split_seed=42, order_seed=4201, epochs=5,
                          download=args.download)
    reference = load_checkpoint(args.reference_checkpoint, configuration=asdict(control), dataset=data.metadata)
    if len(reference.history) != 5:
        parser.error("the reference checkpoint must contain all five control epochs")
    with args.reference_checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    case = ForgettingCondition(**{**asdict(control), "name": "four-identity-forgetting-42"})
    trained = run(case, data, checkpoints=args.checkpoints_dir, models=args.models_dir, early=None,
                  resume=args.resume, builder=build_for, factory=trainer_for, restore=False)
    result = {
        "dataset": data.metadata, "half_life_examples": HALF_LIFE_EXAMPLES,
        "half_life_rationale": "one full exposure to the fixed 55,000-example training partition",
        "reference": {"path": str(args.reference_checkpoint), "checkpoint_sha256": digest,
                      "configuration": reference.configuration, "summary": study_summary(reference.history)},
        "summary": study_summary(trained["history"]), "runs": [trained],
    }
    if args.frozen_checkpoint is not None:
        early = load_checkpoint(args.frozen_checkpoint, configuration=asdict(control), dataset=data.metadata)
        if len(early.history) != 1:
            parser.error("frozen replay requires the reference after one epoch")
        learner = control_trainer_for(control, early.model, state=early.state, adaptation=early.adaptation)
        batch_count = 64
        holdout = _prepared_window(data.train[1], batch_count * control.batch, batch_count * control.batch + 512)
        replay = frozen_forecast(learner, tuple(map(prepare_batch, data.train[1][:batch_count])), holdout)
        with args.frozen_checkpoint.open("rb") as stream:
            replay["checkpoint_sha256"] = file_digest(stream, "sha256").hexdigest()
        result["frozen_forecast"] = {
            **replay, "checkpoint": str(args.frozen_checkpoint), "training_order_seed": data.metadata["order_seeds"][1],
            "exposure_start_offset": 0, "independent_training_start_offset": batch_count * control.batch,
            "independent_training_examples": len(holdout[1]),
        }
    write_report(args.output, result)


if __name__ == "__main__":
    main()
