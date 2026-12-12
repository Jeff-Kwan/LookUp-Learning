"""Train reference–candidate constructive LCL on MNIST."""

import argparse
from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

import numpy as np

from lcl.constructive import CompiledBank
from lcl.constructive_scale import metrics, packed_cache_scores
from lcl.plasticity import Plasticity, PlasticityConfig, legacy_tanh_scale

from .io import read_gzip_report, write_report
from .step12b_learning import BATCH, Data, cache_scores


DEFAULT_DESTINATION = Path("artifacts/step12d-reference-candidate")
LANDMARKS = (1, 5, 15, 30, 60, 100)
# Zero is counted explicitly so a large null component is visible.
READINESS_BINS = (-1e10, -160., -80., -40., -20., -10., -5., -1.25, -.5, 0.,
                  .5, 1.25, 5., 10., 20., 40., 80., 160., 1e10)


def readiness_bins(config):
    if config.tanh_scale is None:
        return READINESS_BINS
    return tuple(edge * config.tanh_scale for edge in READINESS_BINS)


class Observations:
    """Epoch aggregates of expensive and inexpensive presence activity."""

    def __init__(self, bins=READINESS_BINS):
        self.bins = bins
        self.ages = {name: Counter() for name in ("activation", "restart", "retirement")}
        self.signal = {name: np.zeros(len(self.bins) - 1, dtype=np.int64)
                       for name in ("activation", "activation_sampled", "retirement", "retirement_sampled")}
        self.null = Counter()
        self.activity = Counter()
        self.events = Counter()
        self.gains = {key: Counter() for key in ("single", "multiple")}
        self.on_abs, self.off_abs = [], []
        self.edits = np.zeros(3, dtype=np.int64)

    def record(self, result):
        for name, ages in (("activation", result.activated_ages), ("restart", result.restarted_ages),
                           ("retirement", result.retired_ages)):
            self.ages[name].update(map(int, ages))
        for name, r, mask in (("activation", result.on_signal, result.activated),
                              ("retirement", result.off_signal, result.retired)):
            self.signal[name] += np.histogram(r, self.bins)[0]
            self.signal[name + "_sampled"] += np.histogram(r[mask], self.bins)[0]
            self.null[name] += int(np.count_nonzero(r == 0))
        adds, removes = len(result.added), len(result.removed)
        refinements = len(result.refinements)
        transitions = adds + removes + refinements
        self.events["activation"] += adds
        if refinements:
            self.events["refinement"] += refinements
        self.events["restart"] += len(result.restarted_ages)
        self.events["retirement"] += removes
        self.events["recycled"] += result.recycled
        if result.post_action is not None:
            self.events[f"post_{result.post_action}"] += 1
        if result.reflected_replacements:
            self.events["reflected_replacements"] += result.reflected_replacements
        self.events["mixed_steps"] += int(bool(adds and removes))
        self.activity[transitions] += 1
        self.on_abs.append(result.on_mean_abs_gain)
        if result.off_mean_abs_gain is not None:
            self.off_abs.append(result.off_mean_abs_gain)
        self.edits += result.changed_entries
        if transitions:
            row = self.gains["single" if transitions == 1 else "multiple"]
            row["steps"] += 1
            row["isolated_gain_sum"] += result.isolated_gain
            row["joint_gain_sum"] += result.joint_gain
            row["interference_sum"] += result.isolated_gain - result.joint_gain
            row["absolute_interference_sum"] += abs(result.isolated_gain - result.joint_gain)
            row["joint_loss_increases"] += int(result.joint_gain < 0)
            row["positive_isolated_negative_joint"] += int(result.isolated_gain > 0 and result.joint_gain < 0)

    def payload(self):
        return {"events": dict(self.events), "concurrent": dict(self.activity), "gain": self.gains,
                "age_histograms": self.ages, "readiness_histograms": {k: v.tolist() for k, v in self.signal.items()},
                "zero_readiness": dict(self.null), "changed_entries": self.edits.tolist(),
                "mean_absolute_on_gain": float(np.mean(self.on_abs)), "mean_absolute_off_gain":
                float(np.mean(self.off_abs)) if self.off_abs else None}


def update_scores(scores, data, step, learner, fit):
    """Apply only the selected modules' votes and independently check the current batch."""
    added = step.added + tuple(new for _, new in step.refinements)
    removed = step.removed + tuple(old for old, _ in step.refinements)
    if not added and not removed:
        return
    before = scores[0][fit]
    for modules, sign in ((added, 1), (removed, -1)):
        if not modules:
            continue
        bank = CompiledBank(replace(learner.interface, modules=modules))
        for target, x in zip(scores, (data.train, data.validation), strict=True):
            votes = packed_cache_scores(bank, x)
            target += sign * votes
    if not np.array_equal(scores[0][fit], before + step.delta):
        raise AssertionError("transition cache differs from the observed minibatch votes")


def run(data, max_epochs, destination, *, config=None, batch=BATCH):
    config = config or PlasticityConfig()
    # Preserve the layout of saved reference–candidate runs.
    case = "turnover" if config.retire else "acquisition"
    path = destination / case
    latest = path / "latest.json.gz"
    state = read_gzip_report(latest) if latest.is_file() else None
    options = {"case": case, "plasticity": config.checkpoint_settings(), "batch": batch, "dataset": data.metadata}
    if state:
        previous = dict(state["configuration"])
        previous["plasticity"] = PlasticityConfig.from_checkpoint(previous["plasticity"]).checkpoint_settings()
        if previous != options:
            raise ValueError("checkpoint configuration or dataset changed")
    t = process_time()
    learner = Plasticity(data.train.shape[1], data.classes if hasattr(data, "classes") else 10, config,
                         state["state"] if state else None)
    p = learner.program()
    scores = [cache_scores(p, x) for x in (data.train, data.validation)]
    clocks = Counter(state["cpu"] if state else {})
    clocks["initialization"] += process_time() - t
    history = state["history"] if state else []
    initial = state["initial"] if state else {"width": 0, "updates": 0,
              "training": metrics(scores[0], data.targets, config.objective),
              "validation": metrics(scores[1], data.val_targets, config.objective)}
    bins = readiness_bins(config)
    if state:
        bins = state["readiness_bins"]
        scale = legacy_tanh_scale(state["state"]["config"])
        if scale is not None:
            bins = [edge * scale for edge in bins]
    for epoch in range(len(history) + 1, max_epochs + 1):
        observed = Observations(bins)
        order = data.order(epoch)
        for i in range(0, len(order), batch):
            fit = order[i:i+batch]
            started = process_time()
            result = learner.step(data.train[fit].astype(np.uint8), scores[0][fit], data.targets[fit])
            developed = process_time()
            update_scores(scores, data, result, learner, fit)
            updated = process_time()
            observed.record(result)
            clocks["plasticity_and_development"] += developed - started
            clocks["score_cache"] += updated - developed
            clocks["diagnostics"] += process_time() - updated
        started = process_time()
        p = learner.program()
        if epoch in LANDMARKS or epoch == max_epochs:
            for x, cached in zip((data.train, data.validation), scores, strict=True):
                if not np.array_equal(cached, cache_scores(p, x)) or np.any(cached < 0):
                    raise AssertionError("population score cache differs from the executable")
        paired = {objective: {"training": metrics(scores[0], data.targets, objective),
                              "validation": metrics(scores[1], data.val_targets, objective)}
                  for objective in ("count", "softmax")}
        training, validation = paired[config.objective]["training"], paired[config.objective]["validation"]
        distinct = len({(m.receiver.mixer, m.receiver.activation, m.outputs) for m in p.modules})
        clocks["evaluation_and_audits"] += process_time() - started
        fates = learner.retirement_fates()
        row = {"epoch": epoch, "updates": learner.updates, "width": p.width, "distinct": distinct,
               "retirement_fates": fates,
               "lut_bits": learner.committed_lut_bits, "training": training,
               "validation": validation, "paired_objectives": paired,
               "cpu_seconds": sum(clocks.values()), "activity": observed.payload()}
        history.append(row)
        payload = {"configuration": options, "readiness_bins": bins, "initial": initial,
                   "history": history, "cpu": dict(clocks), "state": learner.payload()}
        write_report(latest, payload)
        if epoch in LANDMARKS or epoch == max_epochs:
            write_report(path / f"epoch-{epoch:03d}.json.gz", payload)
        print(f"reference–candidate {config.objective} e{epoch:03d} train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {validation['accuracy']:.4f}/{validation['ce']:.5f} width {p.width} "
              f"on {observed.events['activation']} off {observed.events['retirement']} "
              f"refined {observed.events['refinement']} "
              f"retirees {fates['readmitted']} readmitted / {fates['discarded']} discarded / {fates['pending']} pending "
              f"CPU {row['cpu_seconds']:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=BATCH,
                   help="number of training examples per update (default: %(default)s)")
    defaults = PlasticityConfig()
    p.add_argument("--objective", choices=("count", "softmax"), default=defaults.objective)
    p.add_argument("--bit-decay-factor", type=float, default=defaults.bit_decay_factor,
                   help="fraction of previous bit readiness retained (default: %(default)s)")
    p.add_argument("--module-decay-factor", type=float,
                   help="fraction of previous admission and retirement readiness retained "
                        "(default: 0.99 for additive, 1.0 for tanh)")
    p.add_argument("--tanh-scale", type=float,
                   help="use native tanh readiness with this evidence scale and decay factors of 1")
    p.add_argument("--bit-threshold", type=float,
                   help="bit-flip threshold in stored units (default: 0.5 additive, 0.5 times tanh scale)")
    p.add_argument("--module-threshold", type=float,
                   help="module threshold in stored units (default: 1 additive, the tanh scale for tanh)")
    p.add_argument("--retirement-budget-bits", type=int,
                   help="scale retirement pressure by occupied budget; deterministic tanh reaches -1 at full budget")
    p.add_argument("--budget-admission-offset", action="store_true",
                   help="apply budget pressure to new admissions; deterministic tanh closes admission at full budget")
    p.add_argument("--no-retirement", dest="retire", action="store_false",
                   help="disable module retirement while continuing acquisition and refinement")
    p.add_argument("--receiving-entries", type=int,
                   help="CountQuant receiving LUT resolution (default: one entry per raw count)")
    p.add_argument("--fixed-threshold", action="store_true",
                   help="freeze the receiving LUT at its midpoint initialization")
    p.add_argument("--surrogate-mixer-credit", nargs="?", const="adaptive", choices=("adaptive", "narrow"),
                   help="use adaptive slopes or a narrow band around LUT transitions")
    p.add_argument("--surrogate-radius", type=int, default=2,
                   help="counts on each side of a narrow surrogate boundary (default: %(default)s)")
    p.add_argument("--no-reflected-replacement", dest="reflected_replacement", action="store_false",
                   help="disable reflected stochastic replacement of prospective modules")
    p.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    p.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch size must be positive")
    if args.epochs < 1:
        p.error("epochs must be positive")
    try:
        config = PlasticityConfig(retire=args.retire, bit_decay_factor=args.bit_decay_factor,
                                  module_decay_factor=args.module_decay_factor,
                                  tanh_scale=args.tanh_scale,
                                  bit_threshold=args.bit_threshold, module_threshold=args.module_threshold,
                                  retirement_budget_bits=args.retirement_budget_bits,
                                  budget_admission_offset=args.budget_admission_offset,
                                  reflected_replacement=args.reflected_replacement, fixed_threshold=args.fixed_threshold,
                                  receiving_entries=args.receiving_entries,
                                  surrogate_mixer_credit=args.surrogate_mixer_credit,
                                  surrogate_radius=args.surrogate_radius, objective=args.objective)
    except ValueError as error:
        p.error(str(error))
    run(Data(args.data_dir), args.epochs, args.destination, config=config, batch=args.batch_size)


if __name__ == "__main__":
    main()
