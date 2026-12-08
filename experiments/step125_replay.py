"""Read-only exact count-loss replays for frozen Step 12.5 proposals."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lcl.adaptation import ScaledMoments, deterministic_eligibility
from lcl.learner import ArrayTrainer, prepare_batch
from lcl.stability import count_gain

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _apply, _binary_entropy, _edit, _motion, _oracle_loss
from .step123_diagnostics import _adaptation_fingerprint
from .step123_interference import _frozen_families
from .step124_composition import _exact_feature_credit
from .training_checkpoint import _data_identity


_GAIN_TOLERANCE = 1e-12
_SPLITS = ("fitting", "separate")


@dataclass(frozen=True)
class FamilyProposal:
    """Point-parameter evidence at the frozen executable before any reset."""

    bits: np.ndarray
    current: ScaledMoments
    retained: ScaledMoments | None
    advanced: ScaledMoments
    eligible: np.ndarray


def freeze_proposal(trainer, fitting):
    """Compute the deterministic candidate set with no memory or executable mutation."""
    adapter = trainer.adaptation
    if (trainer.objective != "count" or adapter is None or adapter.memory != "statistical"
            or getattr(trainer, "basis", "point") != "point"):
        raise ValueError("Replay requires point-basis count CE and statistical evidence.")
    output = {}
    for name, bits, weights in _frozen_families(trainer, fitting):
        opposing = weights.signed * (1 - 2 * bits.astype(np.int8, copy=False))
        current = ScaledMoments(opposing, weights.squared, weights.exponent, weights.broad_groups)
        previous = adapter.states.get(name)
        advanced = current if previous is None else previous.merged(current)
        eligible = deterministic_eligibility(advanced, adapter.threshold, opposing > 0)
        output[name] = FamilyProposal(bits, current, previous, advanced, eligible)
    return output


def paired_batches(data, epoch, batch, separate_batch=None):
    """Use the requested fitting minibatch and a different same-epoch minibatch."""
    if not 1 <= epoch <= len(data.train):
        raise ValueError("The replay epoch is outside the data schedule.")
    batches = data.train[epoch - 1]
    if len(batches) < 2 or not 1 <= batch <= len(batches):
        raise ValueError("Replay requires a valid fitting minibatch and a disjoint minibatch.")
    if separate_batch is None:
        nominal = data.metadata["nominal_batch_size"]
        others = [(batch + offset) % len(batches) + 1 for offset in range(len(batches) - 1)]
        separate_batch = next((index for index in others if len(batches[index - 1][1]) == nominal), others[0])
    if separate_batch == batch or not 1 <= separate_batch <= len(batches):
        raise ValueError("The separate minibatch must be distinct and from the same epoch.")
    return prepare_batch(batches[batch - 1]), prepare_batch(batches[separate_batch - 1]), separate_batch


def _sign(gain):
    if gain > _GAIN_TOLERANCE:
        return "positive"
    if gain < -_GAIN_TOLERANCE:
        return "negative"
    return "tie"


def _representation(frozen):
    return [{
        "distinct": len(np.unique(state, axis=0)),
        "mean_entropy_bits": _binary_entropy(state),
    } for state in frozen.states()]


def _outcome(scores, labels):
    rows = np.arange(len(labels))
    rivals = scores.copy()
    rivals[rows, labels] = -1
    return {
        "count_ce": float(_oracle_loss(scores, labels, "count").mean()),
        "accuracy": float(np.mean(scores.argmax(axis=1) == labels)),
        "mean_true_class_margin": float(np.mean(scores[rows, labels] - rivals.max(axis=1))),
        "mean_class_score_mass": float(np.mean(scores.sum(axis=1))),
    }


class ReplayPair:
    """Compare candidate masks on the same frozen executable and two training batches."""

    def __init__(self, trainer, fitting, separate):
        self.trainer = trainer
        self.executable = (tuple(trainer.banks), trainer.head_bits)
        self.splits = dict(zip(_SPLITS, (fitting, separate), strict=True))
        self.baseline = {name: _apply(trainer, inputs, self.executable)
                         for name, (inputs, _) in self.splits.items()}

    def evaluate(self, masks, *, details=True, representation=False):
        edits = sum(int(np.count_nonzero(mask)) for mask in masks.values())
        executable = _edit(self.executable, masks) if edits else self.executable
        result = {"edits": edits}
        for name, (inputs, labels) in self.splits.items():
            baseline = self.baseline[name]
            candidate = _apply(self.trainer, inputs, executable) if edits else baseline
            gain = count_gain(baseline.head.scores, candidate.head.scores, labels)
            result[name] = {"gain": gain}
            if details:
                result[name].update(
                    _outcome(candidate.head.scores, labels),
                    examples=len(labels),
                    movement={
                        **_motion(baseline, candidate),
                        "logical_state_fractions": [
                            float((before != after).mean())
                            for before, after in zip(baseline.states(), candidate.states(), strict=True)
                        ],
                        "bank_count_change_fractions": [
                            float((before.counts != after.counts).mean())
                            for before, after in zip(baseline.banks, candidate.banks, strict=True)
                        ],
                    },
                )
            if representation:
                result[name]["representation"] = _representation(candidate)
        result["transfer"] = "/".join(_sign(result[name]["gain"]) for name in _SPLITS)
        return result


def _rank(values):
    """Average ranks for ties, without adding a dependency for sampled comparisons."""
    ordered = np.sort(values)
    return (np.searchsorted(ordered, values, "left") + np.searchsorted(ordered, values, "right") - 1) / 2


def _correlation(left, right):
    if len(left) < 2 or not np.ptp(left) or not np.ptp(right):
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _agreement(local, actual):
    local = np.asarray(local, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    jointly_nonzero = (np.abs(local) > _GAIN_TOLERANCE) & (np.abs(actual) > _GAIN_TOLERANCE)
    return {
        "samples": len(local),
        "jointly_nonzero": int(jointly_nonzero.sum()),
        "sign_agreement": float(np.mean(np.sign(local[jointly_nonzero]) == np.sign(actual[jointly_nonzero])))
        if jointly_nonzero.any() else None,
        "signed_pearson": _correlation(local, actual),
        "absolute_magnitude_pearson": _correlation(np.abs(local), np.abs(actual)),
        "signed_spearman": _correlation(_rank(local), _rank(actual)),
        "mean_absolute_difference": float(np.mean(np.abs(local - actual))) if len(local) else None,
        "mean_absolute_local": float(np.mean(np.abs(local))) if len(local) else None,
        "mean_absolute_exact": float(np.mean(np.abs(actual))) if len(actual) else None,
    }


def flip_mask(shape, index):
    mask = np.zeros(shape, dtype=bool)
    if not 0 <= index < mask.size:
        raise IndexError("Parameter index is outside its family.")
    mask.flat[index] = True
    return mask


def _sample_locations(masks, rng, limit):
    """Balance isolated probes across nonempty parameter families."""
    pools = {}
    for name, mask in masks.items():
        indices = np.flatnonzero(mask)
        if len(indices):
            pools[name] = list(rng.choice(indices, size=min(limit, len(indices)), replace=False))
    picked = []
    while pools and len(picked) < limit:
        for name in tuple(pools):
            picked.append((name, int(pools[name].pop())))
            if not pools[name]:
                del pools[name]
            if len(picked) == limit:
                break
    return picked


def _choose_locations(masks, rng, fraction):
    """Sample a fixed number of edits uniformly across the full proposal."""
    families = tuple(masks)
    positions = [np.flatnonzero(masks[name]) for name in families]
    ends = np.cumsum([len(indices) for indices in positions])
    total = int(ends[-1]) if len(ends) else 0
    if total == 0:
        return {}
    count = max(1, total // fraction)
    choices = np.sort(rng.choice(total, size=count, replace=False))
    result = {}
    start = 0
    for name, indices, end in zip(families, positions, ends, strict=True):
        within = choices[(choices >= start) & (choices < end)] - start
        if len(within):
            result[name] = np.zeros_like(masks[name])
            result[name].flat[indices[within]] = True
        start = end
    return result


def _collective(pair, masks):
    family_kind = {"mixer": "U", "receiving": "T", "head": "O"}
    groups = {"U": {}, "T": {}, "O": {}}
    banks = {}
    for name, mask in masks.items():
        bank, dot, kind = name.partition(".")
        groups[family_kind[kind if dot else name]][name] = mask
        if dot:
            banks.setdefault(bank, {})[name] = mask
    family = {combo: pair.evaluate({name: mask for code in combo for name, mask in groups[code].items()},
                                   representation=combo == "UTO")
              for combo in ("U", "T", "O", "UT", "UO", "TO", "UTO")}
    interactions = {}
    for split in _SPLITS:
        values = {combo: replay[split]["gain"] for combo, replay in family.items()}
        interactions[split] = {
            **{combo: values[combo] - values[combo[0]] - values[combo[1]] for combo in ("UT", "UO", "TO")},
            "joint_minus_sum": values["UTO"] - sum(values[code] for code in ("U", "T", "O")),
        }
    banks_results = {}
    for bank, selected in banks.items():
        only = pair.evaluate(selected)
        leave = pair.evaluate({name: mask for name, mask in masks.items() if name not in selected})
        banks_results[bank] = {"only": only, "leave_out": leave,
                               "across_bank_interaction": {split: family["UTO"][split]["gain"]
                                                           - only[split]["gain"] - leave[split]["gain"]
                                                           for split in _SPLITS}}
    cross = {split: family["UT"][split]["gain"] - sum(result["only"][split]["gain"]
                                                       for result in banks_results.values())
             for split in _SPLITS}
    return {"families": family, "family_interactions": interactions,
            "banks": banks_results, "hidden_cross_bank_interaction": cross}


def _isolated(pair, families, cohort, fitting_size, rng, limit, support_threshold):
    records = []
    for key, index in _sample_locations(cohort, rng, limit):
        family = families[key]
        current, advanced, history = family.current, family.advanced, family.retained
        idx = np.unravel_index(index, current.signed.shape)
        local = float(np.ldexp(np.float64(current.signed[idx]), int(current.exponent[idx]))) / fitting_size
        def support(moment):
            if moment is None or moment.squared[idx] <= 0:
                return 0.0
            return float(np.float64(moment.signed[idx]) / np.sqrt(np.float64(moment.squared[idx])))
        evaluated = pair.evaluate({key: flip_mask(family.bits.shape, index)})
        records.append({"family": key, "flat_index": index, "parameter_index": tuple(map(int, idx)),
                        "local_evidence_per_fitting_example": local,
                        "current_support": support(current), "retained_support": support(history),
                        "advanced_support": support(advanced), "eligible": bool(family.eligible[idx]),
                        "eligible_without_retained_history": local > 0 and support(current) >= support_threshold,
                        "intervention": evaluated})
    comparison = {}
    for split in _SPLITS:
        local = [row["local_evidence_per_fitting_example"] for row in records]
        actual = [row["intervention"][split]["gain"] for row in records]
        comparison[split] = _agreement(local, actual)
    return {"parameters": sum(int(np.count_nonzero(mask)) for mask in cohort.values()),
            "samples": records, "local_vs_exact": comparison,
            "transfer_counts": dict(Counter(row["intervention"]["transfer"] for row in records))}


def _interaction(pair, records, families):
    selected = {}
    for row in records:
        name, index = row["family"], row["flat_index"]
        if name not in selected:
            selected[name] = np.zeros_like(families[name].eligible)
        selected[name].flat[index] = True
    joint = pair.evaluate(selected)
    isolated = {split: sum(row["intervention"][split]["gain"] for row in records) for split in _SPLITS}
    residual = {split: joint[split]["gain"] - isolated[split] for split in _SPLITS}
    return {"isolated_sum": isolated, "joint": joint, "interaction": residual,
            "destructive": {split: _sign(isolated[split]) == "positive"
                            and _sign(joint[split]["gain"]) == "negative" for split in _SPLITS}}


def replay(trainer, fitting, separate, *, recent=None, sample=20, thinning_repeats=6, seed=125):
    """Assay exact gains, frozen evidence, downstream movement, and independent transfer."""
    if sample < 1 or thinning_repeats < 1:
        raise ValueError("Sample counts must be positive.")
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    families = freeze_proposal(trainer, fitting)
    rng = np.random.default_rng(seed)
    pair = ReplayPair(trainer, fitting, separate)
    all_eligible = {key: family.eligible for key, family in families.items()}
    cohorts = {"eligible": all_eligible, "blocked_support": {}, "blocked_current": {},
               "blocked_by_history": {}}
    if recent:
        cohorts["recently_committed"] = {
            name: np.zeros_like(families[name].eligible) for name in recent
        }
        for name, locations in recent.items():
            cohorts["recently_committed"][name].flat[locations] = True
    evidence = {}
    for key, family in families.items():
        current = family.current
        current_positive = current.signed > 0
        now = deterministic_eligibility(current, trainer.threshold, current_positive)
        cohorts["blocked_support"][key] = current_positive & ~family.eligible
        cohorts["blocked_by_history"][key] = now & ~family.eligible
        cohorts["blocked_current"][key] = (current.squared > 0) & ~current_positive
        effect = np.ldexp(current.signed.astype(np.float64), current.exponent) / len(fitting[1])
        support = family.advanced.support()
        evidence[key] = {
            "parameters": int(family.bits.size),
            "observed": int(np.count_nonzero(current.squared)),
            "local_nonzero": int(np.count_nonzero(effect)),
            "local_positive": int(np.count_nonzero(current_positive)),
            "local_mean_absolute": float(np.abs(effect).mean()),
            "current_only_eligible": int(now.sum()),
            "eligible": int(family.eligible.sum()),
            "eligible_with_history_but_not_current_only": int((family.eligible & ~now).sum()),
            "eligible_support_quantiles": np.quantile(support[family.eligible], [0, .25, .5, .75, 1]).tolist()
            if family.eligible.any() else [],
        }
    individual = {name: _isolated(pair, families, masks, len(fitting[1]), rng, sample, trainer.threshold)
                  for name, masks in cohorts.items()}
    sampled = {"eligible_mixed": _interaction(pair, individual["eligible"]["samples"], families)}
    early = {"bank0.mixer": all_eligible["bank0.mixer"]} if "bank0.mixer" in all_eligible else {}
    if early and early["bank0.mixer"].any():
        early_isolated = _isolated(pair, families, early, len(fitting[1]), rng, sample, trainer.threshold)
        sampled["early_mixer"] = {**_interaction(pair, early_isolated["samples"], families),
                                  "isolated": early_isolated}
    collective = _collective(pair, all_eligible)
    thinned = {
        "1/4": [pair.evaluate(_choose_locations(all_eligible, rng, 4)) for _ in range(thinning_repeats)],
        "1/2": [pair.evaluate(_choose_locations(all_eligible, rng, 2)) for _ in range(thinning_repeats)],
        "1": [collective["families"]["UTO"]],
    }

    features, labels = fitting
    frozen = pair.baseline["fitting"]
    direct = trainer.head.direct(frozen.head, labels, "count")
    wishes = trainer.backward_credit(frozen, trainer.head.backward(frozen.head, direct))
    source = [_exact_feature_credit(trainer, features, labels, wish, bank, max_examples=32)
              for bank, wish in enumerate(wishes)]
    baseline = pair.evaluate({}, representation=True)
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("Replay modified its frozen program or optimizer state.")
    return {"baseline": baseline, "evidence": evidence, "exact_source_comparison": source,
            "isolated": individual, "collective": collective,
            "same_mask_interactions": sampled, "thinning": thinned}


def _trainer(checkpoint):
    case = checkpoint.configuration
    return ArrayTrainer(checkpoint.model, state=checkpoint.state, objective=case["objective"],
                        backward=case["backward"], policy=case["policy"], threshold=case["threshold"],
                        eta=case["eta"], optimizer_state=checkpoint.adaptation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--case", nargs=4, metavar=("LABEL", "CHECKPOINT", "EPOCH", "BATCH"),
                        action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=20, help="maximum isolated edits per cohort and replay")
    parser.add_argument("--thinning-repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=125)
    args = parser.parse_args()
    cases = []
    datasets = {}
    for name, path, epoch, batch in args.case:
        checkpoint = load_checkpoint(Path(path))
        epoch, batch = int(epoch), int(batch)
        cursor = checkpoint.initial.get("step125_cursor")
        if cursor is not None and (epoch, batch) != (cursor["epoch"], cursor["batch"]):
            parser.error(f"{path} resumes at epoch {cursor['epoch']}, minibatch {cursor['batch']}.")
        key = checkpoint.dataset["nominal_batch_size"]
        cases.append((name, path, checkpoint, epoch, batch, key))
        datasets[key] = max(datasets.get(key, 0), epoch, len(checkpoint.history))
    schedules = {
        size: prepare_epochs(args.data_dir, batch_size=size, split_seed=42, order_seed=4201,
                             epochs=epochs, download=args.download)
        for size, epochs in datasets.items()
    }
    output = []
    for name, path, saved, epoch, batch, key in cases:
        data = schedules[key]
        archive_epochs = min(len(saved.dataset["train_order_sha256"]), epoch)
        if _data_identity(saved.dataset, archive_epochs) != _data_identity(data.metadata, archive_epochs):
            parser.error(f"Checkpoint {path} has a different data schedule.")
        fit, separate, separate_index = paired_batches(data, epoch, batch)
        trainer = _trainer(saved)
        record = replay(trainer, fit, separate, recent=saved.initial.get("step125_recent"),
                        sample=args.sample, thinning_repeats=args.thinning_repeats, seed=args.seed)
        output.append({
            "label": name, "checkpoint": path, "configuration": saved.configuration,
            "epoch": epoch, "fitting_batch": batch, "separate_batch": separate_index,
            "order_seed": data.metadata["order_seeds"][epoch - 1],
            "train_order_sha256": data.metadata["train_order_sha256"][epoch - 1],
            **record,
        })
        print(f"{name}: exact fitting gain {record['collective']['families']['UTO']['fitting']['gain']:+.6f}, "
              f"separate {record['collective']['families']['UTO']['separate']['gain']:+.6f}", flush=True)
    write_report(args.output, {"cases": output, "seed": args.seed, "gain_tolerance": _GAIN_TOLERANCE,
                               "isolated_per_cohort_limit": args.sample, "thinning_repeats": args.thinning_repeats})


if __name__ == "__main__":
    main()
