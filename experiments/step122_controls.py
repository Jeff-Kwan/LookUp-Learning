"""Small matched MNIST controls for additive scaling and collective interference."""

import argparse
from pathlib import Path

import numpy as np

from lcl.architecture import build_programmable_classifier
from lcl.behavior import cross_entropy
from lcl.learner import ArrayTrainer, prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_diagnostics import _apply, _edit, _motion, _sample_masks, _statistics, probe_objectives


def _max_difference(first, second):
    return float(np.abs(first - second).max(initial=0))


def matched_addition(model, batches, *, seed=122042):
    """Compare two stochastic trajectories whose local wishes differ by fixed scaling."""
    base = dict(objective="count", policy="statistical", seed=seed, threshold=4, eta=1 / 64)
    fanout = ArrayTrainer(model, backward="fanout", **base)
    additive = ArrayTrainer(model, backward="additive", **base)
    rows = []
    factor = 1
    factors = [factor]
    for width in reversed(model.hidden_widths[1:]):
        factor *= width
        factors.append(factor)
    factors.reverse()
    first_difference = None
    for step, batch in enumerate(batches, 1):
        small, large = fanout.step(batch), additive.step(batch)
        layers = [_max_difference(x * np.float32(factor), y) for x, y, factor in zip(
            small.fitting, large.fitting, factors, strict=True,
        )]
        families = {}
        for name in small.entries:
            left, right = small.entries[name], large.entries[name]
            factor = factors[int(name.split(".")[0][4:])] if name.startswith("bank") else 1
            expected_shift = factor.bit_length() - 1
            live = (left.moments.squared > 0) & (right.moments.squared > 0)
            families[name] = {
                "support_max_absolute_error": _max_difference(left.support, right.support),
                "eligibility_disagreements": int(np.count_nonzero(left.eligible != right.eligible)),
                "commitment_disagreements": int(np.count_nonzero(left.accepted != right.accepted)),
                "committed": int(np.count_nonzero(left.accepted)),
                "eligible": int(np.count_nonzero(left.eligible)),
                "post_commit_signed_mantissa_max_error": _max_difference(left.moments.signed, right.moments.signed),
                "post_commit_squared_mantissa_max_error": _max_difference(left.moments.squared, right.moments.squared),
                "post_commit_exponent_disagreements": int(np.count_nonzero(
                    live & (right.moments.exponent - left.moments.exponent != expected_shift)
                )) if factor == (1 << expected_shift) else None,
            }
        trace_equal = np.array_equal(small.forward.head.scores, large.forward.head.scores)
        rows.append({
            "update": step, "examples": len(batch[1]),
            "identical_frozen_head_scores": trace_equal,
            "local_credit_scale_max_absolute_error": layers, "families": families,
        })
        if not trace_equal or any(row["commitment_disagreements"] for row in families.values()):
            first_difference = step
            break
    left_model, left_state = fanout.snapshot()
    right_model, right_state = additive.snapshot()
    frozen = probe_objectives(fanout, batches[0])
    return {
        "stochastic_seed": seed, "support_threshold": 4, "eta": 1 / 64,
        "raw_over_fixed_bank_scale_factor": factors,
        "first_trajectory_difference": first_difference,
        "final_executable_equal": left_model == right_model,
        "final_ordinary_snapshot_equal": left_state == right_state,
        "final_rng_state_equal": fanout.adaptation.to_payload(arrays=True)["rng"]
        == additive.adaptation.to_payload(arrays=True)["rng"],
        "frozen_after_matched_updates": frozen, "updates": rows,
    }


def _paired_gain(trainer, executable, changed, batch):
    inputs, labels = batch
    before = _apply(trainer, inputs, executable)
    after = _apply(trainer, inputs, changed)
    return {
        objective: float((cross_entropy(before.head.scores, labels, objective) -
                          cross_entropy(after.head.scores, labels, objective)).mean())
        for objective in ("count", "raw")
    }


def collective_failure(trainer, batches, holdout, *, seed=122042, replicates=32, selection="update"):
    """Replay equal eligible sets at a fixed early deterministic failure."""
    selected = None
    trajectory = []
    for step, batch in enumerate(batches, 1):
        before = (tuple(trainer.banks), trainer.head_bits)
        update = trainer.step(batch)
        after = (tuple(trainer.banks), trainer.head_bits)
        gain = _paired_gain(trainer, before, after, batch)
        holdout_gain = _paired_gain(trainer, before, after, holdout)
        counts = {name: int(fit.eligible.sum()) for name, fit in update.entries.items()}
        trajectory.append({"step": step, "update_gain": gain, "holdout_gain": holdout_gain, "eligible": counts})
        measured = (gain if selection == "update" else holdout_gain)["count"]
        if selected is None or measured < selected[0]:
            selected = (measured, step, before, batch, {name: fit.eligible for name, fit in update.entries.items()})

    _, step, before, batch, eligible = selected
    base_update = _apply(trainer, batch[0], before)
    base_holdout = _apply(trainer, holdout[0], before)
    all_eligible = _edit(before, eligible)
    trial = {
        "eta": 1.0, "eligible": {name: int(mask.sum()) for name, mask in eligible.items()},
        "update_gain": _paired_gain(trainer, before, all_eligible, batch),
        "holdout_gain": _paired_gain(trainer, before, all_eligible, holdout),
        "update_movement": _motion(base_update, _apply(trainer, batch[0], all_eligible)),
        "holdout_movement": _motion(base_holdout, _apply(trainer, holdout[0], all_eligible)),
    }

    isolated = _sample_masks(eligible, 36)
    combined_masks = {name: np.zeros_like(mask) for name, mask in eligible.items()}
    paired_isolations = []
    for family, mask in isolated:
        combined_masks[family] |= mask
        edit = _edit(before, {family: mask})
        paired_isolations.append({
            "family": family, "update_gain": _paired_gain(trainer, before, edit, batch),
            "holdout_gain": _paired_gain(trainer, before, edit, holdout),
        })
    sampled_joint = _edit(before, combined_masks)
    isolated_report = {}
    for name, used in (("update", batch), ("holdout", holdout)):
        joint = _paired_gain(trainer, before, sampled_joint, used)
        sums = {kind: sum(row[f"{name}_gain"][kind] for row in paired_isolations) for kind in joint}
        isolated_report[name] = {
            "sum_isolated_gains": sums, "joint_gain": joint,
            "joint_minus_sum_isolated": {kind: joint[kind] - sums[kind] for kind in joint},
            "helpful_isolated": sum(row[f"{name}_gain"]["count"] > 0 for row in paired_isolations),
        }

    probabilities = (1 / 64, 1 / 256)
    outcomes = {eta: [] for eta in probabilities}
    rng = np.random.default_rng(seed + 1)
    for i in range(replicates):
        draws = {name: rng.random(mask.shape, dtype=np.float32) for name, mask in eligible.items()}
        for eta, rows in outcomes.items():
            accept = {name: mask & (draws[name] < eta) for name, mask in eligible.items()}
            edited = _edit(before, accept)
            rows.append({
                "draw": i, "committed": {name: int(mask.sum()) for name, mask in accept.items()},
                "update_gain": _paired_gain(trainer, before, edited, batch),
                "holdout_gain": _paired_gain(trainer, before, edited, holdout),
                "update_movement": _motion(base_update, _apply(trainer, batch[0], edited)),
                "holdout_movement": _motion(base_holdout, _apply(trainer, holdout[0], edited)),
            })
    sampled = {}
    for eta, rows in outcomes.items():
        sampled[str(eta)] = {
            "expected_commits": eta * sum(trial["eligible"].values()),
            "actual_commits": _statistics([sum(row["committed"].values()) for row in rows]),
            "update_gain": _statistics([row["update_gain"]["count"] for row in rows]),
            "holdout_gain": _statistics([row["holdout_gain"]["count"] for row in rows]),
            "update_harmful_draws": sum(row["update_gain"]["count"] < 0 for row in rows),
            "holdout_harmful_draws": sum(row["holdout_gain"]["count"] < 0 for row in rows),
            "draws": rows,
        }
    return {
        "selection_rule": f"Minimum deterministic count CE gain on {selection} among {len(batches)} updates, earliest on ties",
        "selected_update": step, "update_examples": len(batch[1]), "holdout_examples": len(holdout[1]),
        "support_threshold": 4, "stochastic_seed": seed, "matched_draw_seed": seed + 1,
        "deterministic_trajectory": trajectory, "all_eligible": trial,
        "isolated_sample": paired_isolations, "isolated_and_joint": isolated_report,
        "probabilistic_replays": sampled,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--anchor", type=Path, help="optionally replay a deterministic end-of-epoch checkpoint")
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=2560, validation_limit=1, download=args.download)
    batches = tuple(map(prepare_batch, data.train[0]))
    stream = batches[:16]
    holdout = tuple(np.concatenate(items) for items in zip(*batches[16:], strict=True))
    two_banks = build_programmable_classifier(784, (128, 128), 10, 42, initialization="identity")
    single = build_programmable_classifier(784, (128,), 10, 42)
    deterministic = ArrayTrainer(single, objective="count", policy="statistical", backward="fanout", eta=1, seed=122042)
    result = {
        "data": data.metadata, "circuit_seed": 42,
        "matched_additive": matched_addition(two_banks, stream),
        "collective_interference": collective_failure(deterministic, stream, holdout),
    }
    if args.anchor:
        from .step122_checkpoint import load_checkpoint
        from .step122_learning import Condition, trainer_for

        saved = load_checkpoint(args.anchor)
        settings = Condition(**saved.configuration)
        if settings.policy != "statistical" or settings.eta != 1:
            parser.error("the anchor must use deterministic statistical adaptation")
        continuation = prepare_epochs(args.data_dir, batch_size=settings.batch, split_seed=42, order_seed=4201,
                                      epochs=len(saved.history) + 1, download=args.download)
        saved = load_checkpoint(args.anchor, dataset=continuation.metadata)
        replay = tuple(map(prepare_batch, continuation.train[-1][:64]))
        disjoint = tuple(map(prepare_batch, continuation.train[-1][64:68]))
        late_holdout = tuple(np.concatenate(items) for items in zip(*disjoint, strict=True))
        fixed = trainer_for(settings, saved.model, state=saved.state, adaptation=saved.adaptation)
        result["checkpoint_anchored_interference"] = {
            "anchor": str(args.anchor), "completed_epochs": len(saved.history),
            "next_training_order_seed": continuation.metadata["order_seeds"][-1],
            "next_training_order_sha256": continuation.metadata["train_order_sha256"][-1],
            "holdout_epoch_batch_indices": [64, 68],
            **collective_failure(fixed, replay, late_holdout, selection="holdout"),
        }
    write_report(args.output, result)


if __name__ == "__main__":
    main()
