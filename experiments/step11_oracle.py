"""Frozen local synthesis, functional geometry, and persistent-rewrite probes."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from lrp.behavior import direct_ce
from lrp.kernels import mixer_evidence
from lrp.learner import CompositionTrainer, build_learner, prepare_batch
from lrp.oracle11 import Receiver, describe, enumerate_receiver
from lrp.rewrite11 import ProposalWork, propose_receiver

from .epoch_data import prepare_epochs
from .io import write_report
from .step11_metrics import loss_vector
from .training_checkpoint import load_training_checkpoint


_BASE = Path("experiments/results/step107-checkpoints/epoch5")
_CASES = (
    ("mature", _BASE / "f32-one-bounded-greedy-42.json.gz", (0,)),
    ("two_bank", _BASE / "f32-two-bounded-greedy-42.json.gz", (0, 1)),
    ("saturated", _BASE / "f32-four-bounded-greedy-42.json.gz", (0, 2, 3)),
    ("residual", _BASE / "f32-four-bounded-greedy-residual-zero-correction-42.json.gz", (1, 3)),
)


@dataclass(frozen=True)
class Replacement:
    bank: int
    receiver: int
    entries: tuple


def _fixture(inputs, mixer, threshold, evidence, pressure=None):
    inputs, bits = np.asarray(inputs, dtype=np.uint8), np.asarray(mixer, dtype=np.uint8)
    counts = bits[np.arange(inputs.shape[1]), inputs].sum(axis=1, dtype=np.int16)
    if pressure is None:
        pressure = np.zeros(bits.shape, dtype=np.float32)
    return Receiver(inputs, bits, counts, threshold, np.asarray(evidence, dtype=np.float32), pressure)


def fixtures():
    all_one = np.ones((512, 4), dtype=np.uint8)
    all_off = np.zeros((4, 2), dtype=np.uint8)
    compact = np.zeros((512, 4), dtype=np.uint8)
    compact[:195, 0] = 1
    compact[np.r_[0:180, 195:235], 1] = 1
    wishes = np.zeros(512, dtype=np.float32)
    wishes[:180] = -0.12
    wishes[180:195] = -0.9
    wishes[195:235] = 0.5
    base = all_off.copy()
    base[0, 1] = 1
    thresholds = {
        "redundant": _fixture(all_one, all_off, 1, np.full(512, 0.5)),
        "coordination_above_cost": _fixture(all_one, all_off, 2, np.full(512, 0.25)),
        "coordination_below_cost": _fixture(all_one, all_off, 2, np.full(512, 0.09)),
        "exchange_changes_fewer_rows": _fixture(compact, base, 1, wishes),
        "eight_inputs": _fixture(
            np.random.default_rng(1103).integers(0, 2, (512, 8)),
            np.tile((0, 1), (8, 1)), 4, compact[:, 1] * 0.6 - 0.25,
        ),
    }
    results = {}
    for name, receiver in thresholds.items():
        oracle = enumerate_receiver(receiver, np.arange(len(receiver.mixer)))
        row = describe(receiver, oracle)
        if name == "exchange_changes_fewer_rows":
            row["tradeoff_witness"] = {"accepted_single": oracle.assess(2), "two_bit_exchange": oracle.assess(10)}
        results[name] = row

    # Independent receiving flips can activate a favorable XOR vote individually.
    # Together they activate the adverse AND vote and lose the favorable vote.
    scores = np.asarray([[0, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float64) / 32
    ce = np.logaddexp(scores[:, 0], scores[:, 1]) - scores[:, 0]
    results["global_interference"] = {"before": float(ce[0]), "one": float(ce[1]), "other": float(ce[2]),
                                      "both": float(ce[3])}
    # One newly constant-one input cannot cross a threshold of two, even
    # on the complete four-input truth table.
    truth = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.uint8)
    equivalent = _fixture(truth, all_off, 2, np.full(16, 0.5))
    results["equal_function_different_encoding"] = enumerate_receiver(
        equivalent, np.arange(4)).assess(3)

    # The same two entry flips vote for the true class on the synthesis batch
    # and for a rival on the independent batch, where both inputs agree less.
    independent_inputs = all_one.copy()
    independent_inputs[::2, 0] = 0
    favorable_q = np.full(512, np.log(2) - np.logaddexp(0, -1 / 32)) * 32
    adverse_q = np.full(512, np.log(2) - np.logaddexp(0, 1 / 32)) * 32
    results["batch_non_generalization"] = {
        name: enumerate_receiver(_fixture(x, all_off, 2, q), np.arange(4)).assess(10)
        for name, x, q in (("synthesis", all_one, favorable_q), ("independent", independent_inputs, adverse_q))
    }

    # The same two-entry operation is invisible to isolated Boolean credit
    # on every batch, even when its collective gain repeats.
    repeated = _fixture(all_one, all_off, 2, np.full(512, 0.025))
    repeated_oracle = enumerate_receiver(repeated, np.arange(4))
    gain = repeated_oracle.gain[10]
    reverse = replace(repeated, evidence=-repeated.evidence)
    results["persistent_invisible_support"] = {
        "single_constituent_gains": [float(repeated_oracle.gain[m]) for m in (2, 8)],
        "same_pair_collective_gain": float(gain),
        "hypothetical_pressure_after_three_batches": [float(gain * i) for i in (1, 2, 3)],
        "reversed_evidence_batch_gain": float(enumerate_receiver(reverse, np.arange(4)).gain[10]),
    }
    return results


def _frozen(trainer, batch, direct_ce):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = direct_ce(frozen.head.scores, labels, frozen.head.votes)
    fitting, _, _ = trainer.backward_credit(frozen, direct)
    return frozen, fitting


def _receiver(trainer, frozen, fitting, bank, receiver):
    trace, state = frozen.banks[bank], trainer.banks[bank]
    active_counts = np.flatnonzero(state.activation[receiver])
    threshold = int(active_counts[0]) if len(active_counts) else state.activation.shape[1]
    if not np.array_equal(state.activation[receiver], np.arange(state.activation.shape[1]) >= threshold):
        raise ValueError("oracle samples fixed thresholds, not free activation tables")
    return Receiver(trace.inputs, state.mixer[receiver], trace.counts[:, receiver], threshold,
                    fitting[bank][:, receiver], state.mixer_pressure[receiver])


def _groups(receiver, rng, n):
    pressure = receiver.pressure.max(axis=1)
    score = receiver.count_directed_opposition().reshape((-1, 2)).max(axis=1)
    return {
        "random": rng.choice(len(pressure), n, replace=False),
        "pressure": np.argsort(-pressure, kind="stable")[:n],
        "count_directed": np.argsort(-score, kind="stable")[:n],
    }


def _selected(receiving_bank, weights, pressure, opposition):
    boundary = ((receiving_bank.d0 != 0) | (receiving_bank.d1 != 0)).mean(axis=0)
    budget = np.abs(weights).sum(axis=0)
    high = np.lexsort((np.arange(len(boundary)), -budget, -boundary))[0]
    low = np.lexsort((np.arange(len(boundary)), -budget, boundary))[0]
    rows = [("boundary_high", int(high))]
    if high != low:
        rows.append(("boundary_low", int(low)))
    candidate_counts = np.count_nonzero(pressure + opposition >= 32, axis=(1, 2))
    most_eligible = int(np.argmax(candidate_counts))
    if candidate_counts[most_eligible] and most_eligible not in (high, low):
        rows.append(("maximum_contention", most_eligible))
    return rows


def _changed_banks(trainer, replacements):
    result = list(trainer.banks)
    for item in replacements:
        if not item.entries:
            continue
        bank = result[item.bank]
        new_mixer = bank.mixer.copy()
        entries = np.asarray(item.entries, dtype=np.intp)
        new_mixer[item.receiver, entries // 2, entries % 2] ^= True
        result[item.bank] = replace(bank, mixer=new_mixer)
    return result


def _global(trainer, batch, before, new_banks, loss_vector):
    inputs, labels = batch
    after = trainer.forward(inputs, banks=new_banks)
    return {
        "ce_gain": float((loss_vector(before.head.scores, labels) - loss_vector(after.head.scores, labels)).mean()),
        "vote_fraction_changed": float(np.mean(before.head.votes != after.head.votes)),
        "class_score_movement": float(np.abs(before.head.scores - after.head.scores).mean()),
    }


def _single_metrics(trainer, batch, before, new_banks, one, loss_vector):
    metrics = _global(trainer, batch, before, new_banks, loss_vector)
    post = trainer.forward(batch[0], banks=new_banks)
    metrics["receiver_output_fraction_changed"] = float(np.mean(
        before.banks[one.bank].outputs[:, one.receiver] != post.banks[one.bank].outputs[:, one.receiver]))
    return metrics


def _scale(oracle, receiver):
    cost = 32 - receiver.pressure.ravel()[oracle.entries]
    one = oracle.gain[np.left_shift(1, np.arange(len(oracle.entries)))]
    indices = np.arange(len(oracle.gain))
    rows = {}
    for scale in (0.25, 1, 4):
        veto = sum(1 << i for i in range(len(one)) if scale * one[i] < cost[i])
        allowed = indices[(indices & veto) == 0]
        usefulness = scale * oracle.gain - oracle.costs
        rows[str(scale)] = {"eligible_entries": len(one) - veto.bit_count(),
                            "best_eligible_utility": float(usefulness[allowed].max()),
                            "best_unrestricted_utility": float(usefulness.max()),
                            "both_scaled_matches_original": bool(np.argmax(scale * oracle.utility) ==
                                                                  np.argmax(oracle.utility))}
    return rows


def _count_prefix(receiver, connections):
    """Score the production prefix generator in the matched oracle subspace."""
    work = ProposalWork()
    found = propose_receiver(
        receiver.inputs[:, connections], receiver.counts, receiver.threshold,
        receiver.mixer[connections], receiver.evidence, receiver.pressure[connections],
        work=work,
    )
    mask = sum(1 << int(i) for i in found.indices)
    return mask, work.evaluated


def _persistent(trainer_type, model, state, initial, candidates, batches, direct_ce, loss_vector):
    results = []
    for one in candidates:
        if not one.entries:
            continue
        replay = trainer_type(model, state=state)
        anchored = replay.banks[one.bank].mixer[one.receiver].copy()
        activation = replay.banks[one.bank].activation[one.receiver].copy()
        target = anchored.copy()
        target.ravel()[list(one.entries)] ^= True
        replay.step(batches[0])
        episodes = []
        for index, batch in enumerate(batches[1:], start=2):
            if not np.array_equal(anchored, replay.banks[one.bank].mixer[one.receiver]) or not np.array_equal(
                    activation, replay.banks[one.bank].activation[one.receiver]):
                break
            before, fitting = _frozen(replay, batch, direct_ce)
            new_banks = _changed_banks(replay, [one])
            changed = replay.forward(batch[0], banks=new_banks)
            old_y = before.banks[one.bank].outputs[:, one.receiver].astype(np.float32)
            new_y = changed.banks[one.bank].outputs[:, one.receiver].astype(np.float32)
            q = fitting[one.bank][:, one.receiver]
            p = replay.banks[one.bank].mixer_pressure[one.receiver].ravel()[list(one.entries)]
            episodes.append({"batch": index, "gain": float(q @ (new_y - old_y)),
                             "output_distance": int(np.count_nonzero(old_y != new_y)),
                             "target_output_sha256": sha256(np.packbits(new_y.astype(bool)).tobytes()).hexdigest(),
                             "ce_gain": float((loss_vector(before.head.scores, batch[1]) -
                                               loss_vector(changed.head.scores, batch[1])).mean()),
                             "constituent_pressure": p.tolist()})
            replay.step(batch)
        results.append({"bank": one.bank + 1, "receiver": one.receiver, "entries": list(one.entries),
                        "anchor_mixer": anchored.astype(int).tolist(), "target_mixer": target.astype(int).tolist(),
                        "anchor_activation": activation.astype(int).tolist(),
                        "original_gain": initial[one], "subsequent_batches_in_valid_anchor": episodes})
    return results


def study(model, state, trainer, trainer_type, banks, batches, direct_ce, loss_vector, *, small_group=6):
    original, wishes = _frozen(trainer, batches[0], direct_ce)
    independent, _ = _frozen(trainer, batches[1], direct_ce)
    cohort, singles, deferred, original_gains = [], [], [], {}
    rng = np.random.default_rng(1107)
    for bank in banks:
        traces = original.banks[bank]
        evidence = mixer_evidence(traces.inputs, traces.u0, traces.u1, traces.d0, traces.d1, wishes[bank])
        opposition = np.where(trainer.banks[bank].mixer, -evidence, evidence)
        for label, idx in _selected(traces, wishes[bank], trainer.banks[bank].mixer_pressure, opposition):
            rec = _receiver(trainer, original, wishes, bank, idx)
            for group, group_connections in _groups(rec, rng, small_group).items():
                connections = np.sort(group_connections)
                cpu, wall = process_time(), perf_counter()
                oracle = enumerate_receiver(rec, connections, opposition=opposition[idx])
                enumeration_cpu, enumeration_wall = process_time() - cpu, perf_counter() - wall
                row = describe(rec, oracle)
                count_mask, prefixes = _count_prefix(rec, connections)
                candidate = oracle.assess(count_mask)
                row["alternatives"]["count_prefix"] = candidate
                row["count_prefixes_evaluated"] = prefixes
                row["count_prefix_regret"] = row["alternatives"]["all_optimum"]["bit_utility"] - candidate["bit_utility"]
                row.update(bank=bank + 1, receiver=idx, selection=label, group=group,
                           enumeration_cpu_seconds=enumeration_cpu, enumeration_wall_seconds=enumeration_wall,
                           boundary_fraction=float(np.mean((original.banks[bank].d0[:, idx] != 0) |
                                                           (original.banks[bank].d1[:, idx] != 0))),
                           scale_sensitivity=_scale(oracle, rec))
                single = row["alternatives"]["eligible_single"]
                if single["mask"]:
                    smaller = ((oracle.edit_count > 1) & (oracle.movement < single["output_distance"])
                               & (oracle.utility <= 0) & (oracle.gain > 0))
                    if smaller.any():
                        mask = oracle.best("free", allowed=smaller)
                        row["alternatives"]["smaller_cost_rejected"] = oracle.assess(mask)
                probes = {}
                for which, option in row["alternatives"].items():
                    one = Replacement(bank, idx, tuple(option["entries"]))
                    if not one.entries:
                        continue
                    if one not in probes:
                        new = _changed_banks(trainer, [one])
                        probes[one] = {
                            "synthesis_batch": _single_metrics(trainer, batches[0], original, new, one, loss_vector),
                            "independent_batch": _single_metrics(trainer, batches[1], independent, new, one, loss_vector),
                        }
                    option["global"] = probes[one]
                    if which == "free_optimum" and option["gain"] > 0:
                        singles.append((option["gain"], one, probes[one]))
                        if not option["all_entries_eligible"]:
                            deferred.append(one)
                            original_gains[one] = option["gain"]
                cohort.append(row)
    joint = []
    used = set()
    for _, one, measured in sorted(singles, key=lambda x: -x[0]):
        key = one.bank, one.receiver
        if key not in used:
            used.add(key)
            joint.append((one, measured))
    interventions = {}
    if len(joint) > 1:
        changed = _changed_banks(trainer, [one for one, _ in joint])
        for key, batch, before in (("synthesis_batch", batches[0], original),
                                   ("independent_batch", batches[1], independent)):
            score = _global(trainer, batch, before, changed, loss_vector)
            individual_gain = sum(measured[key]["ce_gain"] for _, measured in joint)
            score.update(replacements=len(joint), sum_of_isolated_ce_gains=individual_gain,
                         interaction=score["ce_gain"] - individual_gain)
            interventions[key] = score
    pending = list(dict.fromkeys(sorted(deferred, key=lambda x: -original_gains[x])))[:2]
    return {
        "groups": cohort, "same_batch_joint_free_replay": interventions.get("synthesis_batch"),
        "independent_batch_joint_free_replay": interventions.get("independent_batch"),
        "persistence": _persistent(trainer_type, model, state, original_gains, pending,
                                   batches, direct_ce, loss_vector),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--early-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append",
                        choices=("initial", "early", *[name for name, _, _ in _CASES]))
    parser.add_argument("--group-size", type=int, default=6, choices=(4, 5, 6, 7, 8))
    args = parser.parse_args()
    epochs = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                            epochs=1, train_limit=512 * 9, validation_limit=1)
    batches = [prepare_batch(x) for x in epochs.train[0]]
    configurations = [("initial", None, (0,)), *_CASES]
    if args.early_checkpoint:
        configurations.insert(1, ("early", args.early_checkpoint, (0,)))
    rows = {}
    for name, path, banks in configurations:
        if args.case and name not in args.case:
            continue
        if path is None:
            trainer = build_learner(seed=42)
            model, state = trainer.snapshot()
        else:
            stored = load_training_checkpoint(path)
            model, state = stored.model, stored.state
            trainer = CompositionTrainer(model, state=state)
        before = trainer.snapshot()
        results = study(model, state, trainer, CompositionTrainer, banks, batches, direct_ce, loss_vector,
                        small_group=args.group_size)
        if trainer.snapshot() != before:
            raise AssertionError("frozen probes modified the input executable or optimizer pressure")
        rows[name] = {"checkpoint": str(path) if path else None, **results}
        print(f"{name}: {len(results['groups'])} exact groups", flush=True)
    write_report(args.output, {"dataset": epochs.metadata, "group_size": args.group_size,
                               "cases": rows, "synthetic": fixtures()})


if __name__ == "__main__":
    main()
