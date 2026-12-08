"""Matched read-only rewrites and threshold synthesis on actual MNIST states."""

import argparse
from dataclasses import replace
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time

import numpy as np

from lrp.behavior import assess_outputs, direct_ce
from lrp.inertia import fit_dense, greedy_proposal
from lrp.kernels import mixer_evidence, trace_bank
from lrp.learner import ArrayTrainer, CompositionTrainer, build_learner, prepare_batch
from lrp.rewrite11 import decode_thresholds, rewrite_transition

from .epoch_data import prepare_epochs
from .io import write_report
from .step11_metrics import loss_vector
from .training_checkpoint import load_training_checkpoint


_RESULTS = Path("experiments/results")
_DEFAULTS = (
    ("early_single", _RESULTS / "step11-checkpoints/epoch1/greedy-42.json.gz"),
    ("mature_single", _RESULTS / "step11-checkpoints/epoch5/greedy-42.json.gz"),
    ("learned_two", _RESULTS / "step107-checkpoints/epoch5/f32-two-bounded-greedy-42.json.gz"),
    ("saturated_four", _RESULTS / "step107-checkpoints/epoch5/f32-four-bounded-greedy-42.json.gz"),
    ("identity_four", _RESULTS / "step107-checkpoints/epoch5/f32-four-bounded-greedy-sequential-identity-42.json.gz"),
)
_POLICIES = (
    ("greedy", "bit"), ("count", "bit"), ("count", "free"), ("count", "functional"),
    ("threshold", "free"), ("threshold", "functional"),
    ("greedy-threshold", "functional"), ("count-threshold", "functional"),
)
_SCALES = (.25, 1., 4.)


def _point(trace, tau, fitting):
    boundary = (trace.d0 != 0) | (trace.d1 != 0)
    responsive = boundary.any(axis=0)
    useful = (fitting != 0).any(axis=0)
    constant = np.all(trace.outputs == trace.outputs[:1], axis=0)
    balance = trace.outputs.mean(axis=0)
    p = balance[(balance > 0) & (balance < 1)]
    entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    distance = np.minimum(np.abs(trace.counts - tau), np.abs(trace.counts - tau + 1))
    evidence = np.abs(fitting)
    return {
        "boundary_row_fraction": boundary.mean().item(),
        "count_variance": trace.counts.var(axis=0).mean().item(),
        "distance_to_boundary_mean": distance.mean().item(),
        "activation_balance": balance.mean().item(),
        "mean_bit_entropy": entropy.sum().item() / len(balance),
        "constant_receivers": int(constant.sum()),
        "insensitive_receivers": int((~responsive).sum()),
        "insensitive_with_wishes": int((~responsive & useful).sum()),
        "nonzero_wish_fraction": np.mean(fitting != 0).item(),
        "mean_absolute_wish": evidence.mean().item(),
        "evidence_budget_by_receiver": evidence.sum(axis=0).tolist(),
        "disagreement_budget_by_receiver": np.where((fitting > 0) != trace.outputs, evidence, 0).sum(axis=0).tolist(),
    }


def _delta(trainer, batch, reference, banks):
    inputs, labels = batch
    proposed = trainer.forward(inputs, banks=banks).head
    return {
        "ce_delta": (loss_vector(proposed.scores, labels) - loss_vector(reference.scores, labels)).mean().item(),
        "vote_movement_fraction": np.mean(proposed.votes != reference.votes).item(),
        "mean_absolute_score_change": np.abs(proposed.scores - reference.scores).mean().item(),
    }


def _greedy_scale(bank, trace, fitting, evidence):
    """Rescale wishes alone or together with all original bit-cost units."""
    if bank.mixer_pressure is None:
        return None
    threshold = np.float32(32)
    mixer = np.asarray(bank.mixer, dtype=np.bool_)
    activation = np.asarray(bank.activation, dtype=np.bool_)
    opposition = np.where(mixer, -evidence, evidence)
    fresh = threshold - bank.mixer_pressure

    def measure(factor, units):
        eligible = np.maximum(0, units * bank.mixer_pressure + factor * opposition) >= units * threshold
        proposal = greedy_proposal(trace.inputs, trace.counts, mixer, activation, factor * fitting,
                                   factor * opposition, units * bank.mixer_pressure, eligible, units * threshold)
        outputs = activation[np.arange(len(activation)), proposal.counts]
        measured = assess_outputs(trace.outputs, outputs, fitting)
        original_gain = measured.gain.sum().item()
        original_cost = fresh[proposal.edits].sum().item()
        return proposal.edits, {
            "eligible_entries": int(eligible.sum()), "committed_entries": int(proposal.edits.sum()),
            "committed_receivers": int(proposal.edits.any(axis=(1, 2)).sum()),
            "original_gain": original_gain, "original_remaining_cost": original_cost,
            "scaled_utility": float(factor * original_gain - units * original_cost),
            "output_movement": int(measured.out_distance.sum()),
        }

    original, _ = measure(np.float32(1), np.float32(1))
    rows = {}
    for scale in _SCALES:
        factor = np.float32(scale)
        _, wishes_only = measure(factor, np.float32(1))
        consistent, both = measure(factor, factor)
        both["same_executable_as_original"] = np.array_equal(consistent, original)
        rows[str(scale)] = {"wishes_only": wishes_only, "wishes_and_costs": both}
    return rows


def _head_fanout(trainer):
    program = trainer.model.program
    width = len(trainer.banks[-1].mixer)
    first = program.n_inputs + len(program.cells) - len(trainer.head_cells) - width
    static = np.zeros(width, dtype=np.intp)
    for cell in trainer.head_cells:
        for source in set(cell.sources):
            static[source - first] += 1
    return {"distinct_vote_cells_by_feature": static.tolist(), "mean": static.mean().item(),
            "minimum": static.min().item(), "maximum": static.max().item()}


def examine(trainer, synthesis, probe):
    inputs, labels = synthesis
    before = trainer.forward(inputs)
    held = trainer.forward(probe[0]).head
    direct = direct_ce(before.head.scores, labels, before.head.votes)
    fitting, _, _ = trainer.backward_credit(before, direct)
    pressure = trainer.snapshot()[1]
    traces = list(zip(trainer.banks, before.banks, fitting, strict=True))
    evidence = [mixer_evidence(trace.inputs, trace.u0, trace.u1, trace.d0, trace.d1, wish)
                if bank.mixer_pressure is not None else None for bank, trace, wish in traces]
    operating = [_point(trace, decode_thresholds(bank.activation), wish) for bank, trace, wish in traces]
    scaling = [_greedy_scale(bank, trace, wish, g) for (bank, trace, wish), g in zip(traces, evidence, strict=True)]
    cases = []
    for generator, criterion in _POLICIES:
        transition = fit_dense if generator == "greedy" else rewrite_transition(generator, criterion)
        if generator not in ("greedy", "threshold") and any(bank.mixer_pressure is None for bank in trainer.banks):
            continue
        chosen_banks, rows = [], []
        started = process_time()
        for (bank, trace, wish), g in zip(traces, evidence, strict=True):
            result = transition(trace.inputs, trace.counts, bank.mixer, bank.activation, wish,
                                g, None, bank.mixer_pressure, None, threshold=32)
            chosen_banks.append(replace(bank, mixer=result.mixer, activation=result.activation))
            rows.append(result)
        proposal_cpu = process_time() - started
        layers = []
        accepts = []
        for index, ((bank, trace, wish), result) in enumerate(zip(traces, rows, strict=True)):
            proposed = trace_bank(trace.inputs, result.mixer, result.activation)
            measures = assess_outputs(trace.outputs, proposed.outputs, wish)
            old_tau = decode_thresholds(bank.activation)
            new_tau = decode_thresholds(result.activation)
            threshold_movement = np.abs(old_tau - new_tau)
            was_insensitive = ~np.any((trace.d0 != 0) | (trace.d1 != 0), axis=0)
            now_sensitive = np.any((proposed.d0 != 0) | (proposed.d1 != 0), axis=0)
            informative = np.any(wish != 0, axis=0)
            rewrites = np.count_nonzero(mixer_change := result.mixer ^ bank.mixer, axis=(1, 2))
            selected = (rewrites > 0) | (threshold_movement > 0)
            ineligible = (mixer_change & ~result.mixer_eligible if result.mixer_eligible is not None
                          else mixer_change)
            budget = np.abs(wish).sum(axis=0)
            relative = np.divide(measures.gain, budget, out=np.zeros_like(budget), where=budget > 0)
            other_metrics = {name: value for name, value in result.metrics.items()
                             if name not in ("mixer", "activation")}
            layers.append({
                "selected_receivers": int(selected.sum()),
                "mixer_edits": rewrites.sum().item(),
                "ineligible_mixer_edits": int(ineligible.sum()),
                "threshold_changes": int(np.count_nonzero(threshold_movement)),
                "threshold_mean_shift": threshold_movement.mean().item(),
                "threshold_max_shift": threshold_movement.max().item(),
                "gain": measures.gain.sum().item(), "benefit": measures.benefit.sum().item(),
                "harm": measures.harm.sum().item(), "weighted_movement": measures.weighted_distance.sum().item(),
                "gain_over_available_evidence": (measures.gain.sum() / budget.sum()).item() if budget.sum() else None,
                "selected_receiver_relative_gain": relative[selected].tolist(),
                "output_movement_fraction": measures.out_distance.sum().item() / trace.outputs.size,
                "informative_insensitive_recovered": int((was_insensitive & now_sensitive & informative).sum()),
                "new_operating_point": _point(proposed, new_tau, wish),
                "metrics": other_metrics,
            })
            for receiver in np.flatnonzero(selected):
                accepts.append((float(measures.gain[receiver]), index, receiver))
        strongest = []
        for gain, index, receiver in sorted(accepts, key=lambda item: (-item[0], item[1], item[2]))[:2]:
            old = trainer.banks[index]
            fitted = chosen_banks[index]
            mix, activation = old.mixer.copy(), old.activation.copy()
            mix[receiver], activation[receiver] = fitted.mixer[receiver], fitted.activation[receiver]
            solo = list(trainer.banks)
            solo[index] = replace(old, mixer=mix, activation=activation)
            recipient_budget = np.abs(fitting[index][:, receiver]).sum().item()
            strongest.append({"bank": index, "receiver": int(receiver), "local_gain": gain,
                              "evidence_budget": recipient_budget, "relative_gain": gain / recipient_budget,
                              "synthesis": _delta(trainer, synthesis, before.head, solo),
                              "separate_probe": _delta(trainer, probe, held, solo)})
        cases.append({
            "generator": generator, "criterion": criterion, "proposal_cpu": proposal_cpu,
            "layers": layers, "synthesis": _delta(trainer, synthesis, before.head, chosen_banks),
            "separate_probe": _delta(trainer, probe, held, chosen_banks),
            "strongest_isolated": strongest,
        })
    if trainer.snapshot()[1] != pressure:
        raise RuntimeError("A frozen rewrite assay changed active state")
    return {"operating_point": operating, "head_fanout": _head_fanout(trainer),
            "greedy_scale_sensitivity": scaling, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--checkpoint", type=Path, action="append")
    parser.add_argument("--wide-initial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, epochs=1, batch_size=512, split_seed=42, order_seed=4201,
                          train_limit=1024, validation_limit=1)
    synthesis, probe = map(prepare_batch, data.train[0])
    workloads = [(name, path) for name, path in _DEFAULTS] if args.checkpoint is None else [
        (p.name.removesuffix(".json.gz"), p) for p in args.checkpoint
    ]
    rows = {"initial_single": {"checkpoint": None, **examine(build_learner(), synthesis, probe)}}
    if args.wide_initial:
        rows["initial_wide"] = {"checkpoint": None, **examine(build_learner(width=128), synthesis, probe)}
    for name, path in workloads:
        stored = load_training_checkpoint(path)
        residual = (stored.model.metadata or {}).get("dense_composition") == "residual"
        trainer = (CompositionTrainer if residual else ArrayTrainer)(stored.model, state=stored.state)
        rows[name] = {"checkpoint": str(path), **examine(trainer, synthesis, probe)}
        print(f"Measured {name}", flush=True)
    write_report(args.output, {"dataset": data.metadata, "workloads": rows,
                              "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss})


if __name__ == "__main__":
    main()
