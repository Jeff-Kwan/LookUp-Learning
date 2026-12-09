"""Measure repair and collateral changes under the ordinary shallow learner."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from lcl.adaptation import ScaledMoments
from lcl.architecture import save_model

from .io import write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step123_diagnostics import _adaptation_fingerprint
from .step126_geometry import Interventions, flip_model, probability
from .step126_landscape import enumerate_subcube
from .step126_learning import trainer_for
from .step126_tasks import tasks


FAMILIES = ("bank0.mixer", "bank0.receiving", "head")
_GAIN_TOLERANCE = 1e-12


def _score_outcome(scores, labels):
    probabilities = probability(scores)
    true = np.take_along_axis(probabilities, np.broadcast_to(labels, scores.shape[:-1])[..., None], axis=-1)
    return probabilities, -np.log(true[..., 0]), scores.argmax(axis=-1)


def plant(assay, labels, *, family, specification=False):
    """Find a one-bit teacher specification change or an actual behavioral defect."""
    base = assay.scores.argmax(axis=-1)
    changed_predictions = (assay.scores[:, None, :] + assay.score_jacobian).argmax(axis=-1)
    candidates = []
    for index, key in enumerate(assay.parameters):
        if key[0] != family:
            continue
        changed = changed_predictions[:, index] != base
        wrong = changed & (base == labels)
        right = changed & (base != labels)
        count = int(changed.sum()) if specification else int(wrong.sum())
        if not count:
            continue
        if specification:
            rank = (count > 16, abs(count - 8), index)
        else:
            if int(right.sum()) >= count:
                continue
            rank = (bool(right.any()), count > 16, abs(count - 8), index)
        candidates.append((rank, key, index, changed if specification else wrong))
    if not candidates:
        raise ValueError(f"no one-bit behavioral defect or specification change for {family}")
    _, key, index, repair = min(candidates, key=lambda row: row[0])
    return key, repair, changed_predictions[:, index].copy()


def _retained_state(checkpoint, modified, key):
    """Apply ordinary commit reset at the externally flipped address only."""
    family, index = key
    prior = checkpoint.adaptation
    families = dict(prior["families"])
    source = families.get(family)
    if source is not None:
        moments = ScaledMoments.from_payload(source)
        edit = np.zeros(moments.signed.shape, dtype=bool)
        edit.flat[index] = True
        families[family] = moments.reset(edit).to_payload(arrays=True)
    return replace(checkpoint.state, program=modified.program), {**prior, "families": families}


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


def _frontier(rows):
    ordered = sorted(rows, key=lambda row: (row["preservation_tv"], -row["repair_gain"], str(row["edits"])))
    frontier, best = [], -np.inf
    for row in ordered:
        if row["repair_gain"] > best + _GAIN_TOLERANCE:
            best = row["repair_gain"]
            frontier.append(row)
    return frontier


def _repair_neighborhood(assay, inputs, labels, region, baseline, inverse):
    elementary = [{"edits": [], **_measurement(baseline, baseline, labels, region)}]
    scores = assay.scores[:, None, :] + assay.score_jacobian
    predictions = _score_outcome(scores.transpose(1, 0, 2), labels)
    for index, key in enumerate(assay.parameters):
        state = tuple(values[index] for values in predictions)
        elementary.append({"edits": [key], **_measurement(state, baseline, labels, region)})
    helpful = sorted(
        (row for row in elementary[1:] if row["repair_gain"] > _GAIN_TOLERANCE),
        key=lambda row: (-row["repair_gain"], row["preservation_tv"], row["edits"]),
    )
    # Include the guaranteed repair, useful alternatives, and other involved families.
    keys = dict.fromkeys([inverse])
    for family in FAMILIES:
        chosen = [row["edits"][0] for row in helpful if row["edits"][0][0] == family][:2]
        keys.update(dict.fromkeys(chosen))
    for row in helpful:
        if len(keys) >= 8:
            break
        keys.update(dict.fromkeys(row["edits"]))
    if len(keys) < 8:
        for key in assay.parameters:
            keys.setdefault(key)
            if len(keys) == 8:
                break
    keys = tuple(keys)
    return {
        "elementary": elementary,
        "elementary_frontier": _frontier(elementary),
        "subcube_keys": keys,
        "subcube": enumerate_subcube(assay.trainer.snapshot()[0], inputs, labels, keys, repair_region=region),
    }


def _run(label, start, reference, inputs, labels, region, key, *, passes, output, prior=None, capture_neighborhood=True):
    state, adaptation = (None, None) if prior is None else _retained_state(prior, start, key)
    learner = trainer_for(start, threshold=2, state=state, adaptation=adaptation)
    baseline = _score_outcome(learner.forward(inputs).head.scores, labels)
    original_state = learner.snapshot(), _adaptation_fingerprint(learner)
    if original_state[0][0] != start:
        raise AssertionError("optimizer initialization modified the damaged executable")
    initial = _measurement(baseline, baseline, labels, region)
    if initial["repair_errors"] != int(region.sum()) or not region.any() or region.all():
        raise AssertionError("the verified change must create a nonempty and local repair region")
    guide_scores = trainer_for(reference, threshold=2).forward(inputs).head.scores
    known = _measurement(_score_outcome(guide_scores, labels), baseline, labels, region)
    if known["repair_errors"] or known["preservation_new_errors"]:
        raise AssertionError("the constructive inverse did not restore the original behavior")
    if flip_model(start, [key]) != reference:
        raise AssertionError("the constructive repair is not that executable bit flip")
    assay = Interventions(learner, inputs, labels)
    neighborhood = _repair_neighborhood(assay, inputs, labels, region, baseline, key) if capture_neighborhood else None
    if (learner.snapshot(), _adaptation_fingerprint(learner)) != original_state:
        raise AssertionError("read-only repair neighborhoods modified the executable or optimizer")

    trajectory = [{"update": 0, "examples": 0, "committed": 0, "cumulative_committed": 0,
                   "known_inverse_committed": False, "known_inverse_active": False,
                   "training_cpu_seconds": 0.0, **initial}]
    cpu = 0.0
    clock_start = perf_counter()
    cumulative = 0
    first_full_repair = first_inverse = first_exact = None
    known_active = False
    for number in range(1, passes + 1):
        begin = process_time()
        update = learner.step((inputs, labels))
        cpu += process_time() - begin
        flips = {name: np.flatnonzero(fit.accepted).tolist() for name, fit in update.entries.items()}
        hit = key[1] in flips[key[0]]
        repair_fit = update.entries[key[0]]
        bank_evidence, output_evidence = update.evidence
        current = dict(zip(FAMILIES, (*bank_evidence, output_evidence), strict=True))[key[0]]
        opposing = float(np.ldexp(np.float64(repair_fit.opposing.flat[key[1]]), int(current.exponent.flat[key[1]])))
        known_active ^= hit
        committed = sum(map(len, flips.values()))
        cumulative += committed
        outcome = _measurement(_score_outcome(learner.forward(inputs).head.scores, labels), baseline, labels, region)
        if first_inverse is None and hit:
            first_inverse = number
        if first_full_repair is None and not outcome["repair_errors"]:
            first_full_repair = number
        if first_exact is None and cumulative and known_active and learner.snapshot()[0] == reference:
            first_exact = number
        trajectory.append({
            "update": number, "examples": number * len(labels), "committed": committed, "cumulative_committed": cumulative,
            "known_inverse_committed": hit, "known_inverse_active": known_active,
            "known_address_current_opposition": opposing,
            "known_address_support_before_commit": float(repair_fit.support.flat[key[1]]),
            "committed_entries": flips, "training_cpu_seconds": cpu, **outcome,
        })

    origin = output / f"{label}-starting.json"
    target = output / f"{label}-constructive.json"
    endpoint = output / f"{label}-final.npz"
    configuration = {"case": label, "policy": "statistical", "threshold": 2, "retained": prior is not None}
    metadata = {"repair_examples": np.flatnonzero(region).tolist(), "target_labels": labels.tolist(),
                "constructive_edit": key, "passes": passes}
    save_model(start, origin)
    save_model(reference, target)
    save_checkpoint(endpoint, learner, configuration, {"domain_examples": len(labels)}, metadata, trajectory)
    return {
        "configuration": configuration, **metadata,
        "starting_model": str(origin), "constructive_model": str(target), "final_checkpoint": str(endpoint),
        "known_repair": known, "frozen_neighborhood": neighborhood, "trajectory": trajectory,
        "first_behavioral_repair_update": first_full_repair,
        "first_known_inverse_commit_update": first_inverse, "first_exact_executable_update": first_exact,
        "elapsed_seconds": perf_counter() - clock_start,
    }


def run_suite(output, destination, passes, learned_checkpoint=None):
    destination.mkdir(parents=True, exist_ok=True)
    task = tasks()["teacher"]
    inputs, labels, teacher = task.inputs, task.targets, task.teacher
    records = []
    source = trainer_for(teacher, threshold=2)
    landscape = Interventions(source, inputs, labels)
    if not np.array_equal(landscape.scores.argmax(axis=1), labels):
        raise AssertionError("the teacher is not constructively verified")
    for family in FAMILIES:
        key, region, _ = plant(landscape, labels, family=family)
        start = flip_model(teacher, [key])
        records.append(_run("teacher-" + family.rsplit(".", 1)[-1], start, teacher, inputs, labels, region,
                            key, passes=passes, output=destination))
    key, region, changed = plant(landscape, labels, family="bank0.receiving", specification=True)
    revised = flip_model(teacher, [key])
    if not np.array_equal(trainer_for(revised, threshold=2).forward(inputs).head.scores.argmax(axis=1), changed):
        raise AssertionError("independent revised teacher evaluation differs from the specified target")
    records.append(_run("changed-specification", teacher, revised, inputs, changed, region,
                        key, passes=passes, output=destination))
    if learned_checkpoint is not None:
        checkpoint = load_checkpoint(learned_checkpoint)
        learned = checkpoint.model
        learned_assay = Interventions(trainer_for(learned, threshold=2), inputs, labels)
        key, region, _ = plant(learned_assay, labels, family="bank0.receiving")
        start = flip_model(learned, [key])
        records.append(_run("learned-cleared", start, learned, inputs, labels, region,
                            key, passes=passes, output=destination))
        records.append(_run("learned-retained", start, learned, inputs, labels, region,
                            key, passes=passes, output=destination, prior=checkpoint, capture_neighborhood=False))
    write_report(output, {"task": "teacher", "domain_examples": len(labels), "observation": "exhaustive",
                          "completed_domain_equivalents": passes,
                          "learned_checkpoint": str(learned_checkpoint) if learned_checkpoint is not None else None,
                          "runs": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=100)
    parser.add_argument("--learned", type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("provide a positive number of domain passes")
    run_suite(args.output, args.models_dir, args.passes, args.learned)


if __name__ == "__main__":
    main()
