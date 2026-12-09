"""Replay ordinary trajectories with paired, read-only behavioral histories."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .io import write_report
from .step123_diagnostics import _adaptation_fingerprint
from .step125_replay import _agreement, freeze_proposal
from .step126_geometry import Interventions, total_variation
from .step126_learning import partition, schedule, trainer_for
from .step127_behavior import behavioral_wish
from .step127_learning import Condition, _fork, _start


_TOLERANCE = 1e-12


def _statistics(geom, selected, support, indices, outside, withheld, fit_gain, beyond_gain, region=None):
    edits = [key for key, flag in zip(geom.parameters, selected, strict=True) if flag]
    candidate = geom.apply(edits)
    gain = geom.loss - candidate.loss
    tv = total_variation(geom.probabilities, candidate.probabilities)
    result = {
        "selected": len(edits), "selected_keys": edits,
        "fitting_useful": int((selected & (fit_gain > _TOLERANCE)).sum()),
        "separate_useful": int((selected & (beyond_gain > _TOLERANCE)).sum()) if len(outside) else None,
        "separate_harmful": int((selected & (beyond_gain < -_TOLERANCE)).sum()) if len(outside) else None,
        "fitting_gain": float(gain[indices].mean()),
        "fitting_isolated_sum": float(fit_gain[selected].sum()),
        "full_gain": float(gain.mean()), "displacement": float(tv.mean()),
        "separate_gain": float(gain[outside].mean()) if len(outside) else None,
        "separate_isolated_sum": float(beyond_gain[selected].sum()) if len(outside) else None,
        "support_vs_current_exact_gain": _agreement(support, fit_gain),
        "support_vs_separate_exact_gain": _agreement(support, beyond_gain) if len(outside) else None,
    }
    if region is not None:
        result["repair_gain"] = float(gain[region].mean())
        result["preservation_tv"] = float(tv[~region].mean())
        baseline = geom.scores.argmax(axis=1)
        labels = geom.targets.argmax(axis=1)
        result["preservation_new_errors"] = int(((baseline == labels) & (candidate.scores.argmax(axis=1) != labels)
                                                 & ~region).sum())
    if len(withheld):
        withheld_gain = -geom.loss_jacobian[withheld].mean(axis=0)
        result["withheld_gain"] = float(gain[withheld].mean())
        result["withheld_harmful"] = int((selected & (withheld_gain < -_TOLERANCE)).sum())
        result["support_vs_withheld_exact_gain"] = _agreement(support, withheld_gain)
    return result


def assay(case, results, exposures):
    task, start, state, _, repair, origin = _start(case, results)
    learner = trainer_for(start, case.threshold, state=state)
    _, withheld = partition(task, case.regime)
    patterns, representatives, inverse = np.unique(task.inputs, axis=0, return_index=True, return_inverse=True)
    shape = len(patterns), case.width
    signed, squares = np.zeros(shape), np.zeros(shape)
    persistent_signed, persistent_squares = np.zeros(shape), np.zeros(shape)
    records = []
    for exposure in range(1, exposures + 1):
        batches = schedule(task, case.regime, origin + exposure)
        for batch, indices in enumerate(batches):
            geom = Interventions(learner, task.inputs, task.targets)
            fingerprint = _adaptation_fingerprint(learner)
            exact = behavioral_wish(geom)[indices]
            for history, moment in ((signed, exact), (persistent_signed, exact),
                                    (squares, np.square(exact)), (persistent_squares, np.square(exact))):
                np.add.at(history, inverse[indices], moment)
            if exposure in (1, 2, 5, 10, exposures) and batch == 0:
                fitting = task.inputs[indices], task.targets[indices]
                frozen = freeze_proposal(learner, fitting)
                ordinary = np.concatenate([frozen[key].eligible.ravel() for key in geom.family_slices])
                support = np.concatenate([frozen[key].advanced.support().ravel() for key in geom.family_slices])
                current = np.concatenate([frozen[key].current.signed.ravel() for key in geom.family_slices])
                delta = geom.hidden_delta[representatives]
                hidden = geom.family_slices["head"].start
                def reconstruct(first, second):
                    m = (first[:, geom.units[:hidden]] * delta[:, :hidden]).sum(axis=0)
                    q = (second[:, geom.units[:hidden]] * np.square(delta[:, :hidden])).sum(axis=0)
                    score = np.divide(m, np.sqrt(q), out=np.zeros_like(m), where=q > 0)
                    return np.r_[score, support[hidden:]]
                behavioral = reconstruct(signed, squares)
                changing_context = reconstruct(persistent_signed, persistent_squares)
                fit_gain = -geom.loss_jacobian[indices].mean(axis=0)
                outside = np.setdiff1d(np.arange(len(task.targets)), indices)
                beyond_gain = -geom.loss_jacobian[outside].mean(axis=0) if len(outside) else None
                selectors = {
                    "independent_parameter_histories": (ordinary, support),
                    "behavioral_reset_when_actual_module_commits": ((behavioral >= case.threshold) & (current > 0), behavioral),
                    "behavioral_never_reset_diagnostic": ((changing_context >= case.threshold) & (current > 0), changing_context),
                }
                records.append({
                    "exposure": exposure, "fit_examples": indices.tolist(), "separate_examples": outside.tolist(),
                    "withheld_examples": withheld.tolist(),
                    "current_exact_isolated_benefits": int((fit_gain > _TOLERANCE).sum()),
                    "independent_versus_behavioral_hidden_support_disagreement": int(
                        (np.abs(behavioral[:hidden] - support[:hidden]) > 1e-6).sum()),
                    "behavioral_vs_persistent_hidden_support_disagreement": int(
                        (np.abs(changing_context[:hidden] - behavioral[:hidden]) > 1e-6).sum()),
                    "streams": {name: _statistics(geom, mask, h, indices, outside, withheld, fit_gain, beyond_gain,
                                                   repair[0] if repair else None)
                                for name, (mask, h) in selectors.items()},
                })
            if fingerprint != _adaptation_fingerprint(learner):
                raise AssertionError("read-only history comparison modified the executable's optimizer")
            update = learner.step((task.inputs[indices], task.targets[indices]))
            edited = [geom.index[(key, int(pos))] for key, entry in update.entries.items()
                      for pos in np.flatnonzero(entry.accepted)]
            modules = np.unique(geom.units[edited])
            signed[:, modules] = 0
            squares[:, modules] = 0
    return {"condition": case.name, "origin": origin, "regime": case.regime, "source": case.source, "assays": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--exposures", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    teacher = _fork("teacher-e100", "teacher", 32, 42, 100)
    triangle = _fork("triangle-e100", "triangle", 64, 43, 100)
    views = [replace(case, retain=False) for case in (teacher, triangle)]
    views.extend([Condition("teacher-subsampled", "teacher", 32, 42, regime="incomplete"),
                  Condition("triangle-shuffled", "triangle", 64, 43, regime="stochastic"),
                  Condition("changed-specification", "teacher", 8, 42, repair="changed-specification")])
    if args.exposures < 1:
        parser.error("exposures must be positive")
    write_report(args.output, {
        "protocol": "Ordinary fresh-history simultaneous trajectory, shadow histories follow the same actual programs.",
        "cases": [assay(case, args.results, args.exposures) for case in views],
    })


if __name__ == "__main__":
    main()
