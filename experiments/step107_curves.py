"""Archive Step 10.7 series and render the seed-42 methodological comparisons."""

import argparse
import gzip
import json
from pathlib import Path

from .step106_curves import _plot_rows, load_curves


RESULTS = Path("experiments/results")
FIGURES = Path("docs/reports/figures")
PRECISION_PANELS = (
    ("Precision with greedy", (
        ("f32-one-bounded-greedy-42", "One bank · FP32", "greedy"),
        ("f64-one-bounded-greedy-42", "One bank · FP64", "top-one"),
        ("f32-two-bounded-greedy-42", "Two banks · FP32", "greedy-decay"),
        ("f64-two-bounded-greedy-42", "Two banks · FP64", "top-one-conditional"),
    )),
    ("Allocation with FP32", (
        ("f32-one-bounded-greedy-42", "Greedy", "greedy"),
        ("f32-one-bounded-ranked-prefix-42", "Ranked prefix", "conditional"),
    )),
)
DEPTH_PANEL = ("Depth with greedy and FP32", (
    ("f32-two-bounded-greedy-42", "Two banks · bounded", "greedy-decay"),
    ("f32-two-full-greedy-42", "Two banks · full", "top-one-conditional"),
    ("f32-four-bounded-greedy-42", "Four banks · bounded", "greedy"),
    ("f32-four-full-greedy-42", "Four banks · full", "top-one"),
))


def _composition_panel(curves):
    """Use the credit rule common to the paired four-bank initialization panel."""
    for credit in ("bounded", "full"):
        base = f"f32-four-{credit}-greedy"
        cases = (
            (f"{base}-42", "Sequential · random", "independent"),
            (f"{base}-sequential-identity-42", "Sequential · identity", "greedy"),
            (f"{base}-residual-random-42", "XOR · random correction", "conditional"),
            (f"{base}-residual-zero-correction-42", "XOR · zero correction", "top-one"),
        )
        if all(name in curves and curves[name]["optimizer_updates"] == 540 for name, _, _ in cases):
            return f"Four-bank composition · {credit} credit", cases
    raise ValueError("need four matched 540-update composition arms under the same backward rule")


def _validate_panels(curves, panels):
    missing = [
        name for _, entries in panels for name, _, _ in entries
        if name not in curves or curves[name]["optimizer_updates"] != 540
    ]
    if missing:
        raise ValueError(f"missing complete 540-update figure cases: {', '.join(missing)}")


def _prefer_measured_wall(curves, alternatives):
    """Prefer the executed run to an equally long archive rebuilt from its final checkpoint."""
    for name, repeats in alternatives.items():
        candidates = [curves[name], *repeats]
        winner = max(range(len(candidates)), key=lambda index: (
            candidates[index]["optimizer_updates"],
            candidates[index]["wall_time_provenance"] == "monotonic_worker_elapsed",
        ))
        curves[name] = candidates.pop(winner)
        alternatives[name] = candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path,
                        help="learning archives; defaults to the Step 10.7 results directory")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--data-out", type=Path, default=RESULTS / "step107-curves.json.gz")
    parser.add_argument("--figure-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    paths = args.archives or sorted(args.results_dir.glob("step107-*.json.gz"))
    paths = [
        path for path in paths
        if path.resolve() != args.data_out.resolve() and path.name != "step107-curves.json.gz"
    ]
    archives, curves, alternatives = load_curves(paths)
    _prefer_measured_wall(curves, alternatives)
    try:
        depth_panels = (DEPTH_PANEL, _composition_panel(curves))
        _validate_panels(curves, (*PRECISION_PANELS, *depth_panels))
    except ValueError as error:
        parser.error(str(error))
    args.data_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.data_out, "wt", encoding="utf-8") as stream:
        json.dump({
            "format": "lrp-step107-curves-v1",
            "archives": archives,
            "runs": curves,
            "alternate_archived_runs": alternatives,
            "figures": {"precision_allocation": PRECISION_PANELS, "depth_composition": depth_panels},
        }, stream, separators=(",", ":"), allow_nan=False)
    _plot_rows(curves, PRECISION_PANELS, "Numerical precision and mixer allocation · seed 42",
               args.figure_dir / "step107-precision-allocation.png")
    _plot_rows(curves, depth_panels, "Deep credit and computational composition · seed 42",
               args.figure_dir / "step107-depth-composition.png")


if __name__ == "__main__":
    main()
