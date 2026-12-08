"""Compare credit on frozen MNIST and time packed signed arithmetic against scalar."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import process_time

from lrp.architecture import load_model
from lrp.bitvectors import batch_mask
from lrp.coherence_study import compare_frozen_credit
from lrp.graded_credit import GradedCreditMetrics, graded_credit, weight_at
from lrp.program import Cell, Program, forward

from .mnist import prepare, write_report


def _or_dag(width, depth):
    cells = [Cell(2, (0,)) for _ in range(width)]
    for layer in range(1, depth):
        start = 1 + (layer - 1) * width
        for position in range(width):
            sources = tuple(start + (position + offset) % width for offset in range(min(3, width)))
            table = (1 << (1 << len(sources))) - 2
            cells.append(Cell(table, sources))
    return Program(1, tuple(cells), tuple(range(1 + (depth - 1) * width, 1 + depth * width)))


def _scalar_or_credit(program, targets, size):
    # Inputs are all zero, so OR has positive sensitivity on each distinct operand.
    credit = [[0] * size for _ in range(program.n_inputs + len(program.cells))]
    for output, target in zip(program.outputs, targets, strict=True):
        for row in range(size):
            credit[output][row] += 2 * ((target >> row) & 1) - 1
    for signal in range(len(credit) - 1, 0, -1):
        for source in program.cells[signal - 1].sources:
            for row in range(size):
                credit[source][row] += credit[signal][row]
    return credit


def _seconds(function):
    times = []
    for _ in range(5):
        started = process_time()
        function()
        times.append(process_time() - started)
    return median(times)


def synthetic_timings():
    results = []
    for size in (128, 512, 1024):
        for width in (1, 8, 32):
            for depth in (1, 4, 8):
                program = _or_dag(width, depth)
                trace = forward(program, (0,), size)
                rng = Random(910)
                targets = tuple(rng.getrandbits(size) for _ in program.outputs)
                mask = batch_mask(size)
                metrics = GradedCreditMetrics()
                packed = graded_credit(program, trace, targets, size, mask, mode="signed-raw", metrics=metrics)
                scalar = _scalar_or_credit(program, targets, size)
                for expected, weight in zip(scalar, packed.weights, strict=True):
                    assert expected == [weight_at(weight, row) for row in range(size)]
                results.append({
                    "rows": size, "width_and_input_fanout": width, "depth": depth,
                    "scalar_cpu_seconds": _seconds(lambda: _scalar_or_credit(program, targets, size)),
                    "packed_cpu_seconds": _seconds(
                        lambda: graded_credit(program, trace, targets, size, mask, mode="signed-raw")
                    ),
                    "packed_normalized_cpu_seconds": _seconds(
                        lambda: graded_credit(program, trace, targets, size, mask, mode="signed-normalized")
                    ),
                    "peak_count_planes": metrics.peak_count_planes,
                    "peak_credit": metrics.peak_abs_credit,
                    "peak_path_mass": metrics.peak_path_mass,
                })
    return results


def _one_port(model):
    cells = tuple(
        replace(cell, candidate_pairs=(cell.candidate_pairs[0],) + (None,) * (len(cell.sources) - 1),
                selectors=cell.selectors & 1, routing_trainable=True)
        if isinstance(cell, Cell) and cell.candidate_pairs and cell.candidate_pairs[0] else cell
        for cell in model.program.cells
    )
    return replace(model, program=replace(model.program, cells=cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-models", type=Path, nargs="+")
    parser.add_argument("--conditional-models", type=Path, nargs="+")
    parser.add_argument("--hierarchy-models", type=Path, nargs="+")
    parser.add_argument("--hierarchy-initial", action="store_true", help="probe the four seed-42 fixed-route starts")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    if args.synthetic:
        result["synthetic"] = synthetic_timings()
    if args.frozen_models or args.conditional_models or args.hierarchy_models or args.hierarchy_initial:
        data = prepare(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                       train_limit=512, validation_limit=1)
        inputs, labels = data.train[0]
    if args.frozen_models:
        result["frozen_credit"] = {
            str(path): compare_frozen_credit(load_model(path), inputs, labels)
            for path in args.frozen_models
        }
        result["frozen_model_sha256"] = {
            str(path): sha256(path.read_bytes()).hexdigest() for path in args.frozen_models
        }
    if args.conditional_models:
        from lrp.coherence_study import _credit, _prepare
        from lrp.coherent_diagnostics import compare_coherent_proposals, conditional_opportunities
        from lrp.optimization import initialize_state

        result["conditional"] = {}
        for path in args.conditional_models:
            model = _one_port(load_model(path))
            state = initialize_state(model.program, model.program.trainable_signals)
            cache, trace, targets, masks = _prepare(model, inputs, labels, "multiclass", 32)
            preferences, weights, _ = _credit(model, trace, targets, masks, len(labels), cache, "consensus")
            result["conditional"][str(path)] = {
                "pressure": "zero; executable archives do not store optimizer pressure",
                "opportunities": conditional_opportunities(
                    state, trace, preferences, len(labels), 32, weights=weights,
                ),
                "updates": compare_coherent_proposals(
                    model, state, inputs, labels, trace, preferences, 32, weights=weights, max_isolated=8,
                ),
            }
    if args.hierarchy_models:
        from lrp.hierarchy import hierarchy_probe

        result["hierarchy"] = {
            str(path): hierarchy_probe(load_model(path), inputs, labels)
            for path in args.hierarchy_models
        }
    if args.hierarchy_initial:
        from lrp.composition import build_composition
        from lrp.hierarchy import hierarchy_probe

        from .step09_learning import condition_catalog

        result["hierarchy_initial"] = {}
        catalog = condition_catalog()
        for name in ("body4-consensus", "body4-banks", "body8-consensus", "body8-banks"):
            condition = catalog[name]
            model = build_composition(
                784, condition.hidden_widths, 10, condition.votes_per_class, condition.model_seed,
                state=condition.state_pool, routing=condition.routing, arity=condition.arity,
                head_arity=condition.head_arity, operand_policy=condition.operand_policy,
                route_ports=condition.route_ports,
            )
            result["hierarchy_initial"][name] = hierarchy_probe(model, inputs, labels)
    if not result:
        parser.error("choose --synthetic or at least one frozen-state probe")
    write_report(args.output, result)


if __name__ == "__main__":
    main()
