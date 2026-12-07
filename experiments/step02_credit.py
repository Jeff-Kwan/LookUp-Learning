"""Measure exact cost agreement and coordination on bounded Step 2 diagnostics."""

import argparse
import json
import platform
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import tracemalloc

from lrp import Cell, Program, batch_mask, forward, hamming_loss, truth_table_inputs
from lrp.credit import individual_credit, intervention_forward, inverse_credit, reverse_credit


def full_tree(depth, rng):
    """Build a full ternary tree with reusable fixed external inputs."""
    signals = [0, 1, 2] * (3 ** (depth - 1))
    cells = []
    for _ in range(depth):
        next_layer = []
        for start in range(0, len(signals), 3):
            next_layer.append(3 + len(cells))
            cells.append(Cell(rng.randrange(256), tuple(signals[start:start + 3])))
        signals = next_layer
    return Program(3, tuple(cells), (signals[0],))


def measure(operation):
    samples = []
    for _ in range(3):
        start = perf_counter()
        operation()
        samples.append(perf_counter() - start)
    tracemalloc.start()
    result = operation()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, {"median_seconds": median(samples), "traced_peak_bytes": peak}


def scaling(seed, batch_size):
    rng = Random(seed)
    inputs = tuple(rng.getrandbits(batch_size) for _ in range(3))
    target, observed = (rng.getrandbits(batch_size) for _ in range(2))
    rows = []
    for depth in range(1, 6):
        program = full_tree(depth, rng)
        arguments = (program, inputs, target, batch_size, observed)
        oracle, oracle_stats = measure(lambda: individual_credit(*arguments))
        reverse, reverse_stats = measure(lambda: reverse_credit(*arguments))
        if oracle != reverse:
            raise RuntimeError("reverse cost masks disagree with intervention")
        n = len(program.cells)
        # One LUT uses three complements and sixteen ANDs, then one OR per set table entry.
        lut_ops = [19 + cell.table.bit_count() for cell in program.cells]
        oracle_stats["packed_lut_evaluations"] = 2 * n * (n - 1)
        oracle_stats["estimated_packed_bitwise_ops"] = 2 * (n - 1) * sum(lut_ops) + 4 * n
        reverse_stats["packed_lut_evaluations"] = n + 2 * (n - 1)
        reverse_stats["estimated_packed_bitwise_ops"] = sum(lut_ops) + 3 + sum(
            2 * (lut_ops[index] + 4) * sum(source >= 3 for source in cell.sources)
            for index, cell in enumerate(program.cells)
        )
        rows.append({
            "depth": depth,
            "cells": n,
            "observed": observed.bit_count(),
            "agreeing_cost_masks": 2 * n,
            "oracle": oracle_stats,
            "reverse": reverse_stats,
        })
    return rows


def coordinate(seed):
    from lrp.joint import joint_credit, relational_credit

    rng = Random(seed)
    inputs = truth_table_inputs(3)
    batch_size = 8
    observed = batch_mask(batch_size)
    cut = (3, 4, 5)
    fixed = tuple(Cell(0, (0, 1, 2)) for _ in cut)
    cases = [
        ("AND", 0x88, observed),
        ("XOR", 0x66, observed),
        ("majority", 0xE8, observed),
        ("multiplexer", 0xCA, observed),
        ("constant", 0, observed),
    ]
    rows = []
    for name, table, target in cases:
        program = Program(3, (*fixed, Cell(table, cut)), (6,))
        rows.append(coordination_row(program, name, inputs, target, cut, observed))
    for trial in range(16):
        program = Program(
            3,
            (
                *(Cell(rng.randrange(256), (0, 1, 2)) for _ in cut),
                Cell(rng.randrange(256), (3, 4, 0)),
                Cell(rng.randrange(256), (6, 5, 1)),
            ),
            (7,),
        )
        rows.append(coordination_row(
            program, f"random-{trial}", inputs, rng.randrange(256), cut, rng.randrange(1, 256)
        ))
    return rows


def coordination_row(program, name, inputs, target, cut, observed):
    from lrp.joint import joint_credit, relational_credit

    batch_size = 8
    arguments = (program, inputs, target, batch_size)
    original = forward(program, inputs, batch_size)
    exact = joint_credit(*arguments, cut, observed)
    relational = relational_credit(*arguments, cut, observed)
    if (exact.loss, exact.distance) != (relational.loss, relational.distance):
        raise RuntimeError("relational objective disagrees with enumeration")
    independent = individual_credit(*arguments, observed, cells=cut)
    inverse = inverse_credit(*arguments, observed)
    preferences = {
        "independent": {i: (item.wants_zero, item.wants_one) for i, item in independent.items()},
        "inverse": inverse.targets,
        "relational": dict(zip(cut, zip(relational.wants_zero, relational.wants_one))),
    }
    methods = {}
    for method, targets in preferences.items():
        overrides = {}
        unsupervised = 0
        for index in cut:
            zero, one = targets.get(index, (0, 0))
            overrides[index] = (original[index] & ~zero) | one
            unsupervised += (observed & ~(zero | one)).bit_count()
        predicted = intervention_forward(program, inputs, batch_size, overrides)[program.outputs[0]]
        loss = hamming_loss(predicted, target, batch_size, observed)
        distance = sum(((value ^ original[i]) & observed).bit_count() for i, value in overrides.items())
        methods[method] = {
            "loss": loss,
            "distance": distance,
            "unsupervised_pairs": unsupervised,
            "objective_regret": (len(cut) + 1) * (loss - exact.loss) + distance - exact.distance,
        }
    return {
        "case": name,
        "observed": observed.bit_count(),
        "initial_loss": hamming_loss(original[program.outputs[0]], target, batch_size, observed),
        "joint_loss": exact.loss,
        "joint_distance": exact.distance,
        "joint_ambiguous_rows": sum(count > 1 for count in exact.optimal_counts),
        "evaluated_assignments": exact.evaluated_assignments,
        "inverse_ambiguous_requests": inverse.ambiguous,
        "inverse_impossible_requests": inverse.impossible,
        "methods": methods,
    }


def realizability():
    from lrp.joint import joint_credit
    from lrp.learning import fit_updates, parameter_oracle

    # The hidden LUT observes x0 only, but the desired output is x1.
    program = Program(2, (Cell(0, (0, 0, 0)), Cell(0xAA, (2, 0, 0))), (3,))
    inputs = truth_table_inputs(2)
    target = inputs[1]
    trace = forward(program, inputs, 4)
    exact = joint_credit(program, inputs, target, 4, (2,))
    proposal = fit_updates(
        program, trace, 4, target, {2: (exact.wants_zero[0], exact.wants_one[0])}
    )
    oracle = parameter_oracle(program, inputs, 4, target, (2,))
    return {
        "activation_intervention_loss": exact.loss,
        "local_fitting_error": proposal.minimum_local_error,
        "supervised_pairs": proposal.supervised_pairs,
        "contradictory_labels": proposal.contradictory_labels,
        "changed_entries": proposal.changed_entries,
        "initial_loss": proposal.before_loss,
        "actual_loss": proposal.loss,
        "parameter_oracle_loss": oracle.loss,
        "evaluated_configurations": oracle.evaluated_configurations,
    }



def parameter_diagnostics():
    from lrp.joint import joint_credit
    from lrp.learning import fit_updates, parameter_oracle

    rows = []
    cases = [
        (name, Program(
            1, (Cell(0, (0, 0, 0)), Cell(0, (0, 0, 0)), Cell(table, (1, 2, 0))), (3,)
        ), 0b11)
        for name, table in (("AND", 0x88), ("XOR", 0x66), ("constant", 0x00))
    ]
    # A frozen-trace proposal with conflicting local labels and negative oracle-relative gain.
    cases.append((
        "negative gain",
        Program(4, (Cell(0xDC, (0, 1, 2)), Cell(0x6A, (1, 2, 3)), Cell(0x91, (4, 5, 0))), (6,)),
        0xA653,
    ))
    for name, program, target in cases:
        inputs = truth_table_inputs(program.n_inputs)
        batch_size = 1 << program.n_inputs
        cut = (program.n_inputs, program.n_inputs + 1)
        trace = forward(program, inputs, batch_size)
        individual = individual_credit(program, inputs, target, batch_size, cells=cut)
        joint = joint_credit(program, inputs, target, batch_size, cut)
        oracle = parameter_oracle(program, inputs, batch_size, target, cut)
        methods = {
            "independent": {index: (cost.wants_zero, cost.wants_one) for index, cost in individual.items()},
            "inverse": {
                index: masks for index, masks in inverse_credit(program, inputs, target, batch_size).targets.items()
                if index in cut
            },
            "joint": dict(zip(cut, zip(joint.wants_zero, joint.wants_one))),
        }
        outcomes = {}
        for method, masks in methods.items():
            update = fit_updates(program, trace, batch_size, target, masks)
            available = update.before_loss - oracle.loss
            outcomes[method] = {
                "local_error": update.minimum_local_error,
                "supervised_pairs": update.supervised_pairs,
                "changed_entries": update.changed_entries,
                "changed_cells": update.changed_cells,
                "candidate_loss": update.loss,
                "eta": (update.before_loss - update.loss) / available if available > 0 else None,
            }
        rows.append({
            "case": name,
            "neighborhood": cut,
            "before_loss": hamming_loss(trace[program.outputs[0]], target, batch_size),
            "oracle_loss": oracle.loss,
            "configurations": oracle.evaluated_configurations,
            "methods": outcomes,
        })

    parity = Program(4, (Cell(0, (0, 1, 2)), Cell(0, (4, 3, 3))), (5,))
    inputs = truth_table_inputs(4)
    targets = inputs[0] ^ inputs[1] ^ inputs[2] ^ inputs[3]
    direct = parameter_oracle(parity, inputs, 16, targets, (4, 5))
    factored = parameter_oracle(parity, inputs, 16, targets, (4, 5), fit_output=True)
    if direct.loss != factored.loss or direct.loss != 0:
        raise RuntimeError("exact readout fitting disagrees with exhaustive parity search")
    rows.append({
        "case": "four-bit parity",
        "neighborhood": (4, 5),
        "oracle_loss": direct.loss,
        "configurations": direct.evaluated_configurations,
        "readout_fit_configurations": factored.evaluated_configurations,
    })
    return rows


def reconvergence():
    # Each identity path is sensitive in isolation. Their shared source is not.
    program = Program(
        1, (
            Cell(0xAA, (0, 0, 0)), Cell(0xAA, (1, 0, 0)),
            Cell(0xAA, (1, 0, 0)), Cell(0x66, (2, 3, 0)),
        ), (4,)
    )
    arguments = (program, truth_table_inputs(1), 0b11, 2)
    credit = individual_credit(*arguments, cells=(1, 2, 3))
    try:
        reverse_credit(*arguments)
    except ValueError:
        rejected = True
    else:
        raise RuntimeError("reverse propagation accepted reconvergence")
    return {
        "shared_signal_costs": [credit[1].error_zero, credit[1].error_one],
        "branch_costs": [[credit[index].error_zero, credit[index].error_one] for index in (2, 3)],
        "reverse_rejected": rejected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the same JSON to this path")
    parser.add_argument("--scaling-only", action="store_true")
    args = parser.parse_args()
    seed = 5832
    data = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seed": seed,
        "batch_size": 128,
        "scaling": scaling(seed, 128),
    }
    if not args.scaling_only:
        data["coordination"] = coordinate(seed)
        data["reconvergence"] = reconvergence()
        data["realizability"] = realizability()
        data["parameter_diagnostics"] = parameter_diagnostics()
    result = json.dumps(data, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
