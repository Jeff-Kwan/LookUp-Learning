"""Measure DAG credit agreement, update quality, and backward work."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter, process_time

from lrp import Cell, Program, batch_mask, fit_lut, forward, truth_table_inputs
from lrp.credit import intervention_forward
from lrp.dag_credit import CreditWork, consensus_credit, fit_signed_lut, signed_credit
from lrp.dag_oracle import exact_credit
from lrp.learning import replace_tables
from lrp.lut import _pattern_masks


def graph_metadata(program):
    """Describe the structurally active graph, independent of LUT semantics."""
    active = set(program.outputs)
    depths = [0] * program.n_inputs
    for cell in program.cells:
        depths.append(1 + max(depths[source] for source in cell.sources))
    fanout = Counter()
    for i in reversed(range(program.n_inputs, len(depths))):
        if i in active:
            sources = set(program.cells[i - program.n_inputs].sources)
            active.update(sources)
            fanout.update(sources)
    return {
        "available_cells": len(program.cells),
        "active_cells": sum(i >= program.n_inputs for i in active),
        "output_count": len(program.outputs),
        "depth": max((depths[i] for i in program.outputs), default=0),
        "active_cell_fanout": dict(Counter(fanout[i] for i in active if i >= program.n_inputs)),
    }, depths, active


def loss(program, trace, targets, observations):
    return sum(
        ((trace[output] ^ target) & observed).bit_count()
        for output, target, observed in zip(program.outputs, targets, observations, strict=True)
    )


def fit(program, inputs, trace, targets, observations, batch_size, credits, packed=False):
    """Compare simultaneous fits from the same frozen forward trace."""
    tables = {}
    entries = changed_entries = 0
    full_mask = batch_mask(batch_size)
    for i, cell in enumerate(program.cells, program.n_inputs):
        a, b, c = (trace[source] for source in cell.sources)
        if packed:
            wants_zero, wants_one = credits[i]
            table, _ = fit_lut(a, b, c, wants_zero, wants_one, cell.table, full_mask)
            entries += sum(
                (pattern & wants_zero).bit_count() != (pattern & wants_one).bit_count()
                for pattern in _pattern_masks(a, b, c, full_mask)
            )
        else:
            table, evidence = fit_signed_lut(a, b, c, credits[i], cell.table, batch_size)
            entries += sum(value != 0 for value in evidence)
        if table != cell.table:
            tables[i] = table
            changed_entries += (table ^ cell.table).bit_count()
    candidate = replace_tables(program, tables)
    return {
        "entries_with_evidence": entries,
        "changed_entries": changed_entries,
        "changed_cells": len(tables),
        "candidate_loss": loss(program, forward(candidate, inputs, batch_size), targets, observations),
    }


def sign(value):
    return (value > 0) - (value < 0)


def agreement(expected, estimated):
    exact = [value for vector in expected for value in vector]
    approximate = [value for vector in estimated for value in vector]
    paired = tuple(zip(exact, approximate, strict=True))
    return {
        "pairs": len(paired),
        "exact_nonzero": sum(a != 0 for a in exact),
        "estimated_nonzero": sum(b != 0 for b in approximate),
        "magnitude_and_sign_agreement": sum(a == b for a, b in paired),
        "direction_agreement": sum(sign(a) == sign(b) for a, b in paired),
        "informative_direction_agreement": sum(a != 0 and sign(a) == sign(b) for a, b in paired),
        "false_credit": sum(a == 0 and b != 0 for a, b in paired),
        "missing_credit": sum(a != 0 and b == 0 for a, b in paired),
        "opposite_direction": sum(a * b < 0 for a, b in paired),
        "estimated_magnitudes": dict(Counter(map(abs, approximate))),
        "estimated_positive": sum(value > 0 for value in approximate),
        "estimated_negative": sum(value < 0 for value in approximate),
    }


def intervention_case(name, program, inputs, targets, batch_size, observations):
    trace = forward(program, inputs, batch_size)
    exact_work, signed_work, consensus_work = CreditWork(), CreditWork(), CreditWork()
    exact = exact_credit(program, inputs, targets, batch_size, observations, work=exact_work)
    signed = signed_credit(program, trace, targets, batch_size, observations, work=signed_work)
    consensus = consensus_credit(program, trace, targets, batch_size, observations, work=consensus_work)
    consensus_int = {
        i: tuple(((one >> row) & 1) - ((zero >> row) & 1) for row in range(batch_size))
        for i, (zero, one) in enumerate(consensus)
    }
    metadata, depths, active = graph_metadata(program)
    hidden = [i for i in exact if i in active and i not in program.outputs]
    # Avoid counting rows supervised by no output as trivially correct.
    observed = 0
    for mask in observations:
        observed |= mask
    labeled_rows = [j for j in range(batch_size) if observed & (1 << j)]
    reference = [tuple(exact[i][j] for j in labeled_rows) for i in hidden]
    by_method = {}
    for method, vectors, work in (
        ("signed", signed, signed_work), ("consensus", consensus_int, consensus_work)
    ):
        by_method[method] = {
            "hidden_agreement": agreement(reference, [tuple(vectors[i][j] for j in labeled_rows) for i in hidden]),
            "work": asdict(work),
            "fit": fit(program, inputs, trace, targets, observations, batch_size,
                       consensus if method == "consensus" else vectors, packed=method == "consensus"),
        }
    by_depth = {}
    for depth in sorted({depths[i] for i in hidden}):
        values = [signed[i][j] for i in hidden if depths[i] == depth for j in labeled_rows]
        by_depth[depth] = {
            "pairs": len(values),
            "positive": sum(value > 0 for value in values),
            "negative": sum(value < 0 for value in values),
            "max_abs": max(map(abs, values), default=0),
        }
    return {
        "case": name,
        **metadata,
        "observed_pairs": sum(mask.bit_count() for mask in observations),
        "initial_loss": loss(program, trace, targets, observations),
        "exact_magnitudes": dict(Counter(abs(value) for vector in reference for value in vector)),
        "exact_fit": fit(program, inputs, trace, targets, observations, batch_size, exact),
        "exact_work": asdict(exact_work),
        "methods": by_method,
        "signed_by_depth": by_depth,
        "first_cell_credit": {
            "exact": exact[program.n_inputs],
            "signed": signed[program.n_inputs],
            "consensus": consensus_int[program.n_inputs],
        },
    }


def small_diagnostics(rng):
    root = Cell(0, (0, 0, 0))
    identity = Cell(0xAA, (1, 0, 0))
    fanout = Program(1, (root, identity, identity, identity), (2, 3, 4))
    for name, targets in (
        ("ordinary unanimous fanout", (3, 3, 3)),
        ("unequal conflict", (3, 3, 0)),
        ("equal conflict", (3, 0, 0)),
    ):
        observed = (3, 3, 0) if name == "equal conflict" else (3, 3, 3)
        yield intervention_case(name, fanout, (2,), targets, 2, observed)
    for name, table in (("reconvergent XOR", 0x66), ("reconvergent AND", 0x88)):
        program = Program(1, (root, identity, identity, Cell(table, (2, 3, 0))), (4,))
        yield intervention_case(name, program, (2,), (3,), 2, (3,))

    for trial in range(30):
        count = (6, 9, 12)[trial % 3]
        span = (4, 6, count + 4)[(trial // 3) % 3]
        cells = tuple(
            Cell(rng.randrange(256), tuple(rng.sample(range(max(0, i - span), i), 3)))
            for i in range(4, 4 + count)
        )
        program = Program(4, cells, (4 + count // 2, 4 + count - 2, 4 + count - 1))
        inputs = tuple(rng.getrandbits(64) for _ in range(4))
        targets = tuple(rng.getrandbits(64) for _ in program.outputs)
        masks = tuple(rng.getrandbits(64) for _ in program.outputs)
        row = intervention_case(f"random-{trial}", program, inputs, targets, 64, masks)
        row["source_window"] = span
        yield row


def large_magnitude():
    """Stress unbounded arithmetic on a fully reconvergent OR network."""
    cells = [Cell(0, (0, 0, 0)), Cell(0, (0, 0, 0)), Cell(0, (0, 0, 0))]
    for _ in range(42):
        sources = tuple(range(len(cells) - 2, len(cells) + 1))
        cells.extend(Cell(0xFE, sources) for _ in range(3))
    sources = tuple(range(len(cells) - 2, len(cells) + 1))
    cells.append(Cell(0xFE, sources))
    program = Program(1, tuple(cells), (len(cells),))
    trace = forward(program, (0,), 1)
    credit = signed_credit(program, trace, (1,), 1)[1][0]
    exact = exact_credit(program, (0,), (1,), 1, cells=(1,))[1][0]
    packed = consensus_credit(program, trace, (1,), 1)[1]
    if credit != 3 ** 42 or exact != 1 or packed != (0, 1):
        raise RuntimeError("incorrect credit on the path multiplicity control")
    return {"layers_of_triples": 42, "cells": len(cells), "signed": credit, "exact": exact, "consensus": 1}


def scale_row(rng, width, depth, batch_size):
    external = 8
    cells = []
    previous = list(range(external))
    for _ in range(depth):
        layer = []
        for _ in range(width):
            layer.append(external + len(cells))
            cells.append(Cell(rng.randrange(1, 255), tuple(rng.sample(previous, 3))))
        previous = layer
    program = Program(external, tuple(cells), tuple(previous[:2]))
    inputs = tuple(rng.getrandbits(batch_size) for _ in range(external))
    targets = tuple(rng.getrandbits(batch_size) for _ in program.outputs)
    trace = forward(program, inputs, batch_size)
    measurements = {}
    metadata, depths, active = graph_metadata(program)
    depth_groups = {
        layer: tuple(i for i in active if i >= external and depths[i] == layer)
        for layer in range(1, depth + 1)
    }
    for name, operation in (("signed", signed_credit), ("consensus", consensus_credit)):
        # Time backward only; trace construction and reporting are outside the timed interval.
        wall_times, cpu_times = [], []
        for _ in range(5):
            work = CreditWork()
            wall_start, cpu_start = perf_counter(), process_time()
            credit = operation(program, trace, targets, batch_size, work=work)
            cpu_times.append(process_time() - cpu_start)
            wall_times.append(perf_counter() - wall_start)
        by_depth = {}
        for layer, indices in depth_groups.items():
            if name == "signed":
                positive = sum(value > 0 for i in indices for value in credit[i])
                negative = sum(value < 0 for i in indices for value in credit[i])
                max_abs = max((abs(value) for i in indices for value in credit[i]), default=0)
            else:
                positive = sum(credit[i][1].bit_count() for i in indices)
                negative = sum(credit[i][0].bit_count() for i in indices)
                max_abs = int(bool(positive or negative))
            by_depth[layer] = {
                "active_cells": len(indices),
                "positive": positive,
                "negative": negative,
                "max_abs": max_abs,
            }
        measurements[name] = {
            "backward_wall_seconds": median(wall_times),
            "backward_cpu_seconds": median(cpu_times),
            "work": asdict(work),
            "credit_by_depth": by_depth,
        }
    return {"width": width, "layers": depth, "batch_size": batch_size, **metadata, "methods": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seed = 3302
    rng = Random(seed)
    data = {
        "seed": seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "diagnostics": list(small_diagnostics(rng)),
        "large_magnitude_control": large_magnitude(),
        "backward_scaling": [
            scale_row(Random(seed + width * 100 + depth), width, depth, batch)
            for width, depth in ((4, 2), (8, 2), (4, 4), (8, 4), (16, 4), (16, 8), (32, 8), (64, 16))
            for batch in (256, 1024)
        ],
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(data['diagnostics'])} oracle diagnostics and {len(data['backward_scaling'])} backward timings")


if __name__ == "__main__":
    main()
