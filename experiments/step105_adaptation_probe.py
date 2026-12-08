"""Measure exact local candidate reconsideration on controlled packed counts."""

import argparse
from pathlib import Path
from statistics import median
from time import process_time

from lrp.adaptation105 import ADAPTATION_MODES, AdaptationMetrics, propose_dense_update
from lrp.aggregation import decode_counts
from lrp.credit import _positions
from lrp.dense import DenseReceiver, dense_trace
from lrp.graded_credit import AGREEMENT_SCALE, PackedWeight, weight_difference, weighted_entry_evidence
from lrp.optimization import initialize_state
from lrp.program import Program, forward

from .mnist import write_report


def _workload(fan_in, size, clusters, activation):
    """Make all useful edits either overlap or partition the same finite batch."""
    full = (1 << size) - 1
    chunk = size // clusters
    masks = tuple(((1 << chunk) - 1) << (j * chunk) for j in range(clusters))
    inputs = tuple(masks[j % clusters] for j in range(fan_in))
    table = (1 << (fan_in + 1)) - 2 if activation == "threshold" else 0b10
    return inputs, full, DenseReceiver(tuple(range(fan_in)), 0, table, True, False)


def probe_workload(fan_in, size, clusters=1, activation="threshold"):
    threshold = 32 * AGREEMENT_SCALE
    inputs, full, cell = _workload(fan_in, size, clusters, activation)
    program = Program(fan_in, (cell,), (fan_in,))
    cache = {}
    trace = forward(program, inputs, size, aggregation_cache=cache)
    weights = (PackedWeight(),) * fan_in + (PackedWeight((), (0, 0, 0, 0, full)),)
    initial = initialize_state(program, program.trainable_signals)
    evidence = weighted_entry_evidence(program, trace, weights, program.trainable_signals, size, aggregation_cache=cache)
    measured = {}
    for mode in ADAPTATION_MODES:
        timings = []
        for _ in range(5):
            start = process_time()
            installed = propose_dense_update(
                initial, trace, evidence, size, threshold, weights=weights, mode=mode, aggregation_cache=cache,
            )
            timings.append(process_time() - start)
        profile = AdaptationMetrics()
        measured_install = propose_dense_update(
            initial, trace, evidence, size, threshold, weights=weights, mode=mode,
            aggregation_cache=cache, profile=profile,
        )
        assert measured_install == installed
        updated = installed.program.cells[-1]
        frozen_counts = dense_trace(updated, trace, full)
        edits = updated.mixer.bit_count()
        local_gain = weight_difference(trace[-1], frozen_counts.output, weights[-1], full)
        isolated = sum(evidence[0][index] for index in _positions(updated.mixer))
        measured[mode] = {
            "median_proposal_cpu_seconds": median(timings),
            "changed_count_rows": (full ^ dict(frozen_counts.occupied).get(0, 0)).bit_count(),
            "mean_count_displacement": sum(decode_counts(frozen_counts.planes, size)) / size,
            "isolated_gains_sum": isolated / AGREEMENT_SCALE,
            "joint_gain": local_gain / AGREEMENT_SCALE,
            "local_objective_improvement": (local_gain - edits * threshold) / AGREEMENT_SCALE,
            **profile.summary(),
        }
    return {
        "receivers": 1, "fan_in": fan_in, "batch_size": size, "affected_row_groups": clusters,
        "activation": activation, "threshold": threshold, "proposals": measured,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    workloads = [
        probe_workload(fan_in, 512, clusters, activation)
        for fan_in, clusters, activation in ((128, 1, "threshold"), (784, 1, "threshold"),
                                            (784, 8, "threshold"), (784, 1, "exact_one"))
    ]
    write_report(args.output, {"workloads": workloads, "proposal_repetitions": 5})


if __name__ == "__main__":
    main()
