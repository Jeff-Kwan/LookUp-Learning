"""Benchmark exact packed dense receiver execution and local fitting."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
from sys import getsizeof
from time import process_time

from lrp.aggregation import decode_counts
from lrp.bitvectors import batch_mask, pack
from lrp.dense import DenseMetrics, DenseReceiver, dense_evidence, dense_sensitivities, dense_trace, masked_hamming
from lrp.graded_credit import PackedWeight
from lrp.optimization import _advance

from .mnist import write_report


def _cpu_seconds(operation, repeat):
    samples = []
    for _ in range(repeat):
        start = process_time()
        operation()
        samples.append(process_time() - start)
    return median(samples)


def _scalar(cell, rows, weights):
    """Reference forward, isolated vote/source sensitivities and parameter fitting."""
    fan_in = len(cell.sources)
    counts = []
    output = []
    source_credit = [[0] * len(rows) for _ in range(fan_in)]
    mixer_evidence = [0] * cell.mixer_bits
    activation_evidence = [0] * cell.activation_bits
    mixer = tuple((cell.mixer >> (2 * source)) & 3 for source in range(fan_in))
    activation = tuple((cell.activation >> k) & 1 for k in range(fan_in + 1))
    for row_index, (row, weight) in enumerate(zip(rows, weights, strict=True)):
        votes = tuple((code >> row[source]) & 1 for source, code in enumerate(mixer))
        count = sum(votes)
        counts.append(count)
        output.append(activation[count])
        activation_evidence[count] += weight
        for source, (code, vote) in enumerate(zip(mixer, votes, strict=True)):
            without = count - vote
            derivative = activation[without + 1] - activation[without]
            mixer_evidence[2 * source + row[source]] += weight * derivative
            source_credit[source][row_index] = derivative * ((code >> 1) - (code & 1))
    return tuple(counts), tuple(output), source_credit, tuple(mixer_evidence + activation_evidence)


def _profile_traces(receivers, signals, full, metric=None):
    return tuple(dense_trace(cell, signals, full, metrics=metric) for cell in receivers)


def _backward(receivers, signals, traces, full, *, weight=None, preferences=None, metrics=None):
    return tuple(
        (
            tuple(dense_sensitivities(cell, signals, trace, full, metrics=metrics)),
            dense_evidence(cell, signals, trace, full, weight=weight, preferences=preferences, metrics=metrics),
        )
        for cell, trace in zip(receivers, traces, strict=True)
    )


def _tuple_size(items):
    return getsizeof(items) + sum(map(getsizeof, items))


def _workload(size, fan_in, width, *, with_scalar):
    rng = Random(f"step 10 kernel {size} {fan_in}")
    full = batch_mask(size)
    signals = tuple(rng.getrandbits(size) for _ in range(fan_in))
    receivers = tuple(
        DenseReceiver(tuple(range(fan_in)), rng.getrandbits(2 * fan_in), rng.getrandbits(fan_in + 1))
        for _ in range(width)
    )
    weights = tuple(rng.randrange(-16, 17) for _ in range(size))
    packed_weight = PackedWeight(
        tuple(pack(w < 0 and ((-w >> k) & 1) for w in weights) for k in range(5)),
        tuple(pack(w > 0 and ((w >> k) & 1) for w in weights) for k in range(5)),
    )
    preferences = pack(w < 0 for w in weights), pack(w > 0 for w in weights)
    forward = _profile_traces(receivers, signals, full)
    unit_results = _backward(receivers, signals, forward, full, preferences=preferences)
    weighted_results = _backward(receivers, signals, forward, full, weight=packed_weight)
    metrics_by_mode = {}
    for mode, fitting in (("ternary", {"preferences": preferences}), ("weighted", {"weight": packed_weight})):
        metrics = DenseMetrics()
        traces = _profile_traces(receivers, signals, full, metrics)
        _backward(receivers, signals, traces, full, metrics=metrics, **fitting)
        assert metrics.shared_sensitivities == width and metrics.sensitivity_requests == width * 2
        metrics_by_mode[mode] = asdict(metrics)
    pressures = tuple((0,) * cell.adjustable_bits for cell in receivers)
    result = {
        "batch": size, "fan_in": fan_in, "width": width,
        "timed_repetitions": 5,
        "forward_cpu_seconds": _cpu_seconds(lambda: _profile_traces(receivers, signals, full), 5),
        "ternary_backward_cpu_seconds": _cpu_seconds(
            lambda: _backward(receivers, signals, forward, full, preferences=preferences), 5,
        ),
        "weighted_backward_cpu_seconds": _cpu_seconds(
            lambda: _backward(receivers, signals, forward, full, weight=packed_weight), 5,
        ),
        "optimizer_cpu_seconds": _cpu_seconds(lambda: tuple(
            _advance(cell.table, evidence, pressure, 32)
            for cell, (_, evidence), pressure in zip(receivers, unit_results, pressures, strict=True)
        ), 5),
        "work": metrics_by_mode,
        "storage": {
            "executable_mixer_bits": sum(cell.mixer_bits for cell in receivers),
            "executable_activation_bits": sum(cell.activation_bits for cell in receivers),
            "pressure_entries": sum(map(len, pressures)),
            "python_pressure_tuple_bytes": getsizeof(pressures) + sum(map(getsizeof, pressures)),
            "python_packed_input_bytes": _tuple_size(signals),
            "python_packed_output_bytes": _tuple_size(tuple(trace.output for trace in forward)),
            "python_count_plane_bytes": sum(_tuple_size(trace.planes) for trace in forward),
            "python_occupied_address_bytes": sum(
                getsizeof(trace.occupied) + sum(_tuple_size(pair) for pair in trace.occupied) for trace in forward
            ),
            "python_receiver_weight_plane_bytes": _tuple_size(packed_weight.negative) + _tuple_size(packed_weight.positive),
            "temporary_connection_vectors_per_receiver_with_profiling": sum(
                len(part) for part in receivers[0]._source_groups[1:3]
            ),
            "retained_connection_vectors_in_forward_trace": 0,
        },
    }
    if with_scalar:
        rows = tuple(tuple((column >> row) & 1 for column in signals) for row in range(size))
        normalized = tuple((w > 0) - (w < 0) for w in weights)
        packed_rows = tuple(pack(row) for row in rows)
        for cell, trace, unit, weighted in zip(receivers, forward, unit_results, weighted_results, strict=True):
            counts, outputs, credit, evidence = _scalar(cell, rows, weights)
            assert decode_counts(trace.planes, size) == counts
            assert trace.output == pack(outputs)
            assert tuple(masked_hamming(cell, row) for row in packed_rows) == outputs
            assert weighted[1] == evidence and unit[1] == _scalar(cell, rows, normalized)[3]
            packed_credit = {source: (zero, one) for source, zero, one in weighted[0]}
            for source, column in enumerate(credit):
                assert packed_credit.get(source, (0, 0)) == (
                    pack(value < 0 for value in column), pack(value > 0 for value in column),
                )
        result["scalar_forward_and_weighted_backward_cpu_seconds"] = _cpu_seconds(
            lambda: tuple(_scalar(cell, rows, weights) for cell in receivers), 3,
        )
        result["masked_hamming_reference_cpu_seconds"] = _cpu_seconds(
            lambda: tuple(tuple(masked_hamming(cell, row) for row in packed_rows) for cell in receivers), 3,
        )
        result["scalar_packed_and_hamming_exact"] = True
    result["process_peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probes = (
        (64, 16, 4, True),
        (216, 128, 4, True),
        (512, 128, 4, False),
        (512, 784, 4, False),
        (512, 784, 16, False),
        (512, 784, 32, False),
        (64, 784, 32, False),
        (216, 784, 32, False),
    )
    result = {
        "receiver_weights": "fixed seeded integer weights in [-16,16], shared across receivers",
        "storage_measurements": "shallow Python sizes including immediate payloads and pointers",
        "workloads": [
            _workload(batch, fan_in, width, with_scalar=scalar) for batch, fan_in, width, scalar in probes
        ],
    }
    write_report(args.output, result)


if __name__ == "__main__":
    main()
