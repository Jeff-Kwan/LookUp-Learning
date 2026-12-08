"""Pair isolated packed and array dense kernel timings on frozen MNIST states."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time

import numpy as np

from lrp.aggregation import decode_counts
from lrp.architecture import load_model
from lrp.credit105 import propagate_graded
from lrp.dense import dense_evidence, dense_trace
from lrp.graded_credit import weight_at
from lrp.kernels106 import (
    activation_evidence, dense_bank, mixer_evidence, pack_columns,
    trace_bank, unpack_columns, unpack_words,
)
from lrp.objectives import classification_scores
from lrp.objectives105 import direct_supervision
from lrp.program import forward

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog

LATE_MODEL = Path("experiments/results/step105-models/epoch5/dense-ce-full-top-one-conditional-42.json")
THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def _time(operation, repeats):
    operation()
    cpu, wall = [], []
    for _ in range(repeats):
        started_cpu, started_wall = process_time(), perf_counter()
        operation()
        cpu.append(process_time() - started_cpu)
        wall.append(perf_counter() - started_wall)
    return {"median_cpu_seconds": median(cpu), "median_wall_seconds": median(wall)}


def _compare_bank(cells, trace, weights, size, repeats):
    sources = cells[0].sources
    packed = tuple(trace[index] for index in sources)
    width, fan_in = len(cells), len(sources)
    full = (1 << size) - 1
    inputs = unpack_columns(packed, size)
    mixer = unpack_words(tuple(cell.mixer for cell in cells), 2 * fan_in).reshape(width, fan_in, 2)
    activation = unpack_words(tuple(cell.activation for cell in cells), fan_in + 1)
    fitting = np.array([[weight_at(weight, row) for weight in weights] for row in range(size)], dtype=np.int8)

    def packed_forward():
        states = tuple(dense_trace(cell, trace, full) for cell in cells)
        tuple(state.adjacent for state in states)
        return states

    frozen = packed_forward()
    array = trace_bank(inputs, mixer, activation, sources=sources)

    def packed_evidence():
        return tuple(dense_evidence(cell, trace, state, full, weight=weight)
                     for cell, state, weight in zip(cells, frozen, weights, strict=True))

    def array_evidence():
        return (
            mixer_evidence(inputs, array.u0, array.u1, array.d0, array.d1, fitting),
            activation_evidence(array.counts, fitting, fan_in + 1),
        )

    packed_counts = np.array([decode_counts(state.planes, size) for state in frozen]).T
    integers = trace_bank(inputs, mixer, activation, method="integer", sources=sources)
    if not (np.array_equal(array.counts, packed_counts) and np.array_equal(integers.counts, packed_counts)
            and pack_columns(array.outputs) == tuple(state.output for state in frozen)):
        raise RuntimeError("array count or output diverged from packed execution")
    for state_index, difference in enumerate((array.d0, array.d1)):
        packed_pairs = tuple(zip(pack_columns(difference < 0), pack_columns(difference > 0), strict=True))
        if packed_pairs != tuple(state.adjacent[state_index] for state in frozen):
            raise RuntimeError("array adjacent differences diverged from packed execution")
    mix, act = array_evidence()
    combined = tuple(tuple(row.ravel().tolist()) + tuple(values.tolist())
                     for row, values in zip(mix, act, strict=True))
    if combined != packed_evidence():
        raise RuntimeError("array evidence diverged from packed Q16 weighted popcounts")

    operations = {
        "unpack_inputs": lambda: unpack_columns(packed, size),
        "packed_forward_with_adjacent": packed_forward,
        "array_exact_blas_forward_with_adjacent": lambda: trace_bank(inputs, mixer, activation, sources=sources),
        "array_integer_forward_with_adjacent": lambda: trace_bank(
            inputs, mixer, activation, method="integer", sources=sources,
        ),
        "array_forward_with_executable_decode": lambda: dense_bank(cells, inputs),
        "packed_mixer_and_activation_evidence": packed_evidence,
        "array_mixer_and_activation_evidence": array_evidence,
    }
    return {
        "fan_in": fan_in, "width": width, "exact_packed_equivalence": True,
        "timing": {name: _time(operation, repeats) for name, operation in operations.items()},
    }


def _compare(model, batch, backward, repeats):
    packed, labels = batch
    size = len(labels)
    trace = forward(model.program, packed, size)
    scores = classification_scores(model, trace, size)
    direct, support = direct_supervision(model, trace, labels, size, objective="cross_entropy", scores=scores)
    credit = propagate_graded(model.program, trace, direct, support, size, mode=backward, propagate_inputs=False)
    start, banks = 0, []
    for width in model.hidden_widths:
        first = model.program.n_inputs + start
        cells = model.program.cells[start:start + width]
        weights = credit.weights[first:first + width]
        banks.append(_compare_bank(cells, trace, weights, size, repeats))
        start += width
    return {"examples": size, "credit_merge": backward, "banks": banks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--late-model", type=Path, default=LATE_MODEL)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1, validation_limit=1)
    initial = build_condition(catalog()["dense-ce-full"])
    deeper = build_condition(catalog()["dense2-ce-full-bounded"])
    late = load_model(args.late_model)
    workloads = (
        ("dense_full_initial", initial, data.train[0][0], "full"),
        ("dense_bounded_tail", initial, data.train[0][-1], "bounded"),
        ("dense2_bounded_initial", deeper, data.train[0][0], "bounded"),
        ("dense_full_late_conditional", late, data.train[0][0], "full"),
    )
    runtime = StringIO()
    with redirect_stdout(runtime):
        np.show_runtime()
    results = {
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
        "thread_environment": {key: os.environ.get(key) for key in THREAD_SETTINGS},
        "numpy_runtime": runtime.getvalue().strip(), "dataset": data.metadata,
        "timing": {"warmups_per_operation": 1, "repetitions_per_operation": args.repeats},
        "late_model": str(args.late_model),
        "workloads": {name: _compare(model, batch, rule, args.repeats) for name, model, batch, rule in workloads},
    }
    results["process_peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
    write_report(args.output, results)


if __name__ == "__main__":
    main()
