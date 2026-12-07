"""Measure reference LRP operations on reproducible synthetic batches."""

import operator
import platform
from collections.abc import Callable
from functools import reduce
from pathlib import Path
from random import Random
from statistics import median
from timeit import repeat

from lrp import (
    batch_mask,
    eval_lut,
    eval_lut_scalar,
    fit_lut,
    forward,
    hamming_loss,
    select_outputs,
    unpack,
)

from .step01_demo import nine_bit_parity_program


def cpu_name() -> str:
    """Return the CPU model if the platform exposes it."""
    try:
        cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        cpu_info = ""
    for line in cpu_info.splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "model name":
            return value.strip()
    return platform.processor() or platform.machine()


def median_microseconds(operation: Callable[[], object], iterations: int) -> float:
    """Measure per-call time using the median of five repeat totals."""
    seconds = repeat(operation, number=iterations, repeat=5)
    return median(seconds) * 1_000_000 / iterations


def main() -> None:
    """Check the workloads, then report wall-clock timings per batch."""
    seed = 202602
    random = Random(seed)
    table = 0xE8
    program = nine_bit_parity_program()

    print(f"Python {platform.python_version()} ({platform.python_implementation()})")
    print(f"CPU {cpu_name()} on {platform.system()} {platform.machine()}")
    print(f"Seed {seed}. Input generation, unpacking, and checks were outside timing.")
    print("Median wall-clock microseconds per batch across five timeit repeats.")
    print("Each repeat uses 2,000 packed calls or 100 scalar batch calls.")
    print("Forward times include retaining intermediate signals.")
    print(
        f"{'Batch':>5} {'Packed LUT':>12} {'Scalar LUT':>12} "
        f"{'Packed forward':>16} {'Local fit':>12}"
    )

    for batch_size in (64, 512, 1024):
        mask = batch_mask(batch_size)
        inputs = tuple(random.getrandbits(batch_size) for _ in range(program.n_inputs))
        a, b, c = inputs[:3]
        scalar_inputs = tuple(zip(*(unpack(signal, batch_size) for signal in (a, b, c))))
        target = random.getrandbits(batch_size)
        w0 = target ^ mask

        def scalar_lut_batch() -> tuple[int, ...]:
            return tuple(eval_lut_scalar(table, *bits) for bits in scalar_inputs)

        def packed_lut_batch() -> int:
            return eval_lut(table, a, b, c, mask)

        def packed_forward() -> tuple[int, ...]:
            return forward(program, inputs, batch_size)

        def local_fit() -> tuple[int, int]:
            return fit_lut(a, b, c, w0, target, table, mask)

        if scalar_lut_batch() != unpack(packed_lut_batch(), batch_size):
            raise RuntimeError("Packed and scalar benchmark predictions disagree")
        (parity,) = select_outputs(program, packed_forward())
        if parity != reduce(operator.xor, inputs):
            raise RuntimeError("The benchmark program did not match parity")
        fitted_table, fitted_error = local_fit()
        fitted_prediction = eval_lut(fitted_table, a, b, c, mask)
        if fitted_error != hamming_loss(fitted_prediction, target, batch_size):
            raise RuntimeError("The benchmark fit did not match measured Hamming loss")

        packed = median_microseconds(packed_lut_batch, 2000)
        scalar = median_microseconds(scalar_lut_batch, 100)
        program_time = median_microseconds(packed_forward, 2000)
        fit = median_microseconds(local_fit, 2000)
        print(
            f"{batch_size:5d} {packed:12.3f} {scalar:12.3f} "
            f"{program_time:16.3f} {fit:12.3f}"
        )


if __name__ == "__main__":
    main()
