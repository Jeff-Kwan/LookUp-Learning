"""Forward traces and additive local credit for connected LCL banks."""

from dataclasses import dataclass, replace

import numpy as np

from .behavior import dense_backward
from .kernels import DenseBank, _bit_array, adjacent, unary_counts


@dataclass(frozen=True)
class ResidualTrace(DenseBank):
    """Record the joint shortcut sensitivity and the receiving LUT polarity."""

    branch_outputs: np.ndarray
    receiving_direction: np.ndarray | None
    joint_source_sensitivity: np.ndarray


def trace_residual(inputs, mixer, activation, kind, *, use_shortcut=True) -> ResidualTrace:
    """Evaluate a fixed coordinate shortcut sharing a programmable unary input."""
    examples = _bit_array(inputs, ndim=2)
    words = _bit_array(mixer, ndim=3)
    tables = _bit_array(activation, ndim=2).view(np.int8)
    width = examples.shape[1]
    if not width or words.shape != (width, width, 2):
        raise ValueError("a residual bank requires matching input and output widths")
    if kind not in ("xor", "count_additive"):
        raise ValueError("unknown residual operation")
    if tables.shape != (width, width + 1 + (kind == "count_additive")):
        raise ValueError("activation must have one entry for every residual count")

    u0, u1 = words[:, :, 0], words[:, :, 1]
    counts = unary_counts(examples, u0, u1)
    input_bits = examples.view(np.int8)
    jump = u1.diagonal().view(np.int8) - u0.diagonal().view(np.int8)
    if use_shortcut and kind == "count_additive":
        counts += examples
        jump += 1

    branch, d0, d1 = adjacent(counts, tables)
    # Force both shortcut occurrences to share the same source value.
    zero = counts - input_bits * jump
    one = zero + jump
    receivers = np.arange(width)
    branch_zero = tables[receivers, zero]
    branch_one = tables[receivers, one]
    direction = None
    outputs = branch
    joint = branch_one - branch_zero
    if use_shortcut and kind == "xor":
        direction = 1 - 2 * input_bits
        outputs = branch ^ input_bits
        # A parameter mutation keeps the shortcut input fixed.
        d0 *= direction
        d1 *= direction
        joint = 1 - branch_one - branch_zero

    return ResidualTrace(examples, u0, u1, counts, outputs, d0, d1, branch, direction, joint)


def connected_backward(banks, terminal, *, accumulating):
    """Sum local evidence in common units while walking the banks in reverse."""
    fitting = [np.zeros(bank.outputs.shape, dtype=terminal.dtype) for bank in banks[:-1]] + [terminal]
    for index in range(len(banks) - 1, 0, -1):
        trace = banks[index]
        outgoing = fitting[index]
        if isinstance(trace, ResidualTrace):
            # Remove the learned diagonal before adding the joint source effect.
            # This keeps cancellation inside the Boolean intervention.
            u1 = trace.u1.copy()
            np.fill_diagonal(u1, trace.u0.diagonal())
            numerator, _ = dense_backward(replace(trace, u1=u1), outgoing, sensitive_counts=False)
            numerator += outgoing * trace.joint_source_sensitivity
        else:
            numerator, _ = dense_backward(trace, outgoing, sensitive_counts=False)

        if accumulating:
            start = 0
            for target in fitting[:index]:
                stop = start + target.shape[1]
                target += numerator[:, start:stop]
                start = stop
        else:
            fitting[index - 1] = numerator
    return tuple(fitting)
