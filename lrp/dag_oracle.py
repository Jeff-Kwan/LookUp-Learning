"""Exact summed intervention credit for supervised outputs on a feedforward DAG."""

from collections.abc import Sequence

from .credit import _cell_signal, intervention_forward
from .dag_credit import CreditWork, ObservationMask, _supervision
from .program import Program


def exact_credit(
    program: Program,
    packed_inputs: Sequence[int],
    targets: Sequence[int],
    batch_size: int,
    observation_mask: ObservationMask = None,
    *,
    cells: Sequence[int] | None = None,
    work: CreditWork | None = None,
) -> dict[int, tuple[int, ...]]:
    """Force each selected cell twice and return observed error differences by row.

    Targets and optional output-specific masks follow declared output order.
    Duplicate declared outputs contribute separately, as in summed Hamming loss.
    """
    full_mask, labels, observations = _supervision(program, targets, batch_size, observation_mask)
    indices = tuple(range(program.n_inputs, program.n_inputs + len(program.cells))) if cells is None else tuple(cells)
    for index in indices:
        _cell_signal(program, index)
    if len(set(indices)) != len(indices):
        raise ValueError("selected cell signals must be distinct")
    if not indices:
        intervention_forward(program, packed_inputs, batch_size, {})

    if work is not None:
        count = len(program.cells)
        work.packed_lut_evaluations += 2 * (count - 1) * len(indices) if indices else count
        work.packed_boolean_operations += 8 * len(program.outputs) * len(indices)

    result = {}
    for index in indices:
        zero = intervention_forward(program, packed_inputs, batch_size, {index: 0})
        one = intervention_forward(program, packed_inputs, batch_size, {index: full_mask})
        credit = [0] * batch_size
        for output, target, observed in zip(program.outputs, labels, observations, strict=True):
            # An output contributes only where the two interventions differ.
            error_zero = (zero[output] ^ target) & observed
            error_one = (one[output] ^ target) & observed
            for sign, changes in ((1, error_zero & ~error_one), (-1, error_one & ~error_zero)):
                while changes:
                    row_bit = changes & -changes
                    credit[row_bit.bit_length() - 1] += sign
                    if work is not None:
                        work.integer_credit_operations += 1
                    changes ^= row_bit
        result[index] = tuple(credit)
    return result
