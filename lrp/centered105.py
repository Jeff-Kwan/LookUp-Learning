"""Matched initialization for a fixed-threshold centered unary control."""

from dataclasses import replace

from .architecture import Model
from .dense import DenseReceiver


def centered_threshold(cell: DenseReceiver) -> DenseReceiver:
    """Separate the initial operating point from editable input-dependent terms."""
    if cell.centered_offset is not None or cell.train_activation:
        raise ValueError("the centered control starts from an ordinary fixed activation")
    fan_in = len(cell.sources)
    old_domain = (1 << (fan_in + 1)) - 1
    first_one = (cell.activation & -cell.activation).bit_length() - 1 if cell.activation else fan_in + 1
    if cell.activation != old_domain ^ ((1 << first_one) - 1):
        raise ValueError("the centered control requires a threshold activation")
    offset = cell.mixer.bit_count() - fan_in
    domain = (1 << (2 * fan_in + 1)) - 1
    threshold = max(0, min(2 * fan_in + 1, 2 * first_one - offset))
    activation = domain ^ ((1 << threshold) - 1)
    return replace(cell, activation=activation, centered_offset=offset)


def center_threshold_body(model: Model) -> Model:
    """Center a model's fixed-threshold dense receivers, leaving its readout intact."""
    if not model.program.has_dense_receivers:
        raise ValueError("the centered control requires a dense body")
    outputs = set(model.program.outputs)
    cells = tuple(
        centered_threshold(cell) if isinstance(cell, DenseReceiver) and signal not in outputs else cell
        for signal, cell in enumerate(model.program.cells, model.program.n_inputs)
    )
    return replace(model, program=replace(model.program, cells=cells))
