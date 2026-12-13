"""Shared support for constructive LCL experiments."""

from dataclasses import replace
import numpy as np
from lcl.kernels import pack_columns, unpack_columns
from lcl.program import forward, select_outputs

_MIXER, _RECEIVING, _HEAD = "bank0.mixer", "bank0.receiving", "head"

def probability(scores):
    masses = scores.astype(np.float64) + 1
    return masses / masses.sum(axis=-1, keepdims=True)

def flip_model(model, keys):
    """Flip flattened editable bit coordinates directly in the packed program."""
    if len(model.hidden_widths) != 1 or model.connectivity != "sequential":
        raise ValueError("Only one-bank point-table coordinates are supported.")
    width, = model.hidden_widths
    cells = list(model.program.cells)
    mixer_bits = cells[0].mixer_bits
    receiving_bits = cells[0].activation_bits
    formats = {_MIXER: (0, width, mixer_bits, "mixer"),
               _RECEIVING: (0, width, receiving_bits, "activation"),
               _HEAD: (width, model.classes * width, 2, "table")}
    seen = set()
    for family, index in keys:
        start, size, bits, field = formats[family]
        if not 0 <= index < size * bits or (family, index) in seen:
            raise ValueError("A modification set needs distinct valid bit coordinates.")
        seen.add((family, index))
        unit, address = divmod(index, bits)
        cell = cells[start + unit]
        if (family == _MIXER and not cell.train_mixer) or (family == _RECEIVING and not cell.train_activation):
            raise ValueError("Cannot modify a fixed parameter family.")
        cells[start + unit] = replace(cell, **{field: getattr(cell, field) ^ (1 << address)})
    return replace(model, program=replace(model.program, cells=tuple(cells)))

def packed_scores(model, inputs):
    """Independent complete-program reference using the exact packed executor."""
    inputs = np.asarray(inputs)
    trace = forward(model.program, pack_columns(inputs), len(inputs))
    hidden = unpack_columns(trace[model.program.n_inputs:model.program.n_inputs + model.votes_per_class], len(inputs))
    votes = unpack_columns(select_outputs(model.program, trace), len(inputs))
    scores = votes.reshape(len(inputs), model.classes, model.votes_per_class).sum(axis=-1, dtype=np.int64)
    return hidden, scores
