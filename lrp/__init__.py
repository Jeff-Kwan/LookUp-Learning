"""Lookup–Routing–Popcount reference substrate."""

from .bitvectors import batch_mask, pack, unpack
from .datasets import observation_mask, packed_targets, truth_table_inputs
from .fitting import fit_lut, fit_lut_target
from .loss import hamming_loss, total_hamming_loss
from .lut import eval_lut, eval_lut_scalar, eval_lut_scalar_variable, eval_lut_variable
from .program import Cell, CountBit, Program, Threshold, Xor, forward, resolve_routing, select_outputs

__all__ = [
    "Cell",
    "CountBit",
    "Program",
    "Threshold",
    "Xor",
    "batch_mask",
    "eval_lut",
    "eval_lut_scalar",
    "eval_lut_scalar_variable",
    "eval_lut_variable",
    "fit_lut",
    "fit_lut_target",
    "forward",
    "hamming_loss",
    "observation_mask",
    "pack",
    "packed_targets",
    "resolve_routing",
    "select_outputs",
    "total_hamming_loss",
    "truth_table_inputs",
    "unpack",
]
