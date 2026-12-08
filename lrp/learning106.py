"""Resident array execution and adaptation for sequential dense LRP classifiers."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .credit106 import ArrayHead, dense_backward, direct_ce, fit_credit
from .dense import DenseReceiver
from .kernels106 import pack_columns, trace_bank, unpack_columns, unpack_words
from .kernels106 import activation_evidence, mixer_evidence
from .optimization import OptimizerState
from .optimizer106 import fit_dense, fit_head
from .program import Cell, Xor


@dataclass(frozen=True)
class BankState:
    mixer: np.ndarray
    activation: np.ndarray
    mixer_pressure: np.ndarray | None
    activation_pressure: np.ndarray | None


@dataclass(frozen=True)
class ArrayForward:
    banks: tuple
    head: object

    def packed(self):
        layers = (self.banks[0].inputs, *(bank.outputs for bank in self.banks), self.head.votes)
        return tuple(mask for layer in layers for mask in pack_columns(layer))


@dataclass(frozen=True)
class ArrayUpdate:
    forward: ArrayForward
    fitting: tuple
    numerators: tuple
    masses: tuple
    evidence: tuple
    dense_results: tuple
    head_result: object
    timing: dict


def _words(rows):
    return tuple(int.from_bytes(row, "little") for row in np.packbits(rows, axis=1, bitorder="little"))


def prepare_batch(batch):
    inputs, labels = batch
    labels = np.frombuffer(labels, dtype=np.uint8) if isinstance(labels, bytes) else np.asarray(labels, dtype=np.intp)
    return unpack_columns(inputs, len(labels)), labels


class ArrayTrainer:
    """Sequential ordinary dense banks, followed by a fixed-source LUT-3 head.

    Parameters remain binary throughout training. Packing is required solely for
    exported models, portable checkpoints, and matched reference diagnostics.
    """

    _allow_residual = False

    def __init__(self, model, *, state=None, fixed=True, precision="float64", backward="bounded", allocation="independent",
                 conditional=False, pressure_policy="original", threshold=32, forward_method="float"):
        if backward not in ("full", "bounded"):
            raise ValueError("backward rule must be full or bounded")
        if threshold < 1:
            raise ValueError("threshold must be positive")
        self.dtype = np.dtype(precision)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("unquantized learning supports float32 and float64")
        self.model = model
        self.fixed = fixed
        self.scale = 16 if fixed else 1
        self.threshold = threshold * self.scale
        self.backward = backward
        self.allocation = allocation
        self.conditional = conditional
        self.pressure_policy = pressure_policy
        self.forward_method = forward_method
        program = model.program
        if state is not None and state.program != program:
            raise ValueError("optimizer state must describe the supplied executable")
        pressures = dict(zip(program.trainable_signals, state.pressures, strict=True)) if state else {}
        self.banks, self._bank_cells = [], []
        self._bank_starts, self._residual_banks = [], []
        pressure_dtype = np.int32 if fixed else self.dtype
        n_inputs = program.n_inputs
        upstream = tuple(range(n_inputs))
        cursor = 0
        widths = model.hidden_widths
        if self._allow_residual and model.metadata and model.metadata.get("dense_composition") == "residual":
            widths = model.metadata["dense_widths"]
        for width in widths:
            cells = program.cells[cursor:cursor + width]
            if not cells or any(not isinstance(cell, DenseReceiver) or cell.sources != upstream
                                or cell.centered_offset is not None for cell in cells):
                raise ValueError("array execution expects ordinary dense sequential banks")
            flags = {(cell.train_mixer, cell.train_activation) for cell in cells}
            if len(flags) != 1:
                raise ValueError("receivers in one bank must train the same families")
            train_mixer, train_activation = flags.pop()
            fan_in = len(upstream)
            mixer = unpack_words([cell.mixer for cell in cells], 2 * fan_in).reshape(width, fan_in, 2)
            activation = unpack_words([cell.activation for cell in cells], fan_in + 1)
            start = n_inputs + cursor
            outputs = tuple(range(start, start + width))
            p_mixer = p_activation = None
            if train_mixer or train_activation:
                size = cells[0].adjustable_bits
                packed = np.array([pressures.get(signal, (0,) * size) for signal in outputs],
                                  dtype=pressure_dtype)
                if train_mixer:
                    p_mixer = np.ascontiguousarray(packed[:, :2 * fan_in]).reshape(width, fan_in, 2)
                if train_activation:
                    p_activation = np.ascontiguousarray(packed[:, -fan_in - 1:])
            self.banks.append(BankState(mixer, activation, p_mixer, p_activation))
            self._bank_cells.append(cells)
            self._bank_starts.append(cursor)
            cursor += width
            residual = self._allow_residual and cursor < len(program.cells) and isinstance(program.cells[cursor], Xor)
            if residual:
                shortcuts = program.cells[cursor:cursor + width]
                if (len(upstream) != width or len(shortcuts) != width
                        or any(not isinstance(cell, Xor) or cell.sources != pair
                               for cell, pair in zip(shortcuts, zip(upstream, outputs, strict=True), strict=True))):
                    raise ValueError("array execution expects one explicit XOR per shortcut coordinate")
                outputs = tuple(range(n_inputs + cursor, n_inputs + cursor + width))
                cursor += width
            self._residual_banks.append(residual)
            upstream = outputs

        self._head_start = cursor
        cells = program.cells[cursor:]
        outputs = tuple(range(n_inputs + cursor, n_inputs + len(program.cells)))
        if (not self.banks or outputs != program.outputs
                or any(not isinstance(cell, Cell) or len(cell.sources) != 3 or not cell.adjustable_bits
                       or cell.routing_trainable for cell in cells)):
            raise ValueError("array execution expects an adjustable LUT-3 population head")
        self.head = ArrayHead(cells, upstream, model.classes, model.votes_per_class)
        self.head_cells = cells
        self.head_bits = unpack_words([cell.table for cell in cells], 8)
        self.head_pressure = np.array([pressures.get(signal, (0,) * 8) for signal in outputs],
                                      dtype=pressure_dtype)

    def _head_words(self):
        return np.packbits(self.head_bits, axis=1, bitorder="little").ravel()

    def forward(self, inputs, *, banks=None, head_bits=None):
        traces = []
        for bank in self.banks if banks is None else banks:
            trace = trace_bank(inputs, bank.mixer, bank.activation, method=self.forward_method)
            traces.append(trace)
            inputs = trace.outputs
        words = self._head_words() if head_bits is None else np.packbits(head_bits, axis=1, bitorder="little").ravel()
        return ArrayForward(tuple(traces), self.head.trace(inputs, words))

    def snapshot(self):
        """Export a packed executable with a separate copy of all pressures."""
        cells, pressures = list(self.model.program.cells), []
        for bank, template, start in zip(self.banks, self._bank_cells, self._bank_starts, strict=True):
            mixer = _words(bank.mixer.reshape(len(template), -1))
            activation = _words(bank.activation)
            cells[start:start + len(template)] = (
                replace(cell, mixer=u, activation=t)
                for cell, u, t in zip(template, mixer, activation, strict=True)
            )
            families = [array.reshape(len(template), -1) for array in (bank.mixer_pressure, bank.activation_pressure)
                        if array is not None]
            if families:
                pressures.extend(tuple(row) for row in np.concatenate(families, axis=1).tolist())
        cells[self._head_start:] = (replace(cell, table=int(word))
                                    for cell, word in zip(self.head_cells, self._head_words(), strict=True))
        pressures.extend(tuple(row) for row in self.head_pressure.tolist())
        program = replace(self.model.program, cells=tuple(cells))
        return replace(self.model, program=program), OptimizerState(program, tuple(pressures))

    def backward_credit(self, frozen, direct):
        numerator, mass = self.head.backward(frozen.head, direct)
        numerators, masses, fitting = [], [], []
        for index in reversed(range(len(frozen.banks))):
            fitted = fit_credit(numerator, mass, fixed=self.fixed)
            fitting.append(fitted)
            numerators.append(numerator)
            masses.append(mass)
            if index:
                if self.backward == "bounded":
                    numerator, mass = dense_backward(frozen.banks[index], fitted)
                else:
                    numerator, mass = dense_backward(frozen.banks[index], numerator, mass)
        fitting.reverse()
        numerators.reverse()
        masses.reverse()
        return fitting, numerators, masses

    def step(self, batch, *, audit=False):
        inputs, labels = batch
        start = process_time()
        frozen = self.forward(inputs)
        after_forward = process_time()
        direct = direct_ce(frozen.head.scores, labels, frozen.head.votes, fixed=self.fixed, dtype=self.dtype)
        after_direct = process_time()
        fitting, numerators, masses = self.backward_credit(frozen, direct)
        after_backward = process_time()

        evidence = []
        for bank, trace, fitted in zip(self.banks, frozen.banks, fitting, strict=True):
            g_mix = None if bank.mixer_pressure is None else mixer_evidence(
                trace.inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitted,
            )
            g_act = None if bank.activation_pressure is None else activation_evidence(
                trace.counts, fitted, bank.activation.shape[1],
            )
            evidence.append((g_mix, g_act))
        g_head = self.head.evidence(frozen.head, direct)
        after_evidence = process_time()

        proposals = []
        for bank, trace, fitted, (g_mix, g_act) in zip(self.banks, frozen.banks, fitting, evidence, strict=True):
            proposals.append(fit_dense(
                trace.inputs, trace.counts, bank.mixer, bank.activation, fitted, g_mix, g_act,
                bank.mixer_pressure, bank.activation_pressure, threshold=self.threshold, unit_scale=self.scale,
                allocation=self.allocation, conditional=self.conditional, pressure_policy=self.pressure_policy,
                audit=audit,
            ))
        head = fit_head(self.head_bits, g_head, self.head_pressure, threshold=self.threshold,
                        pressure_policy=self.pressure_policy)
        self.banks = [BankState(p.mixer, p.activation, p.mixer_pressure, p.activation_pressure) for p in proposals]
        self.head_bits, self.head_pressure = head.bits, head.pressure
        return ArrayUpdate(frozen, (*fitting, direct), tuple(numerators), tuple(masses),
                           (*evidence, g_head), tuple(proposals), head, {
                               "forward": after_forward - start,
                               "direct_graded_credit": after_direct - after_forward,
                               "backward_graded": after_backward - after_direct,
                               "entry_evidence": after_evidence - after_backward,
                               "optimizer": process_time() - after_evidence,
                           })
