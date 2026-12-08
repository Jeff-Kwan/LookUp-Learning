"""Vectorized learning of sequential Lookup–Count–Lookup layers."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .architecture import build_programmable_classifier
from .behavior import dense_backward, fit_credit
from .inertia import OptimizerState, fit_dense, fit_entries
from .kernels import activation_evidence, mixer_evidence, pack_columns, trace_bank, unpack_columns, unpack_words
from .unary_head import UnaryHead

INERTIA_THRESHOLD = 32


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
    """Execute and adapt a programmable model without repacking its hidden layers."""

    def __init__(self, model, *, state=None, activation_states=None):
        self.model = model
        program = model.program
        if state is not None and state.program != program:
            raise ValueError("optimizer state must describe the supplied executable")
        pressures = dict(zip(program.trainable_signals, state.pressures, strict=True)) if state else {}

        def read_pressure(outputs, size):
            if state is None:
                return np.zeros((len(outputs), size), dtype=np.float32)
            rows = np.asarray([pressures[signal] for signal in outputs], dtype=np.float32)
            if rows.shape != (len(outputs), size):
                raise ValueError("optimizer pressure shape differs from the executable")
            return rows

        self.banks = []
        self._bank_cells = []
        cursor = 0
        for width in model.hidden_widths:
            cells = program.cells[cursor:cursor + width]
            receiver = cells[0]
            fan_in = len(receiver.sources)
            mixer = unpack_words([cell.mixer for cell in cells], 2 * fan_in).reshape(width, fan_in, 2)
            activation = unpack_words([cell.activation for cell in cells], fan_in + 1)
            start = program.n_inputs + cursor
            bank_pressure = read_pressure(range(start, start + width), receiver.adjustable_bits) \
                if receiver.adjustable_bits else None
            mixer_pressure = activation_pressure = None
            if receiver.train_mixer:
                mixer_pressure = np.ascontiguousarray(bank_pressure[:, :2 * fan_in]).reshape(width, fan_in, 2)
            if receiver.train_activation:
                activation_pressure = np.ascontiguousarray(bank_pressure[:, -fan_in - 1:])
            self.banks.append(BankState(mixer, activation, mixer_pressure, activation_pressure))
            self._bank_cells.append(cells)
            cursor += width

        self.activation_states = None if activation_states is None else tuple(activation_states)
        if self.activation_states is not None:
            for bank, evidence in zip(self.banks, self.activation_states, strict=True):
                if evidence is not None and (bank.activation_pressure is None
                                             or bank.activation.shape != evidence.signed.shape):
                    raise ValueError("statistical state requires a matching editable receiving table")

        self.head_cells = program.cells[cursor:]
        first = program.n_inputs + cursor - model.votes_per_class
        sources = tuple(range(first, first + model.votes_per_class))
        self.head = UnaryHead(self.head_cells, sources, model.classes, model.votes_per_class)
        self.head_bits = unpack_words([cell.table for cell in self.head_cells], 2)
        self.head_pressure = read_pressure(program.outputs, 2)

    def forward(self, inputs, *, banks=None, head_bits=None, timing=None):
        traces = []
        for bank in self.banks if banks is None else banks:
            trace = trace_bank(inputs, bank.mixer, bank.activation)
            traces.append(trace)
            inputs = trace.outputs

        if timing is not None:
            start = process_time()
        if head_bits is None:
            head_bits = self.head_bits
        words = np.packbits(head_bits, axis=1, bitorder="little").ravel()
        head = self.head.trace(inputs, words)
        if timing is not None:
            timing["head_forward"] = process_time() - start
        return ArrayForward(tuple(traces), head)

    def snapshot(self):
        """Export the packed executable and a separate snapshot of ordinary pressure."""
        cells, pressures = [], []
        for bank, template in zip(self.banks, self._bank_cells, strict=True):
            mixer = _words(bank.mixer.reshape(len(template), -1))
            activation = _words(bank.activation)
            cells.extend(replace(cell, mixer=u, activation=t)
                         for cell, u, t in zip(template, mixer, activation, strict=True))
            families = [array.reshape(len(template), -1) for array in (bank.mixer_pressure, bank.activation_pressure)
                        if array is not None]
            if families:
                pressures.extend(tuple(row) for row in np.concatenate(families, axis=1).tolist())
        cells.extend(replace(cell, table=word) for cell, word in zip(self.head_cells, _words(self.head_bits), strict=True))
        pressures.extend(tuple(row) for row in self.head_pressure.tolist())
        program = replace(self.model.program, cells=tuple(cells))
        return replace(self.model, program=program), OptimizerState(program, tuple(pressures))

    def head_direct(self, frozen, labels):
        return self.head.direct(frozen.head, labels)

    def backward_credit(self, frozen, direct, *, terminal=None):
        numerator, mass = self.head.backward(frozen.head, direct) if terminal is None else terminal
        numerators, masses, fitting = [], [], []
        for index in reversed(range(len(frozen.banks))):
            fitted = fit_credit(numerator, mass)
            fitting.append(fitted)
            numerators.append(numerator)
            masses.append(mass)
            if index:
                numerator, mass = dense_backward(frozen.banks[index], fitted)
        fitting.reverse()
        numerators.reverse()
        masses.reverse()
        return fitting, numerators, masses

    def step(self, batch):
        inputs, labels = batch
        timing = {}
        start = process_time()
        frozen = self.forward(inputs, timing=timing)
        after_forward = process_time()
        direct = self.head_direct(frozen, labels)
        after_direct = process_time()
        terminal = self.head.backward(frozen.head, direct)
        after_terminal = process_time()
        fitting, numerators, masses = self.backward_credit(frozen, direct, terminal=terminal)
        after_backward = process_time()

        states = (None,) * len(self.banks) if self.activation_states is None else self.activation_states
        evidence = []
        mixer_cpu = activation_cpu = 0.0
        for bank, trace, fitted, memory in zip(self.banks, frozen.banks, fitting, states, strict=True):
            started = process_time()
            g_mix = None if bank.mixer_pressure is None else mixer_evidence(
                trace.inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitted,
            )
            after_mixer = process_time()
            g_act = None
            if bank.activation_pressure is not None and memory is None:
                g_act = activation_evidence(trace.counts, fitted, bank.activation.shape[1])
            mixer_cpu += after_mixer - started
            activation_cpu += process_time() - after_mixer
            evidence.append((g_mix, g_act))
        before_head_evidence = process_time()
        g_head = self.head.evidence(frozen.head, direct)
        after_evidence = process_time()

        proposals = []
        for bank, trace, fitted, (g_mix, g_act), memory in zip(self.banks, frozen.banks, fitting, evidence, states,
                                                            strict=True):
            proposals.append(fit_dense(
                trace.inputs, trace.counts, bank.mixer, bank.activation, fitted, g_mix, g_act,
                bank.mixer_pressure, bank.activation_pressure, threshold=INERTIA_THRESHOLD,
                activation_statistics=memory,
            ))
        head = fit_entries(self.head_bits, g_head, self.head_pressure, threshold=INERTIA_THRESHOLD)

        # Every proposal is derived from the same frozen trace before any shape changes.
        if self.activation_states is not None:
            self.activation_states = tuple(p.activation_statistics.state if m is not None else None
                                           for p, m in zip(proposals, states, strict=True))
        self.banks = [BankState(p.mixer, p.activation, p.mixer_pressure, p.activation_pressure) for p in proposals]
        self.head_bits, self.head_pressure = head.bits, head.pressure
        timing.update(
            forward=after_forward - start,
            direct_graded_credit=after_direct - after_forward,
            terminal_credit=after_terminal - after_direct,
            backward_graded=after_backward - after_direct,
            body_backward=after_backward - after_terminal,
            entry_evidence=after_evidence - after_backward,
            mixer_entry_evidence=mixer_cpu,
            activation_entry_evidence=activation_cpu,
            head_entry_evidence=after_evidence - before_head_evidence,
            optimizer=process_time() - after_evidence,
        )
        return ArrayUpdate(frozen, (*fitting, direct), tuple(numerators), tuple(masses),
                           (*evidence, g_head), tuple(proposals), head, timing)


def build_learner(*, input_bits=784, width=128, depth=1, classes=10, seed=42, initialization="random",
                  train_mixer=True, train_activation=True):
    """Build the ordinary sequential learner with both hidden families adjustable by default."""
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    model = build_programmable_classifier(
        input_bits, (width,) * depth, classes, seed,
        initialization=initialization, train_mixer=train_mixer, train_activation=train_activation,
    )
    return ArrayTrainer(model)
