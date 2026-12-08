"""Resident array execution and adaptation for sequential dense LRP classifiers."""

from dataclasses import dataclass, replace
from random import Random
from time import process_time

import numpy as np

from .behavior import ArrayHead, dense_backward, fit_credit
from .dense import DenseReceiver
from .dense_architecture import build_dense_classifier
from .kernels import pack_columns, trace_bank, unpack_columns, unpack_words
from .kernels import activation_evidence, mixer_evidence
from .inertia import OptimizerState, fit_dense, fit_head
from .program import Cell, Xor
from .unary_head import UnaryHead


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
    """Sequential dense banks followed by a count-based classifier head.

    Parameters remain binary throughout training. Packing is required solely for
    exported models, portable checkpoints, and matched reference diagnostics.
    """

    _allow_residual = False

    def __init__(self, model, *, state=None, conditional=False, threshold=32, bank_transition=fit_dense,
                 activation_states=None):
        if threshold < 1:
            raise ValueError("threshold must be positive")
        self.model = model
        self.threshold = threshold
        self.conditional = conditional
        self.bank_transition = bank_transition
        program = model.program
        if state is not None and state.program != program:
            raise ValueError("optimizer state must describe the supplied executable")
        pressures = dict(zip(program.trainable_signals, state.pressures, strict=True)) if state else {}
        self.banks, self._bank_cells = [], []
        self._bank_starts, self._residual_banks = [], []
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
                                  dtype=np.float32)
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

        self.activation_states = None if activation_states is None else tuple(activation_states)
        if self.activation_states is not None:
            for bank, evidence in zip(self.banks, self.activation_states, strict=True):
                if evidence is not None and (bank.activation_pressure is None
                                             or bank.activation.shape != evidence.signed.shape):
                    raise ValueError("statistical states need a matching editable receiving table")

        self._head_start = cursor
        cells = program.cells[cursor:]
        outputs = tuple(range(n_inputs + cursor, n_inputs + len(program.cells)))
        if (not self.banks or outputs != program.outputs
                or any(not isinstance(cell, Cell) or not cell.adjustable_bits or cell.routing_trainable
                       for cell in cells)):
            raise ValueError("array execution expects an adjustable population head")
        head_kind = (model.metadata or {}).get("output_head", "inherited")
        if head_kind not in ("dense-unary", "inherited"):
            raise ValueError("array execution requires an inherited or dense unary head")
        head_type, head_entries = {
            "dense-unary": (UnaryHead, 2), "inherited": (ArrayHead, 8),
        }[head_kind]
        self.head = head_type(cells, upstream, model.classes, model.votes_per_class)
        self.head_cells = cells
        self.head_bits = unpack_words([cell.table for cell in cells], head_entries)
        self.head_pressure = np.array([pressures.get(signal, (0,) * head_entries) for signal in outputs],
                                      dtype=np.float32)

    def _head_words(self):
        return np.packbits(self.head_bits, axis=1, bitorder="little").ravel()

    def _trace_head(self, inputs, head_bits, timing):
        if timing is not None:
            start = process_time()
        words = self._head_words() if head_bits is None else np.packbits(head_bits, axis=1, bitorder="little").ravel()
        trace = self.head.trace(inputs, words)
        if timing is not None:
            timing["head_forward"] = process_time() - start
        return trace

    def forward(self, inputs, *, banks=None, head_bits=None, timing=None):
        traces = []
        for bank in self.banks if banks is None else banks:
            trace = trace_bank(inputs, bank.mixer, bank.activation)
            traces.append(trace)
            inputs = trace.outputs
        return ArrayForward(tuple(traces), self._trace_head(inputs, head_bits, timing))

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

    def step(self, batch, *, audit=False):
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

        evidence = []
        mixer_cpu = activation_cpu = 0.0
        for bank, trace, fitted in zip(self.banks, frozen.banks, fitting, strict=True):
            started = process_time()
            g_mix = None if bank.mixer_pressure is None else mixer_evidence(
                trace.inputs, trace.u0, trace.u1, trace.d0, trace.d1, fitted,
            )
            after_mixer = process_time()
            g_act = None if bank.activation_pressure is None else activation_evidence(
                trace.counts, fitted, bank.activation.shape[1],
            )
            mixer_cpu += after_mixer - started
            activation_cpu += process_time() - after_mixer
            evidence.append((g_mix, g_act))
        before_head_evidence = process_time()
        g_head = self.head.evidence(frozen.head, direct)
        after_evidence = process_time()

        proposals = []
        states = (None,) * len(self.banks) if self.activation_states is None else self.activation_states
        for bank, trace, fitted, (g_mix, g_act), memory in zip(self.banks, frozen.banks, fitting, evidence, states,
                                                            strict=True):
            options = {} if memory is None else {"activation_statistics": memory}
            proposals.append(self.bank_transition(
                trace.inputs, trace.counts, bank.mixer, bank.activation, fitted, g_mix, g_act,
                bank.mixer_pressure, bank.activation_pressure, threshold=self.threshold, unit_scale=1,
                allocation="greedy", conditional=self.conditional, pressure_policy="original",
                audit=audit, **options,
            ))
        head = fit_head(self.head_bits, g_head, self.head_pressure, threshold=self.threshold)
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


def build_composed_classifier(n_inputs, hidden_widths, classes, votes_per_class, seed, *,
                              composition="sequential", initialization="random", train_mixer=True,
                              train_activation=False, head="inherited"):
    """Initialize later dense banks as random, identity, or zero residual correction."""
    if composition not in ("sequential", "residual"):
        raise ValueError("composition must be sequential or residual")
    if initialization not in {
        "sequential": ("random", "identity"), "residual": ("random", "zero-correction"),
    }[composition]:
        raise ValueError("initialization does not match composition")
    model = build_dense_classifier(
        n_inputs, hidden_widths, classes, votes_per_class, seed, composition=composition,
        train_activation=train_activation, train_mixer=train_mixer, head=head,
    )
    if initialization == "random":
        return model
    widths = model.metadata["dense_widths"]
    if len(set(widths)) != 1:
        raise ValueError("identity initialization requires equal hidden widths")
    cells = list(model.program.cells)
    rng = Random(f"dense identity constants {seed}")
    stage = widths[0]
    for width in widths[1:]:
        ones = (width + 1) // 2 - 1
        for receiver in range(width):
            index = stage + receiver
            # The same constant locations serve the identity and zero-correction
            # controls. Only that receiver's diagonal unary entry differs.
            others = [source for source in range(width) if source != receiver]
            word = sum(3 << (2 * source) for source in rng.sample(others, ones))
            if initialization == "identity":
                word |= 2 << (2 * receiver)
            cells[index] = replace(cells[index], mixer=word)
        stage += width if composition == "sequential" else 2 * width
    return replace(model, program=replace(model.program, cells=tuple(cells)),
                   metadata={**model.metadata, "dense_initialization": initialization})


def build_programmable_classifier(n_inputs, hidden_widths, classes, seed, *, head="dense-unary",
                                  train_mixer=True, train_activation=True, initialization="random"):
    """Build sequential count-indexed LUT banks with a dense unary readout."""
    return build_composed_classifier(
        n_inputs, hidden_widths, classes, 128, seed, initialization=initialization, head=head,
        train_mixer=train_mixer, train_activation=train_activation,
    )


@dataclass(frozen=True)
class CompositionForward(ArrayForward):
    shortcuts: tuple

    @property
    def effective_banks(self):
        """Return the signal bank read by the next computational block."""
        return tuple(bank.outputs if shortcut is None else shortcut
                     for bank, shortcut in zip(self.banks, self.shortcuts, strict=True))

    def packed(self):
        layers = [self.banks[0].inputs]
        for bank, shortcut in zip(self.banks, self.shortcuts, strict=True):
            layers.append(bank.outputs)
            if shortcut is not None:
                layers.append(shortcut)
        layers.append(self.head.votes)
        return tuple(mask for layer in layers for mask in pack_columns(layer))


def _forced(values, first, force):
    if force is not None and first <= force[0] < first + values.shape[1]:
        values = values.copy()
        values[:, force[0] - first] = force[1]
    return values


class CompositionTrainer(ArrayTrainer):
    """Execute dense banks and explicit XORs, retaining each reconvergent edge."""

    _allow_residual = True

    def forward(self, inputs, *, banks=None, head_bits=None, force=None, timing=None):
        width_in = self.model.program.n_inputs
        if force is not None and (not 0 <= force[0] < width_in + self._head_start or force[1] not in (0, 1)):
            raise ValueError("an isolated intervention requires one input or body signal and bit")
        inputs = _forced(inputs, 0, force)
        traces, shortcuts = [], []
        selected = self.banks if banks is None else banks
        for bank, residual, start in zip(selected, self._residual_banks, self._bank_starts, strict=True):
            trace = trace_bank(inputs, bank.mixer, bank.activation)
            dense_first = start + width_in
            outputs = _forced(trace.outputs, dense_first, force)
            if outputs is not trace.outputs:
                trace = replace(trace, outputs=outputs)
            traces.append(trace)
            if residual:
                inputs = np.bitwise_xor(inputs, outputs)
                inputs = _forced(inputs, dense_first + outputs.shape[1], force)
                shortcuts.append(inputs)
            else:
                inputs = outputs
                shortcuts.append(None)
        return CompositionForward(tuple(traces), self._trace_head(inputs, head_bits, timing), tuple(shortcuts))

    def backward_credit(self, frozen, direct, *, terminal=None):
        """Reverse explicit XOR and dense operations in topological order."""
        if not any(self._residual_banks):
            return super().backward_credit(frozen, direct, terminal=terminal)
        numerator, mass = self.head.backward(frozen.head, direct) if terminal is None else terminal
        numerators, masses, fitting = [], [], []
        for index in reversed(range(len(frozen.banks))):
            bank = frozen.banks[index]
            residual = self._residual_banks[index]
            shortcut = None
            if residual:
                outgoing = fit_credit(numerator, mass)
                # R(h,f)=h XOR f. Edge signs depend on the *other* frozen bit.
                # Even in a zero-correction branch the shortcut edge retains unit
                # immediate mass and the residual receiver gets a fitting wish.
                shortcut_mass = np.ones_like(mass)
                shortcut = outgoing * (1 - 2 * bank.outputs.astype(np.int8, copy=False))
                numerator = outgoing * (1 - 2 * bank.inputs.astype(np.int8, copy=False))
                mass = shortcut_mass
            fitted = fit_credit(numerator, mass)
            fitting.append(fitted)
            numerators.append(numerator)
            masses.append(mass)
            if index:
                numerator, mass = dense_backward(bank, fitted)
                if shortcut is not None:
                    numerator = numerator + shortcut
                    # Upcast prior to summation: narrow local edge counts may
                    # just fill their own representation.
                    mass = mass.astype(np.result_type(mass.dtype, shortcut_mass.dtype, np.int64)) + shortcut_mass
        fitting.reverse()
        numerators.reverse()
        masses.reverse()
        return fitting, numerators, masses


def build_learner(*, input_bits=784, width=32, depth=1, classes=10, votes_per_class=128, seed=42,
                  bank_transition=fit_dense):
    """Build the standard FP32 learner, with zero-correction XORs at depth."""
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    widths = (width,) * depth
    if depth == 1:
        model = build_dense_classifier(input_bits, widths, classes, votes_per_class, seed, train_activation=False)
        trainer = ArrayTrainer
    else:
        model = build_composed_classifier(input_bits, widths, classes, votes_per_class, seed,
                                          composition="residual", initialization="zero-correction")
        trainer = CompositionTrainer
    return trainer(model, bank_transition=bank_transition)
