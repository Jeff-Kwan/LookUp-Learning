"""Vectorized learning of programmable Lookup–Count–Lookup networks."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .architecture import build_programmable_classifier
from .behavior import dense_backward, fit_credit
from .connectivity import ResidualTrace, connected_backward, trace_coupling, trace_residual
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
    connectivity: str = "sequential"

    def packed(self):
        layers = (self.banks[0].inputs, *(bank.outputs for bank in self.banks), self.head.votes)
        return tuple(mask for layer in layers for mask in pack_columns(layer))

    def states(self):
        """Return each logical state in its readout order."""
        outputs = tuple(bank.outputs for bank in self.banks)
        if self.connectivity == "persistent":
            return tuple(np.concatenate(outputs[:i], axis=1) for i in range(1, len(outputs) + 1))
        if self.connectivity == "coupling":
            a, b = np.split(outputs[0], 2, axis=1)
            states = [outputs[0]]
            for index, correction in enumerate(outputs[1:], 1):
                if index % 2:
                    b = correction
                else:
                    a = correction
                states.append(np.concatenate((a, b), axis=1))
            return tuple(states)
        return outputs


@dataclass(frozen=True)
class ArrayUpdate:
    forward: ArrayForward
    fitting: tuple
    evidence: tuple
    dense_results: tuple
    head_result: object
    timing: dict
    entries: dict | None = None
    transitions: tuple = ()
    collective: dict | None = None


def _words(rows):
    return tuple(int.from_bytes(row, "little") for row in np.packbits(rows, axis=1, bitorder="little"))


def prepare_batch(batch):
    inputs, labels = batch
    labels = np.frombuffer(labels, dtype=np.uint8) if isinstance(labels, bytes) else np.asarray(labels, dtype=np.intp)
    return unpack_columns(inputs, len(labels)), labels


class ArrayTrainer:
    """Execute and adapt a programmable model without repacking its hidden layers."""

    def __init__(
        self, model, *, state=None, activation_states=None,
        objective="raw", backward="sensitive", policy="greedy", threshold=None,
        eta=1 / 64, seed=42, optimizer_state=None, commitment="fixed",
    ):
        if objective not in ("raw", "count"):
            raise ValueError("choose raw or count supervision")
        if backward not in ("sensitive", "fanout", "additive"):
            raise ValueError("choose sensitive, fanout, or additive backward evidence")
        if policy not in ("greedy", "ordinary", "statistical", "sign"):
            raise ValueError("choose greedy, ordinary, statistical, or sign adaptation")
        if commitment != "fixed" and policy != "statistical":
            raise ValueError("only statistical adaptation supports evidence-priority commitment")
        if threshold is None:
            threshold = 4 if policy in ("statistical", "sign") else INERTIA_THRESHOLD
        with np.errstate(over="ignore", under="ignore"):
            threshold = np.float32(threshold)
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("the adaptation threshold must be positive and finite in FP32")
        if policy == "greedy" and optimizer_state is not None:
            raise ValueError("greedy adaptation uses ordinary pressure in the snapshot")
        if policy != "greedy" and activation_states is not None:
            raise ValueError("global adaptation has its own memory for every LUT family")
        self.objective = objective
        self.backward = backward
        self.policy = policy
        self.threshold = float(threshold)
        self.adaptation = None
        if policy == "sign":
            from .sign_history import SignAdaptation

            self.adaptation = (
                SignAdaptation(threshold=threshold, eta=eta, seed=seed)
                if optimizer_state is None else SignAdaptation.from_payload(optimizer_state)
            )
        elif policy != "greedy":
            from .adaptation import GlobalAdaptation

            self.adaptation = (
                GlobalAdaptation(memory=policy, threshold=threshold, eta=eta, seed=seed, commitment=commitment)
                if optimizer_state is None else GlobalAdaptation.from_payload(optimizer_state)
            )
        if self.adaptation is not None and (
            self.adaptation.memory != policy or self.adaptation.threshold != threshold or self.adaptation.eta != eta
            or getattr(self.adaptation, "commitment", "fixed") != commitment
        ):
            raise ValueError("global adaptation state differs from the requested settings")
        self.model = model
        program = model.program
        if program.cells[0].receiving_entries is not None:
            raise ValueError("train fixed-resolution receivers with the shallow constructive learner")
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
            activation = unpack_words([cell.activation for cell in cells], receiver.activation_bits)
            start = program.n_inputs + cursor
            bank_pressure = read_pressure(range(start, start + width), receiver.adjustable_bits) \
                if receiver.adjustable_bits else None
            mixer_pressure = activation_pressure = None
            if receiver.train_mixer:
                mixer_pressure = np.ascontiguousarray(bank_pressure[:, :2 * fan_in]).reshape(width, fan_in, 2)
            if receiver.train_activation:
                activation_pressure = np.ascontiguousarray(bank_pressure[:, -receiver.activation_bits:])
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
        sources = model.readout_sources
        self.head = UnaryHead(self.head_cells, sources, model.classes, model.votes_per_class)
        self.head_bits = unpack_words([cell.table for cell in self.head_cells], 2)
        self.head_pressure = read_pressure(program.outputs, 2)
        if model.connectivity in ("persistent", "coupling"):
            offsets = np.cumsum((0, *model.hidden_widths))
            self._bank_slices = tuple(slice(start, end) for start, end in zip(offsets[:-1], offsets[1:], strict=True))
            self._hidden_width = cursor
            self._readout_columns = np.asarray(sources) - program.n_inputs
            self._mixer_columns = tuple(np.asarray(bank[0].sources) - program.n_inputs for bank in self._bank_cells)
            if model.connectivity == "coupling":
                self._shortcut_columns = tuple(np.asarray([cell.shortcut for cell in bank]) - program.n_inputs
                                               for bank in self._bank_cells[1:])

    def forward(self, inputs, *, banks=None, head_bits=None, timing=None, disabled_shortcuts=(), forced_feature=None):
        """Trace executable banks, optionally intervening on a shortcut or bank feature."""
        connectivity = self.model.connectivity
        disabled = frozenset(disabled_shortcuts)
        residual = connectivity in ("xor", "count_additive")
        coupling = connectivity == "coupling"
        if disabled and (not (residual or coupling) or not disabled.issubset(range(1, len(self.banks)))):
            raise ValueError("only later residual banks have fixed shortcuts")
        graph = connectivity in ("persistent", "coupling")
        if graph:
            if banks is not None:
                banks = tuple(banks)
                if len(banks) != len(self.banks):
                    raise ValueError("a connected state requires every configured bank")
            hidden = np.empty((len(inputs), self._hidden_width), dtype=np.int8)
        if forced_feature is not None:
            target, columns, value = forced_feature
            columns = np.asarray(columns)
            if (not 0 <= target < len(self.banks) or columns.shape != (len(inputs),)
                    or columns.dtype.kind not in "iu" or np.any(columns < 0)
                    or np.any(columns >= self.model.hidden_widths[target]) or value not in (0, 1)):
                raise ValueError("force one valid feature per example in the requested bank")
        traces = []
        for index, bank in enumerate(self.banks if banks is None else banks):
            if index and connectivity == "accumulating":
                inputs = np.concatenate([trace.outputs for trace in traces], axis=1)
            elif index and graph:
                inputs = hidden[:, self._mixer_columns[index]]
            if index and coupling:
                shortcut = hidden[:, self._shortcut_columns[index - 1]]
                trace = trace_coupling(inputs, shortcut, bank.mixer, bank.activation,
                                       use_shortcut=index not in disabled)
            elif index and residual:
                trace = trace_residual(inputs, bank.mixer, bank.activation, connectivity,
                                       use_shortcut=index not in disabled)
            else:
                trace = trace_bank(inputs, bank.mixer, bank.activation)
            if forced_feature is not None and index == target:
                outputs = trace.outputs.copy()
                outputs[np.arange(len(outputs)), columns] = value
                trace = replace(trace, outputs=outputs)
            traces.append(trace)
            inputs = trace.outputs
            if graph:
                hidden[:, self._bank_slices[index]] = inputs

        if graph:
            inputs = hidden[:, self._readout_columns]

        if timing is not None:
            start = process_time()
        if head_bits is None:
            head_bits = self.head_bits
        words = np.packbits(head_bits, axis=1, bitorder="little").ravel()
        head = self.head.trace(inputs, words)
        if timing is not None:
            timing["head_forward"] = process_time() - start
        return ArrayForward(tuple(traces), head, connectivity)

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

    def backward_credit(self, frozen, terminal):
        if self.model.connectivity != "sequential":
            if self.backward != "additive":
                raise ValueError("connected banks require additive backward evidence")
            if self.model.connectivity in ("persistent", "coupling"):
                return self._state_backward(frozen, terminal)
            return connected_backward(frozen.banks, terminal, accumulating=self.model.connectivity == "accumulating")
        fitting = [terminal]
        for downstream in reversed(frozen.banks[1:]):
            numerator, mass = dense_backward(downstream, fitting[-1], sensitive_counts=self.backward == "sensitive")
            if self.backward == "sensitive":
                numerator = fit_credit(numerator, mass)
            elif self.backward == "fanout":
                numerator /= np.float32(downstream.outputs.shape[1])
            fitting.append(numerator)
        return tuple(reversed(fitting))

    def _state_backward(self, frozen, terminal):
        """Merge direct readout and additive local wishes in shared units."""
        if terminal.shape != frozen.head.features.shape:
            raise ValueError("terminal wishes must match the connected readout features")
        wishes = np.zeros((len(terminal), self._hidden_width), dtype=terminal.dtype)
        wishes[:, self._readout_columns] = terminal
        for index in range(len(frozen.banks) - 1, 0, -1):
            trace = frozen.banks[index]
            outgoing = wishes[:, self._bank_slices[index]]
            numerator, _ = dense_backward(trace, outgoing, sensitive_counts=False)
            wishes[:, self._mixer_columns[index]] += numerator
            if self.model.connectivity == "coupling":
                wishes[:, self._shortcut_columns[index - 1]] += outgoing * trace.joint_source_sensitivity
        return tuple(wishes[:, bank] for bank in self._bank_slices)

    def step(self, batch, *, eta=None):
        if self.model.connectivity != "sequential" and self.adaptation is None:
            raise ValueError("connected banks require global adaptation")
        frozen, fitting, direct, timing = self._learning_trace(batch)
        if self.adaptation is not None:
            return self._global_step(frozen, fitting, direct, timing, eta)
        if eta is not None:
            raise ValueError("an update probability is only used for global adaptation")
        return self._greedy_step(frozen, fitting, direct, timing)

    def _learning_trace(self, batch, *, banks=None, head_bits=None):
        """Obtain local learning evidence in the supplied executable context."""
        inputs, labels = batch
        timing = {}
        start = process_time()
        frozen = self.forward(inputs, timing=timing, banks=banks, head_bits=head_bits)
        after_forward = process_time()
        direct = self.head.direct(frozen.head, labels, self.objective)
        after_direct = process_time()
        terminal = self.head.backward(frozen.head, direct)
        after_terminal = process_time()
        fitting = self.backward_credit(frozen, terminal)
        after_backward = process_time()

        timing.update(
            forward=after_forward - start,
            direct_graded_credit=after_direct - after_forward,
            terminal_credit=after_terminal - after_direct,
            backward_graded=after_backward - after_direct,
            body_backward=after_backward - after_terminal,
        )
        return frozen, fitting, direct, timing

    def _greedy_step(self, frozen, fitting, direct, timing):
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
                bank.mixer_pressure, bank.activation_pressure, threshold=self.threshold,
                activation_statistics=memory,
            ))
        head = fit_entries(self.head_bits, g_head, self.head_pressure, threshold=self.threshold)

        # Every proposal is derived from the same frozen trace before any shape changes.
        if self.activation_states is not None:
            self.activation_states = tuple(p.activation_statistics.state if m is not None else None
                                           for p, m in zip(proposals, states, strict=True))
        self.banks = [BankState(p.mixer, p.activation, p.mixer_pressure, p.activation_pressure) for p in proposals]
        self.head_bits, self.head_pressure = head.bits, head.pressure
        timing.update(
            entry_evidence=after_evidence - after_backward,
            mixer_entry_evidence=mixer_cpu,
            activation_entry_evidence=activation_cpu,
            head_entry_evidence=after_evidence - before_head_evidence,
            optimizer=process_time() - after_evidence,
        )
        return ArrayUpdate(frozen, fitting, (*evidence, g_head), tuple(proposals), head, timing)

    def _history_inputs(self, frozen, fitting, direct, families):
        """Return the default, unweighted observations for global adaptation."""
        return families

    def _receiving_family(self, trace, fitting, activation, moments):
        """Prepare the receiving entries described by one frozen bank."""
        return activation, moments(trace, fitting, activation.shape[1])

    def _compile_receiving(self, activation, proposal):
        """Return the ordinary count-indexed table after receiving adaptation."""
        return proposal.bits

    def _global_evidence(self, frozen, fitting, direct, timing, *, banks=None, head_bits=None, kinds=None):
        """Reduce the selected parameter families using one frozen trace."""
        if self.policy == "sign":
            from .sign_history import mixer_sign_evidence as mixer_moments
            from .sign_history import output_sign_evidence as output_moments
            from .sign_history import receiving_sign_evidence as receiving_moments
        else:
            from .adaptation import mixer_moments, output_moments, receiving_moments

        started = process_time()
        banks = self.banks if banks is None else banks
        head_bits = self.head_bits if head_bits is None else head_bits
        families, evidence = {}, []
        mixer_cpu = activation_cpu = 0.0
        for index, (bank, trace, fitted) in enumerate(zip(banks, frozen.banks, fitting, strict=True)):
            clock = process_time()
            mixer = None
            if bank.mixer_pressure is not None and (kinds is None or "mixer" in kinds):
                mixer = mixer_moments(trace, fitted)
                families[f"bank{index}.mixer"] = (bank.mixer, mixer)
            after_mixer = process_time()
            receiving = None
            if bank.activation_pressure is not None and (kinds is None or "receiving" in kinds):
                receiving_fitting = fitted
                if isinstance(trace, ResidualTrace) and trace.receiving_direction is not None:
                    receiving_fitting = fitted * trace.receiving_direction
                coefficients, receiving = self._receiving_family(
                    trace, receiving_fitting, bank.activation, receiving_moments,
                )
                families[f"bank{index}.receiving"] = (coefficients, receiving)
            mixer_cpu += after_mixer - clock
            activation_cpu += process_time() - after_mixer
            evidence.append((mixer, receiving))
        head_started = process_time()
        head_evidence = None
        if kinds is None or "head" in kinds:
            head_evidence = output_moments(frozen.head, direct)
            families["head"] = (head_bits, head_evidence)
        head_cpu = process_time() - head_started
        families = self._history_inputs(frozen, fitting, direct, families)
        timing.update(
            entry_evidence=process_time() - started,
            mixer_entry_evidence=mixer_cpu,
            activation_entry_evidence=activation_cpu,
            head_entry_evidence=head_cpu,
        )
        return families, (*evidence, head_evidence)

    def _proposed_executable(self, banks, head_bits, entries):
        """Construct the replacements without publishing the executable."""
        updated_banks = []
        for index, bank in enumerate(banks):
            mixer = entries.get(f"bank{index}.mixer")
            receiving = entries.get(f"bank{index}.receiving")
            updated_banks.append(replace(
                bank, mixer=bank.mixer if mixer is None else mixer.bits,
                activation=bank.activation if receiving is None else self._compile_receiving(bank.activation, receiving),
            ))
        return updated_banks, head_bits if "head" not in entries else entries["head"].bits

    def _global_step(self, frozen, fitting, direct, timing, eta):
        families, evidence = self._global_evidence(frozen, fitting, direct, timing)
        started = process_time()
        entries = self.adaptation.step(families, eta=eta)
        # Publish only once the adapter has proposed every family.
        self.banks, self.head_bits = self._proposed_executable(self.banks, self.head_bits, entries)
        timing["optimizer"] = process_time() - started
        return ArrayUpdate(frozen, fitting, evidence, (), entries["head"], timing, entries)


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
