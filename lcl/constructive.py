"""Immutable shallow LCL programs and finite-intervention development."""

from dataclasses import dataclass, replace
from functools import cached_property
from decimal import Decimal, localcontext
from fractions import Fraction
from math import fsum

import numpy as np

from .adaptation import GlobalAdaptation, mixer_moments, output_moments, receiving_moments
from .architecture import Model, build_programmable_classifier
from .behavior import contribution_credit
from .count_quant import count_quant, cq_indices, cq_surrogate
from .dense import DenseReceiver
from .kernels import PackedUnaryCount, _bit_array, trace_bank, unary_counts, unpack_words
from .program import Cell, Program
from .stability import _log_count_ratios, count_decision
from .unary_head import UnaryDirect, UnaryHeadTrace, count_feature_wish


@dataclass(frozen=True)
class Module:
    """An ordinary dense receiver and one unary output word per class."""

    receiver: DenseReceiver
    outputs: tuple[int, ...]


@dataclass(frozen=True)
class ShallowProgram:
    """Class-score executable with a fixed interface and possibly zero modules."""

    n_inputs: int
    classes: int
    modules: tuple[Module, ...] = ()
    receiving_entries: int | None = None

    def __post_init__(self):
        if (type(self.n_inputs) is not int or type(self.classes) is not int
                or self.n_inputs < 1 or self.classes < 2):
            raise ValueError("a shallow program needs inputs and at least two classes")
        sources = tuple(range(self.n_inputs))
        if self.receiving_entries is not None:
            if type(self.receiving_entries) is not int or self.receiving_entries < 1:
                raise ValueError("receiving entries must be a positive integer")
            if self.receiving_entries == self.n_inputs + 1:
                object.__setattr__(self, "receiving_entries", None)
        modules = tuple(self.modules)
        for module in modules:
            if (not isinstance(module, Module) or not isinstance(module.receiver, DenseReceiver)
                    or module.receiver.sources != sources or module.receiver.shortcut is not None
                    or module.receiver.receiving_entries != self.receiving_entries
                    or type(module.outputs) is not tuple or len(module.outputs) != self.classes
                    or any(type(word) is not int or not 0 <= word < 4 for word in module.outputs)):
                raise ValueError("modules must share the ordinary shallow interface")
        _check_width(len(modules), self.classes)
        object.__setattr__(self, "modules", modules)

    @property
    def width(self):
        return len(self.modules)

    @property
    def activation_bits(self):
        return self.n_inputs + 1 if self.receiving_entries is None else self.receiving_entries

    def append(self, other):
        if (self.n_inputs, self.classes, self.receiving_entries) != (
            other.n_inputs, other.classes, other.receiving_entries,
        ):
            raise ValueError("program interfaces differ")
        return replace(self, modules=self.modules + other.modules)

    def to_model(self):
        """Export a nonempty program using the ordinary classifier format."""
        if not self.width:
            raise ValueError("use the shallow format to serialize an empty classifier")
        receivers = tuple(module.receiver for module in self.modules)
        head = tuple(Cell(module.outputs[c], (self.n_inputs + i,))
                     for c in range(self.classes) for i, module in enumerate(self.modules))
        start = self.n_inputs + self.width
        return Model(Program(self.n_inputs, receivers + head, tuple(range(start, start + len(head)))),
                     self.classes, (self.width,))

    @classmethod
    def from_model(cls, model):
        if len(model.hidden_widths) != 1 or model.connectivity != "sequential":
            raise ValueError("the active classifier must be an ordinary shallow model")
        width, = model.hidden_widths
        cells = model.program.cells
        return cls(model.program.n_inputs, model.classes, tuple(
            Module(cell, tuple(cells[(c + 1) * width + i].table for c in range(model.classes)))
            for i, cell in enumerate(cells[:width])
        ), receiving_entries=cells[0].receiving_entries)

    def to_payload(self):
        payload = {"format": "lcl-shallow-v1", "n_inputs": self.n_inputs, "classes": self.classes,
                   "modules": [[m.receiver.mixer, m.receiver.activation, *m.outputs] for m in self.modules],
                   "trainable": [[m.receiver.train_mixer, m.receiver.train_activation] for m in self.modules]}
        if self.receiving_entries is not None:
            payload.update(format="lcl-shallow-v2", receiving_entries=self.receiving_entries)
        return payload

    @classmethod
    def from_payload(cls, data):
        if data["format"] not in ("lcl-shallow-v1", "lcl-shallow-v2"):
            raise ValueError("unknown shallow executable format")
        inputs = data["n_inputs"]
        sources = tuple(range(inputs))
        entries = data["receiving_entries"] if data["format"] == "lcl-shallow-v2" else None
        modules = tuple(Module(DenseReceiver(sources, mixer, table, *flags, receiving_entries=entries),
                               tuple(outputs))
                        for (mixer, table, *outputs), flags in zip(data["modules"], data["trainable"], strict=True))
        return cls(inputs, data["classes"], modules, receiving_entries=entries)


def _check_width(width, classes):
    if 2 * classes * (int(width) + 2) ** 2 > np.iinfo(np.int64).max:
        raise OverflowError("shallow class-score intervention products must fit int64")


def initialize(n_inputs, classes, width, seed, *, zero=None, receiving_entries=None, train_activation=True):
    """Initialize a shallow bank with the existing LCL random mixer."""
    if type(width) is not int or width < 1:
        raise ValueError("prospective width must be positive")
    interface = ShallowProgram(n_inputs, classes, receiving_entries=receiving_entries)
    model = build_programmable_classifier(n_inputs, (width,), classes, seed, train_activation=train_activation)
    bank = ShallowProgram.from_model(model)
    if interface.receiving_entries is not None:
        entries = interface.receiving_entries
        midpoint = (1 << entries) - (1 << (entries // 2))
        modules = tuple(replace(module, receiver=replace(module.receiver, activation=midpoint,
                                                         receiving_entries=entries)) for module in bank.modules)
        bank = replace(interface, modules=modules)
    if zero is None:
        zero = receiving_entries is None and train_activation
    if not zero:
        return bank
    rng = np.random.default_rng(seed)
    modules = []
    for module in bank.modules:
        votes = tuple(word & 2 for word in module.outputs)
        if not any(votes):
            chosen = int(rng.integers(classes))
            votes = tuple(2 * int(c == chosen) for c in range(classes))
        modules.append(Module(replace(module.receiver, activation=0), votes))
    return replace(bank, modules=tuple(modules))


def _pack(bits):
    return tuple(int.from_bytes(row, "little") for row in np.packbits(bits, axis=1, bitorder="little"))


@dataclass(frozen=True)
class CQTrace:
    inputs: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    addresses: np.ndarray
    outputs: np.ndarray


class CompiledBank:
    """Vectorized execution of an immutable program, without optimizer arrays."""

    def __init__(self, program):
        self.program = program
        width, n_inputs, classes = program.width, program.n_inputs, program.classes
        self.mixer = unpack_words([m.receiver.mixer for m in program.modules], 2 * n_inputs).reshape(width, n_inputs, 2)
        self.receiving = unpack_words([m.receiver.activation for m in program.modules], program.activation_bits)
        self.head = unpack_words([m.outputs[c] for c in range(classes) for m in program.modules], 2)
        self.words = np.packbits(self.head, axis=1, bitorder="little").ravel()
        self.head_matrix = self.words.reshape(classes, width)
        for array in (self.mixer, self.receiving, self.head, self.words, self.head_matrix):
            array.setflags(write=False)

    @cached_property
    def cq_weights(self):
        weights = self.mixer[..., 1].astype(np.float32) - self.mixer[..., 0]
        return weights, self.mixer[..., 0].sum(axis=1, dtype=np.int32)

    @cached_property
    def cq_output_change(self):
        return (self.head_matrix >> 1).astype(np.int8) - (self.head_matrix & 1).astype(np.int8)

    @cached_property
    def cq_packed_mixer(self):
        return PackedUnaryCount(self.mixer[..., 0], self.mixer[..., 1])

    @cached_property
    def cq_packed_readout(self):
        return PackedUnaryCount(self.head_matrix & 1, self.head_matrix >> 1)

    def cq_trace(self, inputs, *, integer_only=False):
        if integer_only:
            counts = self.cq_packed_mixer(inputs)
        elif self.program.n_inputs > 2**24:
            counts = unary_counts(inputs, self.mixer[..., 0], self.mixer[..., 1])
        else:
            weights, bias = self.cq_weights
            counts = (inputs.astype(np.float32, copy=False) @ weights.T).astype(np.int32) + bias
        entries = self.program.activation_bits
        indices = cq_indices(counts, self.program.n_inputs, entries)
        addresses = np.minimum(indices, entries - 1)
        return CQTrace(inputs, counts, indices, addresses,
                       self.receiving[np.arange(self.program.width), addresses])

    def cq_slopes(self, trace):
        slopes, _ = cq_surrogate(self.receiving, trace.counts, self.program.n_inputs)
        return slopes

    def readout(self, hidden, columns=slice(None), *, integer_only=False):
        """Sum the unary output votes from a selection of receiver columns."""
        words = self.head_matrix[:, columns]
        if integer_only or not words.shape[1]:
            return unary_counts(hidden[:, columns], words & 1, words >> 1,
                                integer_only=integer_only).astype(np.int64, copy=False)
        from .unary_count import UnaryCount
        return UnaryCount(np.stack((words & 1, words >> 1), axis=-1)).forward(hidden[:, columns])

    def receiving_addresses(self, counts):
        if self.program.receiving_entries is None:
            return counts
        return count_quant(counts, self.program.n_inputs, self.program.activation_bits)

    def trace_receivers(self, inputs, *, integer_only=False):
        return trace_bank(inputs, self.mixer, self.receiving, normalized=self.program.receiving_entries is not None,
                          integer_only=integer_only)

    def scores(self, inputs):
        x = _bit_array(inputs, ndim=2)
        if x.shape[1] != self.program.n_inputs:
            raise ValueError("input width differs from the program interface")
        if not self.program.width:
            return np.zeros((len(x), self.program.classes), dtype=np.int64)
        from .unary_count import UnaryCount
        counts = UnaryCount(self.mixer).forward(x)
        return self.readout(self.receiving[np.arange(self.program.width), self.receiving_addresses(counts)])

    def trace(self, inputs, active):
        bank = self.trace_receivers(inputs)
        active = np.asarray(active)
        if (active.shape != (len(inputs), self.program.classes) or active.dtype.kind not in "iu"
                or np.any(active < 0)):
            raise ValueError("active scores must be aligned nonnegative integers")
        _check_width(int(active.max(initial=0)) + self.program.width, self.program.classes)
        scores = active.astype(np.int64, copy=False) + self.readout(bank.outputs)
        return bank, UnaryHeadTrace(bank.outputs, scores, self.words)

    def revised(self, mixer, receiving, head):
        width = self.program.width
        words = _pack(head)
        modules = tuple(
            Module(replace(module.receiver, mixer=u, activation=t), tuple(words[c * width + i]
                   for c in range(self.program.classes)))
            for i, (module, u, t) in enumerate(zip(self.program.modules,
                                                   _pack(mixer.reshape(width, -1)), _pack(receiving), strict=True))
        )
        return replace(self.program, modules=modules)


def _gain_ratios(before, after, targets):
    masses = before + 1
    revised = after + 1
    numerator = masses.sum(axis=1)[:, None] * revised
    denominator = revised.sum(axis=1)[:, None] * masses
    if targets.ndim == 1:
        rows = np.arange(len(targets))
        return numerator[rows, targets], denominator[rows, targets]
    return numerator, denominator


def gain_terms(before, after, targets):
    """Stable per-class weighted terms, or one true-class term per example."""
    numerator, denominator = _gain_ratios(before, after, targets)
    terms = _log_count_ratios(numerator, denominator)
    return terms if targets.ndim == 1 else terms * targets


def gain_rows(before, after, targets):
    terms = gain_terms(before, after, targets)
    return terms if targets.ndim == 1 else terms.sum(axis=1)


def gain_decision(before, after, targets):
    """Return mean gain and verified sign, with extra precision on soft ties."""
    if targets.ndim == 1:
        return count_decision(before, after, targets)
    numerator, denominator = _gain_ratios(before, after, targets)
    terms = _log_count_ratios(numerator, denominator) * targets
    gain = fsum(terms.flat)
    if abs(gain) > 24 * np.finfo(float).eps * fsum(np.abs(terms).flat):
        return gain / len(targets), 1 if gain > 0 else -1

    # Group equal odds first, including reciprocal pairs. Exact cancellation
    # is common when outputs abstain or values have a balanced specification.
    groups = {}
    for a, b, t in zip(numerator.flat, denominator.flat, targets.flat, strict=True):
        if a == b or t == 0:
            continue
        ratio = Fraction(int(max(a, b)), int(min(a, b)))
        weight = Fraction(float(t)) * (1 if a > b else -1)
        groups[ratio] = groups.get(ratio, 0) + weight
    groups = {ratio: weight for ratio, weight in groups.items() if weight}
    if not groups:
        return 0.0, 0
    for precision in (64, 128):
        with localcontext() as ctx:
            ctx.prec = precision
            exact_terms = [(Decimal(r.numerator) / Decimal(r.denominator)).ln()
                           * Decimal(w.numerator) / Decimal(w.denominator) for r, w in groups.items()]
            refined = sum(exact_terms)
            if abs(refined) > Decimal(10) ** (4 - precision) * sum(map(abs, exact_terms)):
                return float(refined / len(targets)), 1 if refined > 0 else -1
    return 0.0, 0


def mixture(before, contribution):
    """Per-example additive mixture coefficient, TV, and bank-size inputs."""
    n = before.sum(axis=1) + before.shape[1]
    m = contribution.sum(axis=1)
    p = (before + 1) / n[:, None]
    r = np.divide(contribution, m[:, None], out=np.zeros(p.shape), where=m[:, None] != 0)
    weight = m / (n + m)
    after = (before + contribution + 1) / (n + m)[:, None]
    return n, m, weight, .5 * np.abs(after - p).sum(axis=1), .5 * np.abs(r - p).sum(axis=1)


class Prospective:
    """A trainable bank with no access to the active executable."""

    def __init__(self, program, policy, *, optimizer=None):
        if not program.width or any(not (m.receiver.train_mixer and m.receiver.train_activation)
                                   for m in program.modules):
            raise ValueError("every prospective entry must be editable")
        if (policy not in ("sign", "statistical", "analytical") or optimizer is not None and policy != "statistical"
                or policy == "analytical" and (program.width != 1 or program.classes != 2)):
            raise ValueError("invalid prospective policy or optimizer")
        self.bank = CompiledBank(program)
        self.policy = policy
        self.adapter = None
        if policy == "statistical":
            self.adapter = (GlobalAdaptation("statistical", threshold=2, eta=1)
                            if optimizer is None else GlobalAdaptation.from_payload(optimizer))
            if (self.adapter.memory, self.adapter.threshold, self.adapter.eta, self.adapter.commitment) != (
                "statistical", 2, 1, "fixed"
            ):
                raise ValueError("prospective optimizer must use the fixed H=2 control")

    def evidence(self, inputs, active, targets):
        """Aggregate every editable entry against the same frozen trace."""
        trace, head = self.bank.trace(inputs, active)
        direct = UnaryDirect(*contribution_credit(head.scores, targets, "count"), "count")
        coefficients = ((self.bank.head_matrix >> 1).astype(np.int8)
                        - (self.bank.head_matrix & 1).astype(np.int8))
        wish = count_feature_wish(head.scores, head.features, coefficients, direct.labels)
        families = {
            "mixer": (self.bank.mixer, mixer_moments(trace, wish)),
            "receiving": (self.bank.receiving, receiving_moments(trace, wish, self.bank.program.activation_bits)),
            "head": (self.bank.head, output_moments(head, direct)),
        }
        return families, trace, head, coefficients

    def _opposing_mask(self, name, bits, moments, trace, head, coefficients, targets):
        signed = (1 - 2 * bits.astype(np.int8)) * moments.signed
        positive = signed > 0
        # Resolve FP32 reductions near zero against the exact score intervention.
        radius = 16 * np.finfo(np.float32).eps * len(targets) * np.sqrt(moments.squared)
        checks = 0
        for key in zip(*np.nonzero(np.abs(signed) <= radius), strict=True):
            if name == "head":
                entry, address = key
                category, unit = divmod(entry, self.bank.program.width)
                delta = np.zeros_like(head.scores)
                delta[:, category] = (trace.outputs[:, unit] == address) * (1 - 2 * int(bits[key]))
            else:
                unit = key[0]
                if name == "mixer":
                    source, address = key[1:]
                    count = trace.counts[:, unit] + (trace.inputs[:, source] == address) * (1 - 2 * int(bits[key]))
                    address_after = self.bank.receiving_addresses(count)
                    shift = self.bank.receiving[unit, address_after].astype(np.int8) - trace.outputs[:, unit]
                else:
                    shift = (trace.addresses[:, unit] == key[1]) * (1 - 2 * int(bits[key]))
                delta = shift[:, None] * coefficients[:, unit]
            if np.any(delta):
                positive[key] = gain_decision(head.scores, head.scores + delta, targets)[1] > 0
                checks += 1
        return positive, checks

    def _fit_tables(self, inputs, active, targets):
        bank = self.bank
        trace, head = bank.trace(inputs, active)
        votes = np.stack((bank.head[:, 0], bank.head[:, 1])).astype(np.int64)
        zero = head.scores - votes[trace.outputs[:, 0]] + votes[0]
        one = zero - votes[0] + votes[1]
        receiving = bank.receiving.copy()
        evaluations = rows = 0
        for k in np.unique(trace.addresses[:, 0]):
            cohort = trace.addresses[:, 0] == k
            _, sign = gain_decision(zero[cohort], one[cohort], targets[cohort])
            if sign:
                receiving[0, k] = sign > 0
            evaluations += 1
            rows += int(cohort.sum())
        # Re-execute the fitted receiver, then enumerate the two-class vote
        # vectors separately on each address's disjoint examples.
        changed = CompiledBank(bank.revised(bank.mixer, receiving, bank.head))
        features = changed.trace(inputs, active)[0].outputs[:, 0]
        output = bank.head.copy()
        for address in (0, 1):
            cohort = features == address
            if not cohort.any():
                continue
            best = votes[address]
            votes_on_rows = active[cohort]
            for candidate in ((0, 0), (0, 1), (1, 0), (1, 1)):
                if np.array_equal(best, candidate):
                    continue
                if gain_decision(votes_on_rows + best, votes_on_rows + candidate, targets[cohort])[1] > 0:
                    best = candidate
                evaluations += 1
                rows += int(cohort.sum())
            output[:, address] = best
        self.bank = CompiledBank(bank.revised(bank.mixer, receiving, output))
        return evaluations, rows

    def step(self, inputs, active, targets):
        old = self.bank
        families, trace, head, coefficients = self.evidence(inputs, active, targets)
        evaluations = rows = 0
        if self.adapter is not None:
            proposed = {name: fit.bits for name, fit in self.adapter.step(families).items()}
        else:
            proposed = {}
            for name, (bits, moments) in families.items():
                if self.policy == "analytical" and name != "mixer":
                    proposed[name] = bits
                else:
                    mask, checks = self._opposing_mask(name, bits, moments, trace, head, coefficients, targets)
                    proposed[name] = bits ^ mask
                    evaluations += checks
                    rows += checks * len(targets)
        self.bank = CompiledBank(old.revised(**proposed))
        if self.policy == "analytical":
            evaluations_fit, rows_fit = self._fit_tables(inputs, active, targets)
            evaluations += evaluations_fit
            rows += rows_fit
        stats = {}
        for name, (bits, m) in families.items():
            summed = np.ldexp(m.signed.astype(np.float64), m.exponent)
            stats[name] = {"entries": bits.size, "observed": int(np.count_nonzero(m.squared)),
                           "mean_abs_summed_evidence": float(np.abs(summed).mean()),
                           "changes": int(np.count_nonzero(bits != getattr(self.bank, name)))}
        return stats, evaluations, rows

    def optimizer_payload(self):
        return self.adapter.to_payload() if self.adapter is not None else None

    @property
    def optimizer_bytes(self):
        return (sum(a.nbytes for m in self.adapter.states.values() for a in (m.signed, m.squared, m.exponent))
                if self.adapter is not None else 0)
