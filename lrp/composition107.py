"""Threshold-initialized dense composition with explicit XOR shortcuts."""

from dataclasses import dataclass, replace
from random import Random

import numpy as np

from .credit106 import dense_backward, fit_credit
from .dense_architecture import build_dense_classifier
from .kernels106 import pack_columns, trace_bank
from .learning106 import ArrayForward, ArrayTrainer


def build_composed_classifier(n_inputs, hidden_widths, classes, votes_per_class, seed, *,
                              composition="sequential", initialization="random", train_activation=False):
    """Initialize later dense banks as random, identity, or zero residual correction."""
    if composition not in ("sequential", "residual"):
        raise ValueError("composition must be sequential or residual")
    if initialization not in {
        "sequential": ("random", "identity"), "residual": ("random", "zero-correction"),
    }[composition]:
        raise ValueError("initialization does not match composition")
    model = build_dense_classifier(
        n_inputs, hidden_widths, classes, votes_per_class, seed, composition=composition,
        train_activation=train_activation,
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

    def forward(self, inputs, *, banks=None, head_bits=None, force=None):
        width_in = self.model.program.n_inputs
        if force is not None and (not 0 <= force[0] < width_in + self._head_start or force[1] not in (0, 1)):
            raise ValueError("an isolated intervention requires one input or body signal and bit")
        inputs = _forced(inputs, 0, force)
        traces, shortcuts = [], []
        selected = self.banks if banks is None else banks
        for bank, residual, start in zip(selected, self._residual_banks, self._bank_starts, strict=True):
            trace = trace_bank(inputs, bank.mixer, bank.activation, method=self.forward_method)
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
        words = self._head_words() if head_bits is None else np.packbits(head_bits, axis=1, bitorder="little").ravel()
        return CompositionForward(tuple(traces), self.head.trace(inputs, words), tuple(shortcuts))

    def backward_credit(self, frozen, direct):
        """Reverse explicit XOR and dense operations in topological order."""
        if not any(self._residual_banks):
            return super().backward_credit(frozen, direct)
        numerator, mass = self.head.backward(frozen.head, direct)
        numerators, masses, fitting = [], [], []
        for index in reversed(range(len(frozen.banks))):
            bank = frozen.banks[index]
            residual = self._residual_banks[index]
            shortcut = None
            bounded = self.backward == "bounded"
            if residual:
                outgoing = fit_credit(numerator, mass, fixed=self.fixed) if bounded else numerator
                # R(h,f)=h XOR f. Edge signs depend on the *other* frozen bit.
                # Even in a zero-correction branch the shortcut edge retains unit
                # immediate mass and the residual receiver gets a fitting wish.
                shortcut_mass = np.ones_like(mass) if bounded else mass
                shortcut = outgoing * (1 - 2 * bank.outputs.astype(np.int8, copy=False))
                numerator = outgoing * (1 - 2 * bank.inputs.astype(np.int8, copy=False))
                mass = shortcut_mass
            fitted = fit_credit(numerator, mass, fixed=self.fixed)
            fitting.append(fitted)
            numerators.append(numerator)
            masses.append(mass)
            if index:
                if bounded:
                    numerator, mass = dense_backward(bank, fitted)
                else:
                    numerator, mass = dense_backward(bank, numerator, mass)
                if shortcut is not None:
                    numerator = numerator + shortcut
                    # Upcast prior to summation: narrow local edge counts may
                    # just fill their own representation.
                    mass = mass.astype(np.result_type(mass.dtype, shortcut_mass.dtype, np.int64)) + shortcut_mass
        fitting.reverse()
        numerators.reverse()
        masses.reverse()
        return fitting, numerators, masses
