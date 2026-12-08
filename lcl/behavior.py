"""Finite CE behavioral targets and bounded FP32 backward evidence."""

from dataclasses import dataclass

import numpy as np

from .kernels import exact_matmul
from .program import Cell


BETA = np.float32(1 / 32)
_EXPONENTS = np.exp(-BETA * np.arange(129, dtype=np.float32))
_UP = np.expm1(BETA)
_DOWN = np.expm1(-BETA)


@dataclass(frozen=True)
class HeadTrace:
    """One frozen head evaluation with examples on the first axis."""

    addresses: np.ndarray
    votes: np.ndarray
    scores: np.ndarray
    tables: np.ndarray


class ArrayHead:
    """Static operand and joint intervention indices for a LUT-3 population head."""

    def __init__(self, cells, input_indices, classes, votes_per_class):
        if len(cells) != classes * votes_per_class or not classes or not votes_per_class:
            raise ValueError("head needs a complete list of class vote populations")
        local = {signal: index for index, signal in enumerate(input_indices)}
        if len(local) != len(input_indices):
            raise ValueError("head input signal indices must be distinct")
        sources = []
        edges = []
        for owner, cell in enumerate(cells):
            if not isinstance(cell, Cell) or len(cell.sources) != 3 or cell.routing_trainable:
                raise ValueError("array head requires fixed-source LUT-3 cells")
            try:
                row = tuple(local[signal] for signal in cell.sources)
            except KeyError as error:
                raise ValueError("head LUT must read from the supplied bank") from error
            sources.append(row)
            masks = {}
            for place, source in enumerate(row):
                masks[source] = masks.get(source, 0) | (1 << place)
            edges.extend((source, owner, force) for source, force in masks.items())
        edges.sort()
        sources_with_edges, owners, force = map(np.asarray, zip(*edges, strict=True))
        self._force = force.astype(np.uint8)[:, None]
        self._edge_owners = owners
        self._destinations, starts = np.unique(sources_with_edges, return_index=True)
        limits = (*map(int, starts), len(edges))
        self._groups = tuple(slice(a, b) for a, b in zip(limits[:-1], limits[1:], strict=True))
        maximum_degree = max(group.stop - group.start for group in self._groups)
        self._mass_dtype = np.int32 if maximum_degree <= np.iinfo(np.int32).max else np.int64
        self._operands = np.asarray(sources).T.copy()
        self._width = len(input_indices)
        self._classes = classes
        self._votes_per_class = votes_per_class
        self._pattern_offsets = 8 * np.arange(len(cells), dtype=np.intp)[:, None]

    def trace(self, input_values, tables) -> HeadTrace:
        """Evaluate head addresses and exact integer class populations."""
        inputs = np.asarray(input_values)
        tables = np.asarray(tables)
        if inputs.ndim != 2 or inputs.shape[1] != self._width:
            raise ValueError("head input array has the wrong width")
        if tables.shape != (self._operands.shape[1],) or tables.dtype.kind not in "iu":
            raise ValueError("head tables must be one integer word per vote")
        if tables.min() < 0 or tables.max() >= 256:
            raise ValueError("each LUT-3 table must fit in a byte")
        words = tables.astype(np.uint8, copy=False)
        first, second, third = self._operands
        rows = inputs.T.astype(np.uint8, copy=False)
        addresses = rows[first] | (rows[second] << 1) | (rows[third] << 2)
        votes = (words[:, None] >> addresses) & 1
        sizes = (self._classes, self._votes_per_class, len(inputs))
        scores = votes.reshape(sizes).sum(axis=1, dtype=np.int64).T
        return HeadTrace(addresses.T, votes.T, scores, words)

    def backward(self, trace, direct) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate CE wishes across distinct sensitive sources with unit mass."""
        if direct.shape != trace.votes.shape:
            raise ValueError("direct supervision must have one value per vote and row")
        tables = trace.tables[self._edge_owners, None]
        addresses = trace.addresses.T[self._edge_owners]
        ones = ((tables >> (addresses | self._force)) & 1).astype(np.int8)
        zeroes = ((tables >> (addresses & ~self._force)) & 1).astype(np.int8)
        sensitivity = ones - zeroes
        weighted = sensitivity * direct.T[self._edge_owners]
        dtype = np.float32
        shape = (self._width, len(trace.votes))
        numerator = np.zeros(shape, dtype=dtype)
        mass = np.zeros(shape, dtype=self._mass_dtype)
        # Each segment is contiguous in the edge-major matrix; reducing one
        # source's segment at a time avoids large strided reduceat work.
        numerator[self._destinations] = [weighted[group].sum(axis=0, dtype=dtype) for group in self._groups]
        mass[self._destinations] = [
            np.count_nonzero(sensitivity[group], axis=0) for group in self._groups
        ]
        return numerator.T, mass.T

    def direct(self, trace, labels):
        """Calculate one finite CE difference per vote and example."""
        return direct_ce(trace.scores, labels, trace.votes)

    def evidence(self, trace, direct) -> np.ndarray:
        """Reduce vote wishes by that head LUT's occupied input patterns."""
        if direct.shape != trace.addresses.shape:
            raise ValueError("entry evidence needs one value per vote and row")
        groups = (self._pattern_offsets + trace.addresses.T).ravel()
        flat = direct.T.ravel()
        entries = 8 * len(trace.tables)
        evidence = np.zeros(entries, dtype=np.float32)
        np.add.at(evidence, groups, flat)
        return evidence.reshape(len(trace.tables), 8)


def _ce_context(scores, labels):
    scores = np.asarray(scores)
    labels = np.frombuffer(labels, dtype=np.uint8) if isinstance(labels, bytes) else np.asarray(labels)
    if (scores.ndim != 2 or scores.shape[1] < 2 or scores.dtype.kind not in "iu"
            or labels.shape != (len(scores),) or labels.dtype.kind not in "iu"):
        raise ValueError("CE needs integer class scores and one integer label per row")
    if np.any(scores < 0):
        raise ValueError("class scores must be nonnegative vote counts")
    if np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("class label is outside the class range")
    gaps = scores.max(axis=1, keepdims=True) - scores
    if np.all(gaps < len(_EXPONENTS)):
        exponents = _EXPONENTS[gaps]
    else:
        exponents = np.exp(-BETA * gaps.astype(np.float32, copy=False))
    normalizer = exponents.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    # Direct summation of rivals avoids cancellation in 1-p(correct).
    alternatives = exponents.copy()
    alternatives[rows, labels] = 0
    remainder = alternatives.sum(axis=1)
    probabilities = exponents / normalizer
    correct_complement = remainder / normalizer[:, 0]
    return probabilities, correct_complement, labels


def _ce_cases(probabilities, correct_complement, labels):
    rows = np.arange(len(labels))
    zero = -np.log1p(probabilities * _UP) / BETA
    one = np.log1p(probabilities * _DOWN) / BETA
    zero[rows, labels] = -np.log1p(correct_complement * _DOWN) / BETA
    one[rows, labels] = np.log1p(correct_complement * _UP) / BETA
    return zero, one


def ce_cases(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    """Two finite-intervention cases per class and row, in one chosen unit scale."""
    return _ce_cases(*_ce_context(scores, labels))


def direct_ce(scores, labels, votes) -> np.ndarray:
    """Broadcast each shared class case only to votes in that population."""
    zero, one = ce_cases(scores, labels)
    batch, classes = zero.shape
    if votes.ndim != 2 or votes.shape[0] != batch or votes.shape[1] % classes:
        raise ValueError("vote matrix must align with complete class populations")
    masks = votes.T.reshape(classes, votes.shape[1] // classes, batch)
    weights = np.where(masks, one.T[:, None, :], zero.T[:, None, :])
    return weights.reshape(votes.shape[1], batch).T


def fit_credit(numerator, mass) -> np.ndarray:
    """Normalize one supported signal in FP32, leaving zero mass rows neutral."""
    if numerator.shape != mass.shape:
        raise ValueError("credit and mass must have the same shape")
    return np.divide(numerator, mass, out=np.zeros(numerator.shape, dtype=np.float32),
                     where=mass > 0, dtype=np.float32)


def dense_backward(layer, outgoing) -> tuple[np.ndarray, np.ndarray]:
    """Propagate fitted evidence and count all locally sensitive dense edges."""
    if outgoing.shape != layer.d0.shape:
        raise ValueError("outgoing credit must match the dense receiver bank")
    identity = ((layer.u0 == 0) & (layer.u1 != 0)).astype(np.int8)
    negation = ((layer.u0 != 0) & (layer.u1 == 0)).astype(np.int8)
    d0, d1 = layer.d0, layer.d1
    a0, a1 = outgoing * d0, outgoing * d1
    num0 = a0 @ identity - a1 @ negation
    num1 = a1 @ identity - a0 @ negation
    k0, k1 = np.abs(d0), np.abs(d1)
    count0 = exact_matmul(k0, identity) + exact_matmul(k1, negation)
    count1 = exact_matmul(k1, identity) + exact_matmul(k0, negation)
    return np.where(layer.inputs, num1, num0), np.where(layer.inputs, count1, count0)


@dataclass(frozen=True)
class BehavioralAssessment:
    """Separate signed utility from benefit, harm and observed movement."""

    gain: np.ndarray
    benefit: np.ndarray
    harm: np.ndarray
    out_distance: np.ndarray
    weighted_distance: np.ndarray


def assess_outputs(current, proposed, fitting, *, axis=0) -> BehavioralAssessment:
    """Evaluate actual Boolean replacements against fixed downstream wishes.

    Arrays may contain parallel candidate proposals. Supply the example axis
    to reduce only across those frozen rows.
    """
    movement = np.asarray(proposed, dtype=np.int8) - np.asarray(current, dtype=np.int8)
    signed = movement * np.asarray(fitting, dtype=np.float32)
    gain = signed.sum(axis=axis)
    benefit = np.maximum(0, signed).sum(axis=axis)
    harm = np.maximum(0, -signed).sum(axis=axis)
    return BehavioralAssessment(gain, benefit, harm, np.count_nonzero(movement, axis=axis),
                                np.abs(signed).sum(axis=axis))
