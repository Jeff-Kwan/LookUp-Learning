"""Array credit for fixed sequential dense banks and LUT-3 vote heads."""

from dataclasses import dataclass
from math import expm1

import numpy as np

from .graded_credit import AGREEMENT_SCALE
from .kernels106 import exact_matmul
from .objectives105 import BETA, _EXP_SCORE_GAPS, quantize_credit, vote_credit_cases
from .program import Cell


_EXPONENTS = np.asarray(_EXP_SCORE_GAPS)
_UP = expm1(BETA)
_DOWN = expm1(-BETA)
_BETA32 = np.float32(BETA)
_EXPONENTS32 = np.exp(-_BETA32 * np.arange(len(_EXPONENTS), dtype=np.float32))
_UP32 = np.expm1(_BETA32)
_DOWN32 = np.expm1(-_BETA32)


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
        maximum_num = maximum_degree * AGREEMENT_SCALE
        self._q_dtype = np.int32 if maximum_num <= np.iinfo(np.int32).max else np.int64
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
        """Accumulate signed credit and mass across *distinct* sensitive sources.

        Each observed CE terminal has unit mass, including Q16 zero credits.
        The first merge is consequently identical for full and bounded credit.
        """
        if direct.shape != trace.votes.shape:
            raise ValueError("direct supervision must have one value per vote and row")
        tables = trace.tables[self._edge_owners, None]
        addresses = trace.addresses.T[self._edge_owners]
        ones = ((tables >> (addresses | self._force)) & 1).astype(np.int8)
        zeroes = ((tables >> (addresses & ~self._force)) & 1).astype(np.int8)
        sensitivity = ones - zeroes
        weighted = sensitivity * direct.T[self._edge_owners]
        dtype = self._q_dtype if direct.dtype.kind in "iu" else (
            np.float32 if direct.dtype == np.float32 else np.float64
        )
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

    def evidence(self, trace, direct) -> np.ndarray:
        """Reduce vote wishes by that head LUT's occupied input patterns."""
        if direct.shape != trace.addresses.shape:
            raise ValueError("entry evidence needs one value per vote and row")
        groups = (self._pattern_offsets + trace.addresses.T).ravel()
        flat = direct.T.ravel()
        entries = 8 * len(trace.tables)
        if direct.dtype == np.float32:
            evidence = np.zeros(entries, dtype=np.float32)
            np.add.at(evidence, groups, flat)
            return evidence.reshape(len(trace.tables), 8)
        evidence = np.bincount(groups, weights=flat, minlength=entries)
        # Direct Q16 credit is bounded by 16, so each histogram can
        # accumulate in float64 exactly through batch sizes up to 2**49.
        if direct.dtype.kind in "iu":
            if len(direct) * AGREEMENT_SCALE > 2**53:
                result = np.zeros(entries, dtype=np.int64)
                np.add.at(result, groups, flat)
                return result.reshape(len(trace.tables), 8)
            evidence = evidence.astype(np.int64)
        return evidence.reshape(len(trace.tables), 8)


def _q16_cases(zero, one, scores, labels):
    cases = np.stack((zero, one), axis=2)
    scaled = np.abs(cases) * AGREEMENT_SCALE
    whole = np.floor(scaled)
    quantum = scaled - whole
    magnitude = whole + (quantum >= 0.5)
    quantized = np.copysign(magnitude, cases).astype(np.int16)
    # Vectorized log1p and summation can differ from the scalar reference.
    # If roundoff could change an integer bin, resolve that row with the
    # reference before any fitting or executable transition takes place.
    guard = 64 * scores.shape[1] * np.finfo(np.float64).eps * AGREEMENT_SCALE
    borderline = np.any(np.abs(quantum - 0.5) <= guard, axis=(1, 2))
    for row in np.flatnonzero(borderline):
        values = tuple(map(int, scores[row]))
        reference = vote_credit_cases(values, int(labels[row]), objective="cross_entropy")
        quantized[row] = [[quantize_credit(q) for q in pair] for pair in reference]
    return quantized[:, :, 0], quantized[:, :, 1]


def ce_cases(scores, labels, *, fixed: bool, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    """Two finite-intervention cases per class and row, in one chosen unit scale."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)) or (fixed and dtype == np.float32):
        raise ValueError("CE supports float32, float64, or the established float64-derived Q16 cases")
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
    single = dtype == np.float32
    exponents_table = _EXPONENTS32 if single else _EXPONENTS
    beta, up, down = (_BETA32, _UP32, _DOWN32) if single else (BETA, _UP, _DOWN)
    if np.all(gaps < len(exponents_table)):
        exponents = exponents_table[gaps]
    else:
        exponents = np.exp(-beta * gaps.astype(dtype, copy=False))
    normalizer = exponents.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    if single:
        # Directly sum the rivals to avoid cancellation in 1-p(correct).
        alternatives = exponents.copy()
        alternatives[rows, labels] = 0
        remainder = alternatives.sum(axis=1)
    else:
        remainder = normalizer[:, 0] - exponents[rows, labels]
        cancelled = np.flatnonzero(remainder == 0)
        if len(cancelled):
            alternatives = exponents[cancelled]
            alternatives[np.arange(len(cancelled)), labels[cancelled]] = 0
            remainder[cancelled] = alternatives.sum(axis=1)
    probabilities = exponents / normalizer
    correct_complement = remainder / normalizer[:, 0]
    zero = -np.log1p(probabilities * up) / beta
    one = np.log1p(probabilities * down) / beta
    zero[rows, labels] = -np.log1p(correct_complement * down) / beta
    one[rows, labels] = np.log1p(correct_complement * up) / beta
    return _q16_cases(zero, one, scores, labels) if fixed else (zero, one)


def direct_ce(scores, labels, votes, *, fixed: bool, dtype=np.float64) -> np.ndarray:
    """Broadcast each shared class case only to votes in that population."""
    zero, one = ce_cases(scores, labels, fixed=fixed, dtype=dtype)
    batch, classes = zero.shape
    if votes.ndim != 2 or votes.shape[0] != batch or votes.shape[1] % classes:
        raise ValueError("vote matrix must align with complete class populations")
    masks = votes.T.reshape(classes, votes.shape[1] // classes, batch)
    weights = np.where(masks, one.T[:, None, :], zero.T[:, None, :])
    return weights.reshape(votes.shape[1], batch).T


def fit_credit(numerator, mass, *, fixed: bool) -> np.ndarray:
    """Normalize once at a signal, keeping zero-mass rows unsupported."""
    if numerator.shape != mass.shape:
        raise ValueError("credit and mass must have the same shape")
    supported = mass > 0
    if fixed:
        # Compare r >= mass-r to implement exact half-away rounding without
        # doubling either a path mass or an accumulated numerator.
        valid_mass = np.where(supported, mass, 1)
        if numerator.dtype.kind == "i" and numerator.min(initial=0) == np.iinfo(numerator.dtype).min:
            numerator = numerator.astype(np.int64 if numerator.dtype.itemsize < 8 else object)
        if numerator.dtype.kind == "O" or mass.dtype.kind == "O":
            magnitude = np.abs(numerator.astype(object, copy=False))
            quotient, remainder = magnitude // valid_mass, magnitude % valid_mass
        else:
            quotient, remainder = np.divmod(np.abs(numerator), valid_mass)
        rounded = quotient + (remainder >= valid_mass - remainder)
        return np.where(supported, np.sign(numerator) * rounded, 0).astype(np.int16)
    if numerator.dtype == np.float32:
        # dtype on the ufunc prevents the integer path mass from widening the divide.
        return np.divide(numerator, mass, out=np.zeros(numerator.shape, dtype=np.float32),
                         where=supported, dtype=np.float32)
    return np.divide(numerator, mass, out=np.zeros(numerator.shape, dtype=np.float64), where=supported)


def _integer_product(left, right):
    return left @ right.astype(object) if left.dtype.kind == "O" else exact_matmul(left, right)


def dense_backward(layer, outgoing, mass=None) -> tuple[np.ndarray, np.ndarray]:
    """Return the upstream raw numerator and mass without forming edge tensors.

    Bounded propagation sends already fitted values and counts every sensitive
    consumer. Full propagation sends raw numerators and corresponding masses.
    The caller accumulates all branches before the fitting step at a bank.
    """
    if outgoing.shape != layer.d0.shape or (mass is not None and mass.shape != outgoing.shape):
        raise ValueError("outgoing credit must match the dense receiver bank")
    identity = (layer.u0 == 0) & (layer.u1 != 0)
    negation = (layer.u0 != 0) & (layer.u1 == 0)
    # The Boolean matrices are interpreted numerically rather than through
    # NumPy's Boolean semiring.
    identity, negation = identity.astype(np.int8), negation.astype(np.int8)
    if outgoing.dtype.kind == "i" and outgoing.min(initial=0) == np.iinfo(outgoing.dtype).min:
        outgoing = outgoing.astype(np.int64 if outgoing.dtype.itemsize < 8 else object)
    matmul = np.matmul if outgoing.dtype.kind == "f" else _integer_product
    d0, d1 = layer.d0, layer.d1
    a0, a1 = outgoing * d0, outgoing * d1
    num0 = matmul(a0, identity) - matmul(a1, negation)
    num1 = matmul(a1, identity) - matmul(a0, negation)
    k0, k1 = np.abs(d0), np.abs(d1)
    if mass is not None:
        k0, k1 = k0 * mass, k1 * mass
    count0 = _integer_product(k0, identity) + _integer_product(k1, negation)
    count1 = _integer_product(k1, identity) + _integer_product(k0, negation)
    return np.where(layer.inputs, num1, num0), np.where(layer.inputs, count1, count0)
