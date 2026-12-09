"""Dense unary count readout and complete finite-intervention CE evidence."""

from dataclasses import dataclass

import numpy as np

from .behavior import contribution_credit
from .kernels import unary_counts
from .program import Cell

_SHIFT = np.expm1(np.arange(-2, 3, dtype=np.float32))


@dataclass(frozen=True)
class UnaryHeadTrace:
    features: np.ndarray
    scores: np.ndarray
    tables: np.ndarray

    @property
    def votes(self):
        words = self.tables.reshape(self.scores.shape[1], self.features.shape[1])
        votes = (words[None, :, :] >> self.features[:, None, :]) & 1
        return votes.reshape(len(self.features), len(self.tables))


@dataclass(frozen=True)
class UnaryDirect:
    """Reusable CE cases for current contribution zero and one in each class."""

    probabilities: np.ndarray
    labels: np.ndarray
    zero: np.ndarray
    one: np.ndarray
    objective: str = "raw"


class UnaryHead:
    """An equally sized class population with one unary LUT per feature."""

    def __init__(self, cells, input_indices, classes, votes_per_class):
        inputs = tuple(input_indices)
        if (not inputs or len(inputs) != len(set(inputs)) or len(inputs) != votes_per_class
                or classes < 2 or len(cells) != classes * votes_per_class):
            raise ValueError("unary readout needs one complete feature bank per class")
        if any(not isinstance(cell, Cell) or cell.sources != (source,)
               for cell, source in zip(cells, inputs * classes, strict=True)):
            raise ValueError("unary readout must read every feature in class-major order")
        self.classes = classes
        self.width = votes_per_class

    def trace(self, input_values, tables):
        features, words = np.asarray(input_values), np.asarray(tables)
        if (features.ndim != 2 or features.shape[1] != self.width or features.dtype.kind not in "bui"
                or np.any((features != 0) & (features != 1))):
            raise ValueError("unary readout requires Boolean features in a complete bank")
        if (words.shape != (self.classes * self.width,) or words.dtype.kind not in "iu"
                or np.any((words < 0) | (words > 3))):
            raise ValueError("unary readout requires a two-entry word per class and feature")
        words = words.astype(np.uint8, copy=False)
        current = features.astype(np.uint8, copy=False)
        matrix = words.reshape(self.classes, self.width)
        scores = unary_counts(current, matrix & 1, matrix >> 1).astype(np.int64, copy=False)
        return UnaryHeadTrace(current, scores, words)

    def direct(self, trace, labels, objective="raw"):
        return UnaryDirect(*contribution_credit(trace.scores, labels, objective), objective)

    def evidence(self, trace, direct):
        """Aggregate the correct class CE case at every feature entry."""
        features = trace.features.astype(np.float32)
        visitation = np.concatenate((1 - features, features), axis=1)
        cases = np.concatenate((direct.zero.T, direct.one.T), axis=0)
        by_address = (cases @ visitation).reshape(2, self.classes, 2, self.width)
        words = trace.tables.reshape(self.classes, self.width)
        entry_zero = np.where(words & 1, by_address[1, :, 0], by_address[0, :, 0])
        entry_one = np.where(words & 2, by_address[1, :, 1], by_address[0, :, 1])
        return np.column_stack((entry_zero.ravel(), entry_one.ravel()))

    def backward(self, trace, direct):
        """Return exact feature interventions including simultaneous changes to all class scores."""
        words = trace.tables.reshape(self.classes, self.width)
        coefficients = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
        if direct.objective == "count":
            # A forced score and its shifted total are bounded by width and
            # classes*(width + 1), respectively. This also bounds products.
            if 2 * self.classes * (self.width + 1) ** 2 > np.iinfo(np.int64).max:
                raise OverflowError("feature intervention products must fit int64")
            total_shift = coefficients.sum(axis=0, dtype=np.int64)
            if direct.labels.ndim == 2:
                return self._soft_count_backward(trace, direct.labels, coefficients, total_shift)
            true_shift = coefficients[direct.labels]
            a0 = trace.scores[np.arange(len(direct.labels)), direct.labels][:, None] + 1 - trace.features * true_shift
            n0 = trace.scores.sum(axis=1, dtype=np.int64)[:, None] + self.classes - trace.features * total_shift
            numerator = n0 * true_shift - a0 * total_shift
            denominator = a0 * (n0 + total_shift)
            return np.log1p(np.divide(numerator, denominator, dtype=np.float32))
        rivals = direct.probabilities.copy()
        rivals[np.arange(len(direct.labels)), direct.labels] = 0
        # Work relative to the true class. Excluding its zero shift prevents
        # cancellation when it carries nearly all of the probability mass.
        groups = np.concatenate([coefficients == value for value in (-1, 0, 1)], axis=1).astype(np.float32)
        masses = (rivals @ groups).reshape(len(direct.labels), 3, self.width)
        direction = 1 - 2 * trace.features.astype(np.int8)
        true_coefficient = coefficients[direct.labels]
        change = np.zeros_like(trace.features, dtype=np.float32)
        with np.errstate(under="ignore"):
            for group, value in enumerate((-1, 0, 1)):
                change += masses[:, group] * _SHIFT[2 + direction * (value - true_coefficient)]
            signed = -direction * np.log1p(change)
        return np.clip(signed, -2, 2, out=signed)

    def _soft_count_backward(self, trace, targets, coefficients, total_shift):
        """Combine complete per-class force gains into one wish per observation."""
        features = trace.features.astype(np.int64, copy=False)
        n0 = trace.scores.sum(axis=1, dtype=np.int64)[:, None] + self.classes - features * total_shift
        shifts = coefficients[None, :, :]
        a0 = trace.scores[:, :, None] + 1 - features[:, None, :] * shifts
        numerator = n0[:, None, :] * shifts - a0 * total_shift
        denominator = a0 * (n0 + total_shift)[:, None, :]
        gains = np.log1p(np.divide(numerator, denominator, dtype=np.float32))
        return (targets[:, :, None] * gains).sum(axis=1, dtype=np.float32)
