"""Dense unary count readout and complete finite-intervention CE evidence."""

from dataclasses import dataclass

import numpy as np

from .behavior import BETA, _ce_context, _ce_cases, _DOWN, _UP
from .kernels import unary_counts
from .program import Cell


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

    def direct(self, trace, labels):
        probabilities, complement, labels = _ce_context(trace.scores, labels)
        zero, one = _ce_cases(probabilities, complement, labels)
        return UnaryDirect(probabilities, labels, zero, one)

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
        """Return exact raw feature intervention credit and fixed bounding mass."""
        words = trace.tables.reshape(self.classes, self.width)
        coefficients = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
        probabilities = direct.probabilities
        # Evaluate the log normalizer change for each full class-score vector
        # without building a (batch, feature, class) array. The multipliers
        # for unchanged, incremented, and decremented scores are 1 and exp(±β).
        positive = probabilities @ (coefficients == 1).astype(np.float32)
        negative = probabilities @ (coefficients == -1).astype(np.float32)
        force_one = np.log1p(positive * _UP + negative * _DOWN)
        force_zero = np.log1p(positive * _DOWN + negative * _UP)
        raw = coefficients[direct.labels] + np.where(trace.features, force_zero, -force_one) / BETA
        # A common shift cancels algebraically. Make the zero exact even with
        # FP32 softmax probabilities whose sum can differ slightly from one.
        raw[:, np.all(coefficients == coefficients[:1], axis=0)] = 0
        np.clip(raw, -2, 2, out=raw)
        return raw, np.full(raw.shape, 2, dtype=np.int8)
