"""Invertible Boolean receiving bases compiled to the ordinary count LUT."""

from functools import lru_cache

import numpy as np

from .adaptation import _reduce_moments
from .kernels import activation_moments
from .learner import ArrayTrainer


BASIS_NAMES = ("point", "threshold", "hierarchical", "algebraic")


class ReceivingBasis:
    """Transforms over the final axis, indexed by valid counts 0 through size−1."""

    def __init__(self, name, size):
        if name not in BASIS_NAMES or type(size) is not int or size < 1:
            raise ValueError("choose a receiving basis and a positive count-domain size")
        self.name = name
        self.size = size
        if name == "hierarchical":
            self._prepare_tree()
        if name == "algebraic":
            addresses = np.arange(size)
            self.pairs = []
            bit = 1
            while bit < size:
                large = addresses[(addresses & bit) != 0]
                self.pairs.append((large ^ bit, large))
                bit <<= 1

    def _prepare_tree(self):
        size = self.size
        anchors = np.zeros(size, dtype=np.intp)
        ends = np.full(size, size, dtype=np.intp)
        predicate_nodes = np.empty(size, dtype=np.intp)
        layers = [[] for _ in range((size - 1).bit_length() + 1)]
        next_node = size

        def partition(start, stop):
            nonlocal next_node
            if stop - start == 1:
                return start, 0
            middle = (start + stop) // 2
            left, left_height = partition(start, middle)
            right, right_height = partition(middle, stop)
            height = max(left_height, right_height) + 1
            node = next_node
            next_node += 1
            layers[height].append((node, left, right))
            anchors[middle], ends[middle], predicate_nodes[middle] = start, stop, right
            return node, height

        predicate_nodes[0], _ = partition(0, size)
        self.tree_layers = tuple(np.asarray(layer).T for layer in layers if layer)
        self.anchors, self.ends, self.predicate_nodes = anchors, ends, predicate_nodes

    def _array(self, values, dtype=None):
        array = np.asarray(values, dtype=dtype)
        if not array.ndim or array.shape[-1] != self.size:
            raise ValueError("values must cover every count in the receiving basis")
        return array

    def encode(self, table):
        """Recover the unique GF(2) coefficients for an ordinary Boolean LUT."""
        table = self._array(table, np.bool_)
        if self.name == "algebraic":
            # Over GF(2), the subset zeta transform is its own inverse.
            return self.decode(table)
        result = table.copy()
        if self.name == "threshold":
            result[..., 1:] ^= table[..., :-1]
        elif self.name == "hierarchical":
            # A right child starts at its split. Ancestors contribute the same
            # value there and at the first address of the whole parent region.
            result[..., 1:] ^= table[..., self.anchors[1:]]
        return result

    def decode(self, coefficients):
        """Compile coefficients into the LUT used for forward and backward traces."""
        return self._expand(self._array(coefficients, np.bool_), parity=True)

    def coverage(self, selected):
        """Count selected predicates at every address before XOR cancellation."""
        return self._expand(self._array(selected, np.intp), parity=False)

    def _expand(self, values, *, parity):
        result = values.copy()
        accumulate = np.logical_xor.accumulate if parity else np.add.accumulate
        if self.name == "threshold":
            return accumulate(result, axis=-1)
        if self.name == "hierarchical":
            events = np.zeros((*result.shape[:-1], self.size + 1), dtype=result.dtype)
            events[..., :-1] = result
            # The right endpoints can repeat. Accumulate every closing event.
            add_end = np.logical_xor.at if parity else np.subtract.at
            add_end(np.moveaxis(events, -1, 0), self.ends, np.moveaxis(result, -1, 0))
            return accumulate(events[..., :-1], axis=-1)
        if self.name == "algebraic":
            for low, high in self.pairs:
                if parity:
                    result[..., high] ^= result[..., low]
                else:
                    result[..., high] += result[..., low]
        return result

    def sum_predicates(self, by_address):
        """Sum one sufficient statistic over each predicate's count addresses."""
        values = self._array(by_address)
        if self.name == "point":
            return values
        if self.name == "threshold":
            return np.add.accumulate(values[..., ::-1], axis=-1, dtype=values.dtype)[..., ::-1]
        if self.name == "hierarchical":
            pooled = np.empty((*values.shape[:-1], 2 * self.size - 1), dtype=values.dtype)
            pooled[..., :self.size] = values
            for node, left, right in self.tree_layers:
                pooled[..., node] = pooled[..., left] + pooled[..., right]
            return pooled[..., self.predicate_nodes]
        pooled = values.copy()
        for low, high in self.pairs:
            pooled[..., low] += pooled[..., high]
        return pooled

    def opposing_moments(self, counts, fitting, table):
        """Group signed and squared example evidence without expanding predicates."""
        weights = np.asarray(fitting, dtype=np.float32)
        if weights.shape != counts.shape or table.shape != (counts.shape[1], self.size):
            raise ValueError("receiving evidence must match the frozen counts and bank")
        direction = 1 - 2 * table.astype(np.int8)

        def group(values, receivers):
            signed, squared = activation_moments(counts[:, receivers], values[:, :, 0], self.size)
            return self.sum_predicates(signed * direction[receivers]), self.sum_predicates(squared)

        # Group each existing scale band at its addressed entries before
        # reducing regions. Each predicate keeps the scale of its own evidence.
        return _reduce_moments(weights[..., None], group)


@lru_cache(maxsize=16)
def receiving_basis(name, size):
    return ReceivingBasis(name, size)


class BasisTrainer(ArrayTrainer):
    """Adapt receiving coefficients and keep the executable in decoded form."""

    def __init__(self, model, *, basis, **options):
        if basis not in BASIS_NAMES or options.get("policy") != "statistical":
            raise ValueError("a receiving basis requires the statistical trainer")
        self.basis = basis
        super().__init__(model, **options)

    def _receiving_family(self, trace, fitting, activation, moments):
        if self.basis == "point":
            return super()._receiving_family(trace, fitting, activation, moments)
        basis = receiving_basis(self.basis, activation.shape[1])
        coefficients = basis.encode(activation)
        opposing = basis.opposing_moments(trace.counts, fitting, activation)
        # GlobalAdaptation always applies the entry polarity. Supply the
        # transformed opposing sum in that expected input representation.
        opposing.signed[...] *= 1 - 2 * coefficients.astype(np.int8)
        return coefficients, opposing

    def _compile_receiving(self, activation, proposal):
        basis = receiving_basis(self.basis, activation.shape[1])
        table = basis.decode(proposal.bits)
        proposal.metrics["decoded_lut_changes"] = int(np.count_nonzero(table != activation))
        proposal.metrics["active_coefficients"] = int(np.count_nonzero(proposal.bits))
        return table
