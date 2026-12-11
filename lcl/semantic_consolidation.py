"""Incremental exact consolidation of ordinary shallow LCL modules."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .consolidation import _aggregate, _level_modules
from .constructive import Module, ShallowProgram
from .dense import DenseReceiver


@lru_cache(maxsize=2048)
def _signature(mixer, inputs):
    # Packed unary addresses 0 and 1 produce an exact affine count. The
    # positive and negative coefficient masks are compact integer keys.
    even = ((1 << (2 * inputs)) - 1) // 3
    low, high = mixer & even, (mixer >> 1) & even
    return low.bit_count(), high & ~low, low & ~high


def _addresses(key):
    offset, plus, minus = key
    return range(offset - minus.bit_count(), offset + plus.bit_count() + 1)


def _mask(addresses):
    return ((1 << len(addresses)) - 1) << addresses.start


def _split(module):
    lookup = module.receiver
    key = _signature(lookup.mixer, len(lookup.sources))
    allowed = _mask(_addresses(key))
    predicate = lookup.activation & allowed
    return key, allowed, predicate


def _output_rows(words):
    return (tuple(w & 1 for w in words), tuple(w >> 1 for w in words))


def _relative(row):
    return tuple(a - row[0] for a in row)


def _function_key(module, raw):
    """Return a sufficient algebraic equivalence key, including hidden inversion."""
    key, allowed, predicate = _split(module)
    zero, one = _output_rows(module.outputs)
    if raw:
        zero, one = _relative(zero), _relative(one)
    if predicate == 0 or zero == one:
        return 0, zero
    if predicate == allowed:
        return 0, one
    if predicate > (predicate ^ allowed):
        predicate ^= allowed
        zero, one = one, zero
    return 1, key, predicate, zero, one


def _opposite(key):
    kind, count, lookup, off, on = key
    return kind, count, lookup, tuple(-a for a in off), tuple(-a for a in on)


def _clear_common(module, allowed, predicate):
    words = module.outputs
    remove = 0
    for address, reached in ((0, predicate != allowed), (1, predicate != 0)):
        if reached and all(w & (1 << address) for w in words):
            remove |= 1 << address
    return replace(module, outputs=tuple(w & ~remove for w in words)), remove.bit_count()


class IncrementalConsolidator:
    """Maintain exact affine-count groups and update only groups receiving votes."""

    def __init__(self, program, objective, *, semantic=True, layout=None):
        self.base = ShallowProgram(program.n_inputs, program.classes)
        self.raw = objective == "raw"
        self.semantic = self.raw and semantic
        self.groups = {}
        self.constants = []
        self.width = 0
        self.history = Counter()
        if layout is None:
            self.add(program.modules)
        else:
            cursor = layout[0]
            self.constants = list(program.modules[:cursor])
            for width in layout[1:]:
                group = list(program.modules[cursor:cursor + width])
                self.groups[_split(group[0])[0]] = group
                cursor += width
            if cursor != program.width:
                raise ValueError("checkpoint group layout differs from the active program")
            self.width = program.width

    def layout(self):
        return [len(self.constants), *(len(group) for group in self.groups.values())]

    def add(self, modules):
        """Append candidates and remove only score- or margin-equivalent structure."""
        changes = Counter()
        touched = set()
        previous_constants = len(self.constants)
        for module in modules:
            self.width += 1
            key, allowed, predicate = _split(module)
            if self.semantic:
                module, cleared = _clear_common(module, allowed, predicate)
                changes["class_common_addresses"] += cleared
            signature = _function_key(module, False)
            if signature[0] == 0:
                if not any(signature[1]):
                    self.width -= 1
                    changes["class_common_modules" if self.semantic and cleared else "zero_removed"] += 1
                else:
                    self.constants.append(module)
            else:
                self.groups.setdefault(key, []).append(module)
                touched.add(key)
        if len(self.constants) > previous_constants:
            totals = np.asarray([_function_key(m, False)[1] for m in self.constants], dtype=np.int64).sum(axis=0)
            if self.semantic:
                common = int(totals.min())
                totals -= common
                changes["constant_common_votes"] += common
            template = DenseReceiver(tuple(range(self.base.n_inputs)), 0, 0)
            packed = [Module(template, tuple(3 * int(a >= r) for a in totals))
                      for r in range(1, int(totals.max()) + 1)]
            saved = len(self.constants) - len(packed)
            if saved or self.semantic:
                self.constants = packed
                self.width -= saved
                changes["constant_savings"] += saved
        for key in sorted(touched if not self.raw or self.semantic else ()):
            group = self.groups[key]
            if len(group) == 1:
                continue
            if self.semantic:
                survivors = {}
                original = group
                for module in group:
                    signature = _function_key(module, True)
                    inverse = _opposite(signature)
                    if survivors.get(inverse):
                        survivors[inverse].pop()
                        self.width -= 2
                        changes["opposing_pairs"] += 1
                    else:
                        survivors.setdefault(signature, []).append(module)
                group = [m for candidates in survivors.values() for m in candidates]
                addresses = _addresses(key)
                diff = _aggregate(original, addresses, self.base.classes) - _aggregate(group, addresses, self.base.classes)
                if np.any(diff != diff[:, :1]):
                    raise AssertionError("opposing module removal changed a class margin")
                if group:
                    self.groups[key] = group
                else:
                    del self.groups[key]
            if len(group) < 2:
                continue
            addresses = _addresses(key)
            original = _aggregate(group, addresses, self.base.classes)
            table = original - original.min(axis=1, keepdims=True) if self.semantic else original
            packed = _level_modules(group[0].receiver, addresses, table)
            if len(packed) < len(group):
                checked = _aggregate(packed, addresses, self.base.classes)
                if not np.array_equal(checked, table):
                    raise AssertionError("shared-count consolidation failed on a reachable address")
                self.groups[key] = list(packed)
                saved = len(group) - len(packed)
                self.width -= saved
                changes["shared_count_savings"] += saved
        self.history.update(changes)
        return dict(changes)

    def program(self):
        modules = (*self.constants, *(m for group in self.groups.values() for m in group))
        if len(modules) != self.width:
            raise AssertionError("incremental width does not match the executable")
        return replace(self.base, modules=modules)

    def distinct(self):
        return len({_function_key(m, self.raw) for m in self.program().modules})
