"""Width-reducing exact transformations of shallow nonnegative unit votes."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .constructive import Module
from .dense import DenseReceiver


def count_signature(receiver):
    """Canonical affine count b + sum_j w_j*x_j, including constant mixers."""
    words = tuple((receiver.mixer >> (2 * j)) & 3 for j in range(len(receiver.sources)))
    return sum(word & 1 for word in words), tuple((word >> 1) - (word & 1) for word in words)


def valid_counts(signature):
    offset, coefficients = signature
    return range(offset - coefficients.count(-1), offset + coefficients.count(1) + 1)


def module_votes(module, addresses, classes):
    hidden = np.asarray([(module.receiver.activation >> k) & 1 for k in addresses])
    return ((np.asarray(module.outputs) >> hidden[:, None]) & 1).reshape(len(hidden), classes)


def _aggregate(modules, addresses, classes):
    return sum((module_votes(m, addresses, classes) for m in modules),
               np.zeros((len(addresses), classes), dtype=np.int64))


def _level_modules(template, addresses, table):
    """Pack classwise unit predicates into available identical/complement slots."""
    full = sum(1 << k for k in addresses)
    packed = defaultdict(list)
    classes = table.shape[1]
    for c in range(classes):
        for level in range(1, int(table[:, c].max()) + 1):
            word = sum(1 << k for k, value in zip(addresses, table[:, c], strict=True) if value >= level)
            inverse = word ^ full
            canonical = min(word, inverse)
            peers = packed[canonical]
            if not peers or all(outputs[c] for outputs in peers):
                peers.append([0] * classes)
            slot = next(outputs for outputs in peers if outputs[c] == 0)
            slot[c] = 2 if word == canonical else 1
    return tuple(Module(replace(template, activation=predicate), tuple(outputs))
                 for predicate, slots in packed.items() for outputs in slots)


def consolidate(program):
    """Reduce logical width while preserving every integer vote on every input."""
    groups = defaultdict(list)
    constants = np.zeros(program.classes, dtype=np.int64)
    constant_count = 0
    zero_count = 0
    for module in program.modules:
        signature = count_signature(module.receiver)
        votes = module_votes(module, valid_counts(signature), program.classes)
        if np.all(votes == votes[0]):
            if votes[0].any():
                constants += votes[0]
                constant_count += 1
            else:
                zero_count += 1
        else:
            groups[signature].append(module)

    constant_template = DenseReceiver(tuple(range(program.n_inputs)), 0, 0)
    result = [Module(constant_template, tuple(3 * int(n >= level) for n in constants))
              for level in range(1, int(constants.max()) + 1)]
    constant_savings = constant_count - len(result)
    shared_savings = 0
    for signature, group in groups.items():
        if len(group) > 1:
            addresses = valid_counts(signature)
            aggregate = _aggregate(group, addresses, program.classes)
            replacement = _level_modules(group[0].receiver, addresses, aggregate)
            if len(replacement) < len(group):
                if not np.array_equal(_aggregate(replacement, addresses, program.classes), aggregate):
                    raise AssertionError("shared-mixer replacement changed score multiplicities")
                shared_savings += len(group) - len(replacement)
                group = replacement
        result.extend(group)
    stats = {"zero_removed": zero_count, "constant_savings": constant_savings, "shared_savings": shared_savings}
    return (replace(program, modules=tuple(result)) if sum(stats.values()) else program), stats
