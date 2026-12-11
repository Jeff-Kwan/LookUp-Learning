"""Count-LCL program transactions and evidence for a frozen correction."""

from copy import copy
from dataclasses import dataclass, field, replace
from math import fsum, sqrt

import numpy as np

from .constructive import CompiledBank
from .constructive_scale import contributions, decide, objective_gains
from .semantic_consolidation import _split


@dataclass
class Assessment:
    """Example-level support for one correction against one active revision."""

    revision: int
    seen: set = field(default_factory=set)
    signed: float = 0.
    squared: float = 0.
    batches: int = 0
    examples: int = 0

    def observe(self, revision, indices, gains):
        if revision != self.revision:
            raise ValueError("active revision changed during assessment")
        rows = []
        for i, gain in zip(indices, gains, strict=True):
            key = int(i)
            if key not in self.seen:
                rows.append(float(gain))
                self.seen.add(key)
        self.batches += 1
        self.examples += len(rows)
        self.signed += fsum(rows)
        self.squared += fsum(x*x for x in rows)
        return len(rows)

    @property
    def support(self):
        return self.signed / sqrt(self.squared) if self.squared > 0 else 0.

    @property
    def ready(self):
        return self.examples > 0 and self.signed > 0 and self.support >= 1

    def payload(self):
        return {"revision": self.revision, "seen": sorted(self.seen), "signed": self.signed,
                "squared": self.squared, "batches": self.batches, "examples": self.examples}

    @classmethod
    def restore(cls, data):
        return cls(**dict(data, seen=set(data["seen"])))


def addition_cost(manager, module):
    """Preview the exact count consolidation for one module without changing the active program."""
    trial = copy(manager)
    trial.constants = manager.constants.copy()
    trial.groups = manager.groups.copy()
    trial.history = manager.history.copy()
    key = _split(module)[0]
    if key in trial.groups:
        trial.groups[key] = trial.groups[key].copy()
    trial.add((module,))
    trial.program()
    return trial.width - manager.width


def deletion_scores(program, inputs, scores, labels, *, chunk=64):
    """Score every standalone removal against the same frozen integer baseline."""
    for start in range(0, program.width, chunk):
        bank = CompiledBank(replace(program, modules=program.modules[start:start+chunk]))
        votes = contributions(bank, inputs, True)
        before = np.broadcast_to(scores[:, None], votes.shape)
        after = before - votes
        if np.any(after < 0):
            raise ValueError("deletion is outside the active score function")
        rows = objective_gains(before, after, labels, "count")
        gain = rows.mean(axis=0)
        absolute = np.abs(rows).mean(axis=0)
        for j in np.flatnonzero((absolute > 0) & (abs(gain) <= 32*np.finfo(float).eps*absolute)):
            gain[j], _ = decide(before[:, j], after[:, j], labels, "count")
        yield gain, votes.sum(axis=2).mean(axis=0), (votes != 0).any(axis=(0,2)), votes


def recognize_deletion(scores, labels, positive, vote_blocks):
    """Try the full set of beneficial singleton removals, then its strongest singleton."""
    if not len(positive):
        return (), (), None, None
    # The caller ranks positive indices by descending singleton gain.
    proposed = tuple(map(int, positive))
    total = np.zeros_like(scores)
    offset = 0
    for votes in vote_blocks:
        selected = [j-offset for j in proposed if offset <= j < offset+votes.shape[1]]
        if selected:
            total += votes[:, selected].sum(axis=1, dtype=np.int32)
        offset += votes.shape[1]
    if (total > scores).any():
        raise AssertionError("combined active removals exceeded the stored votes")
    gain, sign = decide(scores, scores-total, labels, "count")
    singleton = proposed[:1]
    return proposed if sign > 0 else singleton, singleton, gain, sign
