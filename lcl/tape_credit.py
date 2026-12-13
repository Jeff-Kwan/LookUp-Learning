"""Structural gains and parameter credit at a constructive bank's exports."""

from dataclasses import dataclass

import numpy as np

from .adaptation import ScaledMoments, complement_moments, reduce_moments
from .binary_vote import binary_vote, vote_proportion_credit
from .constructive import CompiledBank, CQTrace
from .count_quant import cq_directional, cq_values
from .readers import ReaderTrace


def _vote_gains(zero, one, before, wish, words, features):
    """Choose one of two readdressed Boolean outputs per outgoing vote."""
    d0, d1 = zero.astype(np.int8) - before, one.astype(np.int8) - before
    shared = d0 == d1
    baseline = (wish * np.where(shared, d0, 0)).sum(axis=1)[:, None]
    credit = np.concatenate((wish * np.where(shared, 0, d0), wish * np.where(shared, 0, d1)), axis=1)
    at_zero, at_one = (credit @ np.concatenate((1 - vote, vote), axis=0).astype(np.float32)
                       for vote in (words & 1, words >> 1))
    return baseline + np.where(features, at_one, at_zero)


def _reference_moments(features, refs, words, plus, minus):
    """Choose the working gain by each reference's selected outgoing vote.

    For each candidate, partition examples by the candidate and reference
    feature addresses. This lets a matrix product reduce a whole partition
    before selecting the reference's output vote, with no example-edge tensor.
    """
    membership = np.concatenate([
        ((features == a) & (refs == b)).astype(np.float32)
        for b in (0, 1) for a in (0, 1)
    ], axis=1)

    def group(values, columns):
        # Axes after contraction: export, gain direction, ref address, LUT address, slot.
        shaped = values.shape[1], 2, 2, 2, features.shape[1]
        g = values.reshape(len(values), -1)
        first = (g.T @ membership).reshape(shaped)
        second = ((g * g).T @ membership).reshape(shaped)
        by_address = []
        for reference in (0, 1):
            vote = ((words[columns] >> reference) & 1)[:, None, :]
            by_address.append(tuple(np.where(vote, a[:, 1, reference], a[:, 0, reference])
                                    for a in (first, second)))
        return tuple((a + b).transpose(0, 2, 1)
                     for a, b in zip(*by_address, strict=True))

    return reduce_moments(np.stack((plus, minus), axis=-1), group)


@dataclass(frozen=True)
class TapeVoteCredit:
    """Frozen published state and exported wishes for one block."""

    bank: CompiledBank
    features: np.ndarray
    tables: np.ndarray | None
    exported: ReaderTrace
    wish: np.ndarray

    def _read(self, counts, mass):
        if self.tables is None:
            return binary_vote(counts, mass)
        return cq_values(self.tables, counts, mass)

    def proposals(self, prospective, trace, linked, reference_columns):
        u, w, a = self.exported.counts, self.exported.mass, self.exported.outputs
        gains = np.empty(trace.outputs.shape, dtype=np.float32)
        feature_wish = np.empty_like(gains)
        admission = refinement = None
        if (~linked).any():
            base = self._read(u, w + 1).astype(np.int8)
            upper = self._read(u + 1, w + 1).astype(np.int8)
            admission = (vote_proportion_credit(self.wish, w + 1) if self.tables is None
                         else self.wish * (upper - base))
            words = prospective.head_matrix[:, ~linked]
            votes = trace.outputs[:, ~linked]
            gains[:, ~linked] = _vote_gains(base, upper, a, self.wish, words, votes)
            feature_wish[:, ~linked] = admission @ prospective.cq_output_change[:, ~linked].astype(np.float32)
        if linked.any():
            if self.tables is None:
                plus = self.wish * (self._read(u + 1, w).astype(np.int8) - a)
                minus = self.wish * (a.astype(np.int8) - self._read(u - 1, w))
            else:
                plus, minus = cq_directional(self.tables, u, w, a, self.wish)
            words = self.bank.head_matrix[:, reference_columns]
            refs = self.features[:, reference_columns]
            candidate = prospective.head_matrix[:, linked]
            active = trace.outputs[:, linked]
            gains_by_reference, wishes_by_reference = [], []
            for ref_address in (0, 1):
                old = ((words >> ref_address) & 1).astype(np.int8)
                at_zero, at_one = (
                    plus @ ((1 - old) * ((candidate >> address) & 1)).astype(np.float32)
                    - minus @ (old * (1 - ((candidate >> address) & 1))).astype(np.float32)
                    for address in (0, 1)
                )
                gains_by_reference.append(np.where(active, at_one, at_zero))
                wishes_by_reference.append(at_one - at_zero)
            gains[:, linked] = np.where(refs, gains_by_reference[1], gains_by_reference[0])
            if self.tables is None:
                refinement = vote_proportion_credit(self.wish, w)
                feature_wish[:, linked] = refinement @ prospective.cq_output_change[:, linked].astype(np.float32)
            else:
                feature_wish[:, linked] = np.where(refs, wishes_by_reference[1], wishes_by_reference[0])
                refinement = (refs, words, plus, minus)
        return gains, (feature_wish, linked, admission, refinement)

    def development(self, trace: CQTrace, context):
        feature_wish, linked, admission, refinement = context
        exports, population = self.wish.shape[1], len(linked)
        parts = [np.empty((exports, population, 2), dtype=dtype)
                 for dtype in (np.float32, np.float32, np.int16)]
        if admission is not None:
            moments = complement_moments(trace.outputs[:, ~linked], admission)
            for part, values in zip(parts, (moments.signed, moments.squared, moments.exponent), strict=True):
                part[:, ~linked] = values.reshape(exports, -1, 2)
        if refinement is not None:
            if self.tables is None:
                moments = complement_moments(trace.outputs[:, linked], refinement)
            else:
                moments = _reference_moments(trace.outputs[:, linked], *refinement)
            for part, values in zip(parts, (moments.signed, moments.squared, moments.exponent), strict=True):
                part[:, linked] = values.reshape(exports, -1, 2)
        return feature_wish, ScaledMoments(*(part.reshape(-1, 2) for part in parts))

    def retirement_gains(self, sample):
        u, w = self.exported.counts, self.exported.mass
        base = self._read(u, w - 1)
        lower = self._read(u - 1, w - 1)
        return _vote_gains(base, lower, self.exported.outputs, self.wish,
                           self.bank.head_matrix[:, sample], self.features[:, sample])

    def joint_gain(self, delta, width_delta):
        after = self._read(self.exported.counts + delta, self.exported.mass + width_delta)
        return float((self.wish * (after.astype(np.int8) - self.exported.outputs)).sum(axis=1).mean())
