"""Frozen count cross-entropy credit for a published classifier and its prospects."""

from functools import cached_property

import numpy as np

from .adaptation import ScaledMoments, reduce_moments
from .count_loss import log_count_ratios, objective_gains


def module_votes(bank, hidden, columns=slice(None)):
    """Dense class votes for soft-target credit."""
    return dense_module_votes(bank.head_matrix[:, columns], hidden[:, columns])


def dense_module_votes(words, hidden):
    return ((words.T[None, :, :] >> hidden[:, :, None]) & 1).astype(np.int8)


def vote_counts(features, words, totals):
    zero, change = totals
    total = features * change
    total += zero
    return total, (words >> features) & 1


def receiver_states(total, correct, features, total_change, words):
    correct_change = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
    return (total - features * total_change, correct - features * correct_change,
            total_change, correct_change)


def _hard_bit_utilities(total, correct):
    """Orient the four bit utilities toward setting a vote to one, rounded to FP32."""
    rivals = total - correct
    return tuple(q.astype(np.float32) for q in (
        -np.log1p(1 / total), np.log1p(-1 / total),
        np.log1p(rivals / (correct * (total + 1))),
        np.log1p(rivals / (np.maximum(correct - 1, 1) * total)),
    ))


def _head_moments(utilities, features):
    """Reduce example-major utilities into class/slot/address order."""
    addressed = np.tile(features.astype(bool), (1, utilities.shape[1]))
    values = utilities.reshape(len(features), -1)

    def group(scaled, columns):
        one = addressed[:, columns]
        zero = ~one
        q = scaled[:, :, 0]

        def sum_by_address(values):
            return np.stack((np.einsum("bk,bk->k", values, zero),
                             np.einsum("bk,bk->k", values, one)), axis=1)

        return sum_by_address(q), sum_by_address(np.square(q))

    return reduce_moments(values[..., None], group)


def hard_head_moments(words, features, targets, total, correct):
    rival_off, rival_on, target_off, target_on = _hard_bit_utilities(total, correct)
    # Bound transient example/slot/class arrays while preserving each entry's
    # FP32 rounding, scaling and reduction order.
    blocks = []
    for start in range(0, len(words), 4):
        block = words[start:start + 4]
        votes = (block[None] >> features[:, None, :]) & 1
        q = np.where(votes, rival_on[:, None, :], rival_off[:, None, :])
        rows = np.flatnonzero((targets >= start) & (targets < start + len(block)))
        columns = targets[rows] - start
        q[rows, columns] = np.where(votes[rows, columns], target_on[rows], target_off[rows])
        blocks.append(_head_moments(q, features))
    return ScaledMoments(*(np.concatenate([getattr(m, field) for m in blocks])
                           for field in ("signed", "squared", "exponent")),
                         sum(m.broad_groups for m in blocks))


def soft_head_moments(scores, votes, features, targets):
    a = scores + 1
    total = a.sum(axis=-1, keepdims=True)
    q = targets[:, None, :]
    rivals = total - a
    plus = q * np.log1p(rivals / (a * (total + 1))) - (1 - q) * np.log1p(1 / total)
    minus = (-q * np.log1p(rivals / (np.maximum(a - 1, 1) * total))
             - (1 - q) * np.log1p(-1 / total))
    utility = np.where(votes, -minus.astype(np.float32), plus.astype(np.float32))
    return _head_moments(utility.transpose(0, 2, 1), features)


def check_intervention_width(classes, width):
    if 2 * classes * (width + 2) ** 2 > np.iinfo(np.int64).max:
        raise OverflowError("class-score intervention products must fit int64")


def hard_feature_wish(total, correct, features, change, words):
    t0, a0, dk, du = receiver_states(total, correct, features, change, words)
    return np.log1p(np.divide(t0 * du - a0 * dk, a0 * (t0 + dk), dtype=np.float32))


def soft_feature_wish(scores, total, features, targets, change, shifts):
    a0 = scores[:, :, None] + 1 - features[:, None, :] * shifts
    t0 = (total - features * change)[:, None, :]
    ratios = np.divide(t0 * shifts - a0 * change, a0 * (t0 + change), dtype=np.float32)
    return (targets[:, :, None] * np.log1p(ratios)).sum(axis=1, dtype=np.float32)


class TerminalCredit:
    """One batch's frozen published counts, activations, and targets."""

    def __init__(self, bank, features, scores, targets):
        self.bank = bank
        self.features = features
        self.scores = scores
        self.hard = np.ndim(targets) == 1
        self.targets = np.asarray(targets, dtype=np.intp) if self.hard else targets
        self.total = scores.sum(axis=1, dtype=np.int64)[:, None] + scores.shape[1]
        if self.hard:
            self.correct = scores[np.arange(len(scores)), self.targets].astype(np.int64)[:, None] + 1

    @cached_property
    def _target_words(self):
        return self.bank.head_matrix[self.targets]

    @cached_property
    def _published_vote_counts(self):
        return vote_counts(self.features, self._target_words, self.bank.cq_vote_totals)

    def _gain(self, total, correct):
        return log_count_ratios(self.total * correct, total * self.correct)

    def feature_wish(self):
        """Return the published receiver's direct FP32 log1p credit."""
        check_intervention_width(self.bank.classes, int(self.scores.max(initial=0)))
        change = self.bank.cq_vote_totals[1]
        if self.hard:
            return hard_feature_wish(self.total, self.correct, self.features, change, self._target_words)
        return soft_feature_wish(self.scores, self.total, self.features, self.targets,
                                 change, self.bank.cq_output_change[None])

    def proposals(self, bank, trace, linked, reference_columns):
        features = trace.outputs
        if self.hard:
            words = bank.head_matrix[self.targets]
            k, u = vote_counts(features, words, bank.cq_vote_totals)
            total, correct = self.total + k, self.correct + u
            if len(reference_columns):
                ref_k, ref_u = self._published_vote_counts
                total[:, linked] -= ref_k[:, reference_columns]
                correct[:, linked] -= ref_u[:, reference_columns]
            return self._gain(total, correct), (total, correct, words)

        votes = module_votes(bank, features)
        delta = votes.copy()
        if len(reference_columns):
            delta[:, linked] -= module_votes(self.bank, self.features, reference_columns)
        before = np.broadcast_to(self.scores[:, None, :], delta.shape)
        scores = before + delta
        return objective_gains(before, scores, self.targets), (scores, votes)

    def development(self, bank, trace, state):
        features = trace.outputs
        if self.hard:
            total, correct, words = state
            t0, a0, dk, du = receiver_states(total, correct, features, bank.cq_vote_totals[1], words)
            wish = log_count_ratios(t0 * (a0 + du), (t0 + dk) * a0)
            return wish, hard_head_moments(bank.head_matrix, features, self.targets, total, correct)
        scores, votes = state
        coefficients = bank.cq_output_change.T
        off = scores - features[:, :, None] * coefficients
        wish = objective_gains(off, off + coefficients, self.targets)
        return wish, soft_head_moments(scores, votes, features, self.targets)

    def retirement_gains(self):
        if self.hard:
            k, u = self._published_vote_counts
            return self._gain(self.total - k, self.correct - u)

        # A module cannot withdraw a vote from a class with zero score.
        weights = np.divide(-1., self.scores + 1, out=np.zeros(self.scores.shape), where=self.scores > 0)
        np.log1p(weights, out=weights)
        weights *= self.targets
        gains = weights @ (self.bank.head_matrix & 1)
        gains += self.features * (weights @ self.bank.cq_output_change)
        zero, change = self.bank.cq_vote_totals
        withdrawn = self.features * change + zero
        gains -= np.log1p(-withdrawn / self.total)
        return gains

    def joint_gain(self, delta, width_delta):
        if self.hard:
            total = self.total + delta.sum(axis=1, dtype=np.int64)[:, None]
            correct = self.correct + delta[np.arange(len(delta)), self.targets][:, None]
            return float(self._gain(total, correct).mean())
        return float(objective_gains(self.scores, self.scores + delta, self.targets).mean())
