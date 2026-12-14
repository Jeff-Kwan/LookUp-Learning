"""Local credit for frozen integer projections and count-CE classifier credit."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .adaptation import ScaledMoments, addressed_evidence, complement_moments, unary_visits
from .count_loss import log_count_ratios, objective_gains
from .count_quant import cq_surrogate
from .kernels import linear_reference_gains
from .readers import Reader
from .terminal_credit import (
    dense_module_votes, hard_feature_wish, hard_head_moments, receiver_states,
    soft_feature_wish, soft_head_moments, vote_counts,
)


SURROGATE_RADIUS = 1 / 64


def reader_backward(projection, read, wish):
    """Carry count utility and, for variable mass, the normalized mass utility."""
    if isinstance(read.mass, np.ndarray):
        return Reader(projection.tables).backward(read, wish, radius=SURROGATE_RADIUS)
    slope, difference = cq_surrogate(projection.tables, read.counts, read.mass, SURROGATE_RADIUS)
    return wish * slope, None, difference


def bit_evidence(projection, features, read, wish, moments):
    visits = unary_visits(features)
    outgoing = addressed_evidence(projection.bits, moments, visits)
    receiving = None if read is None else Reader(projection.tables).evidence(read, wish)
    return outgoing, receiving


@dataclass(frozen=True)
class ProjectionCredit:
    """Frozen downstream utility for a nonterminal projection."""

    utility: np.ndarray
    published_wish: np.ndarray | None = None

    @property
    def backward_credit(self):
        return self.utility

    def proposals(self, published, trace, candidate, features):
        gains = linear_reference_gains(self.utility, candidate.words, features, published.words, trace.features)
        return gains, None

    def retirement_gains(self, published, trace, null, eligible):
        """Project null-minus-published vote differences for the eligible slots."""
        constants = null.bits[:, eligible, :1].astype(np.float32)
        # Subtract before accumulating. Reusing the receiver wish would
        # subtract separately rounded utilities and can erase small gains.
        differences = np.ascontiguousarray(constants - published.bits[:, eligible])
        features = trace.features[:, eligible]
        gains = (self.utility @ differences.reshape(self.utility.shape[1], -1)).reshape(*features.shape, 2)
        # Keep the original row layout for column-wise readiness reductions.
        result = np.zeros(trace.features.shape, dtype=gains.dtype)
        result[:, eligible] = np.take_along_axis(gains, features[..., None], axis=-1)[..., 0]
        return result

    def row_proposals(self, trace, candidate):
        counts = candidate.forward(trace.features).counts
        return self.utility * (counts - trace.counts).astype(np.float32), counts

    def row_development(self, candidate, features, context):
        return self.development(candidate, features, None, None)

    def receiver_wish(self, published):
        return self.utility @ published.weights

    def development(self, projection, features, read, context):
        wish = None if read is None else self.utility @ projection.weights
        return bit_evidence(projection, features, read, wish, complement_moments(features, self.utility))

    def direct_evidence(self, published, trace):
        wish = self.published_wish
        if trace.reader is not None and wish is None:
            wish = self.receiver_wish(published)
        moments = complement_moments(trace.features, self.utility)
        return bit_evidence(published, trace.features, trace.reader, wish, moments)

    def joint_gain(self, delta):
        return float(np.einsum("bi,bi->b", delta, self.utility, dtype=np.float32, casting="unsafe").mean())


class TerminalProjectionCredit:
    """Exact isolated replacements in the frozen count-CE classifier."""

    def __init__(self, published, trace, targets):
        self.published = published
        self.features = trace.features
        self.scores = trace.counts
        self.targets = np.asarray(targets)
        self.total = self.scores.sum(axis=1, dtype=np.int64)[:, None] + published.output_width
        self.hard = self.targets.ndim == 1
        if self.hard:
            self.correct = self.scores[np.arange(len(self.scores)), self.targets, None] + 1
            self.words = published.words[self.targets]

    @cached_property
    def votes(self):
        return vote_counts(self.features, self.words, self.published.vote_totals)

    def _soft_tiles(self):
        # Keep only a bounded tile of the example × class × slot context live.
        tile = max(1, 2**17 // max(1, self.scores.size))
        for start in range(0, self.published.input_width, tile):
            yield slice(start, start + tile)

    @cached_property
    def published_wish(self):
        change = self.published.vote_totals[1]
        if self.hard:
            return hard_feature_wish(self.total, self.correct, self.features, change, self.words)
        return np.concatenate([
            soft_feature_wish(self.scores, self.total, self.features[:, slots], self.targets,
                              change[slots], self.published.weights[None, :, slots].astype(np.int8))
            for slots in self._soft_tiles()
        ], axis=1)

    @property
    def backward_credit(self):
        return self.published_wish

    def receiver_wish(self, published):
        return self.published_wish

    def _soft_context(self, projection, features, slots):
        votes = dense_module_votes(projection.words[:, slots], features[:, slots])
        reference = dense_module_votes(self.published.words[:, slots], self.features[:, slots])
        scores = self.scores[:, None, :] + (votes - reference)
        return scores, votes

    def proposals(self, published, trace, candidate, features):
        if self.hard:
            words = candidate.words[self.targets]
            k, u = vote_counts(features, words, candidate.vote_totals)
            ref_k, ref_u = self.votes
            total = self.total + (k - ref_k)
            correct = self.correct + (u.astype(np.int8) - ref_u.astype(np.int8))
            gain = log_count_ratios(self.total * correct, total * self.correct)
            return gain.astype(np.float32), (total, correct, words)

        gains = np.empty(features.shape, dtype=np.float32)
        for slots in self._soft_tiles():
            scores, _ = self._soft_context(candidate, features, slots)
            gains[:, slots] = objective_gains(np.broadcast_to(self.scores[:, None, :], scores.shape),
                                              scores, self.targets)
        return gains, None

    @cached_property
    def row_targets(self):
        if self.hard:
            return self.targets[:, None] == np.arange(self.scores.shape[1])
        return self.targets

    def row_proposals(self, trace, candidate):
        counts = candidate.forward(trace.features).counts
        revised_total = self.total + (counts - self.scores)
        a = counts + 1
        normalizer = log_count_ratios(self.total, revised_total)
        gain = normalizer + self.row_targets * log_count_ratios(a, self.scores + 1)
        if self.hard:
            gain = np.where(self.row_targets, log_count_ratios(self.total * a, revised_total * (self.scores + 1)),
                            normalizer)
        return gain.astype(np.float32), counts

    def row_development(self, candidate, features, counts):
        total = self.total + (counts - self.scores)
        a = counts + 1
        q = self.row_targets
        rivals = total - a
        off = q * np.log1p(rivals / (a * (total + 1))) - (1 - q) * np.log1p(1 / total)
        on = q * np.log1p(rivals / (np.maximum(a - 1, 1) * total)) + (1 - q) * np.log1p(-1 / total)
        moments = complement_moments(features, off.astype(np.float32), on.astype(np.float32), bits=candidate.bits)
        return bit_evidence(candidate, features, None, None, moments)

    def retirement_gains(self, published, trace, null, eligible):
        gains, _ = self.proposals(published, trace, null, trace.features)
        return gains

    def _soft_development(self, projection, features, *, reference):
        wish = np.empty(features.shape, dtype=np.float32)
        parts = [np.empty(projection.bits.shape, dtype=dtype) for dtype in (np.float32, np.float32, np.int16)]
        for slots in self._soft_tiles():
            h = features[:, slots]
            if reference:
                votes = dense_module_votes(projection.words[:, slots], h)
                scores = np.broadcast_to(self.scores[:, None, :], votes.shape)
            else:
                scores, votes = self._soft_context(projection, features, slots)
            change = projection.weights[:, slots].T.astype(np.int8)
            off = scores - h[:, :, None].astype(np.int8) * change
            wish[:, slots] = objective_gains(off, off + change, self.targets)
            moments = soft_head_moments(scores, votes, h, self.targets)
            for part, values in zip(parts, (moments.signed, moments.squared, moments.exponent), strict=True):
                part[:, slots] = values.reshape(part[:, slots].shape)
        return wish, ScaledMoments(*parts)

    def development(self, projection, features, read, context):
        reference = projection is self.published and features is self.features
        if self.hard:
            total, correct, words = (self.total, self.correct, self.words) if reference else context
            wish = None
            if read is not None:
                change = projection.vote_totals[1]
                t0, a0, dk, du = receiver_states(total, correct, features, change, words)
                wish = log_count_ratios(t0 * (a0 + du), (t0 + dk) * a0)
            moments = hard_head_moments(projection.words, features, self.targets, total, correct)
        else:
            wish, moments = self._soft_development(projection, features, reference=reference)
        return bit_evidence(projection, features, read, wish, moments)

    def direct_evidence(self, published, trace):
        return self.development(published, trace.features, trace.reader, None)

    def joint_gain(self, delta):
        return float(objective_gains(self.scores, self.scores + delta, self.targets).mean())
