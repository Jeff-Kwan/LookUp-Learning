"""Prospective bank credit for terminal scores and residual votes."""

from dataclasses import dataclass

import numpy as np

from .adaptation import (
    addressed_evidence, address_visits, complement_moments, receiving_moments, reduce_moments,
    step_bit_readiness, unary_visits,
)
from .binary_vote import vote_proportion_credit
from .constructive import CompiledBank
from .count_loss import objective_gains, single_vote_gains
from .count_quant import cq_directional


def module_votes(bank, hidden):
    """Example × module × class contribution array."""
    return ((bank.head_matrix.T[None, :, :] >> hidden[:, :, None]) & 1).astype(np.int8)


def linear_module_credit(bank, features, utility):
    """Return each module's linear vote utility and receiver wish."""
    zero = (bank.head_matrix & 1).astype(np.float32)
    wish = np.asarray(utility, dtype=np.float32) @ bank.cq_readout_affine[0]
    return utility @ zero + features * wish, wish


def linear_reference_gains(utility, candidate_words, candidate_features, reference_words, reference_features):
    """Project the actual vote differences so unchanged votes give exactly zero gain."""
    differences = [((candidate_words >> candidate) & 1).astype(np.float32) - ((reference_words >> reference) & 1)
                   for reference in (0, 1) for candidate in (0, 1)]
    coefficients = np.stack(differences, axis=-1).reshape(utility.shape[1], -1)
    gains = (utility @ coefficients).reshape(*candidate_features.shape, 4)
    addresses = candidate_features + 2 * reference_features
    return np.take_along_axis(gains, addresses[..., None], axis=-1)[..., 0]


def _head_moments(bank, trace, votes, plus, minus):
    # Orient toward bit one before orienting toward a flip.
    head = np.where(votes, -minus, plus).transpose(0, 2, 1).reshape(len(trace.inputs), -1)
    addressed = np.tile(trace.outputs, (1, bank.program.classes))

    def group(values, columns):
        visits = addressed[:, columns, None] == np.arange(2)
        q = values[:, :, 0]
        return (np.einsum("bk,bka->ka", q, visits), np.einsum("bk,bka->ka", np.square(q), visits))

    return reduce_moments(head[..., None], group)


def terminal_development(bank, trace, active, labels, votes, reference_votes):
    """Construct the receiver wish and output moments for an isolated candidate."""
    scores = active[:, None, :] + votes - reference_votes
    coefficients = bank.cq_output_change.T
    off = scores - trace.outputs[:, :, None] * coefficients
    wish = objective_gains(off, off + coefficients, labels)
    plus, minus = single_vote_gains(scores, labels)
    return wish, _head_moments(bank, trace, votes, plus, minus)


def develop_with_inertia(bank, trace, wish, head_moments, survivors, bit_readiness, *,
                         decay_factor, threshold, directional=False, smooth=False):
    """Develop prospective bits and return telemetry in mixer, receiver, head order."""
    if bank.program.binary_vote:
        utility = vote_proportion_credit(wish, bank.program.n_inputs)
        mixing = complement_moments(trace.inputs, utility)
    elif directional and not smooth:
        plus, minus = cq_directional(bank.receiving, trace.counts, bank.program.n_inputs, trace.outputs, wish)
        mixing = complement_moments(trace.inputs, plus, minus, bits=bank.mixer)
    else:
        mixing = complement_moments(trace.inputs, (wish * bank.cq_slopes(trace)).astype(np.float32))
    # Count frozen addresses even when their objective credit is zero.
    families = [("mixer", bank.mixer, mixing, unary_visits(trace.inputs), survivors)]
    edits = dict.fromkeys(("mixer", "receiving", "head"), 0)
    coverage = dict.fromkeys(edits, (0, 0)) if directional else {}
    bits = {"receiving": bank.receiving}
    if not bank.program.binary_vote:
        entries = bank.program.receiving_entries
        moments = receiving_moments(trace.addresses, wish, entries)
        families.append(("receiving", bank.receiving, moments, address_visits(trace.addresses, entries), survivors))
    head_visits = np.tile(unary_visits(trace.outputs), (bank.program.classes, 1))
    families.append(("head", bank.head, head_moments, head_visits, np.tile(survivors, bank.program.classes)))

    for name, current, moments, visits, slots in families:
        evidence = addressed_evidence(current, moments, visits)
        if directional:
            surviving_evidence = evidence[slots]
            coverage[name] = (int(np.count_nonzero(surviving_evidence)), surviving_evidence.size)
        previous = bit_readiness.get(name, np.float32(0.))
        mask = slots.reshape((-1,) + (1,) * (current.ndim - 1))
        bit_readiness[name], accepted = step_bit_readiness(
            previous, evidence, threshold=threshold, decay_factor=decay_factor, eligible=mask)
        bits[name] = current ^ accepted
        edits[name] = int(np.count_nonzero(accepted))
    program = bank.revised(**bits) if any(edits.values()) else bank.program
    return program, tuple(edits.values()), tuple(coverage.values())


@dataclass(frozen=True)
class LocalVoteCredit:
    """Frozen output sensitivities and published module gains for one residual block."""

    bank: CompiledBank
    features: np.ndarray
    utility: np.ndarray
    gains: np.ndarray
    mass_utility: np.ndarray | None = None
    wish: np.ndarray | None = None

    def proposals(self, bank, trace, linked, reference_columns):
        gains, wish = linear_module_credit(bank, trace.outputs, self.utility)
        if linked.any():
            gains[:, linked] = linear_reference_gains(
                self.utility, bank.head_matrix[:, linked], trace.outputs[:, linked],
                self.bank.head_matrix[:, reference_columns], self.features[:, reference_columns])
        if self.mass_utility is not None:
            gains[:, ~linked] += self.mass_utility[:, None]
        return gains, wish

    def development(self, trace, wish):
        return wish, complement_moments(trace.outputs, self.utility)

    def retirement_gains(self, sample):
        gains = -self.gains[:, sample]
        if self.mass_utility is not None:
            gains -= self.mass_utility[:, None]
        return gains

    def joint_gain(self, delta, width_delta):
        gain = float((self.utility * delta).sum(axis=1).mean())
        if self.mass_utility is not None:
            gain += float(self.mass_utility.mean()) * width_delta
        return gain
