"""Prospective bit updates and residual vote credit."""

from dataclasses import dataclass

import numpy as np

from .adaptation import (
    addressed_evidence, complement_moments, receiving_statistics,
    step_bit_readiness, unary_visits,
)
from .constructive import CompiledBank
from .count_quant import DEFAULT_SURROGATE_RADIUS, ENTRIES, cq_directional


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


def develop_with_inertia(bank, trace, wish, head_moments, survivors, bit_readiness, *,
                         decay_factor, threshold, directional=False, smooth=False,
                         surrogate_radius=DEFAULT_SURROGATE_RADIUS):
    """Develop prospective bits and return telemetry in mixer, receiver, head order."""
    if directional and not smooth:
        plus, minus = cq_directional(bank.receiving, trace.counts, bank.n_inputs, trace.outputs, wish)
        mixing = complement_moments(trace.inputs, plus, minus, bits=bank.mixer)
    else:
        mixing = complement_moments(trace.inputs, (wish * bank.cq_slopes(trace, surrogate_radius)).astype(np.float32))
    # Count frozen addresses even when their objective credit is zero.
    families = [("mixer", bank.mixer, mixing, unary_visits(trace.inputs), survivors)]
    edits = dict.fromkeys(("mixer", "receiving", "head"), 0)
    coverage = dict.fromkeys(edits, (0, 0)) if directional else {}
    bits = {}
    moments, visits = receiving_statistics(trace.addresses, wish, ENTRIES)
    families.append(("receiving", bank.receiving, moments, visits, survivors))
    head_visits = np.tile(unary_visits(trace.outputs), (bank.classes, 1))
    families.append(("head", bank.head, head_moments, head_visits, np.tile(survivors, bank.classes)))

    for name, current, moments, visits, slots in families:
        evidence = addressed_evidence(current, moments, visits)
        if directional:
            surviving_evidence = evidence[slots]
            coverage[name] = (int(np.count_nonzero(surviving_evidence)), surviving_evidence.size)
        previous = bit_readiness.get(name, np.float32(0.))
        mask = slots.reshape((-1,) + (1,) * (current.ndim - 1))
        bit_readiness[name], accepted = step_bit_readiness(
            previous, evidence, threshold=threshold, decay_factor=decay_factor, eligible=mask)
        edits[name] = int(np.count_nonzero(accepted))
        if edits[name]:
            bits[name] = current ^ accepted
    return bits, tuple(edits.values()), tuple(coverage.values())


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

    def retirement_gains(self):
        gains = -self.gains
        if self.mass_utility is not None:
            gains -= self.mass_utility[:, None]
        return gains

    def joint_gain(self, delta, width_delta):
        gain = float((self.utility * delta).sum(axis=1).mean())
        if self.mass_utility is not None:
            gain += float(self.mass_utility.mean()) * width_delta
        return gain
