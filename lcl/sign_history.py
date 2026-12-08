"""Exact sign-count history with the graded current-evidence gate."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

from .adaptation import ScaledMoments, mixer_moments, output_moments, receiving_moments
from .kernels import unary_address_reduce


_FORMAT = "lcl-sign-history-v1"
_MAX = int(np.iinfo(np.uint64).max)
_POPCOUNT = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class SignCounts:
    positive: np.ndarray
    negative: np.ndarray

    def merged(self, batch):
        for stored, incoming in zip((self.positive, self.negative), (batch.positive, batch.negative), strict=True):
            if np.any(stored > np.uint64(_MAX) - incoming):
                raise OverflowError("Sign history exceeds its uint64 counter capacity.")
        return SignCounts(self.positive + batch.positive, self.negative + batch.negative)

    def reset(self, accepted):
        zero = np.uint64(0)
        return SignCounts(np.where(accepted, zero, self.positive), np.where(accepted, zero, self.negative))

    def support(self):
        # Subtract counts before converting to float, preserving a small
        # difference even when both counters exceed the float mantissa.
        distance = np.maximum(self.positive, self.negative) - np.minimum(self.positive, self.negative)
        directed = np.where(self.positive < self.negative, -distance.astype(np.float64), distance)
        total = self.positive.astype(np.float64) + self.negative
        return np.divide(directed, np.sqrt(total), where=total != 0, out=np.zeros_like(directed))

    def to_payload(self, *, arrays=False):
        parts = {"positive": self.positive, "negative": self.negative}
        return parts if arrays else {key: value.tolist() for key, value in parts.items()}

    @classmethod
    def from_payload(cls, payload):
        def read(value):
            if isinstance(value, np.ndarray) and value.dtype.kind in "iu":
                if value.dtype.kind == "i" and np.any(value < 0):
                    raise ValueError("Sign counters must be nonnegative.")
                return value.astype(np.uint64, copy=False)
            # NumPy can otherwise infer float64 from a list mixing small
            # Python ints with an integer above INT64_MAX.
            parts = np.asarray(value, dtype=object)
            if any(type(v) is not int or not 0 <= v <= _MAX for v in parts.flat):
                raise ValueError("Sign counters must be exact nonnegative uint64 values.")
            return parts.astype(np.uint64)

        positive, negative = (read(payload[key]) for key in ("positive", "negative"))
        if not positive.size or positive.shape != negative.shape:
            raise ValueError("Sign counters must have the same nonempty shape.")
        return cls(positive, negative)


@dataclass(frozen=True)
class SignEvidence:
    """Frozen pre-orientation counts and the shared current magnitude gate."""

    counts: SignCounts
    current: ScaledMoments


def _packed_address_counts(features, cases):
    features = np.asarray(features, dtype=np.bool_)
    addressed = (np.packbits(~features.T, axis=1), np.packbits(features.T, axis=1))
    result = np.empty((len(cases), cases[0].shape[1], features.shape[1], 2), dtype=np.uint64)
    popcount = getattr(np, "bitwise_count", None)
    for case, target in zip(cases, result, strict=True):
        packed = np.packbits(case.T, axis=1)
        block = max(1, 1_048_576 // max(1, addressed[0].size))
        for start in range(0, len(packed), block):
            selected = packed[start:start + block]
            for address, visits in enumerate(addressed):
                joint = selected[:, None, :] & visits[None, :, :]
                counts = _POPCOUNT[joint] if popcount is None else popcount(joint)
                target[start:start + block, :, address] = counts.sum(axis=2, dtype=np.uint64)
    return result


def _address_counts(features, cases, *, packed):
    if packed:
        return _packed_address_counts(features, cases)
    # All nonnegative integer partial sums are exact in binary32 up to this
    # batch size. Group unusually long streams with integer operands instead.
    if len(features) <= 2**24:
        values = tuple(np.asarray(case, dtype=np.float32) for case in cases)
        return unary_address_reduce(features, values).astype(np.uint64)
    features = np.asarray(features, dtype=np.uint64)
    values = np.concatenate(cases, axis=1).astype(np.uint64).T
    visitation = np.concatenate((np.uint64(1) - features, features), axis=1)
    counts = values @ visitation
    return counts.reshape(len(cases), cases[0].shape[1], 2, features.shape[1]).transpose(0, 1, 3, 2)


def _unary_counts(features, bits, zero, one, *, packed):
    counts = _address_counts(features, (zero > 0, one > 0, zero < 0, one < 0), packed=packed)
    return SignCounts(np.where(bits, counts[1], counts[0]), np.where(bits, counts[3], counts[2]))


def mixer_sign_evidence(trace, fitting, *, current=None, packed=False):
    current = mixer_moments(trace, fitting) if current is None else current
    q = np.asarray(fitting, dtype=np.float32)
    bits = np.stack((trace.u0, trace.u1), axis=2)
    counts = _unary_counts(trace.inputs, bits, q * trace.d0, q * trace.d1, packed=packed)
    return SignEvidence(counts, current)


def receiving_sign_evidence(trace, fitting, naddresses, *, current=None):
    current = receiving_moments(trace, fitting, naddresses) if current is None else current
    q = np.asarray(fitting, dtype=np.float32)
    width = q.shape[1]
    indices = trace.counts.astype(np.intp, copy=False) + np.arange(width, dtype=np.intp) * naddresses
    positive = np.bincount(indices[q > 0], minlength=width * naddresses)
    negative = np.bincount(indices[q < 0], minlength=width * naddresses)
    counts = SignCounts(positive.reshape(width, naddresses).astype(np.uint64),
                        negative.reshape(width, naddresses).astype(np.uint64))
    return SignEvidence(counts, current)


def output_sign_evidence(trace, direct, *, current=None, packed=False):
    current = output_moments(trace, direct) if current is None else current
    words = trace.tables.reshape(trace.scores.shape[1], trace.features.shape[1])
    bits = np.stack((words & 1, words >> 1), axis=2)
    counts = _unary_counts(trace.features, bits, direct.zero, direct.one, packed=packed)
    return SignEvidence(SignCounts(counts.positive.reshape(-1, 2), counts.negative.reshape(-1, 2)), current)


def _eligible(counts, current, threshold_squared):
    """Compare rational squares in uint64, using Python integers at wide entries."""
    eligible = (counts.positive > counts.negative) & (current > 0)
    positive, negative = counts.positive[eligible], counts.negative[eligible]
    difference = positive - negative
    numerator, denominator = threshold_squared
    decisions = np.zeros(len(positive), dtype=np.bool_)
    if numerator <= _MAX and denominator <= _MAX:
        total_fits = positive <= np.uint64(_MAX) - negative
        maximum_sum = np.uint64(_MAX // numerator)
        small = (total_fits & (negative <= maximum_sum)
                 & (difference <= isqrt(_MAX // denominator)))
        # Choose eligible wide entries without computing a potentially
        # overflowing sum or numerator product.
        selected = np.flatnonzero(small)
        total = positive[selected] + negative[selected]
        small[selected] = total <= maximum_sum
        selected = np.flatnonzero(small)
        squared = np.square(difference[selected]) * np.uint64(denominator)
        required = (positive[selected] + negative[selected]) * np.uint64(numerator)
        decisions[selected] = squared >= required
    else:
        small = np.zeros(len(positive), dtype=np.bool_)
    for index in np.flatnonzero(~small):
        p, n = int(positive[index]), int(negative[index])
        decisions[index] = (p - n)**2 * denominator >= (p + n) * numerator
    eligible[eligible] = decisions
    return eligible


@dataclass(frozen=True)
class SignAdaptedEntries:
    bits: np.ndarray
    accepted: np.ndarray
    eligible: np.ndarray
    opposing: np.ndarray
    counts: SignCounts
    metrics: dict
    _before_commit: SignCounts

    @property
    def support(self):
        return self._before_commit.support()


class SignAdaptation:
    """Publish every sign-history update together from one frozen trace."""

    memory = "sign"

    def __init__(self, threshold=4, eta=1 / 64, seed=42):
        self.threshold = np.float32(threshold)
        self.eta = float(eta)
        if not np.isfinite(self.threshold) or self.threshold <= 0 or not 0 <= self.eta <= 1:
            raise ValueError("Invalid sign adaptation settings.")
        numerator, denominator = float(self.threshold).as_integer_ratio()
        self._threshold_squared = (numerator**2, denominator**2)
        self.states = {}
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def _propose(self, bits, evidence, previous, probability):
        positive, negative = evidence.counts.positive, evidence.counts.negative
        current = evidence.current
        if (bits.shape != positive.shape or bits.shape != negative.shape or bits.shape != current.signed.shape
                or bits.dtype.kind not in "bui" or np.any((bits != 0) & (bits != 1))
                or positive.dtype != np.uint64 or negative.dtype != np.uint64
                or not np.isfinite(current.signed).all()):
            raise ValueError("Sign evidence must describe the complete Boolean entry family.")
        if previous is not None and previous.positive.shape != bits.shape:
            raise ValueError("Adjustable family shape differs from the checkpoint state.")
        observed = (positive != 0) | (negative != 0)
        incoming = SignCounts(np.where(bits, negative, positive), np.where(bits, positive, negative))
        advanced = incoming if previous is None else previous.merged(incoming)
        opposing = np.where(bits, -current.signed, current.signed)
        eligible = _eligible(advanced, opposing, self._threshold_squared)
        accepted = eligible if probability == 1 else eligible & (
            self._rng.random(bits.shape, dtype=np.float32) < probability
        )
        counts = advanced.reset(accepted) if accepted.any() else advanced
        metrics = {
            "entries": bits.size,
            "nonzero_evidence": int(np.count_nonzero(observed)),
            "nonzero_opposing_sum": int(np.count_nonzero(opposing)),
            "positive_evidence": int(np.count_nonzero(opposing > 0)),
            "negative_evidence": int(np.count_nonzero(opposing < 0)),
            "historical_negative": int(np.count_nonzero(advanced.positive < advanced.negative)),
            "eligible": int(np.count_nonzero(eligible)),
            "committed": int(np.count_nonzero(accepted)),
            "deferred": int(np.count_nonzero(eligible & ~accepted)),
            "scale_min": int(np.min(current.exponent, where=observed, initial=129)) if observed.any() else None,
            "scale_max": int(current.exponent.max(initial=-512)) if observed.any() else None,
            "broad_groups": current.broad_groups,
        }
        return SignAdaptedEntries(bits ^ accepted, accepted, eligible, opposing, counts, metrics, advanced)

    def step(self, families, *, eta=None):
        probability = self.eta if eta is None else float(eta)
        if not 0 <= probability <= 1:
            raise ValueError("Commitment probability must lie in [0, 1].")
        if self.states and families.keys() != self.states.keys():
            raise ValueError("Adjustable family keys differ from the checkpoint state.")
        stream = self._rng.bit_generator.state
        results = {}
        try:
            for key, (bits, evidence) in families.items():
                results[key] = self._propose(np.asarray(bits), evidence, self.states.get(key), probability)
        except Exception:
            self._rng.bit_generator.state = stream
            raise
        self.states = {key: result.counts for key, result in results.items()}
        return results

    def to_payload(self, *, arrays=False):
        return {"format": _FORMAT, "memory": self.memory, "threshold": float(self.threshold), "eta": self.eta,
                "rng": self._rng.bit_generator.state,
                "families": {key: value.to_payload(arrays=arrays) for key, value in self.states.items()}}

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != _FORMAT or payload["memory"] != cls.memory:
            raise ValueError("Unsupported sign adaptation state.")
        adapter = cls(payload["threshold"], payload["eta"])
        adapter._rng.bit_generator.state = payload["rng"]
        adapter.states = {key: SignCounts.from_payload(value) for key, value in payload["families"].items()}
        return adapter
