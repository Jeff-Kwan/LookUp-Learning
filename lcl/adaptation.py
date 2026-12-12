"""Shared example-level memory and independent executable commitment."""

from dataclasses import dataclass

import numpy as np

from .kernels import activation_moments, unary_address_reduce


# Zero groups must not impose a scale when merged with nonzero history.
_ZERO = -512
_MAX_BANK_SPREAD = np.float32(2.0**-48)
_BAND = 32
_TINY = np.finfo(np.float32).tiny
_COMPARE_MARGIN = np.float32(8 * np.finfo(np.float32).eps)
_FORMAT = "lcl-global-adaptation-v1"


@dataclass(frozen=True)
class ScaledMoments:
    """FP32 sums in units of a per-entry power of two and its square."""

    signed: np.ndarray
    squared: np.ndarray
    exponent: np.ndarray
    broad_groups: int = 0

    def merged(self, other):
        target = np.maximum(self.exponent, other.exponent)
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            left = self.exponent - target
            right = other.exponent - target
            if ((np.any((left < -63) & (self.exponent != _ZERO)))
                    or (np.any((right < -63) & (other.exponent != _ZERO)))):
                signed = np.ldexp(self.signed, left) + np.ldexp(other.signed, right)
                squared = np.ldexp(self.squared, 2 * left) + np.ldexp(other.squared, 2 * right)
            else:
                # Both factors and their squares are exact normal powers of two.
                # Empty states contribute zero at any scale.
                a, b = (_normal_factor(delta) for delta in (left, right))
                signed = self.signed * a + other.signed * b
                squared = self.squared * np.square(a) + other.squared * np.square(b)
        return ScaledMoments(signed, squared, target, other.broad_groups)

    def support(self):
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            return np.divide(self.signed, np.sqrt(self.squared), where=self.squared > 0,
                             out=np.zeros_like(self.signed))

    def reset(self, accepted, *, in_place=False):
        signed, squared, exponent = self.signed, self.squared, self.exponent
        if not in_place:
            signed, squared, exponent = signed.copy(), squared.copy(), exponent.copy()
        if accepted.any():
            np.copyto(signed, np.float32(0), where=accepted)
            np.copyto(squared, np.float32(0), where=accepted)
            np.copyto(exponent, np.int16(_ZERO), where=accepted)
        return ScaledMoments(signed, squared, exponent)

    def to_payload(self, *, arrays=False):
        components = {"signed": self.signed, "squared": self.squared, "exponent": self.exponent}
        return components if arrays else {key: value.tolist() for key, value in components.items()}

    @classmethod
    def from_payload(cls, payload):
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            signed = np.asarray(payload["signed"], dtype=np.float32)
            squared = np.asarray(payload["squared"], dtype=np.float32)
        powers = np.asarray(payload["exponent"])
        if (signed.shape != squared.shape or signed.shape != powers.shape or not signed.size
                or powers.dtype.kind not in "iu" or not np.isfinite(signed).all()
                or not np.isfinite(squared).all() or np.any(squared < 0)
                or np.any((powers != _ZERO) & ((powers < -148) | (powers > 128)))
                or np.any((squared == 0) != (powers == _ZERO))
                or np.any((squared == 0) & (signed != 0))):
            raise ValueError("Invalid scaled evidence state.")
        return cls(signed, squared, powers.astype(np.int16, copy=False))


def _normal_factor(delta):
    # An FP32 power of two in the normal range has a zero significand field.
    exponent = np.maximum(delta, -63).astype(np.int32) + 127
    return (exponent << 23).view(np.float32)


def _shared_scale(values):
    magnitude = np.abs(values)
    peaks = magnitude.max(axis=(0, 2), initial=np.float32(0))
    exponent = np.frexp(peaks)[1].astype(np.int16)
    with np.errstate(under="ignore"):
        normalized = np.ldexp(values, -exponent[None, :, None])
    broad = np.any((values != 0) & (np.abs(normalized) < _MAX_BANK_SPREAD), axis=(0, 2))
    return normalized, exponent, broad


def _in_units(first, second, exponent, broad_groups=0):
    shape = (len(exponent), *(1,) * (first.ndim - 1))
    powers = np.where(second > 0, exponent.reshape(shape), np.int16(_ZERO))
    return ScaledMoments(first, second, powers, broad_groups)


def _reduce_moments(values, group):
    """Fast row scales, with address-specific power-of-two bands in broad rows."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Example evidence must be finite.")
    normalized, exponent, broad = _shared_scale(values)
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        first, second = group(normalized, slice(None))
    moments = _in_units(first, second, exponent, int(broad.sum()))
    if not broad.any():
        return moments

    # A wide group can contain an address whose only observations are tiny.
    # Reduce scale bands directly, then merge their resolved addresses so
    # unrelated large contributions never choose that address's scale.
    included = np.flatnonzero(broad)
    original = values[:, broad]
    power = np.frexp(np.abs(original))[1]
    bins = (power - 1) // _BAND
    restricted = None
    for k in np.unique(bins[original != 0]):
        isolated = np.where(bins == k, original, np.float32(0))
        scaled, exp, _ = _shared_scale(isolated)
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            a, b = group(scaled, included)
        chunk = _in_units(a, b, exp)
        restricted = chunk if restricted is None else restricted.merged(chunk)
    moments.signed[broad] = restricted.signed
    moments.squared[broad] = restricted.squared
    moments.exponent[broad] = restricted.exponent
    return moments


def _select_unary(zero, one, lattice):
    # The all-ones mask selects the second case without branching on random LUT bits.
    first, second = lattice.view(np.uint32)
    selected = np.empty((*zero.shape, 2), dtype=np.uint32)
    for address, active in enumerate((zero, one)):
        a, b = first[..., address], second[..., address]
        mask = np.negative(active, dtype=np.uint32)
        selected[..., address] = a ^ (mask & (a ^ b))
    return selected.view(np.float32)


def mixer_moments(trace, fitting, *, slope=None):
    """Group first and second mixer evidence moments at visited unary entries."""
    weights = np.asarray(fitting, dtype=np.float32)
    if weights.shape != trace.counts.shape:
        raise ValueError("Mixer wishes must match the frozen receiver trace.")

    if slope is not None:
        if slope.shape != weights.shape:
            raise ValueError("Surrogate slopes must match the frozen receiver trace.")

        def surrogate_group(values, _receivers):
            qd = values[:, :, 0]
            return unary_address_reduce(trace.inputs, (qd, np.square(qd)))

        # In the locally additive rule the signed displacement is applied
        # when orienting the aggregated first moment toward a bit flip.
        return _reduce_moments((weights * slope)[..., None], surrogate_group)

    def group(values, receivers):
        q = values[:, :, 0]
        d0, d1 = trace.d0[:, receivers], trace.d1[:, receivers]
        q2 = np.square(q)
        lattice = unary_address_reduce(trace.inputs, (q * d0, q * d1, q2 * np.abs(d0), q2 * np.abs(d1)))
        zero, one = trace.u0[receivers], trace.u1[receivers]
        return _select_unary(zero, one, lattice[:2]), _select_unary(zero, one, lattice[2:])

    return _reduce_moments(weights[..., None], group)


def receiving_moments(trace, fitting, naddresses):
    """Group example moments at each receiver's frozen LUT address."""
    weights = np.asarray(fitting, dtype=np.float32)
    if weights.shape != trace.addresses.shape:
        raise ValueError("Receiving wishes must match the frozen receiver trace.")

    def group(values, receivers):
        return activation_moments(trace.addresses[:, receivers], values[:, :, 0], naddresses)

    return _reduce_moments(weights[..., None], group)


def output_moments(trace, direct):
    """Group both exact contribution cases at the addressed output entries."""
    classes = trace.scores.shape[1]
    words = trace.tables.reshape(classes, trace.features.shape[1])
    bits = np.stack((words & 1, words >> 1), axis=2)

    def group(values, populations):
        zero, one = values[:, :, 0], values[:, :, 1]
        grouped = unary_address_reduce(trace.features, (zero, one, np.square(zero), np.square(one)))
        selected = bits[populations]
        return np.where(selected, grouped[1], grouped[0]), np.where(selected, grouped[3], grouped[2])

    batch = _reduce_moments(np.stack((direct.zero, direct.one), axis=2), group)
    parts = (batch.signed, batch.squared, batch.exponent)
    return ScaledMoments(*(part.reshape(-1, 2) for part in parts), batch.broad_groups)


def complement_moments(features, utility):
    """Visited moments using two contractions and row-total complements."""
    x = features.astype(np.float32, copy=False)

    def group(values, _columns):
        g = values[:, :, 0]
        g2 = np.square(g)
        reduced = np.concatenate((g, g2), axis=1).T @ x
        p1, q1 = np.split(reduced, 2, axis=0)
        qtotal = g2.sum(axis=0)[:, None]
        p0 = g.sum(axis=0)[:, None] - p1
        q0 = qtotal - q1
        # Recover sparse complements whose squared mass was lost to subtraction.
        near_zero = (qtotal > 0) & (q0 < qtotal * 1e-4)
        cols = np.flatnonzero(near_zero.any(axis=1))
        if len(cols):
            inverse = 1 - x
            p0[cols] = g[:, cols].T @ inverse
            q0[cols] = g2[:, cols].T @ inverse
        return np.stack((p0, p1), axis=-1), np.stack((q0, q1), axis=-1)

    result = _reduce_moments(utility[..., None], group)
    return ScaledMoments(*(part.reshape(-1, 2) for part in (result.signed, result.squared, result.exponent)),
                         result.broad_groups)


def linear_output_moments(features, utility):
    """Group vote-count utility by output channel and visited feature bit."""
    def group(values, _populations):
        q = values[:, :, 0]
        return unary_address_reduce(features, (q, np.square(q)))

    batch = _reduce_moments(utility[..., None], group)
    parts = (batch.signed, batch.squared, batch.exponent)
    return ScaledMoments(*(part.reshape(-1, 2) for part in parts), batch.broad_groups)


@dataclass(frozen=True)
class AdaptedEntries:
    bits: np.ndarray
    accepted: np.ndarray
    eligible: np.ndarray
    _support: np.ndarray | None
    opposing: np.ndarray
    moments: ScaledMoments | None
    metrics: dict
    _committed_moments: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def support(self):
        if self._support is not None:
            return self._support
        result = self.moments.support()
        if self._committed_moments is not None:
            signed, squared = self._committed_moments
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                result[self.accepted] = signed / np.sqrt(squared)
        return result


def deterministic_eligibility(moments, threshold, positive):
    """Square the decision, checking legacy FP32 rounding near a boundary."""
    selected = np.flatnonzero(positive & (moments.signed > 0) & (moments.squared > 0))
    eligible = np.zeros(moments.signed.shape, dtype=bool)
    if not selected.size:
        return eligible
    m, q = moments.signed.ravel()[selected], moments.squared.ravel()[selected]
    threshold = np.float32(threshold)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        threshold_squared = np.square(threshold)
        left, right = np.square(m), threshold_squared * q
        # The margin bounds rounding in both routes for normal intermediates.
        # Use the legacy rounded ratio in that margin and at exponent limits.
        boundary = ((left < _TINY) | (right < _TINY) | ~np.isfinite(left) | ~np.isfinite(right)
                    | (np.abs(left - right) <= np.maximum(left, right) * _COMPARE_MARGIN))
        if not np.isfinite(threshold_squared) or threshold_squared < _TINY:
            boundary[:] = True
    decision = left >= right
    if boundary.any():
        with np.errstate(under="ignore", over="ignore", invalid="raise"):
            decision[boundary] = m[boundary] / np.sqrt(q[boundary]) >= threshold
    eligible.ravel()[selected] = decision
    return eligible


def evidence_priority_probability(support, threshold):
    """Map positive support surplus to a commitment probability at rate one."""
    surplus = np.maximum(np.float32(0), support - threshold)
    with np.errstate(under="ignore"):
        return -np.expm1(-surplus)


class GlobalAdaptation:
    """One memory law and reproducible commitment stream for every LUT family."""

    def __init__(self, memory="statistical", threshold=4, eta=1 / 64, seed=42, *, commitment="fixed"):
        self.threshold = np.float32(threshold)
        self.eta = float(eta)
        if (memory not in ("statistical", "ordinary") or not np.isfinite(self.threshold)
                or self.threshold <= 0 or not 0 <= self.eta <= 1):
            raise ValueError("Invalid global adaptation settings.")
        if commitment not in ("fixed", "evidence") or (
            commitment == "evidence" and (memory != "statistical" or self.eta != 1)
        ):
            raise ValueError("Evidence-priority commitment requires statistical history and rate one.")
        self.memory = memory
        self.commitment = commitment
        self.states = {}
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def _propose(self, bits, batch, previous, probability, *, observation=None, reset=True):
        bits = np.asarray(bits)
        if (bits.shape != batch.signed.shape or bits.shape != batch.squared.shape
                or bits.shape != batch.exponent.shape or bits.dtype.kind not in "bui"
                or bits.max(initial=0) > 1 or (bits.dtype.kind == "i" and bits.min(initial=0) < 0)):
            raise ValueError("Evidence must describe the complete Boolean entry family.")
        if (not np.isfinite(batch.signed).all() or not np.isfinite(batch.squared).all()
                or np.any(batch.squared < 0)):
            raise ValueError("Evidence moments must be finite with nonnegative squares.")
        direction = 1 - 2 * bits.astype(np.int8, copy=False)
        opposite = batch.signed * direction
        deterministic = probability == 1 and self.commitment == "fixed"
        if self.memory == "statistical":
            if observation is None:
                observation = ScaledMoments(opposite, batch.squared, batch.exponent, batch.broad_groups)
            else:
                # A weighted memory observation can use a different statistic
                # while the unweighted batch still supplies the current gate.
                observation = ScaledMoments(observation.signed * direction, observation.squared,
                                            observation.exponent, observation.broad_groups)
            advanced = observation if previous is None else previous.merged(observation)
            support = None if deterministic else advanced.support()
            historical_negative = np.count_nonzero(advanced.signed < 0)
        else:
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                opposite = np.ldexp(opposite, batch.exponent.astype(np.int32))
                support = np.maximum(np.float32(0), opposite if previous is None else previous + opposite)
            advanced = None
            historical_negative = 0
        positive = opposite > 0
        eligible = (deterministic_eligibility(advanced, self.threshold, positive)
                    if support is None else (support >= self.threshold) & positive)
        # The random stream depends on the full family shape, not on eligibility.
        if deterministic:
            accepted = eligible
        else:
            if self.commitment == "evidence":
                probability = evidence_priority_probability(support, self.threshold)
            accepted = eligible & (self._rng.random(bits.shape, dtype=np.float32) < probability)
        committed_moments = None
        if advanced is None:
            # Holding a deferred entry at H avoids unbounded banked pressure.
            retained = np.where(accepted, np.float32(0), np.minimum(support, self.threshold))
            moments = None
        elif reset:
            if support is None and accepted.any():
                committed_moments = advanced.signed[accepted], advanced.squared[accepted]
            # Only a merge owns all its arrays. A fresh observation still
            # references the caller's current evidence and opposing sum.
            moments = retained = advanced.reset(accepted, in_place=previous is not None)
        else:
            moments = retained = advanced
        observed = batch.squared > 0
        observed_count = int(np.count_nonzero(observed))
        positive_count = int(np.count_nonzero(positive))
        negative_count = int(np.count_nonzero(opposite < 0))
        eligible_count = int(np.count_nonzero(eligible))
        accepted_count = eligible_count if deterministic else int(np.count_nonzero(accepted))
        metrics = {
            "entries": bits.size,
            "nonzero_evidence": observed_count,
            "nonzero_opposing_sum": positive_count + negative_count,
            "positive_evidence": positive_count,
            "negative_evidence": negative_count,
            "historical_negative": int(historical_negative),
            "eligible": eligible_count,
            "committed": accepted_count,
            "deferred": eligible_count - accepted_count,
            "scale_min": int(np.where(observed, batch.exponent, np.int16(129)).min()) if observed_count else None,
            "scale_max": int(batch.exponent.max(initial=_ZERO)) if observed_count else None,
            "broad_groups": batch.broad_groups,
        }
        if support is not None:
            metrics["support_min"] = float(support.min(initial=0))
            metrics["support_max"] = float(support.max(initial=0))
        return AdaptedEntries(bits ^ accepted, accepted, eligible, support, opposite, moments, metrics,
                              committed_moments), retained

    def step(self, families, *, eta=None):
        """Process every supplied frozen family and publish all memory together."""
        probability = self.eta if eta is None else float(eta)
        if not 0 <= probability <= 1:
            raise ValueError("Commitment probability must lie in [0, 1].")
        if self.commitment == "evidence" and probability != 1:
            raise ValueError("Evidence-priority commitment uses rate one.")
        if self.states and families.keys() != self.states.keys():
            raise ValueError("Adjustable family keys differ from the checkpoint state.")
        old_stream = self._rng.bit_generator.state
        pending, results = {}, {}
        try:
            for name, (bits, batch) in families.items():
                state = self.states.get(name)
                shape = None if state is None else state.signed.shape if isinstance(state, ScaledMoments) else state.shape
                if shape is not None and shape != bits.shape:
                    raise ValueError("Adjustable family shape differs from the checkpoint state.")
                results[name], pending[name] = self._propose(bits, batch, state, probability)
        except Exception:
            self._rng.bit_generator.state = old_stream
            raise
        self.states = pending
        return results

    def to_payload(self, *, arrays=False):
        states = {}
        for key, state in self.states.items():
            if isinstance(state, ScaledMoments):
                states[key] = state.to_payload(arrays=arrays)
            else:
                states[key] = state if arrays else state.tolist()
        payload = {"format": _FORMAT, "memory": self.memory, "threshold": float(self.threshold),
                   "eta": self.eta, "rng": self._rng.bit_generator.state, "families": states}
        if self.commitment != "fixed":
            payload["commitment"] = self.commitment
        return payload

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != _FORMAT:
            raise ValueError("Unsupported global adaptation state.")
        adapter = cls(payload["memory"], payload["threshold"], payload["eta"], commitment=payload.get("commitment", "fixed"))
        adapter._rng.bit_generator.state = payload["rng"]
        for key, value in payload["families"].items():
            if adapter.memory == "statistical":
                state = ScaledMoments.from_payload(value)
            else:
                with np.errstate(under="ignore", over="raise", invalid="raise"):
                    state = np.asarray(value, dtype=np.float32)
                if (not state.size or not np.isfinite(state).all()
                        or np.any(state < 0) or np.any(state > adapter.threshold)):
                    raise ValueError("Invalid ordinary global pressure state.")
            adapter.states[key] = state
        return adapter
