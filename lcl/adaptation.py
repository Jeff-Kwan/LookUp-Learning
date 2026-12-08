"""Shared example-level memory and independent executable commitment."""

from dataclasses import dataclass

import numpy as np

from .kernels import activation_moments, unary_address_reduce


# Zero groups must not impose a scale when merged with nonzero history.
_ZERO = -512
_MAX_BANK_SPREAD = np.float32(2.0**-48)
_BAND = 32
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
        left = self.exponent.astype(np.int32) - target
        right = other.exponent.astype(np.int32) - target
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            signed = np.ldexp(self.signed, left) + np.ldexp(other.signed, right)
            squared = np.ldexp(self.squared, 2 * left) + np.ldexp(other.squared, 2 * right)
        return ScaledMoments(signed, squared, target, other.broad_groups)

    def support(self):
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            return np.divide(self.signed, np.sqrt(self.squared), where=self.squared > 0,
                             out=np.zeros_like(self.signed))

    def reset(self, accepted):
        return ScaledMoments(np.where(accepted, np.float32(0), self.signed),
                             np.where(accepted, np.float32(0), self.squared),
                             np.where(accepted, np.int16(_ZERO), self.exponent))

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
    channels = np.arange(values.shape[1])
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        first, second = group(normalized, channels)
    moments = _in_units(first, second, exponent, int(broad.sum()))
    if not broad.any():
        return moments

    # A wide group can contain an address whose only observations are tiny.
    # Reduce scale bands directly, then merge their resolved addresses so
    # unrelated large contributions never choose that address's scale.
    included = channels[broad]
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


def mixer_moments(trace, fitting):
    """Group signed qD and q²|D| at the addressed entry of each unary LUT."""
    weights = np.asarray(fitting, dtype=np.float32)
    if weights.shape != trace.counts.shape:
        raise ValueError("Mixer wishes must match the frozen receiver trace.")

    def group(values, receivers):
        q = values[:, :, 0]
        d0, d1 = trace.d0[:, receivers], trace.d1[:, receivers]
        q2 = np.square(q)
        lattice = unary_address_reduce(trace.inputs, (q * d0, q * d1, q2 * np.abs(d0), q2 * np.abs(d1)))
        bits = np.stack((trace.u0[receivers], trace.u1[receivers]), axis=2)
        return np.where(bits, lattice[1], lattice[0]), np.where(bits, lattice[3], lattice[2])

    return _reduce_moments(weights[..., None], group)


def receiving_moments(trace, fitting, naddresses):
    """Group example moments at each receiver's frozen count address."""
    weights = np.asarray(fitting, dtype=np.float32)
    if weights.shape != trace.counts.shape:
        raise ValueError("Receiving wishes must match the frozen receiver trace.")

    def group(values, receivers):
        return activation_moments(trace.counts[:, receivers], values[:, :, 0], naddresses)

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


@dataclass(frozen=True)
class AdaptedEntries:
    bits: np.ndarray
    accepted: np.ndarray
    eligible: np.ndarray
    support: np.ndarray
    opposing: np.ndarray
    moments: ScaledMoments | None
    metrics: dict


class GlobalAdaptation:
    """One memory law and reproducible commitment stream for every LUT family."""

    def __init__(self, memory="statistical", threshold=4, eta=1 / 64, seed=42):
        self.threshold = np.float32(threshold)
        self.eta = float(eta)
        if (memory not in ("statistical", "ordinary") or not np.isfinite(self.threshold)
                or self.threshold <= 0 or not 0 <= self.eta <= 1):
            raise ValueError("Invalid global adaptation settings.")
        self.memory = memory
        self.states = {}
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def _propose(self, bits, batch, previous, probability):
        bits = np.asarray(bits)
        if (bits.shape != batch.signed.shape or bits.shape != batch.squared.shape
                or bits.shape != batch.exponent.shape or bits.dtype.kind not in "bui"
                or np.any((bits != 0) & (bits != 1))):
            raise ValueError("Evidence must describe the complete Boolean entry family.")
        if (not np.isfinite(batch.signed).all() or not np.isfinite(batch.squared).all()
                or np.any(batch.squared < 0)):
            raise ValueError("Evidence moments must be finite with nonnegative squares.")
        opposite = np.where(bits, -batch.signed, batch.signed)
        if self.memory == "statistical":
            observation = ScaledMoments(opposite, batch.squared, batch.exponent, batch.broad_groups)
            advanced = observation if previous is None else previous.merged(observation)
            support = advanced.support()
            historical_negative = np.count_nonzero(advanced.signed < 0)
        else:
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                opposite = np.ldexp(opposite, batch.exponent.astype(np.int32))
                support = np.maximum(np.float32(0), opposite if previous is None else previous + opposite)
            advanced = None
            historical_negative = 0
        eligible = (support >= self.threshold) & (opposite > 0)
        # The random stream depends on the full family shape, not on eligibility.
        if probability == 1:
            accepted = eligible
        else:
            accepted = eligible & (self._rng.random(bits.shape, dtype=np.float32) < probability)
        if advanced is None:
            # Holding a deferred entry at H avoids unbounded banked pressure.
            retained = np.where(accepted, np.float32(0), np.minimum(support, self.threshold))
            moments = None
        else:
            moments = retained = advanced.reset(accepted)
        observed = batch.squared > 0
        metrics = {
            "entries": bits.size,
            "nonzero_evidence": int(np.count_nonzero(observed)),
            "nonzero_opposing_sum": int(np.count_nonzero(opposite)),
            "positive_evidence": int(np.count_nonzero(opposite > 0)),
            "negative_evidence": int(np.count_nonzero(opposite < 0)),
            "historical_negative": int(historical_negative),
            "eligible": int(np.count_nonzero(eligible)),
            "committed": int(np.count_nonzero(accepted)),
            "deferred": int(np.count_nonzero(eligible & ~accepted)),
            "support_min": float(support.min(initial=0)),
            "support_max": float(support.max(initial=0)),
            "scale_min": int(np.min(batch.exponent, where=observed, initial=129)) if observed.any() else None,
            "scale_max": int(batch.exponent.max(initial=_ZERO)) if observed.any() else None,
            "broad_groups": batch.broad_groups,
        }
        return AdaptedEntries(bits ^ accepted, accepted, eligible, support, opposite, moments, metrics), retained

    def step(self, families, *, eta=None):
        """Process every supplied frozen family and publish all memory together."""
        probability = self.eta if eta is None else float(eta)
        if not 0 <= probability <= 1:
            raise ValueError("Commitment probability must lie in [0, 1].")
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
        return {"format": _FORMAT, "memory": self.memory, "threshold": float(self.threshold),
                "eta": self.eta, "rng": self._rng.bit_generator.state, "families": states}

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != _FORMAT:
            raise ValueError("Unsupported global adaptation state.")
        adapter = cls(payload["memory"], payload["threshold"], payload["eta"])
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
