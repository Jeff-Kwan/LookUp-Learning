"""Addressed evidence, scaled moment reductions, and additive bit updates."""

from dataclasses import dataclass

import numpy as np

from .kernels import address_indices, group_addresses, unary_address_reduce


_ZERO = -512
_MAX_BANK_SPREAD = np.float32(2.0**-48)
_BAND = 32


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
    np.abs(normalized, out=magnitude)
    broad = np.any((values != 0) & (magnitude < _MAX_BANK_SPREAD), axis=(0, 2))
    return normalized, exponent, broad


def _in_units(first, second, exponent, broad_groups=0):
    shape = (len(exponent), *(1,) * (first.ndim - 1))
    powers = np.where(second > 0, exponent.reshape(shape), np.int16(_ZERO))
    return ScaledMoments(first, second, powers, broad_groups)


def reduce_moments(values, group):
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


def _zero_moments(shape):
    return ScaledMoments(np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32),
                         np.full(shape, _ZERO, dtype=np.int16))


def receiving_statistics(addresses, fitting, entries):
    """Group frozen LUT evidence and visits using the same flat address indices."""
    weights = np.asarray(fitting, dtype=np.float32)
    if weights.shape != addresses.shape:
        raise ValueError("Receiving wishes must match the frozen receiver trace.")
    indices = address_indices(addresses, entries)

    def group(values, receivers):
        # Wide-range rows are reduced separately in a compact address space.
        selected = indices if isinstance(receivers, slice) else address_indices(addresses[:, receivers], entries)
        values = values[:, :, 0]
        return (group_addresses(selected, values, entries),
                group_addresses(selected, np.square(values), entries))

    width = addresses.shape[1]
    moments = (reduce_moments(weights[..., None], group) if weights.any() else
               _zero_moments((width, entries)))
    visits = np.bincount(indices.ravel(), minlength=width * entries).reshape(width, entries)
    return moments, visits


def complement_moments(features, utility, minus=None, *, bits=None):
    """Visited moments using two contractions and row-total complements."""
    if minus is None and not utility.any():
        return _zero_moments((utility.shape[1] * features.shape[1], 2))
    x = features.astype(np.float32, copy=False)

    def group(values, columns):
        batch, outputs, directions = values.shape
        g = values.reshape(batch, -1)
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
        first, second = (np.stack((a, b), axis=-1).reshape(outputs, directions, *x.shape[1:], 2)
                         for a, b in ((p0, p1), (q0, q1)))
        if directions == 1:
            return first[:, 0], second[:, 0]
        addresses = bits[columns, None, :, :]
        return tuple(np.take_along_axis(a, addresses, axis=1)[:, 0] for a in (first, second))

    gains = utility[..., None] if minus is None else np.stack((utility, minus), axis=-1)
    result = reduce_moments(gains, group)
    return ScaledMoments(*(part.reshape(-1, 2) for part in (result.signed, result.squared, result.exponent)),
                         result.broad_groups)


def linear_output_moments(features, utility):
    """Group vote-count utility by output channel and visited feature bit."""
    def group(values, _populations):
        q = values[:, :, 0]
        return unary_address_reduce(features, (q, np.square(q)))

    batch = reduce_moments(utility[..., None], group)
    parts = (batch.signed, batch.squared, batch.exponent)
    return ScaledMoments(*(part.reshape(-1, 2) for part in parts), batch.broad_groups)


def addressed_evidence(bits, moments, visits):
    first = moments.signed.reshape(bits.shape)
    second = moments.squared.reshape(bits.shape)
    signed = (1 - 2 * bits.astype(np.int8)) * first
    scale = np.multiply(second, visits, dtype=second.dtype)
    np.sqrt(scale, out=scale)
    return np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)


def accumulate_evidence(readiness, evidence, decay_factor):
    """Retain a fraction of the previous readiness and add new evidence."""
    return decay_factor * readiness + evidence


def observe_module_readiness(previous, gains, decay_factor):
    """Accumulate the ratio of the batch mean gain to its RMS."""
    rms = np.sqrt(np.square(gains).mean(axis=0))
    evidence = np.divide(gains.mean(axis=0), rms, out=np.zeros_like(rms), where=rms > 0)
    return accumulate_evidence(previous, evidence, decay_factor)


def reflected_probability(readiness):
    """Probability of renewing a prospect with sustained negative readiness."""
    start, full = .5, 10.
    return np.clip((-readiness - start) / (full - start), 0., 1.)


def unary_visits(features):
    ones = np.count_nonzero(features, axis=0)
    return np.stack((len(features) - ones, ones), axis=-1)


def step_bit_readiness(readiness, evidence, *, threshold, decay_factor, eligible=None):
    """Advance eligible accumulators and reset those that trigger a flip."""
    updated = accumulate_evidence(readiness, evidence, decay_factor)
    flips = updated >= threshold
    if eligible is not None:
        flips &= eligible
        updated = np.where(eligible, updated, readiness)
    np.copyto(updated, 0., where=flips)
    return updated, flips
