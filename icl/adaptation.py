"""Shared power-of-two moment scaling and visit-normalized bit evidence."""

from dataclasses import dataclass

import numpy as np

_ZERO = -512
_MAX_BANK_SPREAD = np.float32(2.0**-48)
_BAND = 32


@dataclass(frozen=True)
class ScaledMoments:
    """FP32 sums in units of a per-entry power of two and its square."""

    signed: np.ndarray
    squared: np.ndarray
    exponent: np.ndarray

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
        return ScaledMoments(signed, squared, target)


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


def _in_units(first, second, exponent):
    shape = (len(exponent), *(1,) * (first.ndim - 1))
    powers = np.where(second > 0, exponent.reshape(shape), np.int16(_ZERO))
    return ScaledMoments(first, second, powers)


def reduce_moments(values, group):
    """Fast row scales, with address-specific power-of-two bands in broad rows."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Example evidence must be finite.")
    normalized, exponent, broad = _shared_scale(values)
    with np.errstate(under="ignore", over="raise", invalid="raise"):
        first, second = group(normalized, slice(None))
    moments = _in_units(first, second, exponent)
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


def zero_moments(shape):
    return ScaledMoments(np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32),
                         np.full(shape, _ZERO, dtype=np.int16))


def addressed_evidence(bits, moments, visits):
    first = moments.signed.reshape(bits.shape)
    second = moments.squared.reshape(bits.shape)
    signed = (1 - 2 * bits.astype(np.int8)) * first
    scale = np.multiply(second, visits, dtype=second.dtype)
    np.sqrt(scale, out=scale)
    return np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)
