"""CountQuant Boolean LUTs, surrogate backward credit, and addressed bit evidence."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import numpy as np


from .adaptation import addressed_evidence, reduce_moments, zero_moments
from .kernels import address_indices, group_addresses


ENTRIES = 16
SURROGATE_RADIUS = 1 / 64


def cq_indices(counts, mass, entries):
    """Return the unclipped address, including the exact upper endpoint."""
    batched = isinstance(mass, np.ndarray)
    if (np.any(mass < 1) if batched else mass < 1) or entries < 1:
        raise ValueError("CQLUT requires positive mass and resolution")
    limit = np.iinfo(np.int64).max
    largest = int(mass.max(initial=0)) if batched else mass
    wide = counts.astype(np.int64 if largest * entries <= limit else object, copy=False)
    if batched:
        mass = mass[..., None].astype(wide.dtype, copy=False)
    return ((wide * entries) // mass).astype(np.intp, copy=False)


@dataclass(frozen=True)
class CQLUTTrace:
    counts: np.ndarray
    mass: int | np.ndarray
    addresses: np.ndarray
    outputs: np.ndarray


def forward(tables, counts, mass):
    entries = tables.shape[1]
    if isinstance(mass, np.ndarray):
        indices = cq_indices(counts, mass, entries)
    elif not mass:
        indices = np.zeros(counts.shape, dtype=np.intp)
    elif _can_lookup(counts, mass):
        indices = _count_addresses(mass, entries)[0][counts]
    else:
        indices = cq_indices(counts, mass, entries)
    addresses = np.minimum(indices, entries - 1)
    return CQLUTTrace(counts, mass, addresses, tables[np.arange(len(tables)), addresses])


@lru_cache(maxsize=32)
def _radius_fraction(radius):
    return Fraction(str(radius)).as_integer_ratio()


def _surrogate_addresses(counts, mass, entries, radius):
    numerator, denominator = _radius_fraction(radius)
    limit = np.iinfo(np.int64).max
    largest = int(mass.max(initial=0)) if isinstance(mass, np.ndarray) else mass
    scaled = counts.astype(np.int64 if (numerator + denominator) * largest * entries <= limit else object,
                           copy=False) * denominator
    if isinstance(mass, np.ndarray):
        mass = mass[..., None].astype(scaled.dtype, copy=False)
    offset = numerator * mass
    mass_scaled = denominator * mass

    def address(shifted):
        # Keep fractional counts through quantization, clipping to the endpoint bins.
        return np.clip(shifted * entries // mass_scaled, 0, entries - 1).astype(np.intp, copy=False)

    return address(scaled + offset), address(scaled - offset)


def _can_lookup(counts, mass):
    return (0 < mass <= 8192 and counts.dtype.kind in "iu"
            and (not counts.size or (counts.min() >= 0 and counts.max() <= mass)))


@lru_cache(maxsize=32)
def _count_addresses(mass, entries, radius=SURROGATE_RADIUS):
    # Addresses depend on mass and resolution. Trainable table bits stay live.
    counts = np.arange(mass + 1, dtype=np.int64)
    # One flat index identifies the pair of probe addresses.
    positive, negative = _surrogate_addresses(counts, mass, entries, radius)
    result = cq_indices(counts, mass, entries), positive * entries + negative
    for addresses in result:
        addresses.setflags(write=False)
    return result


def cq_surrogate(tables, counts, mass, radius=SURROGATE_RADIUS):
    """Central difference with radius expressed as a fraction of attainable mass."""
    entries = tables.shape[1]
    rows = np.arange(tables.shape[0])
    if not isinstance(mass, np.ndarray) and 0 < entries <= ENTRIES and _can_lookup(counts, mass):
        _, pairs = _count_addresses(mass, entries, radius)
        differences = tables[:, :, None].astype(np.int8) - tables[:, None, :]
        difference = differences.reshape(len(tables), entries * entries)[rows, pairs[counts]]
    else:
        upper, lower = _surrogate_addresses(counts, mass, entries, radius)
        difference = tables[rows, upper].astype(np.int8) - tables[rows, lower]
    inverse_span = .5 / radius
    scale = ((np.float32(inverse_span) / mass.astype(np.float32))[..., None]
             if isinstance(mass, np.ndarray) else np.float32(inverse_span / mass))
    return difference * scale, difference


def midpoint(width):
    return np.tile(np.arange(ENTRIES) >= ENTRIES // 2, (width, 1)).astype(np.uint8)


def backward(tables, trace, wish):
    slope, difference = cq_surrogate(tables, trace.counts, trace.mass)
    utility = wish * slope
    if not isinstance(trace.mass, np.ndarray):
        return utility, None, difference
    weighted_counts = np.einsum("bi,bi->b", utility, trace.counts, dtype=np.float32, casting="unsafe")
    return utility, -weighted_counts / np.float32(trace.mass), difference


def _receiving_statistics(addresses, fitting, entries):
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
               zero_moments((width, entries)))
    visits = np.bincount(indices.ravel(), minlength=width * entries).reshape(width, entries)
    return moments, visits


def evidence(tables, trace, wish):
    moments, visits = _receiving_statistics(trace.addresses, wish, tables.shape[1])
    return addressed_evidence(tables, moments, visits)
