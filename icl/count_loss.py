"""Count cross-entropy, exact classifier bit evidence, and evaluation metrics."""

import numpy as np

from .adaptation import ScaledMoments, reduce_moments


def _log_count_ratios(numerator, denominator):
    delta = numerator - denominator
    # Evaluate the larger-to-smaller ratio so log1p's argument stays away
    # from -1 and swapping executables negates the result exactly.
    return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(numerator, denominator))


def _soft_gains(before, after, labels):
    previous, revised = before + 1, after + 1
    numerator = previous.sum(axis=-1, keepdims=True) * revised
    denominator = revised.sum(axis=-1, keepdims=True) * previous
    return (_log_count_ratios(numerator, denominator) * labels[:, None, :]).sum(axis=-1)


def _selected_votes(words, hidden):
    return ((words.T[None, :, :] >> hidden[:, :, None]) & 1).astype(np.int8)


def _receiver_states(total, correct, features, total_change, words):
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


def _hard_head_moments(words, features, targets, total, correct):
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
                           for field in ("signed", "squared", "exponent")))


def _soft_head_moments(scores, votes, features, targets):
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


def _soft_feature_wish(scores, total, features, targets, change, shifts):
    a0 = scores[:, :, None] + 1 - features[:, None, :] * shifts
    t0 = (total - features * change)[:, None, :]
    ratios = np.divide(t0 * shifts - a0 * change, a0 * (t0 + change), dtype=np.float32)
    return (targets[:, :, None] * np.log1p(ratios)).sum(axis=1, dtype=np.float32)


# Bound the live example × slot × class context for soft targets.
_SOFT_TILE_SIZE = 2**17


def terminal_evidence(head, features, scores, targets):
    """Return backward wishes, exact receiver flip wishes, and unary bit evidence."""
    targets = np.asarray(targets)
    total = scores.sum(axis=1, dtype=np.int64)[:, None] + head.output_width
    change = head.vote_change
    if targets.ndim == 1:
        correct = scores[np.arange(len(scores)), targets, None] + 1
        t0, a0, dk, du = _receiver_states(total, correct, features, change, head.words[targets])
        # Preserve FP32 wishes for surrogate propagation and use the exact
        # count ratio for addressed receiver bit evidence.
        backward = np.log1p(np.divide(t0 * du - a0 * dk, a0 * (t0 + dk), dtype=np.float32))
        wish = _log_count_ratios(t0 * (a0 + du), (t0 + dk) * a0)
        moments = _hard_head_moments(head.words, features, targets, total, correct)
    else:
        backward = np.empty(features.shape, dtype=np.float32)
        wish = np.empty_like(backward)
        parts = [np.empty(head.bits.shape, dtype=dtype) for dtype in (np.float32, np.float32, np.int16)]
        tile = max(1, _SOFT_TILE_SIZE // max(1, scores.size))
        for start in range(0, head.input_width, tile):
            slots = slice(start, start + tile)
            h = features[:, slots]
            shifts = head.weights[:, slots].astype(np.int8)
            backward[:, slots] = _soft_feature_wish(scores, total, h, targets, change[slots], shifts[None])
            votes = _selected_votes(head.words[:, slots], h)
            context = np.broadcast_to(scores[:, None, :], votes.shape)
            off = context - h[:, :, None].astype(np.int8) * shifts.T
            wish[:, slots] = _soft_gains(off, off + shifts.T, targets)
            local = _soft_head_moments(context, votes, h, targets)
            for part, values in zip(parts, (local.signed, local.squared, local.exponent), strict=True):
                part[:, slots] = values.reshape(part[:, slots].shape)
        moments = ScaledMoments(*parts)
    return backward, wish, head.addressed_evidence(features, moments)
