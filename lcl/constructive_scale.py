"""Count cross-entropy and batched evidence for constructive banks."""

import numpy as np

from .adaptation import _reduce_moments, complement_moments, receiving_moments
from .constructive import CompiledBank, gain_rows, log_count_ratios
from .kernels import unary_counts
from .unary_count import UnaryCount


def from_scores(scores, labels):
    """Return the integer score gaps relative to the target class."""
    shape = (*scores.shape[:-1], 1)
    index = np.broadcast_to(labels.reshape((len(labels),) + (1,) * (scores.ndim - 1)), shape)
    return scores - np.take_along_axis(scores, index, axis=-1)


def objective_gains(before, after, labels):
    if before.ndim == 2:
        return gain_rows(before, after, labels)
    mass, updated = before + 1, after + 1
    numerator = mass.sum(axis=-1, keepdims=True) * updated
    denominator = updated.sum(axis=-1, keepdims=True) * mass
    if labels.ndim == 2:
        return (log_count_ratios(numerator, denominator) * labels[:, None, :]).sum(axis=-1)
    rows = np.arange(len(labels))
    a, b = numerator[rows, :, labels], denominator[rows, :, labels]
    delta = a - b
    return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(a, b))



def module_votes(bank, hidden):
    """Example × module × class contribution array."""
    return ((bank.head_matrix.T[None, :, :] >> hidden[:, :, None]) & 1).astype(np.int8)


def _head_wishes(scores, labels):
    """Actual loss gains of adding and removing one vote in each class."""
    if labels.ndim == 2:
        a = scores + 1
        n = a.sum(axis=-1, keepdims=True)
        target = labels[:, None, :]
        rivals = n - a
        return (target * np.log1p(rivals / (a * (n + 1))) - (1 - target) * np.log1p(1 / n),
                -target * np.log1p(rivals / (np.maximum(a - 1, 1) * n))
                - (1 - target) * np.log1p(-1 / n))
    rows = np.arange(len(scores))
    a = scores[rows, :, labels] + 1
    n = scores.sum(axis=-1) + scores.shape[-1]
    rivals = n - a
    plus = np.broadcast_to(-np.log1p(1 / n)[:, :, None], scores.shape).copy()
    minus = np.broadcast_to(-np.log1p(-1 / n)[:, :, None], scores.shape).copy()
    plus[rows, :, labels] = np.log1p(rivals / (a * (n + 1)))
    minus[rows, :, labels] = -np.log1p(rivals / (np.maximum(a - 1, 1) * n))
    return plus, minus


def frozen_credit(bank, active, labels, reference_votes, prepared):
    """Isolated count-loss wishes for a candidate relative to its reference."""
    trace, votes = prepared
    scores = active[:, None, :] + votes - reference_votes
    words = bank.head_matrix.T
    coefficients = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
    off = scores - trace.outputs[:, :, None] * coefficients
    wish = objective_gains(off, off + coefficients, labels)
    plus, minus = _head_wishes(scores, labels)
    return trace, votes, wish, plus, minus


def _address_sum(counts, wish, entries):
    width = counts.shape[1]
    addr = counts + entries * np.arange(width)
    if wish.dtype == np.float64:
        return np.bincount(addr.ravel(), weights=wish.ravel(), minlength=width * entries).reshape(width, entries)
    bank = np.zeros((width, entries), dtype=wish.dtype)
    np.add.at(bank.ravel(), addr.ravel(), wish.ravel())
    return bank


def accumulate_evidence(readiness, evidence, decay_factor):
    """Retain a fraction of the previous readiness and add new evidence."""
    return decay_factor * readiness + evidence


def linear_module_credit(bank, features, utility):
    """Return each module's linear vote utility and receiver wish."""
    zero = (bank.head_matrix & 1).astype(np.float32)
    bits = np.stack((bank.head_matrix & 1, bank.head_matrix >> 1), axis=-1)
    wish = UnaryCount(bits).backward(utility)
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

    return _reduce_moments(head[..., None], group)


def develop_with_inertia(bank, active, labels, survivors, bit_readiness, *, decay_factor, threshold,
                         reference_votes, linear_credit, prepared):
    """Develop prospective bits using visit-normalized flip evidence."""
    if linear_credit is None:
        trace, votes, wish, plus, minus = frozen_credit(bank, active, labels, reference_votes, prepared)
        head_moments = _head_moments(bank, trace, votes, plus, minus)
    else:
        trace, wish, utility = linear_credit
        head_moments = complement_moments(trace.outputs, utility)
    mixing = complement_moments(trace.inputs, (wish * bank.cq_slopes(trace)).astype(np.float32))
    mixing = type(mixing)(*(part.reshape(bank.mixer.shape) for part in
                           (mixing.signed, mixing.squared, mixing.exponent)), mixing.broad_groups)
    families = {
        "mixer": (bank.mixer, mixing),
        "head": (bank.head, head_moments),
        "receiving": (bank.receiving, receiving_moments(trace, wish, bank.receiving.shape[1])),
    }
    # Count frozen addresses even when their objective credit is zero.
    mixer_ones = np.count_nonzero(trace.inputs, axis=0)
    head_ones = np.tile(np.count_nonzero(trace.outputs, axis=0), bank.program.classes)
    visits = {
        "mixer": np.stack((len(trace.inputs) - mixer_ones, mixer_ones), axis=-1),
        "head": np.stack((len(trace.inputs) - head_ones, head_ones), axis=-1),
    }
    visits["receiving"] = _address_sum(trace.addresses, np.ones_like(trace.addresses, dtype=np.int32),
                                      bank.receiving.shape[1])
    bits, edits = {}, {}
    for name, (current, moments) in families.items():
        slots = np.tile(survivors, bank.program.classes) if name == "head" else survivors
        signed = (1 - 2 * current.astype(np.int8)) * moments.signed
        scale = np.sqrt(np.multiply(moments.squared, visits[name], dtype=moments.squared.dtype))
        evidence = np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)
        previous = bit_readiness.get(name, np.float32(0.))
        updated = accumulate_evidence(previous, evidence, decay_factor)
        mask = slots.reshape((-1,) + (1,) * (current.ndim - 1))
        accepted = (updated >= threshold) & mask
        history = np.where(accepted, 0., updated)
        history = np.where(mask, history, previous)
        bit_readiness[name] = history
        bits[name] = current ^ accepted
        edits[name] = int(np.count_nonzero(accepted))
    return CompiledBank(bank.revised(**bits)), tuple(edits[name] for name in ("mixer", "receiving", "head"))


def metrics(scores, targets):
    differences = from_scores(scores, targets)
    true = scores[np.arange(len(targets)), targets]
    differences[np.arange(len(targets)), targets] = np.iinfo(differences.dtype).min
    margin = -differences.max(axis=1)
    ce = np.log1p((scores.sum(axis=1) + scores.shape[1] - (true + 1)) / (true + 1))
    predicted = scores.argmax(axis=1)
    return {"accuracy": float(np.mean(predicted == targets)), "ce": float(np.mean(ce)),
            "margin": float(np.mean(margin)), "mean_score_mass": float(np.mean(scores.sum(axis=1))),
            "ties": int((margin == 0).sum()), "max_logit_span": int(np.ptp(scores, axis=1).max(initial=0)),
            "p_true_at_least_0999": float(np.mean(ce <= -np.log(.999)))}
