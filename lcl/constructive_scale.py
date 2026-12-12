"""Batched hard-label credit and candidate development for shallow LCL."""

from collections import Counter
from decimal import Decimal, localcontext
from functools import partial
from time import process_time

import numpy as np

from .adaptation import _reduce_moments, complement_moments, linear_output_moments, mixer_moments, receiving_moments
from .constructive import CompiledBank, gain_decision, gain_rows as count_gain_rows
from .kernels import unary_address_reduce, unary_counts
from .stability import _count_ratios, _log_count_ratios
from .surrogate import adaptive_count_slopes, narrow_count_slopes
from .unary_count import UnaryCount


def from_scores(scores, labels):
    """Return the integer score gaps relative to the target class."""
    shape = (*scores.shape[:-1], 1)
    index = np.broadcast_to(labels.reshape((len(labels),) + (1,) * (scores.ndim - 1)), shape)
    return scores - np.take_along_axis(scores, index, axis=-1)


def _raw_terms(old, new, dtype):
    upper = np.maximum(old, new)
    peak = upper.max(axis=-1, keepdims=True)
    with np.errstate(under="ignore", divide="ignore", over="ignore"):
        scale = np.exp((upper - peak).astype(dtype))
        changes = np.sign(old - new) * scale * -np.expm1(-np.abs(old - new).astype(dtype))
        lower = np.where(changes.sum(axis=-1, keepdims=True) >= 0, new, old)
        denominator = np.exp((lower - peak).astype(dtype)).sum(axis=-1)
        difference = changes.sum(axis=-1)
        result = np.sign(difference) * np.log1p(np.abs(difference) / denominator)
    extreme = ~np.isfinite(result)
    if extreme.any():
        result[extreme] = np.logaddexp.reduce(old[extreme].astype(dtype), axis=-1) - np.logaddexp.reduce(
            new[extreme].astype(dtype), axis=-1)
    return result, (scale * (old != new)).sum(axis=-1)


def raw_gain_rows(before, after, labels):
    """Stable softmax CE reduction, retaining force effects far below one ulp."""
    old, new = from_scores(before, labels), from_scores(after, labels)
    gain, scale = _raw_terms(old, new, np.float64)
    uncertain = (np.abs(gain) <= 32 * np.finfo(float).eps * scale) & np.any(old != new, axis=-1)
    if not uncertain.any():
        return gain
    # Remove exactly cancelling powers of e, including symmetric permutations.
    a, b = old[uncertain], new[uncertain]
    same = np.all(np.sort(a, axis=-1) == np.sort(b, axis=-1), axis=-1)
    refined = np.zeros(len(a), dtype=np.longdouble)
    if (~same).any():
        a, b = a[~same], b[~same]
        # Evaluating the residual under a common scale before summing can lose
        # a surviving power far below a pair of cancelling large terms.
        residual = np.concatenate((a, b), axis=1)
        equal = residual[:, :, None] == residual[:, None, :]
        signs = np.repeat((1, -1), a.shape[-1])
        multiplicity = equal @ signs
        first = ~np.tril(equal, -1).any(axis=2)
        coefficients = multiplicity * first
        cutoff = np.max(np.where(coefficients != 0, residual, -1_000_000), axis=1)
        with np.errstate(under="ignore", over="ignore"):
            difference = (np.exp(np.where(coefficients, residual - cutoff[:, None], -1_000_000)
                                 .astype(np.longdouble)) * coefficients).sum(axis=1)
            peak = np.maximum(a, b).max(axis=1)
            lower = np.where(difference[:, None] >= 0, b, a)
            denominator = np.exp((lower - peak[:, None]).astype(np.longdouble)).sum(axis=1)
            refined[~same] = np.sign(difference) * np.log1p(
                np.abs(difference) * np.exp((cutoff - peak).astype(np.longdouble)) / denominator)
    wider = gain.astype(np.longdouble) if np.any((np.abs(refined) < np.finfo(float).tiny) & (refined != 0)) else gain
    wider[uncertain] = refined
    return wider


def objective_gains(before, after, labels, objective):
    if objective == "count":
        if before.ndim == 2:
            return count_gain_rows(before, after, labels)
        mass, updated = before + 1, after + 1
        numerator = mass.sum(axis=-1, keepdims=True) * updated
        denominator = updated.sum(axis=-1, keepdims=True) * mass
        if labels.ndim == 2:
            return (_log_count_ratios(numerator, denominator) * labels[:, None, :]).sum(axis=-1)
        rows = np.arange(len(labels))
        a, b = numerator[rows, :, labels], denominator[rows, :, labels]
        delta = a - b
        return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(a, b))
    return raw_gain_rows(before, after, labels)


def summarize_gain(rows):
    """Means and a cancellation scale for an example-major array."""
    return rows.mean(axis=0), np.abs(rows).mean(axis=0)


def decide(before, after, labels, objective, *, rows=None):
    """Strict selection using stable differences and a high-precision tie check."""
    if objective == "count":
        return gain_decision(before, after, labels)
    rows = raw_gain_rows(before, after, labels) if rows is None else rows
    value = rows.sum(dtype=np.longdouble)
    if abs(value) > 64 * np.finfo(float).eps * np.abs(rows).sum(dtype=np.longdouble):
        return value / len(labels), 1 if value > 0 else -1
    old, new = from_scores(before, labels), from_scores(after, labels)
    # Identical softmax partitions and reciprocal transitions cancel before
    # taking logs. This covers balanced batches and cycles algebraically.
    terms_by_state = Counter(map(tuple, np.sort(old, axis=1).tolist()))
    terms_by_state.subtract(map(tuple, np.sort(new, axis=1).tolist()))
    terms_by_state = {gaps: count for gaps, count in terms_by_state.items() if count}
    if not terms_by_state:
        return 0., 0
    # Refine the remaining log partitions, allowing for uncertainty from
    # normalizing each Decimal partition as well as summing the batch.
    span = max(row[-1] for row in terms_by_state) - min(row[0] for row in terms_by_state)
    for precision in (64, max(128, int(span * .44) + 48)):
        with localcontext() as ctx:
            ctx.prec = precision
            exps = {gap: Decimal(gap).exp() for gap in {gap for row in terms_by_state for gap in row}}
            terms = [count * sum(exps[gap] for gap in row).ln() for row, count in terms_by_state.items()]
            result = sum(terms)
            error = Decimal(10) ** (8 - precision) * (sum(map(abs, terms)) + sum(map(abs, terms_by_state.values())))
            if abs(result) > error:
                return np.longdouble(str(result / len(labels))), 1 if result > 0 else -1
    return 0., 0


def module_votes(bank, hidden):
    """Example × module × class contribution array."""
    return ((bank.head_matrix.T[None, :, :] >> hidden[:, :, None]) & 1).astype(np.int8)


def contributions(bank, x, independent, *, integer_only=False):
    trace = bank.trace_receivers(x, integer_only=integer_only)
    votes = module_votes(bank, trace.outputs)
    return votes if independent else votes.sum(axis=1, keepdims=True, dtype=np.int32)


def _head_wishes(scores, labels, objective):
    """Actual loss gains of adding and removing one vote in each class."""
    if objective == "count":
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
    true = np.arange(scores.shape[-1]) == labels[:, None, None]
    shifted = scores - scores.max(axis=-1, keepdims=True)
    # Preserve tiny true-class rival mass even when p_y rounds to one.
    dtype = np.longdouble if shifted.min() < -690 else np.float64
    with np.errstate(under="ignore"):
        exps = np.exp(shifted.astype(dtype))
        mass = exps.sum(axis=-1, keepdims=True)
        rival = np.where(true, 0., exps).sum(axis=-1, keepdims=True) / mass
        probability = exps / mass
        return tuple(np.where(true, -np.log1p(rival * np.expm1(-step)),
                              -np.log1p(probability * np.expm1(step))) for step in (1, -1))


def frozen_credit(bank, x, active, y, independent, objective, *, timing=None, reference_votes=None,
                  integer_only=False, prepared=None):
    """One frozen trace with isolated feature and output wishes for each module."""
    start = process_time()
    if prepared is None:
        trace = bank.trace_receivers(x, integer_only=integer_only)
        votes = module_votes(bank, trace.outputs)
    else:
        trace, votes = prepared
    contribution = votes if independent else votes.sum(axis=1, keepdims=True, dtype=np.int32)
    if timing is not None:
        timing["prospective_execution_cpu"] = process_time() - start
    scores = active[:, None, :] + contribution
    if reference_votes is not None:
        scores -= reference_votes
    words = bank.head_matrix.T
    coefficients = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
    off = scores - trace.outputs[:, :, None] * coefficients
    wish = objective_gains(off, off + coefficients, y, objective)
    plus, minus = _head_wishes(scores, y, objective)
    return trace, contribution, wish, plus, minus


def _address_sum(counts, wish, entries):
    width = counts.shape[1]
    addr = counts + entries * np.arange(width)
    if wish.dtype == np.float64:
        return np.bincount(addr.ravel(), weights=wish.ravel(), minlength=width * entries).reshape(width, entries)
    bank = np.zeros((width, entries), dtype=wish.dtype)
    np.add.at(bank.ravel(), addr.ravel(), wish.ravel())
    return bank


def grouped_evidence(bank, trace, wish, plus, minus):
    """Aggregate signed flip evidence and its absolute mass for every entry."""
    d0, d1 = trace.d0, trace.d1
    # Reduce the two visited input addresses directly. The downward case
    # already has the sign of the actual one-to-zero mixer bit flip.
    up, down = wish * d0, -wish * d1
    mix = unary_address_reduce(trace.inputs, (up, down, np.abs(up), np.abs(down)))
    mixer, mixer_mass = (np.where(bank.mixer, mix[i+1], mix[i]) for i in (0, 2))
    count = bank.receiving.shape[1]
    recv = _address_sum(trace.addresses, wish, count) * (1 - 2 * bank.receiving.astype(np.int8))
    recv_mass = _address_sum(trace.addresses, np.abs(wish), count)

    head_shape = (bank.program.classes, bank.program.width, 2)
    bits = bank.head.reshape(head_shape).transpose(1, 0, 2)
    head, head_mass = np.empty(bits.shape, dtype=plus.dtype), np.empty(bits.shape, dtype=plus.dtype)
    for address in (0, 1):
        visits = trace.outputs == address
        zero, one = (np.einsum("bkc,bk->kc", values, visits, optimize=False) for values in (plus, minus))
        head[:, :, address] = np.where(bits[:, :, address], one, zero)
        mass_zero, mass_one = (np.einsum("bkc,bk->kc", np.abs(values), visits, optimize=False)
                               for values in (plus, minus))
        head_mass[:, :, address] = np.where(bits[:, :, address], mass_one, mass_zero)
    return {"mixer": (mixer, mixer_mass), "receiving": (recv, recv_mass),
            "head": tuple(a.transpose(1, 0, 2).reshape(-1, 2) for a in (head, head_mass))}


def _count_hidden_rechecks(name, bank, trace, active, labels, votes, close, positive):
    """Compare exact odds products for all uncertain hidden edits of a module."""
    for i in np.flatnonzero(close.reshape(bank.program.width, -1).any(axis=1)):
        h = trace.outputs[:, i]
        words = bank.head_matrix[:, i]
        d = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
        scores = active + votes[:, i]
        changed = scores + (1 - 2*h)[:, None] * d
        numerator, denominator = _count_ratios(scores, changed, labels)
        nontrivial = numerator != denominator
        if name == "mixer":
            j, address = np.nonzero(close[i])
            flips = (trace.inputs[:, j] == address) & np.where(
                bank.mixer[i, j, address], trace.d1[:, i, None] != 0, trace.d0[:, i, None] != 0)
        else:
            address, = np.nonzero(close[i])
            flips = trace.addresses[:, i, None] == address

        flips = flips[nontrivial].T
        a, b = numerator[nontrivial], denominator[nontrivial]
        direction = np.where(a > b, 1, -1)
        divisor = np.gcd(a, b)
        pair = np.column_stack((np.maximum(a, b)//divisor, np.minimum(a, b)//divisor))
        # Use one integer key when all reduced ratios fit. Cancel reciprocal
        # factors before comparing the remaining products as exact integers.
        base = int(pair.max(initial=0)) + 1
        if base <= 2**31:
            keys, group = np.unique(pair[:, 0] * base + pair[:, 1], return_inverse=True)
            odds = list(zip(map(int, keys // base), map(int, keys % base)))
        else:
            values, group = np.unique(pair, axis=0, return_inverse=True)
            odds = [tuple(map(int, value)) for value in values]
        selected, row = np.nonzero(flips)
        counts = np.bincount(selected * len(odds) + group[row], weights=direction[row],
                             minlength=len(flips) * len(odds)).reshape(len(flips), len(odds))
        outcomes = np.zeros(len(flips), dtype=bool)
        for index in np.flatnonzero(counts.any(axis=1)):
            top, bottom = 1, 1
            for (u, v), exponent in zip(odds, map(int, counts[index]), strict=True):
                if exponent < 0:
                    u, v, exponent = v, u, -exponent
                if exponent:
                    top *= pow(u, exponent)
                    bottom *= pow(v, exponent)
            outcomes[index] = top > bottom
        if name == "mixer":
            positive[i, j, address] = outcomes
        else:
            positive[i, address] = outcomes


def _mask(name, bank, trace, totals, active, y, independent, objective, votes):
    signed, magnitude = totals
    positive = signed > 0
    # Null interventions have zero absolute mass. Retry only genuine numerical
    # cancellations, with complete exact score changes in that module context.
    close = (magnitude > 0) & (np.abs(signed) <= 32 * np.finfo(float).eps * len(y) * magnitude)
    if not close.any():
        return positive, 0
    if independent and objective == "count" and name != "head":
        _count_hidden_rechecks(name, bank, trace, active, y, votes, close, positive)
        return positive, int(close.sum())
    features = trace.outputs
    scores = active + votes.sum(axis=1, dtype=np.int32) if not independent else None
    for key in zip(*np.nonzero(close), strict=True):
        if name == "head":
            c, i = divmod(key[0], bank.program.width)
            delta = np.zeros_like(active)
            delta[:, c] = (features[:, i] == key[1]) * (1 - 2 * int(bank.head[key]))
        else:
            i = key[0]
            if name == "mixer":
                j, address = key[1:]
                count = trace.counts[:, i] + (trace.inputs[:, j] == address) * (1 - 2 * int(bank.mixer[key]))
                changed = bank.receiving[i, bank.receiving_addresses(count)].astype(np.int8)
                shift = changed - features[:, i]
            else:
                shift = (trace.addresses[:, i] == key[1]) * (1 - 2 * int(bank.receiving[key]))
            words = bank.head_matrix[:, i]
            delta = shift[:, None] * ((words >> 1).astype(np.int8) - (words & 1).astype(np.int8))
        working = active + votes[:, i] if independent else scores
        positive[key] = decide(working, working + delta, y, objective)[1] > 0
    return positive, int(close.sum())


def develop(bank, x, active, y, *, independent, objective):
    """Vectorize either shared-context or candidate-specific synchronous updates."""
    started = process_time()
    timing = {}
    trace, before, wish, plus, minus = frozen_credit(bank, x, active, y, independent, objective, timing=timing)
    before_grouping = process_time()
    evidence = grouped_evidence(bank, trace, wish, plus, minus)
    grouped = process_time()
    has_close = any(np.any((abs(s) <= 32 * np.finfo(float).eps * len(y) * m) & (m > 0))
                    for s, m in evidence.values())
    votes = module_votes(bank, trace.outputs) if has_close else None
    edits, retries = {}, 0
    for name, totals in evidence.items():
        edits[name], attempted = _mask(name, bank, trace, totals, active, y, independent, objective, votes)
        retries += attempted
    train_activation = np.asarray([m.receiver.train_activation for m in bank.program.modules])
    edits["receiving"] &= train_activation[:, None]
    if any(mask.any() for mask in edits.values()):
        changed = CompiledBank(bank.revised(**{name: getattr(bank, name) ^ mask for name, mask in edits.items()}))
    else:
        changed = bank
    return changed, before, {
        "changed_entries": [int(edits[name].sum()) for name in ("mixer", "receiving", "head")],
        "nonzero_hiddens": int(np.count_nonzero(wish)), "numeric_rechecks": retries,
        **timing, "prospective_evidence_cpu": before_grouping - started - timing["prospective_execution_cpu"],
        "prospective_reduce_cpu": grouped - before_grouping,
        "adaptation_cpu": process_time() - grouped,
    }


def accumulate_evidence(readiness, evidence, decay_factor, *, tanh_scale=None):
    """Update additive readiness or native tanh readiness."""
    if tanh_scale is None:
        return decay_factor * readiness + evidence
    return np.tanh(readiness + tanh_scale * evidence)


def receiver_slopes(bank, counts, *, mode, radius):
    """Gather one raw-count surrogate slope per receiver and example."""
    program = bank.program
    slope_table = (partial(narrow_count_slopes, radius=radius) if mode == "narrow" else adaptive_count_slopes)
    return np.column_stack([
        slope_table(module.receiver.activation, program.n_inputs, program.activation_bits)[counts[:, slot]]
        for slot, module in enumerate(program.modules)
    ])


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


def develop_with_inertia(bank, x, active, y, survivors, bit_readiness, *, decay_factor, threshold,
                         fixed_threshold=False, tanh_scale=None, reference_votes=None, surrogate_mixer_credit=None,
                         surrogate_radius=2, linear_credit=None, integer_only=False, objective="count",
                         cq_bins=False, prepared=None):
    """Develop independent prospective bits using visit-normalized flip evidence."""
    train_activation = np.asarray([m.receiver.train_activation for m in bank.program.modules])
    fixed_threshold = fixed_threshold or not train_activation.any()
    if linear_credit is None:
        trace, votes, wish, plus, minus = frozen_credit(
            bank, x, active, y, True, objective, reference_votes=reference_votes, integer_only=integer_only, prepared=prepared)
        head_moments = _head_moments(bank, trace, votes, plus, minus)
    else:
        trace, wish, utility = linear_credit
        head_moments = (complement_moments if cq_bins else linear_output_moments)(trace.outputs, utility)
    slope = (receiver_slopes(bank, trace.counts, mode=surrogate_mixer_credit, radius=surrogate_radius)
             if surrogate_mixer_credit else None)

    mixing = (complement_moments(trace.inputs, (wish * bank.cq_slopes(trace)).astype(np.float32))
              if cq_bins else mixer_moments(trace, wish, slope=slope))
    if cq_bins:
        mixing = type(mixing)(*(part.reshape(bank.mixer.shape) for part in
                               (mixing.signed, mixing.squared, mixing.exponent)), mixing.broad_groups)
    families = {
        "mixer": (bank.mixer, mixing),
        "head": (bank.head, head_moments),
    }
    if not fixed_threshold:
        families["receiving"] = (bank.receiving, receiving_moments(trace, wish, bank.receiving.shape[1]))
    # Count frozen addresses even when their objective credit is zero.
    mixer_ones = np.count_nonzero(trace.inputs, axis=0)
    head_ones = np.tile(np.count_nonzero(trace.outputs, axis=0), bank.program.classes)
    visits = {
        "mixer": np.stack((len(x) - mixer_ones, mixer_ones), axis=-1),
        "head": np.stack((len(x) - head_ones, head_ones), axis=-1),
    }
    if not fixed_threshold:
        visits["receiving"] = _address_sum(trace.addresses, np.ones_like(trace.addresses, dtype=np.int32),
                                          bank.receiving.shape[1])
    bits, edits = {}, {}
    for name, (current, moments) in families.items():
        slots = np.tile(survivors, bank.program.classes) if name == "head" else survivors
        if name == "receiving":
            slots = slots & train_activation
        signed = (1 - 2 * current.astype(np.int8)) * moments.signed
        scale = np.sqrt(np.multiply(moments.squared, visits[name], dtype=moments.squared.dtype))
        evidence = np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)
        previous = bit_readiness.get(name, np.float32(0.))
        updated = accumulate_evidence(previous, evidence, decay_factor, tanh_scale=tanh_scale)
        mask = slots.reshape((-1,) + (1,) * (current.ndim - 1))
        accepted = (updated >= threshold) & mask
        history = np.where(accepted, 0., updated)
        if reference_votes is not None or linear_credit is not None:
            # A live slot can skip development on commitment or detachment.
            history = np.where(mask, history, previous)
        bit_readiness[name] = history
        bits[name] = current ^ accepted
        edits[name] = int(np.count_nonzero(accepted))
    if fixed_threshold:
        bits["receiving"] = bank.receiving
        edits["receiving"] = 0
    return CompiledBank(bank.revised(**bits)), tuple(edits[name] for name in ("mixer", "receiving", "head"))


def packed_cache_scores(bank, binary_float):
    """Exact small-coefficient contraction on a prevalidated FP32 Boolean matrix."""
    if not bank.program.width:
        return np.zeros((len(binary_float), bank.program.classes), dtype=np.int32)
    zero, one = bank.mixer[:, :, 0], bank.mixer[:, :, 1]
    # Each term is -1, 0, or 1 and every partial sum fits exactly in FP32.
    if zero.shape[1] > 2**24:
        raise ValueError("cache projection exceeds the exact binary32 accumulator")
    coef = one.astype(np.float32) - zero
    counts = (binary_float @ coef.T).astype(np.int32) + zero.sum(axis=1, dtype=np.int32)
    hidden = bank.receiving[np.arange(bank.program.width), bank.receiving_addresses(counts)]
    return unary_counts(hidden, bank.head_matrix & 1, bank.head_matrix >> 1).astype(np.int32, copy=False)


def probability(scores, objective):
    if objective == "count":
        masses = scores.astype(float) + 1
    else:
        with np.errstate(under="ignore"):
            masses = np.exp((scores - scores.max(axis=-1, keepdims=True)).astype(float))
    return masses / masses.sum(axis=-1, keepdims=True)


def metrics(scores, targets, objective):
    differences = from_scores(scores, targets)
    true = scores[np.arange(len(targets)), targets]
    differences[np.arange(len(targets)), targets] = np.iinfo(differences.dtype).min
    margin = -differences.max(axis=1)
    if objective == "count":
        ce = np.log1p((scores.sum(axis=1) + scores.shape[1] - (true + 1)) / (true + 1))
    else:
        ce = np.logaddexp.reduce(np.column_stack((differences.astype(float), np.zeros(len(scores)))), axis=1)
    predicted = scores.argmax(axis=1)
    return {"accuracy": float(np.mean(predicted == targets)), "ce": float(np.mean(ce)),
            "margin": float(np.mean(margin)), "mean_score_mass": float(np.mean(scores.sum(axis=1))) if objective == "count" else None,
            "ties": int((margin == 0).sum()), "max_logit_span": int(np.ptp(scores, axis=1).max(initial=0)),
            "p_true_at_least_0999": float(np.mean(ce <= -np.log(.999)))}
