"""Ternary integer residual execution and constructive learning."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constructive_scale import accumulate_evidence
from .kernels import exact_matmul


def bipolar(values):
    return np.where(values > 0, np.int8(1), np.int8(-1))


def activation_backward(values, utility):
    return utility / np.square(1 + np.abs(values.astype(np.float32)))


def l1_norm(values, cap):
    """Round to nearest, with exact halves away from zero."""
    width = values.shape[1]
    limit = int(cap) * width
    peak = max(abs(int(values.min(initial=0))), abs(int(values.max(initial=0))))
    maxint = np.iinfo(np.int64).max
    if peak * width <= limit:
        return values.copy()
    arithmetic = np.int64 if max(peak * width, peak * limit, limit) <= maxint else object
    wide = values.astype(arithmetic, copy=False)
    magnitude = np.abs(wide)
    mass = magnitude.sum(axis=1)
    capped = mass > limit
    result = values.copy()
    if capped.any():
        total = mass[capped, None]
        numerator = magnitude[capped] * limit
        quotient, remainder = numerator // total, numerator % total
        rounded = quotient + (remainder >= total - remainder)
        result[capped] = np.where(wide[capped] < 0, -rounded, rounded)
    return result


def l1_backward(values, utility, cap):
    """Backpropagate through rational scaling, ignoring integer rounding."""
    values = values.astype(np.float64)
    mass = np.abs(values).sum(axis=1)
    limit = cap * values.shape[1]
    capped = mass > limit
    result = utility.astype(np.float32, copy=True)
    if capped.any():
        selected = values[capped]
        total = mass[capped, None]
        g = utility[capped]
        result[capped] = (limit / total) * (g - np.sign(selected) * ((selected * g).sum(axis=1, keepdims=True) / total))
    return result


def affine(inputs, weights, bias):
    return exact_matmul(inputs, weights.T).astype(np.int64) + bias


def _popcount(words):
    return np.bitwise_count(words) if hasattr(np, 'bitwise_count') else _BYTE_COUNTS[words]


_BYTE_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def pack_inputs(inputs):
    return np.packbits(inputs > 0, axis=1, bitorder='little')


class PackedAffine:
    """Activity/sign masks with cached active counts for Boolean dot products."""

    def __init__(self, weights, bias):
        self.bias = bias.copy()
        self.replace_rows(slice(None), weights)

    def replace_rows(self, rows, weights):
        activity = np.packbits(weights != 0, axis=1, bitorder='little')
        sign = pack_inputs(weights)
        counts = _popcount(activity).sum(axis=1, dtype=np.int64)
        if not hasattr(self, 'activity'):
            self.activity, self.sign, self.active_count = activity, sign, counts
        else:
            self.activity[rows] = activity
            self.sign[rows] = sign
            self.active_count[rows] = counts

    def __call__(self, packed):
        result = np.empty((len(packed), len(self.bias)), dtype=np.int64)
        for start in range(0, len(self.bias), 32):
            rows = slice(start, start + 32)
            mismatch = (packed[:, None, :] ^ self.sign[None, rows, :]) & self.activity[None, rows, :]
            result[:, rows] = self.active_count[rows] - 2 * _popcount(mismatch).sum(axis=-1, dtype=np.int64)
        return result + self.bias


def softmax_credit(logits, targets):
    """Stable per-example CE and its negative logit derivative for labels or distributions."""
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    total = exponent.sum(axis=1, keepdims=True)
    utility = -exponent / total
    if targets.ndim == 1:
        index = np.arange(len(targets)), targets
        utility[index] += 1
        correct = shifted[index]
    else:
        utility += targets
        correct = (targets * shifted).sum(axis=1)
    return np.log(total[:, 0]) - correct, utility.astype(np.float32)


def structural_ce_gains(scores, targets, h, v, reference_h=None, reference_v=None):
    """Exact isolated softmax CE gains for module additions or replacements."""
    scores = scores.astype(np.float64)
    shifted = scores - scores.max(axis=1, keepdims=True)
    baseline = np.log(np.exp(shifted).sum(axis=1))
    gains = np.empty(h.shape, dtype=np.float32)
    for start in range(0, h.shape[1], 16):
        cols = slice(start, start + 16)
        delta = h[:, cols, None] * v[None, cols, :]
        if reference_h is not None:
            delta = delta - reference_h[:, cols, None] * reference_v[None, cols, :]
        changed = shifted[:, None, :] + delta
        peak = changed.max(axis=2)
        log_partition = peak + np.log(np.exp(changed - peak[..., None]).sum(axis=2))
        reward = delta[np.arange(len(targets))[:, None], np.arange(delta.shape[1]), targets[:, None]]
        gains[:, cols] = reward + baseline[:, None] - log_partition
    return gains


def directional_evidence(inputs, utility):
    """RMS-normalized increment evidence for every weight and bias."""
    x, g = inputs.astype(np.float32, copy=False), utility.astype(np.float32, copy=False)
    # Each column is scaled independently. The positive scale cancels out of RMS.
    peak = np.abs(g).max(axis=0)
    scaled = np.divide(g, peak, out=np.zeros_like(g), where=peak != 0)
    denominator = np.sqrt(len(x) * np.square(scaled).sum(axis=0))
    denominator = np.where(denominator > 0, denominator, 1)
    return (scaled.T @ x) / denominator[:, None], scaled.sum(axis=0) / denominator


def unit_steps(parameters, readiness, evidence, threshold, decay, *, lower, upper, observe=None):
    updated = accumulate_evidence(readiness, evidence, decay)
    # Keep only valid directions at a boundary, including previously stored evidence.
    updated = np.where(parameters == upper, np.minimum(updated, 0), updated)
    updated = np.where(parameters == lower, np.maximum(updated, 0), updated)
    delta = (updated >= threshold).astype(np.int8) - (updated <= -threshold).astype(np.int8)
    if observe is not None:
        observe(updated, delta)
    parameters += delta
    readiness[:] = np.where(delta, 0, updated)
    return int(np.count_nonzero(delta))


def _steps(parameters, readiness, evidence, cfg, *, bias=False, probe=None, name=None):
    bound = np.iinfo(parameters.dtype).max if bias else 1
    return unit_steps(parameters, readiness, evidence, cfg.parameter_threshold, cfg.parameter_decay,
                      lower=-bound, upper=bound,
                      observe=None if probe is None else lambda r, d: probe.observe(name, r, d))


def _readiness(previous, gain, decay):
    scale = np.sqrt(np.square(gain).mean(axis=0))
    evidence = np.divide(gain.mean(axis=0), scale, out=np.zeros_like(scale), where=scale > 0)
    return accumulate_evidence(previous, evidence, decay)


def _sparse(rng, shape):
    draws = rng.integers(20, size=shape, dtype=np.uint8)
    return (draws == 1).astype(np.int8) - (draws == 0).astype(np.int8)


@dataclass(frozen=True)
class Config:
    hidden_dim: int = 256
    cap: int = 16
    population: int = 64
    parameter_threshold: float = .5
    module_threshold: float = 1.
    parameter_decay: float = 1.
    module_decay: float = .99
    seed: int = 42
    dense_prospective: bool = False

    def __post_init__(self):
        if min(self.hidden_dim, self.cap, self.population) < 1:
            raise ValueError('hidden width, cap and prospective population must be positive')
        if any(not np.isfinite(k) or k <= 0 for k in (self.parameter_threshold, self.module_threshold)):
            raise ValueError('thresholds must be finite and positive')
        if any(not 0 <= value <= 1 for value in (self.parameter_decay, self.module_decay)):
            raise ValueError('decay factors must be between zero and one')


class Projection:
    def __init__(self, rng, outputs, inputs):
        self.w = _sparse(rng, (outputs, inputs))
        self.b = np.zeros(outputs, dtype=np.int32)
        self.rw = np.zeros(self.w.shape, dtype=np.float32)
        self.rb = np.zeros(outputs, dtype=np.float32)

    def train(self, x, g, cfg, *, probe=None, name="projection"):
        ew, eb = directional_evidence(x, g)
        return _steps(self.w, self.rw, ew, cfg, probe=probe, name=f"{name}.weights") + _steps(
            self.b, self.rb, eb, cfg, bias=True, probe=probe, name=f"{name}.bias")


@dataclass
class BlockTrace:
    stream: np.ndarray
    x: np.ndarray
    z: np.ndarray
    h: np.ndarray
    combined: np.ndarray


class ConstructiveBlock:
    """Published modules and a fixed prospective bank with stable references."""

    def __init__(self, cfg, rng, outputs=None):
        self.cfg, self.rng = cfg, rng
        d, p = cfg.hidden_dim, cfg.population
        outputs = d if outputs is None else outputs
        self.w = np.empty((0, d), dtype=np.int8)
        self.v = np.empty((0, outputs), dtype=np.int8)
        self.b = np.empty(0, dtype=np.int32)
        self.bias = np.zeros(outputs, dtype=np.int32)
        self.bias_readiness = np.zeros(outputs, dtype=np.float32)
        self.identities = np.empty(0, dtype=np.int64)
        self.retirement = np.empty(0, dtype=np.float32)
        self.next_identity = 0
        self.pw = self._initialize_weights((p, d))
        self.pv = self._initialize_weights((p, outputs))
        self.pb = np.zeros(p, dtype=np.int32)
        self.rw = np.zeros((p, d), dtype=np.float32)
        self.rv = np.zeros((p, outputs), dtype=np.float32)
        self.rb = np.zeros(p, dtype=np.float32)
        self.readiness = np.zeros(p, dtype=np.float32)
        self.references = np.full(p, -1, dtype=np.int64)

    def _initialize_weights(self, shape):
        if self.cfg.dense_prospective:
            return 2 * self.rng.integers(0, 2, size=shape, dtype=np.int8) - 1
        return _sparse(self.rng, shape)

    def trace(self, stream):
        x = bipolar(stream)
        z = affine(x, self.w, self.b)
        h = bipolar(z)
        combined = stream + affine(h, self.v.T, self.bias)
        return BlockTrace(stream, x, z, h, combined)

    def _reset(self, slots):
        self.readiness[slots] = 0
        self.rw[slots] = self.rv[slots] = 0
        self.rb[slots] = 0

    def _publish(self, admit, positions, retire, on, off, update, pending):
        linked = self.references >= 0
        new_slots = np.flatnonzero(admit & ~linked)
        refined = np.flatnonzero(admit & linked)
        retired = np.flatnonzero(retire)
        detached = linked & np.isin(self.references, self.identities[retired])
        self.references[detached] = -1
        for slot in refined:
            index = positions[slot]
            self.w[index], self.b[index], self.v[index] = self.pw[slot], self.pb[slot], self.pv[slot]
            off[index] = 0

        fresh_ids = np.arange(self.next_identity, self.next_identity + len(new_slots), dtype=np.int64)
        self.next_identity += len(fresh_ids)
        self.references[new_slots] = fresh_ids
        keep = ~retire
        recycle_pool = np.flatnonzero(~admit & (self.references < 0))
        recycle = recycle_pool[np.argsort(on[recycle_pool], kind='stable')[:len(retired)]]
        sources = retired[:len(recycle)]
        self.pw[recycle], self.pb[recycle], self.pv[recycle] = self.w[sources], self.b[sources], self.v[sources]
        if len(retired) or len(new_slots):
            self.w = np.concatenate((self.w[keep], self.pw[new_slots]))
            self.b = np.concatenate((self.b[keep], self.pb[new_slots]))
            self.v = np.concatenate((self.v[keep], self.pv[new_slots]))
            self.identities = np.concatenate((self.identities[keep], fresh_ids))
            self.retirement = np.concatenate((off[keep], np.zeros(len(new_slots), dtype=np.float32)))
        else:
            self.retirement = off

        slots, w, b, v = pending
        keep_developed = ~np.isin(slots, recycle)
        self.pw[slots[keep_developed]] = w[keep_developed]
        self.pb[slots[keep_developed]] = b[keep_developed]
        self.pv[slots[keep_developed]] = v[keep_developed]
        reset = admit | detached
        reset[recycle] = True
        # Rotate candidate renewal deterministically. Random draws only initialize LUT-free parameters.
        renew = (update - 1) % len(self.references)
        if not reset[renew]:
            self.pw[renew] = self._initialize_weights(self.pw[renew].shape)
            self.pv[renew] = self._initialize_weights(self.pv[renew].shape)
            self.pb[renew] = 0
            self.references[renew] = -1
            reset[renew] = True
        self.readiness[:] = on
        self._reset(reset)
        return {'admitted': len(new_slots), 'retired': len(retired), 'refined': len(refined), 'recycled': len(recycle)}

    def train(self, trace, g, update, *, terminal=None, probe=None, name="block"):
        cfg = self.cfg
        z = affine(trace.x, self.pw, self.pb)
        h = bipolar(z)
        candidate_wish = g @ self.pv.astype(np.float32).T
        current_gain = trace.h * (g @ self.v.astype(np.float32).T)
        gain = h * candidate_wish
        linked = self.references >= 0
        # Published identities remain sorted after deletion and append.
        positions = np.searchsorted(self.identities, self.references)
        gain[:, linked] -= current_gain[:, positions[linked]]
        if terminal is None:
            retirement_gain = -current_gain
        else:
            scores, targets = terminal
            reference_h = np.zeros_like(h)
            reference_v = np.zeros_like(self.pv)
            reference_h[:, linked] = trace.h[:, positions[linked]]
            reference_v[linked] = self.v[positions[linked]]
            gain = structural_ce_gains(scores, targets, h, self.pv, reference_h, reference_v)
            retirement_gain = structural_ce_gains(scores, targets, trace.h, -self.v)
        on = _readiness(self.readiness, gain, cfg.module_decay)
        off = _readiness(self.retirement, retirement_gain, cfg.module_decay)
        admit = on >= cfg.module_threshold
        retire = off >= cfg.module_threshold
        if probe is not None:
            probe.observe(f"{name}.acquisition", on[~linked], admit[~linked])
            probe.observe(f"{name}.refinement", on[linked], admit[linked])
            probe.observe(f"{name}.retirement", off, retire)
        retire[positions[admit & linked]] = False
        detached = linked & np.isin(self.references, self.identities[retire])
        survivors = ~(admit | detached)
        slots = np.flatnonzero(survivors)
        if len(slots):
            ew, eb = directional_evidence(trace.x, activation_backward(z[:, slots], candidate_wish[:, slots]))
            ev, _ = directional_evidence(h[:, slots], g)
            w, b, v = self.pw[slots], self.pb[slots], self.pv[slots]
            rw, rb, rv = self.rw[slots], self.rb[slots], self.rv[slots]
            flips = (_steps(w, rw, ew, cfg, probe=probe, name=f"{name}.incoming")
                     + _steps(b, rb, eb, cfg, bias=True, probe=probe, name=f"{name}.module_bias")
                     + _steps(v, rv, ev.T, cfg, probe=probe, name=f"{name}.outgoing"))
            self.rw[slots], self.rb[slots], self.rv[slots] = rw, rb, rv
        else:
            w, b, v = self.pw[slots], self.pb[slots], self.pv[slots]
            flips = 0
        _, bias_evidence = directional_evidence(trace.x[:, :0], g)
        flips += _steps(self.bias, self.bias_readiness, bias_evidence, cfg, bias=True,
                        probe=probe, name=f"{name}.output_bias")
        return self._publish(admit, positions, retire, on, off, update,
                             pending=(slots, w, b, v)) | {'steps': flips}


class TIRN:
    """Trainable published network plus prospective block state."""

    def __init__(self, inputs, classes, depth, cfg=Config(), *, constructive_head=False):
        if min(inputs, classes, depth) < 1:
            raise ValueError('input width, class count and depth must be positive')
        self.cfg, self.updates = cfg, 0
        seeds = np.random.SeedSequence(cfg.seed).spawn(depth + 2)
        self.embedding = Projection(np.random.default_rng(seeds[0]), cfg.hidden_dim, inputs)
        head_rng = np.random.default_rng(seeds[1])
        self.constructive_head = constructive_head
        self.head = (ConstructiveBlock(cfg, head_rng, outputs=classes) if constructive_head
                     else Projection(head_rng, classes, cfg.hidden_dim))
        self.blocks = [ConstructiveBlock(cfg, np.random.default_rng(seed)) for seed in seeds[2:]]

    def forward(self, x, *, with_head_trace=False):
        head = None
        initial = affine(x, self.embedding.w, self.embedding.b)
        stream = l1_norm(initial, self.cfg.cap)
        traces = []
        for block in self.blocks:
            trace = block.trace(stream)
            traces.append(trace)
            stream = l1_norm(trace.combined, self.cfg.cap)
        features = bipolar(stream)
        if self.constructive_head:
            head = self._head_trace(stream, features)
            scores = head.combined
        else:
            scores = affine(features, self.head.w, self.head.b)
        result = initial, traces, stream, features, scores
        return (*result, head) if with_head_trace else result

    def _head_trace(self, stream, features):
        head = self.head
        z = affine(features, head.w, head.b)
        h = bipolar(z)
        return BlockTrace(stream, features, z, h, affine(h, head.v.T, head.bias))

    def step(self, x, targets, *, probe=None):
        initial, traces, stream, features, scores, head = self.forward(x, with_head_trace=True)
        loss, utility = softmax_credit(scores, targets)
        if self.constructive_head:
            hidden = activation_backward(head.z, utility @ self.head.v.astype(np.float32).T)
            wish = hidden @ self.head.w.astype(np.float32)
        else:
            wish = utility @ self.head.w.astype(np.float32)
        g = activation_backward(stream, wish)
        local = []
        for block, trace in zip(reversed(self.blocks), reversed(traces), strict=True):
            direct = l1_backward(trace.combined, g, self.cfg.cap)
            hidden = activation_backward(trace.z, direct @ block.v.astype(np.float32).T)
            g = direct + activation_backward(trace.stream, hidden @ block.w.astype(np.float32))
            local.append(direct)
        self.updates += 1
        embedding_steps = self.embedding.train(x, l1_backward(initial, g, self.cfg.cap), self.cfg, probe=probe, name="embedding")
        if self.constructive_head:
            head_event = self.head.train(head, utility, self.updates, terminal=(scores, targets), probe=probe, name="head")
            head_steps = head_event['steps']
        else:
            head_steps = self.head.train(features, utility, self.cfg, probe=probe, name="head")
        events = [block.train(trace, direct, self.updates, probe=probe, name=f"residual_{index}")
                  for index, (block, trace, direct) in enumerate(
                      zip(self.blocks, traces, reversed(local), strict=True), 1)]
        if self.constructive_head:
            events.append(head_event)
        return float(loss.mean()), embedding_steps, head_steps, events

    def executable(self):
        return Executable(self.cfg.cap, (self.embedding.w, self.embedding.b),
                          [(block.w, block.b, block.v.T, block.bias) for block in self.blocks],
                          self.head_parameters())

    def head_parameters(self):
        head = self.head
        return (head.w, head.b, head.v.T, head.bias) if self.constructive_head else (head.w, head.b)


class Executable:
    """Portable published parameters with packed integer inference."""

    def __init__(self, cap, embedding, blocks, head):
        self.cap = cap
        self.embedding = PackedAffine(*embedding)
        self.blocks = [(PackedAffine(w, b), PackedAffine(v, bias)) for w, b, v, bias in blocks]
        self.head = PackedAffine(*head[:2])
        self.head_readout = PackedAffine(*head[2:]) if len(head) == 4 else None
        self.input_width = embedding[0].shape[1]

    def scores(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_width:
            raise ValueError('input shape differs from published TIRN')
        stream = l1_norm(self.embedding(pack_inputs(x)), self.cap)
        for mixer, readout in self.blocks:
            hidden = mixer(pack_inputs(stream))
            stream = l1_norm(stream + readout(pack_inputs(hidden)), self.cap)
        output = self.head(pack_inputs(stream))
        return output if self.head_readout is None else self.head_readout(pack_inputs(output))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            blocks = [tuple(data[f'{name}{i}'] for name in ('w', 'b', 'v', 'bias'))
                      for i in range(int(data['depth']))]
            head = (data['head_w'], data['head_b'])
            if 'head_v' in data:
                head += (data['head_v'], data['head_bias'])
            return cls(int(data['cap']), (data['input_w'], data['input_b']), blocks, head)


def save_executable(model, path):
    path = Path(path)
    arrays = dict(cap=model.cfg.cap, depth=len(model.blocks), input_w=model.embedding.w,
                  input_b=model.embedding.b, head_w=model.head.w, head_b=model.head.b)
    if model.constructive_head:
        arrays.update(head_v=model.head.v.T, head_bias=model.head.bias)
    for i, block in enumerate(model.blocks):
        arrays.update({f'w{i}': block.w, f'b{i}': block.b, f'v{i}': block.v.T, f'bias{i}': block.bias})
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix('.tmp').replace(path)
