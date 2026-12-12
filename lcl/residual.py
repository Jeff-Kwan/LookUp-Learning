"""Integer residual streams with constructive shallow blocks."""

from base64 import b64decode, b64encode
from dataclasses import dataclass, replace
from functools import partial
from random import Random

import numpy as np

from .adaptation import linear_output_moments
from .constructive import CompiledBank, ShallowProgram, _pack
from .constructive_scale import _head_wishes, linear_module_credit, receiver_slopes
from .kernels import DenseBank, _bit_array, unary_counts, unpack_words
from .plasticity import LocalVoteCredit, Plasticity
from .unary_head import count_feature_wish
from .unary_count import UnaryCount


def binary_vote(stream):
    """Read one-votes against zero-votes, with ties emitting zero."""
    return (stream[..., 0] > stream[..., 1]).astype(np.uint8)


def binary_vote_backward(stream, wish):
    """Propagate the derivative of the add-one smoothed voting proportion."""
    ones, zeroes = np.moveaxis(stream.astype(np.float32), -1, 0) + 1.
    inverse_mass = np.reciprocal(ones + zeroes)
    scaled_wish = wish * inverse_mass
    return np.stack((scaled_wish * (zeroes * inverse_mass), -scaled_wish * (ones * inverse_mass)), axis=-1)


def _narrow_vote_backward(stream, wish, *, radius):
    """Reproduce the credit used in earlier residual checkpoints."""
    margin = stream[..., 0].astype(np.int64) - stream[..., 1]
    slope = ((margin > -radius) & (margin <= radius)).astype(np.float32) / (2 * radius)
    credit = wish * slope
    return np.stack((credit, -credit), axis=-1)


def vote_norm(stream, cap=63):
    """Cap each coordinate's integer mass, rounding exact halves downward."""
    mass = stream.sum(axis=-1, dtype=np.int64)
    capped = mass > cap
    result = stream.copy()
    if capped.any():
        count = mass[capped]
        ones = stream[..., 0][capped].astype(np.int64)
        if int(ones.max(initial=0)) * cap > np.iinfo(np.int64).max:
            ones = ones.astype(object)
        scaled = cap * ones
        quotient, remainder = scaled // count, scaled % count
        new_ones = quotient + (remainder > count - remainder)
        result[..., 0][capped] = new_ones
        result[..., 1][capped] = cap - new_ones
    return result


def vote_norm_backward(stream, utility, cap=63):
    """Apply the unrounded mass-cap Jacobian to utility sensitivities."""
    mass = stream.sum(axis=-1, dtype=np.int64)
    capped = mass > cap
    result = np.asarray(utility, dtype=np.float32).copy()
    if capped.any():
        count = mass[capped]
        proportion = np.divide(stream[..., 0][capped], count, dtype=np.float32)
        gain = np.divide(cap, count, dtype=np.float32) * (result[..., 0][capped] - result[..., 1][capped])
        result[..., 0][capped] = (1 - proportion) * gain
        result[..., 1][capped] = -proportion * gain
    return result


@dataclass(frozen=True)
class UnaryProjection:
    """One packed row of two-entry unary LUTs per class."""

    n_inputs: int
    classes: int
    words: tuple[int, ...]

    def __post_init__(self):
        if (self.n_inputs < 1 or self.classes < 2 or len(self.words) != self.classes
                or any(type(word) is not int or word < 0 or word.bit_length() > 2 * self.n_inputs
                       for word in self.words)):
            raise ValueError("invalid unary class projection")


@dataclass(frozen=True)
class ResidualProgram:
    blocks: tuple[ShallowProgram, ...]
    head: UnaryProjection | ShallowProgram
    mass_cap: int = 63
    input_vote_mass: int = 1
    input_mixer_seed: int | None = None
    sparse_input_mixer: bool = False
    input_vote_words: tuple[int, ...] | None = None
    input_dimensions: int | None = None
    terminal_norm: bool = False

    def __post_init__(self):
        width = self.head.n_inputs
        if any(block.n_inputs != width or block.classes != 2 * width for block in self.blocks):
            raise ValueError("residual blocks must keep the residual width and emit two counts per coordinate")
        if type(self.mass_cap) is not int or self.mass_cap < 1:
            raise ValueError("residual mass cap must be a positive integer")
        if type(self.input_vote_mass) is not int or not 1 <= self.input_vote_mass <= np.iinfo(np.int64).max:
            raise ValueError("input vote mass must be a positive int64 value")
        if self.input_mixer_seed is not None and (type(self.input_mixer_seed) is not int or self.input_vote_mass != 1):
            raise ValueError("a seeded input mixer replaces fixed input vote mass")
        if self.sparse_input_mixer and self.input_mixer_seed is None:
            raise ValueError("a sparse input mixer requires a seed")
        if self.input_vote_words is not None and (not self.sparse_input_mixer or len(self.input_vote_words) != 2 * width):
            raise ValueError("input vote words require two sparse mixer outputs per coordinate")

    def to_payload(self):
        legacy = isinstance(self.head, ShallowProgram)
        head = self.head.to_payload() if legacy else {
            "n_inputs": self.head.n_inputs, "classes": self.head.classes, "words": self.head.words}
        return {"format": "lcl-residual-v1" if legacy else "lcl-residual-v2",
                "mass_cap": self.mass_cap, "input_vote_mass": self.input_vote_mass,
                "input_mixer_seed": self.input_mixer_seed, "blocks": [block.to_payload() for block in self.blocks],
                "head": head, "sparse_input_mixer": self.sparse_input_mixer,
                "input_vote_words": self.input_vote_words, "input_dimensions": self.input_dimensions, "terminal_norm": self.terminal_norm}

    @classmethod
    def from_payload(cls, state):
        head = state["head"]
        if state["format"] == "lcl-residual-v2":
            head = UnaryProjection(head["n_inputs"], head["classes"], tuple(head["words"]))
        elif state["format"] == "lcl-residual-v1":
            head = ShallowProgram.from_payload(head)
        else:
            raise ValueError("unknown residual program format")
        return cls(tuple(ShallowProgram.from_payload(block) for block in state["blocks"]),
                   head, state["mass_cap"], state.get("input_vote_mass", 1),
                   state.get("input_mixer_seed"), state.get("sparse_input_mixer", False),
                   tuple(state["input_vote_words"]) if state.get("input_vote_words") is not None else None,
                   state.get("input_dimensions"), state.get("terminal_norm", False))

    def compile(self):
        return CompiledResidual(self)


@dataclass(frozen=True)
class BlockTrace:
    inputs: np.ndarray
    stream: np.ndarray
    combined: np.ndarray
    votes: np.ndarray
    receiver: DenseBank | None


@dataclass(frozen=True)
class ResidualTrace:
    blocks: tuple[BlockTrace, ...]
    final_stream: np.ndarray
    head_inputs: np.ndarray
    head_receiver: DenseBank | None
    scores: np.ndarray
    projection_only_input: np.ndarray | None = None


def _forward_bank(bank, inputs):
    if not bank.program.width:
        return None, np.zeros((len(inputs), bank.program.classes), dtype=np.int64)
    trace = bank.trace_receivers(inputs)
    return trace, bank.readout(trace.outputs)


class CompiledResidual:
    """Compose ordinary compiled LCL banks with integer residual operations."""

    def __init__(self, program):
        self.blocks = [CompiledBank(block) for block in program.blocks]
        self.n_inputs, self.classes = program.head.n_inputs, program.head.classes
        self.input_dimensions = program.input_dimensions or self.n_inputs
        self.legacy_head = CompiledBank(program.head) if isinstance(program.head, ShallowProgram) else None
        self.head_bits = (None if self.legacy_head is not None else
                          unpack_words(program.head.words, 2 * self.n_inputs).reshape(self.classes, self.n_inputs, 2))
        self.terminal_norm = program.terminal_norm
        self.mass_cap = program.mass_cap
        self.input_vote_mass = program.input_vote_mass
        self.input_mixer = None
        self.input_vote_bits = None
        if program.input_vote_words is not None:
            width = program.head.n_inputs
            self.input_vote_bits = unpack_words(program.input_vote_words, 2 * self.input_dimensions).reshape(2 * width, self.input_dimensions, 2)
        elif program.input_mixer_seed is not None:
            width = program.head.n_inputs
            rng = Random(f"residual input mixer {program.input_mixer_seed}")
            if program.sparse_input_mixer:
                draws = np.fromiter((rng.randrange(20) for _ in range(width * self.input_dimensions)), dtype=np.uint8).reshape(width, self.input_dimensions)
                self.input_mixer = np.stack((draws == 0, draws == 1), axis=-1).astype(np.uint8)
                self.input_mixer_mass = self.input_mixer.sum(axis=(1, 2), dtype=np.int64)
            else:
                words = unpack_words([rng.getrandbits(2 * width) for _ in range(width)], 2 * width)
                self.input_mixer = words.reshape(width, width, 2)
                self.input_mixer_mass = width

    def forward(self, inputs):
        bits = _bit_array(inputs, ndim=2)
        if bits.shape[1] != self.input_dimensions:
            raise ValueError("residual input width differs from the head interface")
        if self.input_vote_bits is not None:
            votes = UnaryCount(self.input_vote_bits).forward(bits)
            stream = votes.reshape(len(bits), self.n_inputs, 2).astype(np.int64)
        elif self.input_mixer is None:
            stream = np.stack((bits, 1 - bits), axis=-1).astype(np.int64) * self.input_vote_mass
        else:
            ones = unary_counts(bits, self.input_mixer[..., 0], self.input_mixer[..., 1], integer_only=True)
            stream = np.stack((ones, self.input_mixer_mass - ones), axis=-1).astype(np.int64)
        blocks = []
        for i, bank in enumerate(self.blocks):
            bits = binary_vote(stream)
            receiver, votes = _forward_bank(bank, bits)
            combined = stream + votes.reshape(stream.shape) if receiver is not None else stream
            blocks.append(BlockTrace(bits, stream, combined, votes, receiver))
            if receiver is not None or ((self.legacy_head is None or self.terminal_norm) and i == len(self.blocks) - 1):
                stream = vote_norm(combined, self.mass_cap)
        projection_only_input = stream if self.legacy_head is None and not blocks else None
        if projection_only_input is not None:
            stream = vote_norm(stream, self.mass_cap)
        bits = binary_vote(stream)
        if self.legacy_head is not None:
            receiver, scores = _forward_bank(self.legacy_head, bits)
        else:
            receiver = None
            scores = UnaryCount(self.head_bits).forward(bits)
        return ResidualTrace(tuple(blocks), stream, bits, receiver, scores.astype(np.int64, copy=False),
                             projection_only_input)

    def scores(self, inputs):
        return self.forward(inputs).scores


def _input_credit(bank, trace, wish):
    slope = receiver_slopes(bank, trace.counts, mode="narrow", radius=4)
    return UnaryCount(bank.mixer).backward(wish * slope)


def backward(network, frozen, labels, *, vote_backward=binary_vote_backward):
    """Propagate utility through the published head and residual stream."""
    head, trace = network.legacy_head, frozen.head_receiver
    if head is None:
        change = network.head_bits[..., 1].astype(np.int8) - network.head_bits[..., 0].astype(np.int8)
        input_wish = count_feature_wish(frozen.scores, frozen.head_inputs, change, labels)
    elif trace is None:
        input_wish = np.zeros(frozen.head_inputs.shape, dtype=np.float32)
    else:
        words = head.head_matrix
        change = (words >> 1).astype(np.int8) - (words & 1).astype(np.int8)
        wish = count_feature_wish(frozen.scores, trace.outputs, change, labels)
        input_wish = _input_credit(head, trace, wish)
    utility = vote_backward(frozen.final_stream, input_wish)
    if frozen.projection_only_input is not None:
        utility = vote_norm_backward(frozen.projection_only_input, utility, network.mass_cap)
    local = []
    for i in range(len(network.blocks) - 1, -1, -1):
        bank, block = network.blocks[i], frozen.blocks[i]
        normalized = block.receiver is not None or ((head is None or network.terminal_norm) and i == len(network.blocks) - 1)
        direct = vote_norm_backward(block.combined, utility, network.mass_cap) if normalized else utility
        vote_utility = direct.reshape(len(direct), bank.program.classes)
        if block.receiver is None:
            features = np.empty((len(utility), 0), dtype=np.int8)
            gains = np.empty(features.shape, dtype=np.float32)
            utility = direct
        else:
            features = block.receiver.outputs
            gains, wish = linear_module_credit(bank, features, vote_utility)
            branch = _input_credit(bank, block.receiver, wish)
            utility = direct + vote_backward(block.stream, branch)
        local.append(LocalVoteCredit(bank, features, vote_utility, gains))
    return tuple(reversed(local)), utility


class ResidualPlasticity:
    """Train every block against the same frozen published forward and backward pass."""

    def __init__(self, inputs, classes, depth, config, *, mass_cap=63, vote_radius=4, input_vote_mass=1,
                 binary_vote_credit="proportion", input_mixer_seed=None, sparse_input_mixer=False,
                 train_input_mixer=False, saved=None, hidden_dim=None, lcl_head=False):
        self.head = None
        self.lcl_head = lcl_head
        if saved and saved.get("lcl_head", False) != lcl_head:
            raise ValueError("output head architecture changed")
        self.input_dimensions = inputs
        if hidden_dim is not None:
            if hidden_dim < 1 or not train_input_mixer:
                raise ValueError("hidden dimension requires a trainable input mixer")
            inputs = hidden_dim
        self.hidden_dim = inputs
        if type(depth) is not int or depth < 1:
            raise ValueError("residual block depth must be a nonnegative integer")
        if config.objective != "count":
            raise ValueError("residual credit requires count-normalized cross-entropy")
        if train_input_mixer and not sparse_input_mixer:
            raise ValueError("trainable input votes require sparse initialization")
        if saved and "projection" not in saved:
            raise ValueError("this training checkpoint has the historical LCL head")
        if saved and ("input_bit_readiness" in saved) != train_input_mixer:
            raise ValueError("input mixer trainability changed since checkpoint")
        if type(vote_radius) is not int or vote_radius < 1:
            raise ValueError("vote radius must be a positive integer")
        if binary_vote_credit not in ("proportion", "narrow"):
            raise ValueError("unknown Binary Vote credit")
        if saved and saved.get("binary_vote_credit", "narrow") != binary_vote_credit:
            raise ValueError("Binary Vote credit changed since checkpoint")
        self.binary_vote_credit = binary_vote_credit
        self.vote_backward = (binary_vote_backward if binary_vote_credit == "proportion"
                              else partial(_narrow_vote_backward, radius=vote_radius))
        self.vote_radius = vote_radius
        self.mass_cap = mass_cap
        self.input_vote_mass = input_vote_mass
        self.input_mixer_seed = input_mixer_seed
        self.sparse_input_mixer = sparse_input_mixer
        self.train_input_mixer = train_input_mixer
        self.config = config
        self.updates = saved["updates"] if saved else 0
        seeds = np.random.SeedSequence(config.seed).spawn(depth)
        block_states = saved["blocks"] if saved else [None] * depth
        if saved and (saved["mass_cap"], saved["vote_radius"], saved.get("input_vote_mass", 1),
                      saved.get("input_mixer_seed"), saved.get("sparse_input_mixer", False)) != (
            mass_cap, vote_radius, input_vote_mass, input_mixer_seed, sparse_input_mixer,
        ):
            raise ValueError("residual stream settings changed")
        self.blocks = [
            Plasticity(inputs, 2 * inputs,
                       replace(config, seed=int(seed.generate_state(1)[0]), receiving_entries=16,
                               fixed_threshold=False, surrogate_mixer_credit="narrow", surrogate_radius=4),
                       state)
            for seed, state in zip(seeds, block_states, strict=True)
        ]
        rng = Random(f"residual unary class projection {config.seed}")
        if saved:
            projection = tuple(saved["projection"]["words"])
        else:
            # Same 90% off, 5% identity, 5% negation convention as embedding.
            draws = np.fromiter((rng.randrange(20) for _ in range(classes * inputs)),
                                dtype=np.uint8).reshape(classes, inputs)
            bits = np.stack((draws == 0, draws == 1), axis=-1).astype(np.uint8)
            projection = _pack(bits.reshape(classes, -1))
        words = tuple(saved["input_vote_words"]) if saved and train_input_mixer else None
        self.network = self._program(UnaryProjection(inputs, classes, projection), words).compile()
        self.projection_readiness = (np.asarray(saved["projection"]["readiness"], dtype=np.float32)
                                     if saved else np.zeros(self.network.head_bits.shape, dtype=np.float32))
        self.projection_flips = saved["projection"]["flips"] if saved else 0
        if lcl_head:
            head_seed = np.random.SeedSequence(config.seed).spawn(depth + 1)[-1]
            self.head = Plasticity(inputs, classes, replace(config,
                seed=int(head_seed.generate_state(1)[0]), receiving_entries=16,
                fixed_threshold=False, surrogate_mixer_credit="narrow", surrogate_radius=4),
                saved.get("head_state") if saved else None)
            self.network.legacy_head = CompiledBank(self.head.program())
            self.network.terminal_norm = True
        self.input_bit_readiness = None
        self.input_flips = 0
        if train_input_mixer:
            if words is None:
                mixer = self.network.input_mixer
                self.network.input_vote_bits = np.stack((mixer, mixer[..., ::-1]), axis=1).reshape(2 * inputs, self.input_dimensions, 2)
            shape = self.network.input_vote_bits.shape
            self.input_bit_readiness = (np.frombuffer(b64decode(saved["input_bit_readiness"]), "<f4").reshape(shape)
                                        if saved else np.zeros(shape, dtype=np.float32))
            self.input_flips = saved["input_flips"] if saved else 0

    def _program(self, projection, words):
        return ResidualProgram(tuple(block.program() for block in self.blocks), self.head.program() if self.head else projection,
                               self.mass_cap, self.input_vote_mass, self.input_mixer_seed,
                               self.sparse_input_mixer, words, self.input_dimensions, self.lcl_head)

    def program(self):
        bits = self.network.input_vote_bits
        head = self.network.head_bits
        projection = UnaryProjection(self.network.n_inputs, self.network.classes, _pack(head.reshape(len(head), -1)))
        return self._program(projection, _pack(bits.reshape(len(bits), -1)) if bits is not None else None)

    def payload(self):
        state = {"mass_cap": self.mass_cap, "vote_radius": self.vote_radius,
                "input_dimensions": self.input_dimensions, "hidden_dim": self.hidden_dim,
                "input_vote_mass": self.input_vote_mass, "binary_vote_credit": self.binary_vote_credit,
                "input_mixer_seed": self.input_mixer_seed,
                "sparse_input_mixer": self.sparse_input_mixer,
                "blocks": [block.payload() for block in self.blocks], "updates": self.updates,
                "projection": {"words": _pack(self.network.head_bits.reshape(self.network.classes, -1)),
                               "readiness": self.projection_readiness.tolist(), "flips": self.projection_flips}}
        state.update(lcl_head=self.lcl_head, head_state=self.head.payload() if self.head else None)
        if self.train_input_mixer:
            state.update(input_vote_words=self.program().input_vote_words, input_flips=self.input_flips,
                         input_bit_readiness=b64encode(self.input_bit_readiness.astype("<f4").tobytes()).decode("ascii"))
        return state

    def _update_input_mixer(self, inputs, utility):
        cfg = self.config
        if cfg.tanh_scale is None and cfg.bit_decay_factor == 1 and not np.any(utility):
            return
        projection = UnaryCount(self.network.input_vote_bits)
        moments = projection.moments(inputs, utility.reshape(len(inputs), -1))
        evidence = projection.normalized_evidence(inputs, moments)
        self.input_bit_readiness, flips = projection.apply_evidence(
            self.input_bit_readiness, evidence, threshold=cfg.bit_threshold,
            decay_factor=cfg.bit_decay_factor, tanh_scale=cfg.tanh_scale)
        self.network.input_vote_bits = projection.bits
        self.input_flips += int(np.count_nonzero(flips))

    def _update_projection(self, frozen, labels):
        features, bits = frozen.head_inputs, self.network.head_bits
        plus, minus = _head_wishes(frozen.scores[:, None, :], labels, "count")
        moments = linear_output_moments(features, np.concatenate((plus[:, 0], minus[:, 0]), axis=1))
        signed = moments.signed.reshape(2, *bits.shape)
        squared = moments.squared.reshape(2, *bits.shape)
        visits_one = features.sum(axis=0)
        visits = np.stack((len(features) - visits_one, visits_one), axis=-1).astype(np.float32)
        gain = np.where(bits, signed[1], signed[0])
        scale = np.sqrt(np.where(bits, squared[1], squared[0]) * visits)
        evidence = np.divide(gain, scale, out=np.zeros_like(gain), where=scale > 0)
        cfg = self.config
        projection = UnaryCount(bits)
        self.projection_readiness, flips = projection.apply_evidence(
            self.projection_readiness, evidence, threshold=cfg.bit_threshold,
            decay_factor=cfg.bit_decay_factor, tanh_scale=cfg.tanh_scale)
        self.network.head_bits = projection.bits
        self.projection_flips += int(np.count_nonzero(flips))

    def step(self, inputs, labels):
        frozen = self.network.forward(inputs)
        local, input_utility = backward(self.network, frozen, labels, vote_backward=self.vote_backward)
        if self.train_input_mixer:
            self._update_input_mixer(_bit_array(inputs, ndim=2), input_utility)
        events = []
        for i, (learner, block, credit) in enumerate(zip(self.blocks, frozen.blocks, local, strict=True)):
            event = learner.step(block.inputs, block.votes, local_credit=credit)
            events.append(event)
            if event.added or event.removed or event.refinements:
                self.network.blocks[i] = CompiledBank(learner.program())
        if self.head is None:
            self._update_projection(frozen, labels)
        else:
            event = self.head.step(frozen.head_inputs, frozen.scores, labels)
            events.append(event)
            self.network.legacy_head = CompiledBank(self.head.program())
        self.updates += 1
        return tuple(events)
