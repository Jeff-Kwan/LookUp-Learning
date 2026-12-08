"""Regular dense classifiers with sequential, accumulating, and XOR-residual bodies."""

from collections.abc import Sequence
from random import Random

from .architecture import Model, _balanced_routes, _check_dimensions
from .dense import DenseReceiver
from .program import Cell, Program, Xor


def activation_word(fan_in: int, family: str, rng: Random) -> int:
    """Return one predetermined count-indexed initialization."""
    if family == "threshold":
        return ((1 << (fan_in + 1)) - 1) ^ ((1 << ((fan_in + 1) // 2)) - 1)
    if family == "parity":
        return sum(1 << count for count in range(1, fan_in + 1, 2))
    if family == "random":
        return rng.getrandbits(fan_in + 1)
    raise ValueError("activation must be threshold, parity, or random")


def build_dense_classifier(
    n_inputs: int,
    hidden_widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    activation: str = "threshold",
    train_mixer: bool = True,
    train_activation: bool = True,
    composition: str = "sequential",
    dense_head: bool = False,
) -> Model:
    """Build a regular dense body. Only the final feature bank feeds the head."""
    _check_dimensions(n_inputs, classes, votes_per_class, seed)
    widths = tuple(hidden_widths)
    if not widths or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in widths):
        raise ValueError("provide positive integer hidden widths")
    if composition not in ("sequential", "accumulating", "residual"):
        raise ValueError("composition must be sequential, accumulating, or residual")
    if composition == "residual" and any(w != widths[0] for w in widths):
        raise ValueError("residual transformations require matching hidden widths")

    mixers = Random(f"dense mixer {seed}")
    activations = Random(f"dense activation {seed}")
    head_rng = Random(f"dense head {seed}")
    nodes, layer_widths, layer_labels = [], [], []
    available = previous = tuple(range(n_inputs))
    for depth, width in enumerate(widths, 1):
        sources = available if composition == "accumulating" else previous
        first = n_inputs + len(nodes)
        generated = tuple(range(first, first + width))
        nodes.extend(
            DenseReceiver(
                sources, mixers.getrandbits(2 * len(sources)), activation_word(len(sources), activation, activations),
                train_mixer, train_activation,
            )
            for _ in generated
        )
        layer_widths.append(width)
        layer_labels.append(f"dense_{depth}")
        if composition == "residual" and depth > 1:
            first = n_inputs + len(nodes)
            nodes.extend(Xor((left, right)) for left, right in zip(previous, generated, strict=True))
            generated = tuple(range(first, first + width))
            layer_widths.append(width)
            layer_labels.append(f"residual_{depth}")
        if composition == "accumulating":
            available += generated
        previous = generated

    n_votes = classes * votes_per_class
    first_vote = n_inputs + len(nodes)
    if dense_head:
        nodes.extend(
            DenseReceiver(
                previous, head_rng.getrandbits(2 * len(previous)),
                activation_word(len(previous), activation, head_rng),
            )
            for _ in range(n_votes)
        )
    else:
        routes = _balanced_routes(range(previous[0], previous[-1] + 1), n_votes, head_rng, 3)
        nodes.extend(Cell(head_rng.getrandbits(8), sources) for sources in routes)
    program = Program(n_inputs, tuple(nodes), tuple(range(first_vote, first_vote + n_votes)))
    return Model(
        program, classes, votes_per_class, tuple(layer_widths), layer_labels=(*layer_labels, "output"),
        metadata={
            "dense_widths": widths, "dense_composition": composition, "dense_head": dense_head, "activation_init": activation,
        },
    )
