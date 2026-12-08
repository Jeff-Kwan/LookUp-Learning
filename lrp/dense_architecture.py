"""Dense classifiers with midpoint-initialized receiving LUTs."""

from collections.abc import Sequence
from random import Random

from .architecture import Model, _balanced_routes, _check_dimensions
from .dense import DenseReceiver
from .program import Cell, Program, Xor


def midpoint_threshold(fan_in: int) -> int:
    """Encode the midpoint threshold as a count-indexed truth table."""
    return ((1 << (fan_in + 1)) - 1) ^ ((1 << ((fan_in + 1) // 2)) - 1)


def build_dense_classifier(
    n_inputs: int,
    hidden_widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    train_mixer: bool = True,
    train_activation: bool = False,
    composition: str = "sequential",
    head: str = "inherited",
) -> Model:
    """Build a regular dense body. Only the final feature bank feeds the head."""
    _check_dimensions(n_inputs, classes, votes_per_class, seed)
    widths = tuple(hidden_widths)
    if not widths or any(not isinstance(w, int) or isinstance(w, bool) or w < 1 for w in widths):
        raise ValueError("provide positive integer hidden widths")
    if composition not in ("sequential", "residual"):
        raise ValueError("composition must be sequential or residual")
    if composition == "residual" and any(w != widths[0] for w in widths):
        raise ValueError("residual transformations require matching hidden widths")
    if head not in ("inherited", "dense-unary"):
        raise ValueError("head must be inherited or dense-unary")

    mixers = Random(f"dense mixer {seed}")
    head_rng = Random(f"dense head {seed}")
    nodes, layer_widths, layer_labels = [], [], []
    previous = tuple(range(n_inputs))
    for depth, width in enumerate(widths, 1):
        sources = previous
        first = n_inputs + len(nodes)
        generated = tuple(range(first, first + width))
        nodes.extend(
            DenseReceiver(
                sources, mixers.getrandbits(2 * len(sources)), midpoint_threshold(len(sources)),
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
        previous = generated

    first_vote = n_inputs + len(nodes)
    metadata = {
        "dense_widths": widths, "dense_composition": composition, "dense_head": False, "activation_init": "threshold",
    }
    if head == "dense-unary":
        votes_per_class = len(previous)
        unary_rng = Random(f"dense unary head {seed}")
        nodes.extend(Cell(unary_rng.getrandbits(2), (source,)) for source in previous * classes)
        metadata["output_head"] = head
    else:
        routes = _balanced_routes(range(previous[0], previous[-1] + 1), classes * votes_per_class, head_rng, 3)
        nodes.extend(Cell(head_rng.getrandbits(8), sources) for sources in routes)
    n_votes = classes * votes_per_class
    program = Program(n_inputs, tuple(nodes), tuple(range(first_vote, first_vote + n_votes)))
    return Model(
        program, classes, votes_per_class, tuple(layer_widths), layer_labels=(*layer_labels, "output"),
        metadata=metadata,
    )
