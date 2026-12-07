"""Fixed sparse, grouped, butterfly, and reversible communication bodies."""

from collections import Counter
from collections.abc import Sequence
from math import prod
from random import Random
from statistics import median

from .architecture import Model, _balanced_routes, _check_arity, _check_dimensions
from .bitvectors import _require_int, _validate_signal, batch_mask
from .lut import _eval_lut_variable
from .program import Cell, Program, Xor, forward


def _butterfly_groups(radices: tuple[int, ...], stage: int) -> list[tuple[int, ...]]:
    digit = stage % len(radices)
    stride = prod(radices[:digit])
    count = radices[digit]
    span = stride * count
    return [
        tuple(start + offset + index * stride for index in range(count))
        for start in range(0, prod(radices), span)
        for offset in range(stride)
    ]


def _random_groups(width: int, arity: int, rng: Random) -> list[tuple[int, ...]]:
    coordinates = list(range(width))
    rng.shuffle(coordinates)
    return [tuple(coordinates[start:start + arity]) for start in range(0, width, arity)]


def _group_routes(state: tuple[int, ...], groups: Sequence[tuple[int, ...]]):
    routes = [()] * len(state)
    own_slots = [0] * len(state)
    for group in groups:
        sources = tuple(state[coordinate] for coordinate in group)
        for slot, coordinate in enumerate(group):
            routes[coordinate] = sources
            own_slots[coordinate] = slot
    return routes, own_slots


def _identity_table(arity: int, slot: int) -> int:
    return sum(1 << pattern for pattern in range(1 << arity) if pattern & (1 << slot))


def _couple(
    state: tuple[int, ...],
    cells: list[Cell | Xor],
    input_bits: int,
    groups: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    rng: Random,
    identity: bool,
) -> tuple[tuple[int, ...], int]:
    """Apply one half-coupling, preserving the conditioning signals by alias."""
    corrections = []
    for conditioning, changing in groups:
        sources = tuple(state[coord] for coord in conditioning)
        for coord in changing:
            table = rng.randrange(1 << (1 << len(sources)))
            corrections.append((coord, input_bits + len(cells)))
            cells.append(Cell(0 if identity else table, sources))

    updated = list(state)
    for coord, correction in corrections:
        updated[coord] = input_bits + len(cells)
        cells.append(Xor((state[coord], correction)))
    return tuple(updated), len(corrections)


def build_communication(
    input_bits: int,
    radices: Sequence[int],
    stages: int,
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    topology: str = "independent",
    reversible: bool = False,
    initialization: str = "random",
    retain: bool = False,
    head_arity: int = 3,
    shuffle_inputs: bool = False,
) -> Model:
    """Build fixed communication with a class head over the final exposed state.

    The product of the mixed radices sets width. Extra stages cycle through
    the schedule. Retention leaves the original image bits visible to every
    later independent stage and to the head. Optional input shuffling only
    reassigns the real input aliases; padding stays at the end.
    """
    _check_dimensions(input_bits, classes, votes_per_class, seed)
    _check_arity(head_arity)
    _require_int(stages, "stages")
    radices = tuple(radices)
    if not radices or stages < 1:
        raise ValueError("provide at least one radix and one communication stage")
    for radix in radices:
        _check_arity(radix)
        if radix < 2:
            raise ValueError("communication radices must be at least two")
    width = prod(radices)
    if width < input_bits:
        raise ValueError("embedding width must preserve every original input")
    if topology not in {"independent", "grouped", "butterfly"}:
        raise ValueError("topology must be independent, grouped, or butterfly")
    if initialization not in {"random", "identity"}:
        raise ValueError("initialization must be random or identity")
    if topology == "independent" and (reversible or initialization == "identity"):
        raise ValueError("reversible and identity controls require grouped connectivity")
    if retain and topology != "independent":
        raise ValueError("retention uses independent routing over the enlarged embedding")

    route_rng = Random(seed)
    table_rng = Random(seed + 1)
    identity = initialization == "identity"
    padding = width - input_bits
    cells: list[Cell | Xor] = [Xor(()) for _ in range(padding)]
    widths = [padding] if padding else []
    labels = ["padding"] if padding else []
    coordinates = list(range(input_bits))
    if shuffle_inputs:
        Random(seed + 4).shuffle(coordinates)
    original = tuple(coordinates)
    state = (*original, *range(input_bits, width))
    states = [state]

    for index in range(stages):
        arity = radices[index % len(radices)]
        if topology == "independent":
            routes = _balanced_routes(state, width, route_rng, arity)
        else:
            groups = (_butterfly_groups(radices, index) if topology == "butterfly"
                      else _random_groups(width, arity, route_rng))
            if reversible:
                split = arity // 2
                parts = [(group[:split], group[split:]) for group in groups]
                for half, coupling in enumerate((parts, [(b, a) for a, b in parts]), start=1):
                    state, count = _couple(state, cells, input_bits, coupling, table_rng, identity)
                    states.append(state)
                    widths.extend((count, count))
                    labels.extend((f"stage_{index + 1}_correction_{half}", f"stage_{index + 1}_xor_{half}"))
                continue
            routes, own_slots = _group_routes(state, groups)

        first = input_bits + len(cells)
        for coord, route in enumerate(routes):
            table = table_rng.randrange(1 << (1 << arity))
            if identity:
                table = _identity_table(arity, own_slots[coord])
            cells.append(Cell(table, route))
        state = tuple(range(first, first + width))
        if retain:
            state = original + state
        states.append(state)
        widths.append(width)
        labels.append(f"stage_{index + 1}")

    head_routes = _balanced_routes(state, classes * votes_per_class, Random(seed + 2), head_arity)
    head_rng = Random(seed + 3)
    first_head = input_bits + len(cells)
    cells.extend(Cell(head_rng.randrange(1 << (1 << head_arity)), route) for route in head_routes)
    outputs = tuple(range(first_head, input_bits + len(cells)))
    return Model(
        Program(input_bits, tuple(cells), outputs), classes, votes_per_class, tuple(widths),
        layer_labels=(*labels, "output"),
        metadata={
            "topology": topology,
            "radices": radices,
            "stages": stages,
            "reversible": reversible,
            "initialization": initialization,
            "retain": retain,
            "padding": padding,
            "state_signals": tuple(states),
            **({"shuffle_inputs": True} if shuffle_inputs else {}),
        },
    )


def inverse_body(
    model: Model,
    packed_embedding: Sequence[int],
    batch_size: int,
    *,
    subround: int | None = None,
) -> tuple[int, ...]:
    """Invert a saved reversible body from any completed coupling subround."""
    if not model.metadata or not model.metadata.get("reversible"):
        raise ValueError("inverse requires a reversible communication model")
    states = model.metadata["state_signals"]
    if subround is None:
        subround = len(states) - 1
    _require_int(subround, "subround")
    if not 0 <= subround < len(states):
        raise ValueError("subround is outside the saved coupling schedule")
    values = tuple(packed_embedding)
    size = len(states[subround])
    if len(values) != size:
        raise ValueError(f"expected {size} embedding coordinates")
    mask = batch_mask(batch_size)
    for value in values:
        _validate_signal(value, mask, "embedding signal")

    program = model.program
    for index in range(subround, 0, -1):
        before, after = states[index - 1:index + 1]
        output = dict(zip(after, values, strict=True))
        reconstructed = []
        for previous, signal in zip(before, after, strict=True):
            value = output[signal]
            if signal != previous:
                gate = program.cells[signal - program.n_inputs]
                if not isinstance(gate, Xor) or len(gate.sources) != 2 or gate.sources[0] != previous:
                    raise ValueError("saved coupling does not have the required XOR route")
                correction = program.cells[gate.sources[1] - program.n_inputs]
                if not isinstance(correction, Cell) or any(source not in output for source in correction.sources):
                    raise ValueError("saved correction does not depend only on the unchanged register")
                value ^= _eval_lut_variable(correction.table, tuple(output[s] for s in correction.sources), mask)
            reconstructed.append(value)
        values = tuple(reconstructed)
    return values


def verify_reconstruction(model: Model, inputs: Sequence[int], batch_size: int) -> int:
    """Count examples reconstructed from the final reversible body embedding."""
    if not model.metadata or not model.metadata.get("reversible"):
        raise ValueError("reconstruction requires a reversible communication model")
    trace = forward(model.program, inputs, batch_size)
    states = model.metadata["state_signals"]
    actual = inverse_body(model, tuple(trace[index] for index in states[-1]), batch_size)
    mismatches = 0
    for value, index in zip(actual, states[0], strict=True):
        mismatches |= value ^ trace[index]
    return batch_size - mismatches.bit_count()


def _summarize(values: Sequence[int]) -> dict:
    return {
        "min": min(values), "median": median(values),
        "mean": sum(values) / len(values), "max": max(values),
    }


def communication_summary(model: Model) -> dict:
    """Report embedding-level structural reach and computation reuse."""
    metadata = model.metadata
    if not metadata or not metadata.get("state_signals"):
        return {}
    program = model.program
    original = program.n_inputs
    fanout = Counter()
    reachable = [1 << coord for coord in range(original)]
    paths = [1] * original
    depth = [0] * original
    for cell in program.cells:
        distinct_sources = tuple(dict.fromkeys(cell.sources))
        fanout.update(distinct_sources)
        bits = 0
        for source in distinct_sources:
            bits |= reachable[source]
        reachable.append(bits)
        paths.append(sum(paths[source] for source in distinct_sources))
        depth.append(1 + max((depth[source] for source in distinct_sources), default=-1))
    active = model._connected_signals()

    stride = 2 if metadata["reversible"] else 1
    states = (*metadata["state_signals"][::stride], program.outputs)
    stages = []
    for index, state in enumerate(states):
        fields = [reachable[signal].bit_count() for signal in state]
        route_counts = [paths[signal] for signal in state]
        sampled_similarity = []
        if len(state) > 1:
            rng = Random(index)
            for _ in range(min(64, len(state) * (len(state) - 1) // 2)):
                first, second = rng.sample(state, 2)
                a, b = reachable[first], reachable[second]
                if a | b:
                    sampled_similarity.append((a & b).bit_count() / (a | b).bit_count())
        stages.append({
            "stage": "head" if index == len(states) - 1 else index,
            "embedding_width": len(state),
            "structurally_active_coordinates": sum(signal in active for signal in state),
            "structural_receptive_fields": _summarize(fields),
            "mean_original_pixel_coverage": sum(fields) / (original * len(state)),
            "structural_paths": _summarize(route_counts),
            "paths_per_reachable_input": sum(route_counts) / max(1, sum(fields)),
            "reconvergent_signal_fraction": sum(a > b for a, b in zip(route_counts, fields, strict=True)) / len(state),
            "fanout": _summarize([fanout[signal] for signal in state]),
            "sampled_dependency_jaccard": (sum(sampled_similarity) / len(sampled_similarity)
                                           if sampled_similarity else None),
            "depth": max(depth[signal] for signal in state),
        })
    return {
        "topology": metadata["topology"],
        "radices": metadata["radices"],
        "communication_stages": metadata["stages"],
        "coupling_subrounds": 2 * metadata["stages"] if metadata["reversible"] else 0,
        "reversible": metadata["reversible"],
        "initialization": metadata["initialization"],
        "retained_input_aliases_per_stage": original if metadata["retain"] else 0,
        "padding": metadata["padding"],
        **({"shuffle_inputs": True} if metadata.get("shuffle_inputs") else {}),
        "sequential_computational_depth": max(depth[index] for index in program.outputs),
        "embedding_stages": stages,
    }
