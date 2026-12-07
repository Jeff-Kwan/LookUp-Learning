"""Generic fixed-routing classifiers and executable model serialization."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
from random import Random

from .bitvectors import _require_int
from .program import Cell, Program, Threshold


@dataclass(frozen=True)
class Model:
    """A Boolean program with equal-sized output populations in class order."""

    program: Program
    classes: int
    votes_per_class: int
    hidden_widths: tuple[int, ...] = ()
    pixel_threshold: int = 128
    layer_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("classes", "votes_per_class", "pixel_threshold"):
            _require_int(getattr(self, name), name)
        if self.classes < 2 or self.votes_per_class < 1:
            raise ValueError("a classifier requires at least two classes and one vote per class")
        if not 0 <= self.pixel_threshold <= 255:
            raise ValueError("pixel_threshold must fit in an unsigned byte")
        widths = tuple(self.hidden_widths)
        for width in widths:
            _require_int(width, "hidden width")
            if width < 1:
                raise ValueError("hidden widths must be positive")
        object.__setattr__(self, "hidden_widths", widths)
        labels = tuple(self.layer_labels)
        if labels and (
            len(labels) != len(widths) + 1
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("layer labels must name each layer once")
        object.__setattr__(self, "layer_labels", labels)
        outputs = self.program.outputs
        if len(outputs) != self.classes * self.votes_per_class:
            raise ValueError("program outputs must supply one population per class")
        if len(outputs) != len(set(outputs)):
            raise ValueError("each classification vote must use a distinct signal")

    @property
    def layer_widths(self) -> tuple[int, ...]:
        """Node counts in contiguous executable layers, including the output stage."""
        return (*self.hidden_widths, len(self.program.outputs))

    @property
    def layer_names(self) -> tuple[str, ...]:
        return self.layer_labels or (*(
            f"hidden_{index}" for index in range(1, len(self.hidden_widths) + 1)
        ), "output")

    @property
    def populations(self) -> tuple[tuple[int, ...], ...]:
        """Return contiguous groups of output signals in class order."""
        outputs = self.program.outputs
        k = self.votes_per_class
        return tuple(outputs[start:start + k] for start in range(0, len(outputs), k))

    def _connected_signals(self) -> set[int]:
        program = self.program
        connected = set(program.outputs)
        for index in range(len(program.cells) - 1, -1, -1):
            if index + program.n_inputs in connected:
                connected.update(program.cells[index].sources)
        return connected

    @property
    def structurally_active_cells(self) -> int:
        """Count LUT cells with a graph path to at least one output vote."""
        return len(self._connected_signals().intersection(self.program.trainable_signals))

    @property
    def disconnected_inputs(self) -> tuple[int, ...]:
        """Identify input bits with no graph path to an output vote."""
        connected = self._connected_signals()
        return tuple(index for index in range(self.program.n_inputs) if index not in connected)


def _balanced_routes(
    sources: range, n_children: int, rng: Random, arity: int = 3
) -> list[tuple[int, ...]]:
    """Consume shuffled passes, repairing partially filled rows to avoid duplicates."""
    if len(sources) < arity and arity > 3:
        # A fixed cyclic traversal covers every source in each row and balances
        # repeated slots when there are fewer source signals than input slots.
        permutation = list(sources)
        rng.shuffle(permutation)
        return [
            tuple(permutation[(start + slot) % len(sources)] for slot in range(arity))
            for start in range(0, n_children * arity, arity)
        ]
    routes: list[tuple[int, ...]] = []
    partial: list[int] = []
    while len(routes) < n_children:
        permutation = list(sources)
        rng.shuffle(permutation)
        if len(permutation) >= arity and partial:
            needed = arity - len(partial)
            for index in range(needed):
                if permutation[index] in partial:
                    swap = next(
                        i for i in range(needed, len(permutation))
                        if permutation[i] not in partial
                    )
                    permutation[index], permutation[swap] = permutation[swap], permutation[index]
        for source in permutation:
            partial.append(source)
            if len(partial) == arity:
                routes.append(tuple(partial))
                if len(routes) == n_children:
                    return routes
                partial = []
    return routes


def _check_arity(arity: int) -> None:
    _require_int(arity, "arity")
    if not 1 <= arity <= 6:
        raise ValueError("arity must be between one and six")


def _check_dimensions(input_bits: int, classes: int, votes_per_class: int, seed: int) -> None:
    for name, value in (
        ("input_bits", input_bits), ("classes", classes), ("votes_per_class", votes_per_class), ("seed", seed)
    ):
        _require_int(value, name)
    if input_bits < 1 or classes < 2 or votes_per_class < 1:
        raise ValueError("require positive input and vote counts and at least two classes")


def build_network(
    input_bits: int,
    hidden_widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    arity: int = 3,
    head_arity: int | None = None,
) -> Model:
    """Build a layered classifier with balanced, seeded source coverage.

    Routes are assigned backward, giving children already connected to an
    output the first pass over their source layer. This covers as many
    upstream signals as the reachable children and their input slots allow.
    By default the classification head uses the same arity as the hidden layers.
    """
    _check_dimensions(input_bits, classes, votes_per_class, seed)
    _check_arity(arity)
    head_arity = arity if head_arity is None else head_arity
    _check_arity(head_arity)
    widths = tuple(hidden_widths)
    for width in widths:
        _require_int(width, "hidden width")
    if any(width < 1 for width in widths):
        raise ValueError("hidden widths must be positive")
    layers = []
    start = 0
    for width in (input_bits, *widths, classes * votes_per_class):
        layers.append(range(start, start + width))
        start += width
    routes = {}
    active = set(layers[-1])
    rng = Random(seed)
    for parents, children in reversed(tuple(zip(layers, layers[1:]))):
        child_order = list(children)
        rng.shuffle(child_order)
        child_order.sort(key=lambda index: index not in active)
        layer_arity = head_arity if children == layers[-1] else arity
        assigned = _balanced_routes(parents, len(child_order), rng, layer_arity)
        routes.update(zip(child_order, assigned, strict=True))
        active = {
            source for child, sources in zip(child_order, assigned, strict=True)
            if child in active for source in sources
        }
    ordered_routes = (routes[index] for index in range(input_bits, start))
    cells = tuple(Cell(rng.randrange(1 << (1 << len(sources))), sources) for sources in ordered_routes)
    return Model(Program(input_bits, cells, tuple(layers[-1])), classes, votes_per_class, widths)


def _input_field(fields: list[int], sources: Sequence[int]) -> int:
    combined = 0
    for source in sources:
        combined |= fields[source]
    return combined


def _distribution(values: Sequence[int]) -> dict:
    return {"min": min(values), "mean": sum(values) / len(values), "max": max(values)} if values else {}


def _group_statistics(program: Program, groups: Sequence[tuple[int, ...]]) -> dict:
    """Summarize how the trainable contributions partition each input embedding."""
    arities: Counter[int] = Counter()
    shared_pairs: Counter[tuple[int, int]] = Counter()
    coverage = []
    all_coordinates = set()
    for group in groups:
        coordinates = set()
        for signal in group:
            offset = signal - program.n_inputs
            if offset >= 0 and isinstance(program.cells[offset], Cell):
                sources = program.cells[offset].sources
            else:
                sources = (signal,)
            coordinates.update(sources)
            arities[len(sources)] += 1
            shared_pairs.update(combinations(sorted(set(sources)), 2))
        coverage.append(len(coordinates))
        all_coordinates.update(coordinates)
    opportunities = sum(shared_pairs.values()) * (len(groups) - 1)
    overlap = sum(count * (count - 1) for count in shared_pairs.values())
    return {
        "approximation_units": len(groups),
        "input_dimensions": len(all_coordinates),
        "contributions": sum(arities.values()),
        "group_arities": dict(sorted(arities.items())),
        "input_coverage_per_unit": _distribution(coverage),
        "co_grouped_pair_overlap": overlap / opportunities if opportunities else None,
    }


def architecture_summary(model: Model) -> dict:
    """Account for executable parameters, fixed encoding, and structural input reach."""
    program = model.program
    connected = model._connected_signals()
    lut_nodes = [cell for cell in program.cells if isinstance(cell, Cell)]
    threshold_nodes = [cell for cell in program.cells if isinstance(cell, Threshold)]
    fields = [1 << index for index in range(program.n_inputs)]
    for cell in program.cells:
        fields.append(_input_field(fields, cell.sources))
    layers = []
    blocks = []
    start = program.n_inputs
    if sum(model.layer_widths) == len(program.cells):
        layer_layout = zip(model.layer_names, model.layer_widths, strict=True)
    else:
        layer_layout = (("program", len(program.cells)),)
    for name, width in layer_layout:
        signals = range(start, start + width)
        layers.append({
            "name": name,
            "width": width,
            "structurally_active": sum(signal in connected for signal in signals),
            "receptive_fields": _distribution([fields[signal].bit_count() for signal in signals]),
        })
        encodings: dict[tuple[int, ...], list[int]] = {}
        for signal in signals:
            cell = program.cells[signal - program.n_inputs]
            if isinstance(cell, Threshold):
                encodings.setdefault(cell.sources, []).append(cell.threshold)
        if encodings:
            blocks.append({
                "stage": name,
                **_group_statistics(program, tuple(encodings)),
                "encoded_dimensions": sum(map(len, encodings.values())),
                "threshold_sets": sorted({tuple(values) for values in encodings.values()}),
            })
        start += width
    if model.layer_names == ("direct_votes",):
        blocks.append({"stage": "direct_votes", **_group_statistics(program, model.populations)})

    lut_routes = sum(len(cell.sources) for cell in lut_nodes)
    threshold_routes = sum(len(cell.sources) for cell in threshold_nodes)
    routing_indices = lut_routes + threshold_routes
    return {
        "input_bits": program.n_inputs,
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "trainable_luts": len(lut_nodes),
        "lut_arities": dict(sorted(Counter(len(cell.sources) for cell in lut_nodes).items())),
        "parameter_bits": sum(cell.parameter_bits for cell in lut_nodes),
        "fixed_aggregate_groups": len({cell.sources for cell in threshold_nodes}),
        "fixed_thresholds": len(threshold_nodes),
        "class_aggregates": model.classes,
        "intermediate_signals": len(program.cells) - sum(signal >= program.n_inputs for signal in program.outputs),
        "structurally_active_cells": len(connected.intersection(program.trainable_signals)),
        "structurally_active_thresholds": sum(
            signal in connected for signal, node in enumerate(program.cells, program.n_inputs)
            if isinstance(node, Threshold)
        ),
        "disconnected_inputs": [index for index in range(program.n_inputs) if index not in connected],
        "lut_routing_indices": lut_routes,
        "threshold_routing_indices": threshold_routes,
        "routing_indices": routing_indices,
        "routing_bits_fixed_width": routing_indices * max(0, len(fields) - 1).bit_length(),
        "layers": layers,
        "dense_blocks": blocks,
        "vote_receptive_fields": _distribution([fields[signal].bit_count() for signal in program.outputs]),
        "class_receptive_fields": [_input_field(fields, group).bit_count() for group in model.populations],
    }


def save_model(model: Model, path: str | Path) -> None:
    """Save the complete executable and encoding metadata as versioned JSON."""
    program = model.program
    legacy = not model.layer_labels and all(
        isinstance(cell, Cell) and len(cell.sources) == 3 for cell in program.cells
    )
    payload = {
        "format": "lrp-classifier-v1" if legacy else "lrp-classifier-v2",
        "input_bits": program.n_inputs,
        "input_encoding": {"kind": "uint8_threshold", "order": "row_major", "threshold": model.pixel_threshold},
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "cells": (
            [[cell.table, *cell.sources] for cell in program.cells] if legacy
            else [
                ["lut", cell.table, *cell.sources] if isinstance(cell, Cell)
                else ["threshold", cell.threshold, *cell.sources]
                for cell in program.cells
            ]
        ),
        "outputs": program.outputs,
    }
    if not legacy:
        payload["layer_labels"] = model.layer_labels
    Path(path).write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def load_model(path: str | Path) -> Model:
    """Restore a version-one LUT-3 or version-two mixed executable."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    version = payload["format"]
    if version not in {"lrp-classifier-v1", "lrp-classifier-v2"}:
        raise ValueError("unsupported model format")
    encoding = payload["input_encoding"]
    if encoding["kind"] != "uint8_threshold" or encoding["order"] != "row_major":
        raise ValueError("unsupported input encoding")
    if version == "lrp-classifier-v1":
        cells = tuple(Cell(table, tuple(sources)) for table, *sources in payload["cells"])
    else:
        nodes = []
        for kind, value, *sources in payload["cells"]:
            if kind == "lut":
                nodes.append(Cell(value, tuple(sources)))
            elif kind == "threshold":
                nodes.append(Threshold(tuple(sources), value))
            else:
                raise ValueError(f"unsupported cell kind {kind!r}")
        cells = tuple(nodes)
    program = Program(payload["input_bits"], cells, tuple(payload["outputs"]))
    return Model(
        program, payload["classes"], payload["votes_per_class"],
        tuple(payload["hidden_widths"]), encoding["threshold"], tuple(payload.get("layer_labels", ()))
    )
