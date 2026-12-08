"""Boolean classifier architecture and executable model serialization."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import median
from types import MappingProxyType

from .bitvectors import _require_int
from .dense import DenseReceiver
from .program import Cell, CountBit, Node, Program, Threshold, Xor


def _freeze_metadata(value):
    """Snapshot JSON-compatible metadata as immutable mappings and tuples."""
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return MappingProxyType({key: _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_freeze_metadata, value))
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise TypeError("model metadata must contain string keys and scalar or sequence values")


def _json_metadata(value):
    if isinstance(value, Mapping):
        return {key: _json_metadata(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(map(_json_metadata, value))
    return value


@dataclass(frozen=True)
class Model:
    """A Boolean program with equal-sized output populations in class order."""

    program: Program
    classes: int
    votes_per_class: int
    hidden_widths: tuple[int, ...] = ()
    pixel_threshold: int = 128
    layer_labels: tuple[str, ...] = ()
    metadata: Mapping | None = field(default=None, hash=False)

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
        if self.metadata is not None:
            if not isinstance(self.metadata, Mapping):
                raise TypeError("model metadata must be a mapping")
            object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))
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
    if not values:
        return {}
    return {"min": min(values), "median": median(values), "mean": sum(values) / len(values), "max": max(values)}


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
    count_nodes = [cell for cell in program.cells if isinstance(cell, CountBit)]
    xor_nodes = [cell for cell in program.cells if isinstance(cell, Xor)]
    receivers = [cell for cell in program.cells if isinstance(cell, DenseReceiver)]
    fields = [1 << index for index in range(program.n_inputs)]
    input_paths = [1] * program.n_inputs
    depth = [0] * program.n_inputs
    lut_depth = [0] * program.n_inputs
    reconvergent = [False] * program.n_inputs
    fanout = [0] * (program.n_inputs + len(program.cells))
    for cell in program.cells:
        parents = tuple(dict.fromkeys(cell.sources))
        combined = 0
        converges = False
        for source in parents:
            converges |= bool(combined & fields[source])
            combined |= fields[source]
            fanout[source] += 1
        fields.append(combined)
        reconvergent.append(converges)
        input_paths.append(sum(input_paths[source] for source in parents))
        depth.append(1 + max(depth[source] for source in parents) if parents else 0)
        lut_depth.append(max((lut_depth[source] for source in parents), default=0) + isinstance(cell, (Cell, DenseReceiver)))

    def signal_summary(signals: Sequence[int]) -> dict:
        receptive_fields = [fields[signal].bit_count() for signal in signals]
        overlap = []
        for left, right in zip(signals, signals[len(signals) // 2:]):
            if left == right:
                continue
            union = (fields[left] | fields[right]).bit_count()
            if union:
                overlap.append((fields[left] & fields[right]).bit_count() / union)
        return {
            "width": len(signals),
            "structurally_active": sum(signal in connected for signal in signals),
            "receptive_fields": _distribution(receptive_fields),
            "mean_original_input_coverage": (
                sum(receptive_fields) / (len(signals) * program.n_inputs)
                if signals and program.n_inputs else 0.0
            ),
            "mean_paired_receptive_field_jaccard": sum(overlap) / len(overlap) if overlap else None,
            "fanout": _distribution([fanout[signal] for signal in signals]),
            "reconvergent_signals": sum(reconvergent[signal] for signal in signals),
            "structural_input_paths": _distribution([input_paths[signal] for signal in signals]),
            "signals_with_multiple_paths": sum(
                input_paths[signal] > extent for signal, extent in zip(signals, receptive_fields, strict=True)
            ),
            "max_sequential_depth": max((depth[signal] for signal in signals), default=0),
            "max_sequential_lut_depth": max((lut_depth[signal] for signal in signals), default=0),
        }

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
            **signal_summary(signals),
        })
        encodings: dict[tuple[int, ...], list[Threshold | CountBit | Xor]] = {}
        for signal in signals:
            cell = program.cells[signal - program.n_inputs]
            if isinstance(cell, (Threshold, CountBit)) or (
                isinstance(cell, Xor) and name.startswith("mix_") and name.endswith("_xor")
            ):
                encodings.setdefault(cell.sources, []).append(cell)
        if encodings:
            block = {
                "stage": name,
                **_group_statistics(program, tuple(encodings)),
                "encoded_dimensions": sum(map(len, encodings.values())),
            }
            threshold_sets = {
                tuple(cell.threshold for cell in nodes if isinstance(cell, Threshold))
                for nodes in encodings.values()
            } - {()}
            if threshold_sets:
                block["threshold_sets"] = sorted(threshold_sets)
            count_encodings = {
                (cell.encoding, cell.bit) for nodes in encodings.values()
                for cell in nodes if isinstance(cell, CountBit)
            }
            if count_encodings:
                block["count_encodings"] = sorted(count_encodings)
            blocks.append(block)
        start += width
    if model.layer_names == ("direct_votes",):
        blocks.append({"stage": "direct_votes", **_group_statistics(program, model.populations)})

    lut_routes = sum(len(cell.sources) for cell in lut_nodes)
    threshold_routes = sum(len(cell.sources) for cell in threshold_nodes)
    count_routes = sum(len(cell.sources) for cell in count_nodes)
    xor_routes = sum(len(cell.sources) for cell in xor_nodes)
    dense_routes = sum(len(cell.sources) for cell in receivers)
    routing_indices = lut_routes + threshold_routes + count_routes + xor_routes + dense_routes
    width_bits = max(0, len(fields) - 1).bit_length()
    truth_table_bits = sum(cell.parameter_bits for cell in lut_nodes) + sum(
        cell.adjustable_bits for cell in receivers
    )
    routing_bits = sum(cell.routing_bits for cell in lut_nodes)
    candidate_ports = sum(
        pair is not None for cell in lut_nodes for pair in cell.candidate_pairs
    )
    candidate_indices = 2 * candidate_ports
    states = model.metadata.get("state_signals", ()) if model.metadata is not None else ()
    return {
        "input_bits": program.n_inputs,
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "trainable_luts": len(lut_nodes),
        "lut_arities": dict(sorted(Counter(len(cell.sources) for cell in lut_nodes).items())),
        "parameter_bits": truth_table_bits + routing_bits,
        "truth_table_bits": truth_table_bits,
        "routing_bits": routing_bits,
        "optimizer_state_entries": truth_table_bits + routing_bits,
        "candidate_ports": candidate_ports,
        "fixed_aggregate_groups": len({cell.sources for cell in (*threshold_nodes, *count_nodes)}),
        "fixed_operations": len(threshold_nodes) + len(count_nodes) + len(xor_nodes),
        "fixed_thresholds": len(threshold_nodes),
        "fixed_count_bits": len(count_nodes),
        "fixed_xors": sum(bool(cell.sources) for cell in xor_nodes),
        "fixed_zeros": sum(not cell.sources for cell in xor_nodes),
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
        "count_bit_routing_indices": count_routes,
        "xor_routing_indices": xor_routes,
        "routing_indices": routing_indices,
        "routing_bits_fixed_width": routing_indices * width_bits,
        "selected_routing_indices": routing_indices,
        "selected_routing_storage_bits": routing_indices * width_bits,
        "candidate_routing_indices": candidate_indices,
        "candidate_routing_storage_bits": candidate_indices * width_bits,
        "layers": layers,
        "communication_states": [signal_summary(state) for state in states],
        "computational_depth": max(depth[signal] for signal in program.outputs),
        "sequential_lut_depth": max(lut_depth[signal] for signal in program.outputs),
        "reused_signals": sum(consumers > 1 for consumers in fanout),
        "dense_blocks": blocks,
        **({
            "dense_receivers": len(receivers),
            "dense_mixer_bits": 2 * dense_routes,
            "dense_activation_bits": sum(cell.activation_bits for cell in receivers),
            **({"centered_dense_receivers": sum(cell.centered_offset is not None for cell in receivers)}
               if any(cell.centered_offset is not None for cell in receivers) else {}),
            "dense_potential_dependencies": dense_routes,
            "dense_nonconstant_connections": sum(
                ((cell.mixer ^ (cell.mixer >> 1)) & ((1 << (2 * len(cell.sources))) // 3)).bit_count()
                for cell in receivers
            ),
            "stored_executable_bits": sum(cell.stored_bits for cell in receivers)
                + sum(cell.adjustable_bits for cell in lut_nodes),
            "frozen_executable_bits": sum(cell.stored_bits - cell.adjustable_bits for cell in receivers),
        } if receivers else {}),
        "vote_receptive_fields": _distribution([fields[signal].bit_count() for signal in program.outputs]),
        "class_receptive_fields": [_input_field(fields, group).bit_count() for group in model.populations],
    }


def model_to_payload(model: Model) -> dict:
    """Encode the executable and its metadata, without optimizer state."""
    program = model.program
    routed = any(isinstance(cell, Cell) and cell.candidate_pairs for cell in program.cells)
    extended = model.metadata is not None or any(isinstance(cell, (Xor, CountBit)) for cell in program.cells)
    legacy = not routed and not extended and not model.layer_labels and all(
        isinstance(cell, Cell) and len(cell.sources) == 3 for cell in program.cells
    )
    if any(isinstance(cell, DenseReceiver) for cell in program.cells):
        version = 5
    elif routed:
        version = 4
    elif extended:
        version = 3
    else:
        version = 1 if legacy else 2
    payload = {
        "format": f"lrp-classifier-v{version}",
        "input_bits": program.n_inputs,
        "input_encoding": {"kind": "uint8_threshold", "order": "row_major", "threshold": model.pixel_threshold},
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "cells": (
            [[cell.table, *cell.sources] for cell in program.cells] if legacy
            else [_encode_node(cell) for cell in program.cells]
        ),
        "outputs": program.outputs,
    }
    if not legacy:
        payload["layer_labels"] = model.layer_labels
    if model.metadata is not None:
        payload["metadata"] = _json_metadata(model.metadata)
    return payload


def save_model(model: Model, path: str | Path) -> None:
    """Save the complete executable and encoding metadata as versioned JSON."""
    Path(path).write_text(json.dumps(model_to_payload(model), separators=(",", ":")) + "\n", encoding="utf-8")


def _encode_node(cell: Node) -> list:
    if isinstance(cell, Cell):
        if cell.candidate_pairs:
            return ["routed_lut", cell.table, cell.sources, cell.candidate_pairs, cell.selectors, cell.routing_trainable]
        return ["lut", cell.table, *cell.sources]
    if isinstance(cell, Threshold):
        return ["threshold", cell.threshold, *cell.sources]
    if isinstance(cell, CountBit):
        return ["count", cell.encoding, cell.bit, *cell.sources]
    if isinstance(cell, DenseReceiver):
        fields = [cell.sources, hex(cell.mixer), hex(cell.activation), cell.train_mixer, cell.train_activation]
        if cell.centered_offset is not None:
            return ["dense_centered", *fields, cell.centered_offset]
        return ["dense", *fields]
    return ["xor", *cell.sources]


def _decode_node(row: list, *, version: int) -> Node:
    kind, *args = row
    if version >= 4 and kind == "routed_lut":
        table, sources, pairs, selectors, routing_trainable = args
        return Cell(table, sources, pairs, selectors, routing_trainable)
    if kind == "lut":
        return Cell(args[0], tuple(args[1:]))
    if kind == "threshold":
        return Threshold(tuple(args[1:]), args[0])
    if version >= 3 and kind == "count":
        return CountBit(tuple(args[2:]), args[1], args[0])
    if version >= 3 and kind == "xor":
        return Xor(tuple(args))
    if version >= 5 and kind in ("dense", "dense_centered"):
        if kind == "dense":
            sources, mixer, activation, train_mixer, train_activation = args
            offset = None
        else:
            sources, mixer, activation, train_mixer, train_activation, offset = args
            _require_int(offset, "centered receiver offset")
        return DenseReceiver(tuple(sources), int(mixer, 16), int(activation, 16), train_mixer, train_activation, offset)
    raise ValueError(f"unsupported cell kind {kind!r}")


def model_from_payload(payload: Mapping) -> Model:
    """Restore a model from a decoded versioned executable payload."""
    formats = {f"lrp-classifier-v{version}": version for version in range(1, 6)}
    version = formats.get(payload["format"])
    if version is None:
        raise ValueError("unsupported model format")
    encoding = payload["input_encoding"]
    if encoding["kind"] != "uint8_threshold" or encoding["order"] != "row_major":
        raise ValueError("unsupported input encoding")
    if version == 1:
        cells = tuple(Cell(table, tuple(sources)) for table, *sources in payload["cells"])
    else:
        cells = tuple(_decode_node(row, version=version) for row in payload["cells"])
    program = Program(payload["input_bits"], cells, tuple(payload["outputs"]))
    return Model(
        program, payload["classes"], payload["votes_per_class"],
        tuple(payload["hidden_widths"]), encoding["threshold"], tuple(payload.get("layer_labels", ())),
        payload.get("metadata") if version >= 3 else None,
    )



def load_model(path: str | Path) -> Model:
    """Restore a versioned executable, including legacy LUT or threshold models."""
    return model_from_payload(json.loads(Path(path).read_text(encoding="utf-8")))
