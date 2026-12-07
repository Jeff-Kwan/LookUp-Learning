"""Generic fixed-routing classifiers and executable model serialization."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

from .bitvectors import _require_int
from .program import Cell, Program


@dataclass(frozen=True)
class Model:
    """A Boolean program with equal-sized output populations in class order."""

    program: Program
    classes: int
    votes_per_class: int
    hidden_widths: tuple[int, ...] = ()
    pixel_threshold: int = 128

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
        outputs = self.program.outputs
        if len(outputs) != self.classes * self.votes_per_class:
            raise ValueError("program outputs must supply one population per class")
        if len(outputs) != len(set(outputs)):
            raise ValueError("each classification vote must use a distinct signal")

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
        return sum(signal >= self.program.n_inputs for signal in self._connected_signals())

    @property
    def disconnected_inputs(self) -> tuple[int, ...]:
        """Identify input bits with no graph path to an output vote."""
        connected = self._connected_signals()
        return tuple(index for index in range(self.program.n_inputs) if index not in connected)


def _balanced_routes(
    sources: range, n_children: int, rng: Random
) -> list[tuple[int, int, int]]:
    """Consume shuffled passes over the source layer, repairing partial triples."""
    routes: list[tuple[int, int, int]] = []
    partial: list[int] = []
    while len(routes) < n_children:
        permutation = list(sources)
        rng.shuffle(permutation)
        if len(permutation) >= 3 and partial:
            needed = 3 - len(partial)
            for index in range(needed):
                if permutation[index] in partial:
                    swap = next(
                        i for i in range(needed, len(permutation))
                        if permutation[i] not in partial
                    )
                    permutation[index], permutation[swap] = permutation[swap], permutation[index]
        for source in permutation:
            partial.append(source)
            if len(partial) == 3:
                a, b, c = partial
                routes.append((a, b, c))
                if len(routes) == n_children:
                    return routes
                partial = []
    return routes


def build_network(
    input_bits: int,
    hidden_widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
) -> Model:
    """Build a layered classifier with balanced, seeded source coverage.

    Routes are assigned backward, giving children already connected to an
    output the first pass over their source layer. This covers as many
    upstream signals as the reachable children and three input slots allow.
    """
    for name, value in (
        ("input_bits", input_bits), ("classes", classes), ("votes_per_class", votes_per_class), ("seed", seed)
    ):
        _require_int(value, name)
    widths = tuple(hidden_widths)
    for width in widths:
        _require_int(width, "hidden width")
    if input_bits < 1 or classes < 2 or votes_per_class < 1 or any(width < 1 for width in widths):
        raise ValueError("require positive input and layer dimensions and at least two classes")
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
        assigned = _balanced_routes(parents, len(child_order), rng)
        routes.update(zip(child_order, assigned, strict=True))
        active = {
            source for child, sources in zip(child_order, assigned, strict=True)
            if child in active for source in sources
        }
    cells = tuple(Cell(rng.randrange(256), routes[index]) for index in range(input_bits, start))
    return Model(Program(input_bits, cells, tuple(layers[-1])), classes, votes_per_class, widths)


def save_model(model: Model, path: str | Path) -> None:
    """Save the complete executable and encoding metadata as versioned JSON."""
    program = model.program
    payload = {
        "format": "lrp-classifier-v1",
        "input_bits": program.n_inputs,
        "input_encoding": {"kind": "uint8_threshold", "order": "row_major", "threshold": model.pixel_threshold},
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "cells": [[cell.table, *cell.sources] for cell in program.cells],
        "outputs": program.outputs,
    }
    Path(path).write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


def load_model(path: str | Path) -> Model:
    """Restore an executable classifier from version-one JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload["format"] != "lrp-classifier-v1":
        raise ValueError("unsupported model format")
    encoding = payload["input_encoding"]
    if encoding["kind"] != "uint8_threshold" or encoding["order"] != "row_major":
        raise ValueError("unsupported input encoding")
    cells = tuple(Cell(table, tuple(sources)) for table, *sources in payload["cells"])
    program = Program(payload["input_bits"], cells, tuple(payload["outputs"]))
    return Model(
        program, payload["classes"], payload["votes_per_class"],
        tuple(payload["hidden_widths"]), encoding["threshold"]
    )
