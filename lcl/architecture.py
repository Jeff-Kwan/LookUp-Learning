"""Dense programmable architecture, exact initialization and model serialization."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random

from .bitvectors import _require_int
from .dense import DenseReceiver
from .program import Cell, Program

_FORMAT = "lcl-classifier-v1"
_STEP12_FORMAT = "lrp-classifier-v5"
_SHORTCUTS = ("xor", "count_additive")
_CONNECTIVITY = ("sequential", "accumulating", *_SHORTCUTS)


@dataclass(frozen=True)
class Model:
    """Dense receiver banks followed by a unary count projection."""

    program: Program
    classes: int
    hidden_widths: tuple[int, ...]
    pixel_threshold: int = 128
    connectivity: str = "sequential"

    def __post_init__(self) -> None:
        _require_int(self.classes, "classes")
        _require_int(self.pixel_threshold, "pixel_threshold")
        if self.classes < 2 or not 0 <= self.pixel_threshold <= 255:
            raise ValueError("a classifier requires at least two classes and a byte threshold")
        if self.connectivity not in _CONNECTIVITY:
            raise ValueError("unknown bank connectivity")
        widths = _widths(self.hidden_widths)
        object.__setattr__(self, "hidden_widths", widths)

        previous = tuple(range(self.program.n_inputs))
        cursor = 0
        for layer, width in enumerate(widths):
            start = self.program.n_inputs + cursor
            sources = (tuple(range(self.program.n_inputs, start))
                       if layer and self.connectivity == "accumulating" else previous)
            bank = self.program.cells[cursor:cursor + width]
            if len(bank) != width or any(not isinstance(cell, DenseReceiver) or cell.sources != sources
                                         for cell in bank):
                raise ValueError("receiver inputs must match the declared bank connectivity")
            kind = self.connectivity if layer and self.connectivity in _SHORTCUTS else None
            if kind is not None and len(previous) != width:
                raise ValueError("fixed shortcuts require equal bank widths")
            shortcuts = previous if kind is not None else (None,) * width
            if any(cell.shortcut != shortcut or cell.shortcut_kind != kind
                   for cell, shortcut in zip(bank, shortcuts, strict=True)):
                raise ValueError("receiver shortcuts must match the declared bank connectivity")
            if len({(cell.train_mixer, cell.train_activation) for cell in bank}) != 1:
                raise ValueError("all receivers in a layer must train the same families")
            previous = tuple(range(start, start + width))
            cursor += width

        cells = self.program.cells[cursor:]
        first = self.program.n_inputs + cursor
        sources = previous * self.classes
        if len(cells) != len(sources) or any(
            not isinstance(cell, Cell) or cell.sources != (source,)
            for cell, source in zip(cells, sources, strict=True)
        ):
            raise ValueError("the output projection must read every final feature once per class")
        if self.program.outputs != tuple(range(first, first + len(cells))):
            raise ValueError("all and only output contributions must be returned in class order")

    @property
    def votes_per_class(self) -> int:
        return self.hidden_widths[-1]

    @property
    def populations(self) -> tuple[tuple[int, ...], ...]:
        outputs = self.program.outputs
        width = self.votes_per_class
        return tuple(outputs[start:start + width] for start in range(0, len(outputs), width))


def _widths(values: Sequence[int]) -> tuple[int, ...]:
    widths = tuple(values)
    if not widths or any(type(width) is not int or width < 1 for width in widths):
        raise ValueError("provide at least one positive integer hidden width")
    return widths


def midpoint_threshold(fan_in: int) -> int:
    """Return the ordinary receiving table for the initial midpoint threshold."""
    midpoint = (fan_in + 1) // 2
    return ((1 << (fan_in + 1)) - 1) ^ ((1 << midpoint) - 1)


def _receiving_table(fan_in, receiving_init, random, transition_probability):
    if receiving_init == "threshold":
        return midpoint_threshold(fan_in)
    if receiving_init == "random":
        return random.getrandbits(fan_in + 1)
    if receiving_init == "parity":
        return sum(1 << k for k in range(1, fan_in + 1, 2))
    bit = random.getrandbits(1)
    table = bit
    for count in range(1, fan_in + 1):
        bit ^= random.random() < transition_probability
        table |= bit << count
    return table


def _identity_table(fan_in, lower, background, random):
    """Keep the two occupied addresses at 0 and 1 under any background."""
    table = _receiving_table(fan_in, background, random, None)
    if background == "parity" and lower % 2:
        table ^= (1 << (fan_in + 1)) - 1
    return (table & ~(1 << lower)) | (1 << (lower + 1))


def build_programmable_classifier(
    n_inputs: int, hidden_widths: Sequence[int], classes: int, seed: int, *,
    train_mixer: bool = True, train_activation: bool = True, initialization: str = "random",
    receiving_init: str = "threshold", transition_probability: float | None = None,
    identity_background: str = "threshold", later_receiving_init: str | None = None,
    connectivity: str = "sequential",
) -> Model:
    """Initialize programmable count-LUT layers with editable receiving tables.

    With identity initialization, each later output starts by copying its
    matching preceding feature. Its other unary contributions are constant.
    Unoccupied addresses use the chosen identity background. Later random
    banks can select their own receiving initializer without changing the
    first bank or output head.
    Accumulating banks read prior hidden outputs only. Residual variants add
    a fixed shortcut in the receiving count or XOR it with the correction.
    """
    _require_int(n_inputs, "n_inputs")
    _require_int(classes, "classes")
    _require_int(seed, "seed")
    if n_inputs < 1 or classes < 2:
        raise ValueError("require positive input width and at least two classes")
    widths = _widths(hidden_widths)
    if initialization not in ("random", "identity"):
        raise ValueError("initialization must be random or identity")
    if connectivity not in _CONNECTIVITY:
        raise ValueError("unknown bank connectivity")
    if (initialization == "identity" or connectivity in _SHORTCUTS) and len(set(widths)) > 1:
        raise ValueError("identity initialization and fixed shortcuts require matching hidden widths")
    if identity_background not in ("threshold", "random", "parity"):
        raise ValueError("choose threshold, random, or parity for the identity background")
    if initialization != "identity" and identity_background != "threshold":
        raise ValueError("a latent background requires identity initialization")
    if initialization == "identity" and later_receiving_init is not None:
        raise ValueError("choose an identity background for later identity banks")
    receiving_families = ("threshold", "random", "parity", "runs")
    if receiving_init not in receiving_families or (later_receiving_init is not None
                                                      and later_receiving_init not in receiving_families):
        raise ValueError("choose threshold, random, parity, or runs for receiving LUTs")
    if "runs" in (receiving_init, later_receiving_init):
        if transition_probability is None or not 0 < transition_probability <= 1:
            raise ValueError("random runs require a transition probability in (0, 1]")
    elif transition_probability is not None:
        raise ValueError("transition probability is only used for random runs")

    mixers = Random(f"dense mixer {seed}")
    constants = Random(f"dense identity constants {seed}")
    output = Random(f"dense unary head {seed}")
    receivers = Random(f"dense receiving LUTs {seed}")
    latent = Random(f"dense latent identity LUTs {seed}")
    cells = []
    previous = tuple(range(n_inputs))
    for layer, width in enumerate(widths):
        first = n_inputs + len(cells)
        sources = tuple(range(n_inputs, first)) if layer and connectivity == "accumulating" else previous
        fan_in = len(sources)
        kind = connectivity if layer and connectivity in _SHORTCUTS else None
        count_fan_in = fan_in + (kind == "count_additive")
        for receiver in range(width):
            if layer and initialization == "identity":
                ones = (count_fan_in + 1) // 2 - 1
                mixer = 0
                positions = range(fan_in)
                if kind is None:
                    diagonal = fan_in - len(previous) + receiver
                    positions = [source for source in positions if source != diagonal]
                    mixer = 2 << (2 * diagonal)
                mixer |= sum(3 << (2 * source) for source in constants.sample(positions, ones))
                table = _identity_table(count_fan_in, ones, identity_background, latent)
            else:
                mixer = mixers.getrandbits(2 * fan_in)
                family = later_receiving_init if layer and later_receiving_init is not None else receiving_init
                table = _receiving_table(count_fan_in, family, receivers, transition_probability)
            shortcut = previous[receiver] if kind is not None else None
            cells.append(DenseReceiver(sources, mixer, table, train_mixer, train_activation, shortcut, kind))
        previous = tuple(range(first, first + width))
    first_vote = n_inputs + len(cells)
    cells.extend(Cell(output.getrandbits(2), (source,)) for source in previous * classes)
    program = Program(n_inputs, tuple(cells), tuple(range(first_vote, n_inputs + len(cells))))
    return Model(program, classes, widths, connectivity=connectivity)


def architecture_summary(model: Model) -> dict:
    """Count stored and adjustable entries by layer and parameter family."""
    program = model.program
    banks = []
    start = 0
    for width in model.hidden_widths:
        bank = program.cells[start:start + width]
        receiver = bank[0]
        summary = {
            "input_width": len(receiver.sources), "width": width,
            "mixer_entries": width * receiver.mixer_bits,
            "receiving_entries": width * receiver.activation_bits,
            "train_mixer": receiver.train_mixer, "train_receiving_lut": receiver.train_activation,
        }
        if model.connectivity != "sequential":
            summary["fixed_shortcuts"] = width if receiver.shortcut is not None else 0
            summary["count_fan_in"] = receiver.activation_bits - 1
        banks.append(summary)
        start += width
    output_entries = 2 * len(program.outputs)
    summary = {
        "input_bits": program.n_inputs, "classes": model.classes, "count_range": [0, model.votes_per_class],
        "hidden_banks": banks, "output_entries": output_entries,
        "stored_entries": sum(cell.stored_bits if isinstance(cell, DenseReceiver) else cell.adjustable_bits
                              for cell in program.cells),
        "adjustable_entries": sum(cell.adjustable_bits for cell in program.cells),
    }
    if model.connectivity != "sequential":
        summary["connectivity"] = model.connectivity
    return summary


def _encode_node(cell: Cell | DenseReceiver) -> list:
    if isinstance(cell, Cell):
        return ["lut", cell.table, cell.sources[0]]
    row = ["dense", cell.sources, hex(cell.mixer), hex(cell.activation), cell.train_mixer, cell.train_activation]
    if cell.shortcut is not None:
        row.extend((cell.shortcut, cell.shortcut_kind))
    return row


def _decode_node(row: list) -> Cell | DenseReceiver:
    if len(row) == 3 and row[0] == "lut":
        _, table, source = row
        return Cell(table, (source,))
    if len(row) in (6, 8) and row[0] == "dense":
        _, sources, mixer, activation, train_mixer, train_activation, *shortcut = row
        return DenseReceiver(tuple(sources), int(mixer, 16), int(activation, 16), train_mixer, train_activation, *shortcut)
    raise ValueError("unsupported executable cell; historical architectures require their repository tag")


def model_to_payload(model: Model) -> dict:
    """Encode just the executable and its input convention."""
    program = model.program
    payload = {
        "format": _FORMAT,
        "input_bits": program.n_inputs,
        "input_encoding": {"kind": "uint8_threshold", "order": "row_major", "threshold": model.pixel_threshold},
        "hidden_widths": model.hidden_widths,
        "classes": model.classes,
        "votes_per_class": model.votes_per_class,
        "cells": [_encode_node(cell) for cell in program.cells],
        "outputs": program.outputs,
    }
    if model.connectivity != "sequential":
        payload["connectivity"] = model.connectivity
    return payload


def model_from_payload(payload: Mapping) -> Model:
    """Load an LCL model or the compatible dense-unary Step 12 executable."""
    if payload["format"] not in (_FORMAT, _STEP12_FORMAT):
        raise ValueError("unsupported model format")
    encoding = payload["input_encoding"]
    if encoding["kind"] != "uint8_threshold" or encoding["order"] != "row_major":
        raise ValueError("unsupported input encoding")
    cells = tuple(_decode_node(row) for row in payload["cells"])
    model = Model(Program(payload["input_bits"], cells, tuple(payload["outputs"])),
                  payload["classes"], tuple(payload["hidden_widths"]), encoding["threshold"],
                  payload.get("connectivity", "sequential"))
    width = payload["votes_per_class"]
    _require_int(width, "stored output width")
    if width != model.votes_per_class:
        raise ValueError("stored output width differs from the final hidden width")
    return model


def save_model(model: Model, path: str | Path) -> None:
    """Save the executable as versioned JSON."""
    Path(path).write_text(json.dumps(model_to_payload(model), separators=(",", ":")) + "\n", encoding="utf-8")


def load_model(path: str | Path) -> Model:
    return model_from_payload(json.loads(Path(path).read_text(encoding="utf-8")))
