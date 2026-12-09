"""Exhaustive Boolean and thermometer-encoded tasks for Step 12.6."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from lcl.architecture import Model, build_programmable_classifier, save_model

from .io import write_report


DOMAIN_SIZE = 64
WIDTHS = (8, 16, 32, 64, 128)
SEEDS = (42, 43, 44)
EXPOSURES = 100
THERMOMETER_THRESHOLDS = np.arange(1, 16, dtype=np.float64) / 16


@dataclass(frozen=True)
class Task:
    """An explicit uniformly weighted finite input domain."""

    name: str
    inputs: np.ndarray
    targets: np.ndarray
    description: str
    teacher: Model | None = None
    grid: np.ndarray | None = None

    def __post_init__(self):
        self.inputs.setflags(write=False)
        self.targets.setflags(write=False)
        if self.grid is not None:
            self.grid.setflags(write=False)

    @property
    def soft(self):
        return self.targets.ndim == 2

    def specification(self):
        return {
            "name": self.name,
            "description": self.description,
            "uniform_examples": len(self.targets),
            "inputs": self.inputs.tolist(),
            "targets": self.targets.tolist(),
            "target_mode": "probability" if self.soft else "class",
            **({"grid": self.grid.tolist(), "thresholds": THERMOMETER_THRESHOLDS.tolist()} if self.soft else {}),
        }


def _teacher(n_inputs, predicates):
    """Install count predicates and opposing votes in an ordinary width-eight model."""
    width = 8
    model = build_programmable_classifier(n_inputs, (width,), 2, 42)
    cells = list(model.program.cells)
    for index in range(width):
        sources, accepted = predicates[index] if index < len(predicates) else ((), ())
        mixer = sum(2 << (2 * source) for source in sources)
        activation = sum(1 << count for count in accepted)
        cells[index] = replace(cells[index], mixer=mixer, activation=activation)
    for index in range(width):
        active = index < len(predicates)
        cells[width + index] = replace(cells[width + index], table=int(active))
        cells[2 * width + index] = replace(cells[2 * width + index], table=2 * int(active))
    return replace(model, program=replace(model.program, cells=tuple(cells)))


@lru_cache(maxsize=1)
def tasks():
    """Return the fixed experimental tasks and their known Boolean teachers."""
    x = ((np.arange(DOMAIN_SIZE)[:, None] >> np.arange(6)[None, :]) & 1).astype(np.uint8)
    counts = x.sum(axis=1)
    out = {}
    for name, addresses, description in (
        ("majority", (4, 5, 6), "Strict majority of six bits"),
        ("interval", (2, 3, 4), "Total count from two through four, inclusive"),
        ("parity", (1, 3, 5), "Odd parity of six bits"),
        ("nonmonotonic", (0, 2, 5), "Total count in {0, 2, 5}"),
    ):
        target = np.isin(counts, addresses).astype(np.intp)
        out[name] = Task(name, x, target, description, _teacher(6, ((range(6), addresses),)))

    # Independent scalar target calculation and an ordinary programmable teacher.
    a = x[:, :3].sum(axis=1) >= 2
    b = x[:, 3:].sum(axis=1) % 2 == 1
    c = np.isin(x[:, (1, 3, 5)].sum(axis=1), (1, 2))
    prediction = (a.astype(np.intp) + b + c >= 2).astype(np.intp)
    teacher = _teacher(6, (((0, 1, 2), (2, 3)), ((3, 4, 5), (1, 3)), ((1, 3, 5), (1, 2))))
    out["teacher"] = Task("teacher", x, prediction, "Majority of majority(x1,x2,x3), odd parity(x4,x5,x6), and count-in-[1,2](x2,x4,x6)", teacher)

    grid = np.linspace(0, 1, DOMAIN_SIZE)
    thermal = (grid[:, None] >= THERMOMETER_THRESHOLDS[None, :]).astype(np.uint8)
    for label, values, description in (
        ("triangle", 1 - np.abs(2 * grid - 1), "Triangular function, 1 - abs(2*x - 1)"),
        ("sinusoid", (1 + np.sin(2 * np.pi * grid)) / 2, "Shifted sinusoid, (1 + sin(2*pi*x))/2"),
    ):
        out[label] = Task(label, thermal, np.column_stack((1 - values, values)), description, grid=grid)
    return out


def initial_model(task, width, seed):
    """Match the established random mixer and head prefixes across study widths."""
    if width not in WIDTHS:
        raise ValueError("use one of the defined Step 12.6 student widths")
    common = build_programmable_classifier(task.inputs.shape[1], (WIDTHS[-1],), 2, seed)
    if width == WIDTHS[-1]:
        return common
    model = build_programmable_classifier(task.inputs.shape[1], (width,), 2, seed)
    tail = [replace(model.program.cells[width + c * width + i],
                    table=common.program.cells[(c + 1) * WIDTHS[-1] + i].table)
            for c in range(model.classes) for i in range(width)]
    return replace(model, program=replace(model.program, cells=(*common.program.cells[:width], *tail)))


def save_tasks(directory):
    """Write each exact specification and the constructive Boolean classifiers."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, task in tasks().items():
        write_report(directory / f"{name}.json", task.specification())
        if task.teacher is not None:
            save_model(task.teacher, directory / f"{name}-teacher.json")
