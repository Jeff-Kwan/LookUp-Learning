"""Keep Step 4 teacher witnesses separate from student task data."""

from lrp import Program
from lrp.learning import replace_tables

from .step03_tasks import Task, _ripple_adder, tasks

PRIMARY_TASKS = ("parity9_free", "shared_reconvergent", "adder4")
STUDY_TASKS = (*PRIMARY_TASKS, "shared_partial")


def study_tasks() -> dict[str, Task]:
    """Return the fixed Step 3 tasks used in Step 4."""
    return {task.name: task for task in tasks() if task.name in STUDY_TASKS}


def teacher_witness(task: Task) -> Program:
    """Restore the original LUT tables for embedding verification only."""
    known = {
        "parity9_free": (0x96,) * 4,
        "shared_reconvergent": (0x96, 0xE8, 0x96, 0x96, 0xCA),
        "shared_partial": (0x96, 0xE8, 0x96),
    }
    if task.name == "adder4":
        return _ripple_adder(4)
    tables = known[task.name]
    indices = range(task.topology.n_inputs, task.topology.n_inputs + len(task.topology.cells))
    return replace_tables(task.topology, dict(zip(indices, tables, strict=True)))
