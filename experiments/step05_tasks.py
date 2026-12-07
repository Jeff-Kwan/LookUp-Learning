"""Step 4 regression tasks and independent reconvergent confirmation teachers."""

from functools import cache
from random import Random

from lrp import Cell, Program, batch_mask, forward, truth_table_inputs
from lrp.credit import intervention_forward
from lrp.overparameterization import ReplicaArchitecture

from .step03_tasks import Task, _make, _teacher_metrics
from .step04_controls import verify_embedding as _verify_embedding
from .step04_tasks import study_tasks as _existing_tasks
from .step04_tasks import teacher_witness as _existing_witness


CONFIRMATION_SEEDS = {"confirm_reconvergent_a": 50511, "confirm_reconvergent_b": 50512}
_RECONVERGENT_ROUTES = ((0, 1, 2), (9, 3, 4), (9, 5, 6), (10, 11, 7), (9, 10, 8))


@cache
def _draw_teacher(seed: int) -> tuple[Program, int]:
    """Draw on a fixed topology using function criteria independent of learning."""
    inputs = truth_table_inputs(9)
    size = 1 << 9
    full = batch_mask(size)
    rng = Random(seed)
    for attempt in range(1, 4097):
        teacher = Program(
            9, tuple(Cell(rng.randrange(256), route) for route in _RECONVERGENT_ROUTES), (12, 13)
        )
        trace = forward(teacher, inputs, size)
        left, right = trace[12], trace[13]
        if not all(size <= 8 * output.bit_count() <= 7 * size for output in (left, right)):
            continue
        if left == right or left == (full ^ right):
            continue
        metrics = _teacher_metrics(teacher, inputs, trace, size, True)
        if metrics["essential_input_union_count"] != 9:
            continue

        shared_low = intervention_forward(teacher, inputs, size, {9: 0})
        shared_high = intervention_forward(teacher, inputs, size, {9: full})
        if any(shared_low[output] == shared_high[output] for output in teacher.outputs):
            continue
        if any(
            intervention_forward(teacher, inputs, size, {fork: 0})[12]
            == intervention_forward(teacher, inputs, size, {fork: full})[12]
            for fork in (10, 11)
        ):
            continue
        return teacher, attempt

    raise RuntimeError(f"no qualifying reconvergent teacher for seed {seed}")


def study_tasks() -> dict[str, Task]:
    """Return training labels and topology without including teacher tables."""
    tasks = _existing_tasks()
    for name, seed in CONFIRMATION_SEEDS.items():
        teacher, attempt = _draw_teacher(seed)
        tasks[name] = _make(
            name, "confirmation", teacher,
            generation={
                "kind": "independent_uniform_lut_draws_with_fixed_routing",
                "teacher_seed": seed,
                "accepted_draw": attempt,
                "output_balance": "[1/8, 7/8]",
                "essential_input_union": 9,
                "distinct_outputs_up_to_complement": True,
                "both_forks_influence_reconvergent_output": True,
                "shared_source_influences_both_outputs": True,
            },
        )
    return tasks


def teacher_witness(task: Task) -> Program:
    """Return the known teacher program for verification outside training."""
    if task.name in CONFIRMATION_SEEDS:
        return _draw_teacher(CONFIRMATION_SEEDS[task.name])[0]
    return _existing_witness(task)


def verify_embedding(task: Task, architecture: ReplicaArchitecture) -> dict:
    """Check all logical and replica targets against a separate teacher witness."""
    return _verify_embedding(task, architecture, witness=teacher_witness(task))
