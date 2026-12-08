"""Run the Step 11 matched computational-replacement comparisons."""

import argparse
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

from lrp.dense_architecture import build_dense_classifier

from .dense_runs import train
from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_metrics import Turnover, observe, snapshot


@dataclass(frozen=True)
class Condition:
    name: str
    generator: str = "greedy"
    criterion: str = "bit"
    width: int = 32
    depth: int = 1
    composition: str = "sequential"
    initialization: str = "random"
    seed: int = 42
    threshold: int = 32
    representation: str = "float32"
    historical_memory: str = "ordinary"


def catalog():
    cases = (Condition("greedy"), Condition("count-bit", "count"),
             Condition("count-free", "count", "free"), Condition("count-functional", "count", "functional"),
             Condition("threshold-functional", "threshold", "functional"),
             Condition("greedy-threshold-functional", "greedy-threshold", "functional"),
             Condition("count-threshold-functional", "count-threshold", "functional"))
    entries = {case.name: case for case in cases}
    for geometry, arguments in (
        ("wide", {"width": 128}),
        ("two-identity", {"depth": 2, "initialization": "identity"}),
    ):
        for case in cases:
            if case.name not in ("threshold-functional", "count-threshold-functional"):
                name = f"{case.name}-{geometry}"
                entries[name] = replace(case, name=name, **arguments)
    return entries


def build_for(condition):
    widths = (condition.width,) * condition.depth
    editable = condition.generator != "threshold"
    if condition.initialization == "random" and condition.composition == "sequential":
        return build_dense_classifier(784, widths, 10, 128, condition.seed,
                                      train_mixer=editable, train_activation=False)
    from lrp.learner import build_composed_classifier

    model = build_composed_classifier(784, widths, 10, 128, condition.seed,
                                      initialization=condition.initialization, composition=condition.composition)
    return model


def trainer_for(condition, model, state=None, *, pending_state=None):
    from lrp.learner import ArrayTrainer, CompositionTrainer

    cls = CompositionTrainer if condition.composition == "residual" else ArrayTrainer
    if condition.generator == "greedy":
        return cls(model, state=state)
    from lrp.rewrite11 import PendingRewriteTransition, rewrite_transition

    if condition.historical_memory == "pending":
        if (condition.depth, condition.generator, condition.criterion) != (1, "count", "free"):
            raise ValueError("pending rewrites are an experimental single-bank count-free control")
        return cls(model, state=state, bank_transition=PendingRewriteTransition(pending_state))
    return cls(model, state=state, bank_transition=rewrite_transition(condition.generator, condition.criterion))


def run(condition, data, model_path, *, checkpoint_dir, resume, save_first=None, record_proposals=True):
    def make_trainer(config, model, state, memory):
        return trainer_for(config, model, state, pending_state=memory)

    def summarize(trainer, probe, initial):
        return snapshot(trainer, probe[0], initial)

    def measure(trainer, before, update, batch, independent):
        return observe(trainer, before, update, batch)

    def serialize(trainer):
        return getattr(trainer.bank_transition, "checkpoint_state", lambda: None)()

    return train(
        condition, data, model_path, build=build_for, make_trainer=make_trainer, summarize=summarize,
        observe=measure, turnover_type=Turnover, checkpoint_dir=checkpoint_dir, resume=resume,
        save_first=save_first, record_proposals=record_proposals,
        serialize_memory=serialize, historic_memory_key="rewrite_memory",
    )

def main():
    from .parallel import run_sweep
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--condition", action="append", choices=catalog(), required=True)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--epochs", type=int, choices=(1, 5), default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--checkpoints-dir", required=True, type=Path)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--first-epoch-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    names, seeds = args.condition, args.seed or [42]
    if len(set(names)) != len(names) or len(set(seeds)) != len(seeds):
        parser.error("configuration names and seeds must be distinct")
    options = catalog()
    conditions = tuple(replace(options[n], seed=s, name=f"{n}-{s}") for s in seeds for n in names)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    work = partial(run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, save_first=args.first_epoch_dir,
                   record_proposals=not args.no_probes)
    result = run_sweep(conditions, data, args.workers, args.models_dir, run=work)
    result["environment"].update(numpy=np.__version__,
                                 numerical_libraries=np.__config__.show(mode="dicts").get("Build Dependencies", {}),
                                 thread_limits={key: os.getenv(key) for key in _THREADS})
    write_report(args.output, result)


if __name__ == "__main__":
    main()
