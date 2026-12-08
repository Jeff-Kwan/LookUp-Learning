"""Run the matched programmable-LUT and dense-unary-head MNIST studies."""

import argparse
from dataclasses import asdict, dataclass, replace
import gzip
import json
from functools import partial
import os
from pathlib import Path

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for name in _THREADS:
        os.environ.setdefault(name, "1")

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report


@dataclass(frozen=True)
class Condition:
    name: str
    head: str = "dense-unary"
    width: int = 128
    depth: int = 1
    initialization: str = "random"
    composition: str = "sequential"
    train_mixer: bool = True
    train_activation: bool = True
    activation_policy: str = "ordinary"
    seed: int = 42
    threshold: int = 32
    representation: str = "float32"


def catalog():
    cases = (
        Condition("legacy-fixed", head="inherited", train_activation=False),
        Condition("legacy-lut", head="inherited"),
        Condition("dense-fixed", train_activation=False),
        Condition("dense-lut"),
        Condition("dense-lut-stat", activation_policy="statistical"),
        Condition("dense-activation", train_mixer=False),
        Condition("dense-activation-stat", train_mixer=False, activation_policy="statistical"),
        Condition("dense-two", depth=2, initialization="identity"),
        Condition("dense-two-stat", depth=2, initialization="identity", activation_policy="statistical"),
    )
    return {case.name: case for case in cases}


def condition_from_checkpoint(configuration):
    if configuration.get("name") == "greedy-wide-42":
        return replace(catalog()["legacy-fixed"], name="legacy-fixed-42")
    return Condition(**configuration)


def build_for(condition):
    from lrp.learner import build_programmable_classifier

    return build_programmable_classifier(
        784, (condition.width,) * condition.depth, 10, condition.seed, head=condition.head,
        train_mixer=condition.train_mixer, train_activation=condition.train_activation,
        initialization=condition.initialization,
    )


def trainer_for(condition, model, state=None, optimizer_memory=None):
    from lrp.learner import ArrayTrainer

    kwargs = {}
    if condition.activation_policy == "statistical":
        from lrp.statistical import StatisticalState

        if optimizer_memory is None:
            if state is not None:
                raise ValueError("statistical receiving optimizer memory is required for continuation")
            banks = ArrayTrainer(model).banks
            kwargs["activation_states"] = tuple(StatisticalState.zeros(bank.activation.shape) for bank in banks)
        elif optimizer_memory["version"] == 1:
            kwargs["activation_states"] = tuple(
                StatisticalState.from_payload(bank) for bank in optimizer_memory["receiving_luts"]
            )
        else:
            raise ValueError("unsupported statistical receiving optimizer memory")
    elif optimizer_memory is not None:
        raise ValueError("ordinary receiving-LUT runs do not have statistical state")
    return ArrayTrainer(model, state=state, conditional=condition.train_activation and condition.train_mixer,
                        threshold=condition.threshold, **kwargs)


def _pack_memory(trainer):
    if trainer.activation_states is not None:
        return {"version": 1, "receiving_luts": [state.to_payload() for state in trainer.activation_states]}
    return None


def run(condition, data, model_path, *, checkpoint_dir, resume, save_first, record_proposals):
    from .dense_runs import train
    from .step12_diagnostics import snapshot
    from .step12_metrics import ProgrammableTurnover, observe

    return train(
        condition, data, model_path, build=build_for, make_trainer=trainer_for, summarize=snapshot,
        observe=observe, turnover_type=ProgrammableTurnover, checkpoint_dir=checkpoint_dir,
        resume=resume, save_first=save_first, record_proposals=record_proposals, serialize_memory=_pack_memory,
    )


def reuse_legacy(reference_path, dataset):
    """Use Step 11's exact matching wide fixed-threshold reference for seed 42."""
    with gzip.open(reference_path, "rt", encoding="utf-8") as stream:
        source = json.load(stream)
    for key in ("train_order_sha256", "validation_order_sha256", "train_examples", "validation_examples"):
        if source["dataset"][key] != dataset[key]:
            raise ValueError(f"archived reference does not have the requested data protocol ({key})")
    archived, = (run for run in source["runs"] if run["configuration"]["name"] == "greedy-wide-42")
    config = archived["configuration"]
    expected = ("greedy", "bit", 128, 1, "sequential", "random", 42, 32, "float32", "ordinary")
    if tuple(config[key] for key in ("generator", "criterion", "width", "depth", "composition",
                                     "initialization", "seed", "threshold", "representation",
                                     "historical_memory")) != expected:
        raise ValueError("archived reference is not the fixed-threshold ordinary wide learner")
    condition = replace(catalog()["legacy-fixed"], name="legacy-fixed-42")
    return {**archived, "configuration": asdict(condition),
            "reference": {"archive": str(reference_path), "condition": config["name"], "tag": "step11-research"}}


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
    parser.add_argument("--legacy-reference", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-probes", action="store_true")
    args = parser.parse_args()
    names, seeds = args.condition, args.seed or [42]
    if len(names) != len(set(names)) or len(seeds) != len(set(seeds)):
        parser.error("condition names and circuit seeds must be distinct")
    if args.legacy_reference is not None and (
        args.epochs != 5 or args.train_limit is not None or args.validation_limit is not None
        or ("legacy-fixed" in names and 42 in seeds)
    ):
        parser.error("archived reference requires a full five-epoch sweep without a duplicate legacy-fixed-42 run")
    options = catalog()
    conditions = tuple(replace(options[name], seed=seed, name=f"{name}-{seed}") for seed in seeds for name in names)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    reference = reuse_legacy(args.legacy_reference, data.metadata) if args.legacy_reference is not None else None
    work = partial(run, checkpoint_dir=args.checkpoints_dir, resume=args.resume, save_first=args.first_epoch_dir,
                   record_proposals=not args.no_probes)
    result = run_sweep(conditions, data, args.workers, args.models_dir, run=work)
    if reference is not None:
        result["runs"].insert(0, reference)
    result["environment"].update(numpy=np.__version__,
                                 numerical_libraries=np.__config__.show(mode="dicts").get("Build Dependencies", {}),
                                 thread_limits={key: os.getenv(key) for key in _THREADS})
    write_report(args.output, result)


if __name__ == "__main__":
    main()
