"""Train, check, or resume the raw-count Lookup–Count–Lookup MNIST reference."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from lcl.architecture import build_programmable_classifier, save_model
from lcl.behavior import cross_entropy
from lcl.learner import ArrayTrainer, prepare_batch
from lcl.statistical import StatisticalState

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .training_checkpoint import load_training_checkpoint, save_training_checkpoint


@dataclass(frozen=True)
class Configuration:
    width: int = 128
    depth: int = 1
    initialization: str = "random"
    seed: int = 42
    train_mixer: bool = True
    train_activation: bool = True
    statistical_receiving: bool = False


def evaluate(trainer, batches):
    loss = []
    correct = zero_mass = rounded_top_probabilities = ties = examples = 0
    low, high, max_gap = trainer.model.votes_per_class, 0, 0
    for features, labels in batches:
        scores = trainer.forward(features).head.scores
        loss.append(cross_entropy(scores, labels))
        tops = scores.max(axis=1, keepdims=True)
        gaps = tops - scores
        with np.errstate(under="ignore"):
            exponents = np.exp(-gaps.astype(np.float32))
        zero_mass += int(np.count_nonzero(exponents == 0))
        rounded_top_probabilities += int(np.count_nonzero(exponents.sum(axis=1, dtype=np.float32) == 1))
        examples += len(labels)
        correct += int(np.count_nonzero(scores.argmax(axis=1) == labels))
        ties += int(np.count_nonzero((scores == tops).sum(axis=1) > 1))
        low, high = min(low, int(scores.min())), max(high, int(scores.max()))
        max_gap = max(max_gap, int(gaps.max()))
    ce = np.concatenate(loss)
    return {
        "examples": examples, "correct": correct, "accuracy": correct / examples,
        "mean_cross_entropy": ce.mean(dtype=np.float32).item(),
        "zero_fp32_cross_entropy_examples": int(np.count_nonzero(ce == 0)),
        "zero_shifted_exponential_entries": zero_mass,
        "fp32_top_probability_one_examples": rounded_top_probabilities,
        "class_score_entries": examples * trainer.model.classes,
        "logit_range": [low, high], "largest_within_example_logit_gap": max_gap, "ties": ties,
    }


def train(configuration, data, checkpoint, *, resume=False):
    """Run the specified packed data schedule and checkpoint every completed epoch."""
    if configuration.statistical_receiving and not configuration.train_activation:
        raise ValueError("statistical receiving evidence requires adjustable receiving LUTs")
    settings = asdict(configuration)
    if resume:
        saved = load_training_checkpoint(checkpoint, configuration=settings, dataset=data.metadata)
        trainer = ArrayTrainer(saved.model, state=saved.state, activation_states=saved.activation_states)
        history = list(saved.history)
    else:
        model = build_programmable_classifier(
            784, (configuration.width,) * configuration.depth, 10, configuration.seed,
            train_mixer=configuration.train_mixer, train_activation=configuration.train_activation,
            initialization=configuration.initialization,
        )
        states = None
        if configuration.statistical_receiving:
            widths = model.hidden_widths
            fan_ins = (model.program.n_inputs, *widths[:-1])
            states = tuple(StatisticalState.zeros((width, fan_in + 1))
                           for width, fan_in in zip(widths, fan_ins, strict=True))
        trainer = ArrayTrainer(model, activation_states=states)
        history = []
    if len(history) > len(data.train):
        raise ValueError("requested training schedule ends before the loaded checkpoint")

    validation = tuple(map(prepare_batch, data.validation))
    before = evaluate(trainer, validation)
    for epoch in range(len(history), len(data.train)):
        timing = Counter()
        body_edits = Counter()
        head_edits, examples, zero_terminal = 0, 0, 0
        terminal_max = 0.0
        started, wall = process_time(), perf_counter()
        for batch in data.train[epoch]:
            batch = prepare_batch(batch)
            examples += len(batch[1])
            update = trainer.step(batch)
            timing.update(update.timing)
            for fit in update.dense_results:
                body_edits["mixer"] += fit.metrics["mixer"]["committed"]
                body_edits["receiving"] += fit.metrics["activation"]["committed"]
            head_edits += int(np.count_nonzero(update.head_result.accepted))
            terminal = update.fitting[-1]
            zero_terminal += terminal.size - int(np.count_nonzero(terminal))
            terminal_max = max(terminal_max, float(np.max(np.abs(terminal))))
        train_cpu, train_wall = process_time() - started, perf_counter() - wall
        evaluation = evaluate(trainer, validation)
        history.append({
            "epoch": epoch + 1, "examples": examples, "updates": len(data.train[epoch]), "validation": evaluation,
            "body_edits": dict(body_edits), "output_edits": head_edits,
            "zero_terminal_credit_entries": zero_terminal, "max_absolute_terminal_credit": terminal_max,
            "training_cpu_seconds": train_cpu, "training_wall_seconds": train_wall, "stage_cpu_seconds": dict(timing),
        })
        model, state = trainer.snapshot()
        save_training_checkpoint(
            checkpoint, model, state, configuration=settings, dataset=data.metadata,
            history=history, activation_states=trainer.activation_states,
        )
    model, _ = trainer.snapshot()
    return model, {"configuration": settings, "dataset": data.metadata, "validation_at_start": before, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--initialization", choices=("random", "identity"), default="random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-mixer", action="store_true")
    parser.add_argument("--freeze-receiving", action="store_true")
    parser.add_argument("--statistical-receiving", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=1240)
    parser.add_argument("--validation-limit", type=int, default=512)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.depth, args.width, args.epochs) < 1:
        parser.error("provide a positive width, depth, and epoch count")
    config = Configuration(args.width, args.depth, args.initialization, args.seed,
                           not args.freeze_mixer, not args.freeze_receiving, args.statistical_receiving)
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=args.epochs,
                          download=args.download, train_limit=args.train_limit, validation_limit=args.validation_limit)
    model, result = train(config, data, args.checkpoint, resume=args.resume)
    if args.model is not None:
        save_model(model, args.model)
    if args.report is not None:
        write_report(args.report, result)
    print(f"Completed {len(result['history'])} epoch(s). Checkpoint saved at {args.checkpoint}")


if __name__ == "__main__":
    main()
