"""Replay selected Step 10 checkpoints against a fixed training probe batch."""

import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from lrp.architecture import load_model
from lrp.bitvectors import batch_mask
from lrp.dense import DenseReceiver, masked_hamming
from lrp.dense_diagnostics import dense_snapshot, dense_update_probe
from lrp.optimization import initialize_state
from lrp.program import Cell, CountBit, Threshold, Xor, forward
from lrp.training import train_batch

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step10_learning import StudyCondition, _build
from .training_checkpoint import load_training_checkpoint


SCREEN_ANCHORS = (
    "threshold-mixer-42", "threshold-full-42", "parity-mixer-42", "random-full-42",
    "seq2-threshold-full-42",
)


def _reference_dense(cell, signal_word):
    total = 0
    for connection, source in enumerate(cell.sources):
        value = (signal_word >> source) & 1
        total += (cell.mixer >> (2 * connection + value)) & 1
    return (cell.activation >> total) & 1


def _reference_node(cell, signal_word):
    sources = tuple((signal_word >> source) & 1 for source in cell.sources)
    if isinstance(cell, Cell):
        address = sum(value << j for j, value in enumerate(sources))
        return (cell.table >> address) & 1
    if isinstance(cell, Xor):
        return sum(sources) & 1
    if isinstance(cell, Threshold):
        return int(sum(sources) >= cell.threshold)
    if isinstance(cell, CountBit):
        score = sum(sources)
        if cell.encoding == "gray":
            score ^= score >> 1
        return (score >> cell.bit) & 1
    raise TypeError(f"unsupported reference node {type(cell).__name__}")


def _reference_trace(program, inputs, size, evaluate_dense):
    observed = [0] * len(program.cells)
    for row in range(size):
        word = sum(((input_mask >> row) & 1) << source for source, input_mask in enumerate(inputs))
        for offset, cell in enumerate(program.cells):
            output = evaluate_dense(cell, word) if isinstance(cell, DenseReceiver) else _reference_node(cell, word)
            word |= output << (program.n_inputs + offset)
            observed[offset] |= output << row
    return (*inputs, *observed)


def _timed(operation, repeats=1):
    durations = []
    for _ in range(repeats):
        started = process_time()
        result = operation()
        durations.append(process_time() - started)
    return result, median(durations)


def inference_check(model, inputs, size, reference_rows):
    """Compare the entire loaded trace across three independent execution layouts."""
    limited = min(size, reference_rows)
    small = tuple(value & batch_mask(limited) for value in inputs)
    _, full_packed = _timed(lambda: forward(model.program, inputs, size), repeats=3)
    packed, packed_cpu = _timed(lambda: forward(model.program, small, limited), repeats=3)
    scalar, scalar_cpu = _timed(lambda: _reference_trace(model.program, small, limited, _reference_dense))
    hamming, hamming_cpu = _timed(lambda: _reference_trace(model.program, small, limited, masked_hamming))
    if scalar != packed or hamming != packed:
        raise RuntimeError("loaded executable trace differs across the three inference interpretations")
    return {
        "verified_examples": limited, "exact_signal_trace_matches": limited,
        "exact_classification_prediction_matches": limited, "packed_examples": size,
        "packed_full_cpu_seconds": full_packed, "packed_reference_cpu_seconds": packed_cpu,
        "scalar_cpu_seconds": scalar_cpu, "masked_hamming_reference_cpu_seconds": hamming_cpu,
    }


def _proposal(model, state, batch, condition):
    return train_batch(
        model, state, *batch, threshold=condition.threshold, margin=32,
        credit_merge=condition.credit_merge, propagate_inputs=False,
    )


def _score_proposal(model, state, proposal, batch, condition):
    wishes = proposal.preferences if condition.credit_merge in ("consensus", "signed-sign") else None
    return dense_update_probe(
        model, state, proposal.state, *batch, preferences=wishes,
        credit_merge=condition.credit_merge, threshold=condition.threshold,
    )


def _probe_update(model, state, batch, condition):
    proposal = _proposal(model, state, batch, condition)
    return _score_proposal(model, state, proposal, batch, condition)


def _first_dual_batch(run):
    """Use the first actual update that changed both dense parameter families."""
    for index, batch in enumerate(run["history"][0]["batches"], 1):
        families = batch.get("dense_families", {})
        mixer = families.get("mixer", {}).get("flipped_entries", 0)
        activation = families.get("activation", {}).get("flipped_entries", 0)
        if mixer and activation:
            return index, mixer, activation
    return None


def _actual_dual_update(model, state, batches, condition, first):
    index, expected_mixer, expected_activation = first
    for batch in batches[:index - 1]:
        state = _proposal(model, state, batch, condition).state
    batch = batches[index - 1]
    proposal = _proposal(model, state, batch, condition)
    changed = [(a, b) for a, b in zip(state.program.cells, proposal.state.program.cells, strict=True)
               if isinstance(a, DenseReceiver)]
    observed_mixer = sum((a.mixer ^ b.mixer).bit_count() for a, b in changed)
    observed_activation = sum((a.activation ^ b.activation).bit_count() for a, b in changed)
    if (observed_mixer, observed_activation) != (expected_mixer, expected_activation):
        raise RuntimeError("training replay did not match archived family activity")
    return {
        "update": index, "epoch": 1, "mixer_bits_changed": observed_mixer,
        "activation_bits_changed": observed_activation,
        **_score_proposal(model, state, proposal, batch, condition),
    }


def _probe_run(run, dataset, batches, anchors, checkpoints, reference_rows):
    config = run["configuration"]
    condition = StudyCondition(**config)
    path = Path(run["model_path"])
    starting = _build(condition, batches[0])
    trained = load_model(path)
    elaborate = condition.name in anchors
    inputs, labels = batches[0]
    modes = ("consensus", "signed-normalized") if elaborate else None
    result = {
        "configuration": config, "epochs": run["epochs"], "saved_model": str(path),
        "saved_model_sha256": sha256(path.read_bytes()).hexdigest(),
        "initial": dense_snapshot(starting, inputs, labels, initial=starting, credit_merge=modes),
        "final": dense_snapshot(trained, inputs, labels, initial=starting, credit_merge=modes),
    }
    if elaborate:
        start = initialize_state(starting.program, starting.program.trainable_signals)
        result["first_minibatch_replay"] = _probe_update(starting, start, batches[0], condition)
        first = _first_dual_batch(run)
        if first is not None:
            result["first_actual_update_with_both_families"] = _actual_dual_update(
                starting, start, batches, condition, first,
            )
        if checkpoints is not None:
            checkpoint = load_training_checkpoint(
                checkpoints / f"{condition.name}.json.gz", configuration=config, dataset=dataset,
            )
            if checkpoint.completed_epochs != run["epochs"] or checkpoint.model != trained:
                raise ValueError(f"saved optimizer state does not match the executable for {condition.name}")
            result["frozen_final_state_replay"] = _probe_update(
                trained, checkpoint.state, batches[0], condition,
            )
        result["inference"] = inference_check(trained, inputs, len(labels), reference_rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--name", action="append", help="include only this archive condition; repeat to add more")
    parser.add_argument("--anchor", action="append", help="run interventions and inference; defaults to screen anchors")
    parser.add_argument("--checkpoints-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--reference-rows", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.reference_rows <= 512:
        parser.error("reference rows must be between 1 and 512")
    open_archive = gzip.open if args.archive.suffix == ".gz" else open
    with open_archive(args.archive, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    data = archive["dataset"]
    runs = [run for run in archive["runs"] if args.name is None or run["configuration"]["name"] in args.name]
    if not runs or (args.name and len(runs) != len(set(args.name))):
        parser.error("select condition names present in the experiment archive")
    if any(not run.get("model_path") for run in runs):
        parser.error("diagnostics require saved executables recorded by the experiment")
    anchors = set(args.anchor or SCREEN_ANCHORS)
    first_dual_batches = [_first_dual_batch(run) for run in runs if run["configuration"]["name"] in anchors]
    replay_batches = max((item[0] for item in first_dual_batches if item is not None), default=1)
    prepared = prepare_epochs(
        args.data_dir, epochs=1, batch_size=data["nominal_batch_size"], split_seed=data["split_seed"],
        order_seed=data["order_seed"],
        train_limit=min(data["train_examples"], data["nominal_batch_size"] * replay_batches),
        validation_limit=1,
    )
    batches = prepared.train[0]
    result = {
        "source_archive": str(args.archive),
        "dataset_probe": {
            "examples": len(batches[0][1]), "split_seed": data["split_seed"], "first_order_seed": data["order_seed"],
            "replayed_training_prefix_examples": prepared.metadata["train_examples"],
            "replayed_training_prefix_indices_sha256": prepared.metadata["train_order_sha256"][0],
        },
        "runs": {},
    }
    for run in runs:
        name = run["configuration"]["name"]
        result["runs"][name] = _probe_run(
            run, data, batches, anchors, args.checkpoints_dir, args.reference_rows,
        )
        print(f"{name}: frozen probe complete", flush=True)
    write_report(args.output, result)


if __name__ == "__main__":
    main()
