"""Run cold-start integer residual LCL on the repository's MNIST split."""

import argparse
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

import numpy as np

from lcl.constructive_scale import metrics
from lcl.plasticity import PlasticityConfig
from lcl.residual import ResidualPlasticity, binary_vote

from .io import read_gzip_report, write_report
from .step12b_learning import BATCH, Data
from .step12d_learning import Observations, readiness_bins


DEFAULT_DESTINATION = Path("artifacts/residual-unary-projection")


def evaluate(network, inputs, targets, batch, *, trace_stream=False):
    scores = np.empty((len(targets), network.classes), dtype=np.int64)
    counts = np.zeros((len(network.blocks), 3), dtype=np.int64)
    for start in range(0, len(inputs), batch):
        rows = slice(start, start + batch)
        trace = network.forward(inputs[rows].astype(np.uint8))
        scores[rows] = trace.scores
        if trace_stream:
            streams = [*(block.stream for block in trace.blocks[1:]), trace.final_stream]
            for i, (block, output) in enumerate(zip(trace.blocks, streams if trace.blocks else (), strict=True)):
                counts[i] += (np.count_nonzero(binary_vote(output) != block.inputs),
                              np.count_nonzero(block.combined.sum(axis=-1) > network.mass_cap),
                              output.sum(dtype=np.int64))
    total = inputs.size
    stream = [{"changed_bit_fraction": x / total, "capped_fraction": y / total, "mean_mass": z / total}
              for x, y, z in counts.tolist()] if trace_stream else []
    return metrics(scores, targets, "count"), stream


def run(data, depth, max_epochs, destination, *, batch=BATCH, mass_cap=63, input_vote_mass=1,
        additive=False, binary_vote_credit="proportion", input_mixer_seed=None, budget=500_000,
        sparse_input_mixer=False, train_input_mixer=False, hidden_dim=None, lcl_head=False):
    config = PlasticityConfig(receiving_entries=16, tanh_scale=None if additive else .1,
                              stochastic_presence=not additive,
                              retirement_budget_bits=budget, budget_admission_offset=budget is not None)
    vote_radius = 4
    options = {"depth": depth, "head": "lcl_bank" if lcl_head else "unary_projection", "batch": batch, "dataset": data.metadata, "mass_cap": mass_cap,
               "vote_radius": vote_radius, "input_vote_mass": input_vote_mass, "binary_vote_credit": binary_vote_credit,
               "input_mixer_seed": input_mixer_seed, "sparse_input_mixer": sparse_input_mixer,
               "train_input_mixer": train_input_mixer, "hidden_dim": hidden_dim,
               "plasticity": config.checkpoint_settings()}
    path = destination / f"depth-{depth}"
    latest = path / "latest.json.gz"
    saved = read_gzip_report(latest) if latest.is_file() else None
    if saved and {"input_vote_mass": 1, "binary_vote_credit": "narrow", "input_mixer_seed": None,
                  "sparse_input_mixer": False, "train_input_mixer": False, **saved["configuration"]} != options:
        raise ValueError("checkpoint configuration or dataset changed")
    learner = ResidualPlasticity(data.train.shape[1], 10, depth, config, mass_cap=mass_cap,
                                 vote_radius=vote_radius, input_vote_mass=input_vote_mass,
                                 binary_vote_credit=binary_vote_credit,
                                 input_mixer_seed=input_mixer_seed,
                                 sparse_input_mixer=sparse_input_mixer,
                                 train_input_mixer=train_input_mixer, hidden_dim=hidden_dim, lcl_head=lcl_head,
                                 saved=saved["state"] if saved else None)
    history = saved["history"] if saved else []
    layers = learner.blocks + ([learner.head] if lcl_head else [])
    cpu = history[-1]["cpu_seconds"] if history else 0.
    bins = readiness_bins(config)
    for epoch in range(len(history) + 1, max_epochs + 1):
        started = process_time()
        observations = [Observations(bins) for _ in layers]
        order = data.order(epoch)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            events = learner.step(data.train[ids].astype(np.uint8), data.targets[ids])
            for observed, event in zip(observations, events, strict=True):
                observed.record(event)
        training, _ = evaluate(learner.network, data.train, data.targets, batch)
        validation, stream = evaluate(learner.network, data.validation, data.val_targets, batch, trace_stream=True)
        layer_rows = [{"width": layer.program().width, "lut_bits": layer.committed_lut_bits,
                       "activity": observed.payload(), "retirement_fates": layer.retirement_fates()}
                      for layer, observed in zip(layers, observations, strict=True)]
        cpu += process_time() - started
        projection = {"lut_bits": 0 if lcl_head else learner.network.head_bits.size, "cumulative_flips": learner.projection_flips}
        row = {"epoch": epoch, "updates": learner.updates, "training": training, "validation": validation,
               "layers": layer_rows, "stream": stream, "projection": projection,
               "lut_bits": sum(layer["lut_bits"] for layer in layer_rows) + projection["lut_bits"],
               "cpu_seconds": cpu}
        if train_input_mixer:
            bits = learner.network.input_vote_bits
            row["input_mixer"] = {"lut_bits": bits.size, "cumulative_flips": learner.input_flips,
                                  "one_entries": int(np.count_nonzero(bits))}
        history.append(row)
        report = {"configuration": options, "readiness_bins": bins, "history": history, "state": learner.payload()}
        write_report(latest, report)
        if epoch in (1, max_epochs):
            write_report(path / f"epoch-{epoch:03d}.json.gz", report)
        print(f"depth {depth} epoch {epoch} train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {validation['accuracy']:.4f}/{validation['ce']:.5f} "
              f"widths {[layer['width'] for layer in layer_rows]} bits {row['lut_bits']} CPU {cpu:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", required=True, type=int, help="number of residual LCL blocks")
    parser.add_argument("--lcl-head", action="store_true")
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--input-vote-mass", type=int, default=1)
    parser.add_argument("--input-mixer-seed", type=int, help="use a frozen random unary input mixer")
    parser.add_argument("--sparse-input-mixer", action="store_true", help="use 5%% identity and 5%% negation edges")
    parser.add_argument("--train-input-mixer", action="store_true", help="learn the sparse mixer's addressed vote bits")
    parser.add_argument("--no-budget", action="store_true", help="disable admission and retirement budget pressure")
    parser.add_argument("--mass-cap", type=int, default=63)
    parser.add_argument("--additive", action="store_true", help="use additive readiness with deterministic gates")
    parser.add_argument("--binary-vote-credit", choices=("proportion", "narrow"), default="proportion",
                        help="Binary Vote backward rule (narrow reproduces earlier runs)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    if args.depth < 0 or min(args.epochs, args.input_vote_mass, args.mass_cap) < 1:
        parser.error("depth must be nonnegative, and epochs and vote masses must be positive")
    run(Data(args.data_dir), args.depth, args.epochs, args.destination, mass_cap=args.mass_cap,
        input_vote_mass=args.input_vote_mass, additive=args.additive, binary_vote_credit=args.binary_vote_credit,
        input_mixer_seed=args.input_mixer_seed, budget=None if args.no_budget else 500_000,
        sparse_input_mixer=args.sparse_input_mixer, train_input_mixer=args.train_input_mixer, hidden_dim=args.hidden_dim, lcl_head=args.lcl_head)


if __name__ == "__main__":
    main()
