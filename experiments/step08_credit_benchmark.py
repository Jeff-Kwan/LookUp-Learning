"""Measure packed credit merges over controlled request counts."""

import argparse
from pathlib import Path
from random import Random
from statistics import median
from time import process_time

from lrp.architecture import load_model
from lrp.credit import CreditMetrics, consensus_credit
from lrp.interventions import compare_intervention_credit
from lrp.program import Cell, Program, forward

from .mnist import prepare, write_report


def measure(merges):
    rows = []
    for size in (128, 512, 1024):
        full = (1 << size) - 1
        for fanout in (1, 4, 16, 64, 256):
            program = Program(1, (Cell(2, (0,)),) * fanout, tuple(range(1, fanout + 1)))
            rng = Random(801)
            trace = forward(program, (rng.getrandbits(size),), size)
            targets = tuple(rng.getrandbits(size) for _ in range(fanout))
            masks = tuple(full ^ (rng.getrandbits(size) & rng.getrandbits(size)) for _ in range(fanout))
            for merge in merges:
                profile = CreditMetrics()
                consensus_credit(program, trace, targets, size, masks, merge=merge, metrics=profile)
                timings = []
                for _ in range(7):
                    started = process_time()
                    for _ in range(30):
                        consensus_credit(program, trace, targets, size, masks, merge=merge)
                    timings.append((process_time() - started) / 30)
                rows.append({
                    "batch_size": size, "fanout": fanout, "merge": merge,
                    "median_backward_cpu_seconds": median(timings),
                    "consumer_requests": profile.consumer_requests,
                    "multiplicity_signals": profile.multiplicity_signals,
                    "peak_count_planes": profile.peak_count_planes,
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supermajority", action="store_true", help="include the packed 2:1 merge")
    parser.add_argument("--frozen-models", type=Path, nargs="+", help="also compare merges on saved MNIST models")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    args = parser.parse_args()
    merges = ("consensus", "majority", "supermajority") if args.supermajority else ("consensus", "majority")
    result = {"measurements": measure(merges)}
    if args.frozen_models:
        data = prepare(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                       train_limit=512, validation_limit=1)
        inputs, labels = data.train[0]
        probes = {}
        for file in args.frozen_models:
            probes[str(file)] = compare_intervention_credit(
                load_model(file), inputs, labels, sample_per_stage=3, seed=803, rules=merges,
            )
        result["frozen_model_comparisons"] = probes
    write_report(args.output, result)


if __name__ == "__main__":
    main()
