"""Compare ICL and UD-LCL on the seven historical finite-domain tasks."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from lcl.bit_learning import DirectBitLearner
from lcl.icl import DEFAULT_ICL_CONFIG, ICLLearner, ICLProgram, projection_seeds
from lcl.unified import DEFAULT_UD_LCL_CONFIG, DEFAULT_UD_LCL_DEPTH, UnifiedPlasticity

from .io import write_report
from .threshold_schedule import ThresholdSchedule
from .training import READINESS_QUANTILES, bit_telemetry


UPDATES = 300


def tasks():
    x = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
    counts = x.sum(axis=1)
    for name, addresses in (("majority", (4, 5, 6)), ("interval", (2, 3, 4)),
                            ("parity", (1, 3, 5)), ("nonmonotonic", (0, 2, 5))):
        yield name, x, np.isin(counts, addresses).astype(np.intp)
    a = x[:, :3].sum(axis=1) >= 2
    b = x[:, 3:].sum(axis=1) % 2 == 1
    c = np.isin(x[:, (1, 3, 5)].sum(axis=1), (1, 2))
    yield "teacher", x, (a.astype(int) + b + c >= 2).astype(np.intp)
    grid = np.linspace(0, 1, 64)
    thermal = (grid[:, None] >= np.arange(1, 16) / 16).astype(np.uint8)
    for name, values in (("triangle", 1 - np.abs(2 * grid - 1)),
                         ("sinusoid", (1 + np.sin(2 * np.pi * grid)) / 2)):
        yield name, thermal, np.column_stack((1 - values, values))


def evaluate(scores, targets):
    probs = (scores + 1) / (scores.sum(axis=1, keepdims=True) + 2)
    if targets.ndim == 1:
        return dict(correct=int((scores.argmax(axis=1) == targets).sum()),
                    ce=float(-np.log(probs[np.arange(len(targets)), targets]).mean()))
    return dict(rmse=float(np.sqrt(np.mean(np.square(probs[:, 1] - targets[:, 1])))),
                ce=float(-np.sum(targets * np.log(probs), axis=1).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--direct", action="store_true", help="run direct bit ICL only")
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--bit-threshold", type=float, default=1.)
    parser.add_argument("--threshold-schedule", choices=("constant", "linear"), default="constant")
    parser.add_argument("--threshold-end", type=float)
    args = parser.parse_args()
    if args.blocks < 0:
        parser.error("blocks must be nonnegative")
    if not args.direct and (args.blocks or args.bit_threshold != 1. or args.threshold_schedule != "constant"
                            or args.threshold_end is not None):
        parser.error("depth and threshold options require --direct")
    try:
        schedule = ThresholdSchedule(args.bit_threshold, UPDATES, args.threshold_schedule, args.threshold_end)
    except ValueError as exc:
        parser.error(str(exc))
    modes = ("icl-direct",) if args.direct else ("icl", "udlcl", "udlcl-shallow")
    for name, x, y in tasks():
        for mode in modes:
            if args.direct:
                network = ICLProgram.initialize(x.shape[1], 2, args.blocks, width=256, hidden_width=128,
                                                seeds=projection_seeds(args.seed, args.blocks))
                learner = DirectBitLearner(network)
            elif mode == "icl":
                learner = ICLLearner(x.shape[1], 2, config=replace(DEFAULT_ICL_CONFIG, seed=args.seed))
            else:
                depth = DEFAULT_UD_LCL_DEPTH if mode == "udlcl" else 1
                learner = UnifiedPlasticity(x.shape[1], 2, depth, config=replace(DEFAULT_UD_LCL_CONFIG, seed=args.seed))
            history = []
            elapsed = 0.
            names = ["embedding", *(f"residual_{i}_{j}" for i in range(1, args.blocks + 1) for j in (1, 2)), "head"]
            telemetry = {key: dict(outgoing_flips=0, receiver_flips=0) for key in names}
            for update in range(UPDATES):
                if args.direct:
                    start = perf_counter()
                    events, *_ = learner.step(x, y, threshold=schedule(update))
                    elapsed += perf_counter() - start
                    for stats, event in zip(telemetry.values(), events, strict=True):
                        stats["outgoing_flips"] += event.outgoing_flips
                        stats["receiver_flips"] += event.receiver_flips
                else:
                    learner.step(x, y)
                scores = learner.network.forward(x).scores
                history.append(evaluate(scores, y))
            np.testing.assert_array_equal(scores, learner.network.forward(x, packed=True).scores)
            if args.direct or mode == "icl":
                bits = sum(layer.logical_bits for layer in learner.network.projections)
            else:
                bits = (learner.network.embedding.bits.size + sum(r.tables.size for r in learner.network.readers)
                        + sum(layer.committed_lut_bits for layer in learner.layers))
            result = dict(history=history, bits=bits, first_exact=next(
                (i for i, row in enumerate(history, 1) if row.get("correct") == 64), None))
            if args.direct:
                bit_telemetry(learner, telemetry, UPDATES)
                result.update(fit_wall_seconds=elapsed, fit_examples_per_second=UPDATES * len(x) / elapsed,
                              blocks=args.blocks, threshold_schedule=asdict(schedule),
                              readiness_quantiles=READINESS_QUANTILES, telemetry=telemetry)
            write_report(args.destination / f"{name}-{mode}-{args.seed}.json", result)
            print(name, mode, args.seed, history[-1], flush=True)


if __name__ == "__main__":
    main()
