"""Train Dense Tape LCL on binarized MNIST and record bank and credit telemetry."""

import argparse
from collections import Counter
import resource
from time import perf_counter, process_time

import numpy as np

from lcl.count_loss import metrics
from lcl.plasticity import PlasticityConfig
from lcl.tape import TapePlasticity, TapeProgram

from .epoch_data import BATCH, Data
from .io import run_directory, write_checkpoint
from .training import add_training_arguments, evaluate, lifecycle_counts, model_sizes, parse_training_args


def shuffled_exports(network, validation, targets):
    """Measure the final classifier's direct reliance on each downstream tape slice."""
    if len(network.prefixes) == 1:
        return []
    tape = np.concatenate([network.forward(validation[start:start + BATCH]).tape
                           for start in range(0, len(validation), BATCH)])
    order = np.random.default_rng(42).permutation(len(tape))
    results = []
    for left, right in zip(network.prefixes[:-1], network.prefixes[1:], strict=True):
        shuffled = tape.copy()
        shuffled[:, left:right] = tape[order, left:right]
        _, scores = network.classify(shuffled)
        results.append(metrics(scores, targets))
    return results


def _fit_epoch(learner, data, train, epoch):
    lifecycle = [Counter() for _ in learner.layers]
    timing, embedding_flips = Counter(), Counter()
    counts = [dict() for _ in range(len(learner.layers) + 1)]
    order = data.order(epoch)
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        events, embedding, blocks, phases = learner.step(train[rows], data.targets[rows])
        timing.update(phases)
        for row, event, block in zip(lifecycle, events, blocks, strict=True):
            row.update(lifecycle_counts(event), export_lut_flips=block.get("reader_flips", 0))
            for family, flips, coverage in zip(("mixer", "receiving", "outgoing"),
                                               event.changed_entries, event.evidence_counts, strict=True):
                row[family + "_flips"] += flips
                block["prospective_" + family] = coverage
        embedding_flips.update(mixer=embedding["embedding_mixer_flips"], cqlut=embedding.get("reader_flips", 0))
        for aggregate, block in zip(counts, (embedding, *blocks), strict=True):
            for name, pair in block.items():
                if isinstance(pair, tuple):
                    bucket = aggregate.setdefault(name, Counter())
                    bucket.update(nonzero=pair[0], total=pair[1])
    return lifecycle, timing, embedding_flips, counts


def run(data, depth, epochs, path, config, *, head_reads_embedding=True, seed_intermediate=False,
        binary_vote=False, smooth=False):
    learner = TapePlasticity(data.train.shape[1], 10, depth, config=config,
                             head_reads_embedding=head_reads_embedding, seed_intermediate=seed_intermediate,
                             binary_vote=binary_vote, smooth=smooth)
    train = data.train.astype(np.uint8, copy=False)
    validation = data.validation.astype(np.uint8, copy=False)
    path = run_directory(path)
    network = learner.network
    history = []
    report = dict(depth=depth, tape_prefixes=network.prefixes, head_reads_embedding=head_reads_embedding,
                  activation="binary_vote" if binary_vote else "cqlut", smooth_credit=smooth,
                  initial_intermediate_width=int(seed_intermediate), config=config.settings(),
                  dataset=data.metadata, history=history)
    for epoch in range(1, epochs + 1):
        wall_start, cpu_start = perf_counter(), process_time()
        lifecycle, timing, embedding_flips, counts = _fit_epoch(learner, data, train, epoch)
        fit_wall = perf_counter() - wall_start
        evaluation_start = process_time()
        training = evaluate(network, train, data.targets)
        val = evaluate(network, validation, data.val_targets)
        ablation = shuffled_exports(network, validation, data.val_targets) if epoch == epochs else []
        timing["evaluation"] = process_time() - evaluation_start
        verify_start = process_time()
        payload = network.payload()
        exported = TapeProgram.from_payload(payload)
        packed = exported.forward(validation[:64], packed=True)
        affine = network.forward(validation[:64])
        np.testing.assert_array_equal(packed.scores, affine.scores)
        np.testing.assert_array_equal(packed.tape, affine.tape)
        timing["packed_check"] = process_time() - verify_start
        sizes = model_sizes(learner)
        row = dict(epoch=epoch, training=training, validation=val, tape_bits=network.prefixes[-1],
                   **sizes, lifecycle=lifecycle, embedding_flips=embedding_flips, evidence=counts,
                   cpu_seconds=process_time() - cpu_start, fit_wall_seconds=fit_wall,
                   epoch_wall_seconds=perf_counter() - wall_start, cpu_phases=dict(timing),
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if epoch == epochs:
            row["shuffled_export_validation"] = ablation
        history.append(row)
        write_checkpoint(path, payload, report)
        print(f"DT-LCL depth {depth} epoch {epoch} "
              f"train {training['accuracy']:.4f}/{training['ce']:.5f} "
              f"val {val['accuracy']:.4f}/{val['ce']:.5f} widths {sizes['widths']} "
              f"bits {row['total_bits']} fit {fit_wall:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser, "artifacts/dense-tape-lcl")
    parser.add_argument("--head-exports-only", action="store_true", help="give the classifier only appended tape bits")
    parser.add_argument("--seed-intermediate", action="store_true", help="publish one random module per intermediate bank initially")
    credit = parser.add_mutually_exclusive_group()
    credit.add_argument("--binary-vote", action="store_true", help="use strict majority with voting-proportion credit")
    credit.add_argument("--smooth-credit", action="store_true", help="use UD-LCL central-difference credit with CQLUTs")
    args = parse_training_args(parser)
    if args.head_exports_only and args.depth == 1:
        parser.error("--head-exports-only requires depth 2 or 4")
    config = PlasticityConfig(retirement_budget_bits=args.budget or None, budget_admission_offset=bool(args.budget))
    run(Data(args.data_dir), args.depth, args.epochs, args.destination / f"depth-{args.depth}", config,
        head_reads_embedding=not args.head_exports_only, seed_intermediate=args.seed_intermediate,
        binary_vote=args.binary_vote, smooth=args.smooth_credit)


if __name__ == "__main__":
    main()
