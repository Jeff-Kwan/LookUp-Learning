"""Measure learned mixer contributions and profile packed kernels on fixed rows."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import process_time

from lrp.adaptation105 import AdaptationMetrics, propose_dense_update
from lrp.architecture import load_model
from lrp.bitvectors import batch_mask
from lrp.credit105 import PropagationMetrics, propagate_graded
from lrp.dense import DenseMetrics, DenseReceiver, dense_trace
from lrp.graded_credit import AGREEMENT_SCALE, weighted_entry_evidence
from lrp.objectives import classification_scores
from lrp.objectives105 import direct_supervision
from lrp.optimization import initialize_state
from lrp.program import forward
from lrp.training import evaluate

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step105_learning import build_condition, catalog


def _variants(initial, trained):
    groups = ("new_dependencies", "previously_active", "all_mixer")
    variants = {group: [] for group in groups}
    counts = {group: 0 for group in (*groups, "removed_dependencies")}
    activation = []
    activation_entries = 0
    for before, after in zip(initial.program.cells, trained.program.cells, strict=True):
        if not isinstance(after, DenseReceiver):
            for cells in variants.values():
                cells.append(after)
            activation.append(after)
            continue
        activation.append(replace(after, activation=before.activation))
        activation_entries += (before.activation ^ after.activation).bit_count()
        masks = {group: 0 for group in groups}
        for edge, (old, new) in enumerate(zip(before.mixer_codes, after.mixer_codes, strict=True)):
            if old == new:
                continue
            if old in (0, 3) and new in (1, 2):
                masks["new_dependencies"] |= 3 << (2 * edge)
                counts["new_dependencies"] += 1
            if old in (1, 2):
                masks["previously_active"] |= 3 << (2 * edge)
                counts["previously_active"] += 1
                counts["removed_dependencies"] += new in (0, 3)
            masks["all_mixer"] |= 3 << (2 * edge)
            counts["all_mixer"] += 1
        for group in groups:
            mask = masks[group]
            restored = (after.mixer & ~mask) | (before.mixer & mask)
            variants[group].append(replace(after, mixer=restored))
    if activation_entries:
        variants["activation"] = activation
    return counts, activation_entries, {
        group: replace(trained, program=replace(trained.program, cells=tuple(cells)))
        for group, cells in variants.items()
    }


def _profile(model, batch):
    program = model.program
    inputs, labels = batch
    size, cache = len(labels), {}
    trace = forward(program, inputs, size, aggregation_cache=cache)
    dense = DenseMetrics()
    for signal, cell in enumerate(program.cells, start=program.n_inputs):
        if isinstance(cell, DenseReceiver):
            result = dense_trace(cell, trace, batch_mask(size), metrics=dense)
            if result.output != trace[signal]:
                raise RuntimeError("instrumented receiver output differs from ordinary execution")
    scores = classification_scores(model, trace, size)
    direct, support = direct_supervision(model, trace, labels, size, objective="cross_entropy", scores=scores)
    credit_metrics = PropagationMetrics()
    credit = propagate_graded(program, trace, direct, support, size, mode="full", aggregation_cache=cache,
                              propagate_inputs=False, metrics=credit_metrics)
    adaptation = AdaptationMetrics()
    state = initialize_state(program, program.trainable_signals)
    started = process_time()
    evidence = weighted_entry_evidence(program, trace, credit.weights, program.trainable_signals, size,
                                       aggregation_cache=cache)
    evidence_cpu = process_time() - started
    propose_dense_update(state, trace, evidence, size, 32 * AGREEMENT_SCALE, weights=credit.weights,
                         mode="top-one", conditional=True, profile=adaptation, aggregation_cache=cache)
    return {"examples": size, "dense": asdict(dense), "credit": asdict(credit_metrics),
            "entry_evidence_cpu_seconds": evidence_cpu, "adaptation": adaptation.summary()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--models", type=Path, default=Path("experiments/results/step105-models"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=2048)
    results = {"dataset": data.metadata, "runs": [], "profiles": []}
    for epoch, name in (
        (1, "dense-hinge-mixer"), (1, "dense-ce-mixer"), (5, "dense-ce-mixer"),
        (5, "dense-ce-full"), (5, "dense-ce-mixer-top-one"), (5, "dense-ce-full-top-one"),
        (5, "dense-ce-full-top-one-conditional"),
    ):
        initial = build_condition(catalog()[name])
        trained = load_model(args.models / f"epoch{epoch}" / f"{name}-42.json")
        counts, activation_entries, variants = _variants(initial, trained)
        evaluations = {group: evaluate(model, data.validation, common_metrics=True, class_diagnostics=True)
                       for group, model in {"trained": trained, **variants}.items()}
        results["runs"].append({"condition": name, "epoch": epoch, "changed_connections": counts,
                                "changed_activation_entries": activation_entries,
                                "frozen_counterfactuals": evaluations})
    initial = build_condition(catalog()["dense-ce-full"])
    results["profiles"] = [_profile(initial, batch) for batch in data.train[0]]
    write_report(args.output, results)


if __name__ == "__main__":
    main()
