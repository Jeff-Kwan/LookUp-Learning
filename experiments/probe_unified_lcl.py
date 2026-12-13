"""Measure residual vote contributions and layer ablations in saved UD-LCL models."""

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lcl.count_loss import metrics
from lcl.unified import UnifiedProgram

from .epoch_data import BATCH, DEFAULT_DATA_DIR, IMAGE_WIDTH, load_probe_split
from .io import read_report, write_report


def ablate_bank(network, index):
    """Remove all votes and vote mass from a residual bank, keeping its interface."""
    banks = [bank.program for bank in network.banks]
    if not 0 <= index < len(banks) - 1:
        raise ValueError("only residual banks can be bypassed")
    banks[index] = replace(banks[index], modules=())
    return UnifiedProgram(banks, network.readers, network.embedding)


def _changed_by_class(before, after, labels, classes):
    rows = []
    for label in range(classes):
        selected = labels == label
        full = before[selected]
        bypassed = after[selected]
        rows.append(dict(label=label, examples=int(selected.sum()),
                         prediction_changed=int((full != bypassed).sum()),
                         correct_to_wrong=int(((full == label) & (bypassed != label)).sum()),
                         wrong_to_correct=int(((full != label) & (bypassed == label)).sum())))
    return rows


@dataclass
class _BankMeasurements:
    """Collect example-level votes, downstream bit changes, and bypass scores."""

    votes: list[np.ndarray] = field(default_factory=list)
    vote_shares: list[np.ndarray] = field(default_factory=list)
    changed_bits: list[np.ndarray] = field(default_factory=list)
    bypass_scores: list[np.ndarray] = field(default_factory=list)
    signed_change: np.ndarray | int = 0
    absolute_change: float = 0.

    def observe(self, trace, bypassed, index, width):
        reader = trace.readers[index]
        votes = trace.votes[index]
        after = reader.counts + votes
        displacement = after / (reader.mass + width) - reader.counts / reader.mass
        self.signed_change += displacement.sum(axis=0)
        self.absolute_change += float(np.abs(displacement).sum())

        total = after.sum(axis=1)
        self.votes.append(votes)
        self.vote_shares.append(np.divide(votes.sum(axis=1), total,
                                          out=np.zeros(len(votes)), where=total > 0))
        full_readers = (*trace.readers[index + 1:], trace.head_receiver)
        bypass_readers = (*bypassed.readers[index + 1:], bypassed.head_receiver)
        downstream = [np.count_nonzero(full.outputs != dropped.outputs, axis=1)
                      for full, dropped in zip(full_readers, bypass_readers, strict=True)]
        self.changed_bits.append(np.stack(downstream, axis=1))
        self.bypass_scores.append(bypassed.scores)


def probe(network, inputs, labels, *, batch_size=BATCH, packed=False):
    """Compare intact predictions with one mass-aware bypass per residual bank."""
    if network.embedding is None:
        raise ValueError("the probe requires an embedded Unified Deep LCL model")
    if not len(inputs) or len(inputs) != len(labels) or batch_size < 1:
        raise ValueError("provide aligned nonempty data and a positive batch size")
    bank_widths = [bank.program.width for bank in network.banks]
    bypasses = [ablate_bank(network, i) for i in range(len(bank_widths) - 1)]
    measurements = [_BankMeasurements() for _ in bypasses]
    score_batches = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        trace = network.forward(batch, packed=packed)
        score_batches.append(trace.scores)
        for i, (bypass, bank) in enumerate(zip(bypasses, measurements, strict=True)):
            bank.observe(trace, bypass.forward(batch, packed=packed), i, bank_widths[i])
    scores = np.concatenate(score_batches)
    predictions = scores.argmax(axis=1)
    full_metrics = metrics(scores, labels)
    arrays = dict(labels=labels, scores=scores)
    report = dict(examples=len(labels), packed=packed, bank_widths=bank_widths,
                  baseline=full_metrics, layers=[])
    for i, bank in enumerate(measurements):
        votes = np.concatenate(bank.votes)
        share = np.concatenate(bank.vote_shares)
        changes = np.concatenate(bank.changed_bits)
        bypassed = np.concatenate(bank.bypass_scores)
        predicted = bypassed.argmax(axis=1)
        delta = bypassed - scores
        width = bank_widths[i]
        mass = network.masses[i]
        bypass_metrics = metrics(bypassed, labels)
        names = [f"residual_{j + 1}_reader" for j in range(i + 1, len(bypasses))]
        names += ["classifier_reader", "classifier_hidden"]
        report["layers"].append(dict(
            layer=i + 1, width=width, mass_before=mass, mass_after=mass + width,
            mean_votes_per_example=float(votes.sum(axis=1).mean()),
            mean_share_of_post_layer_ones=float(share.mean()),
            mean_absolute_normalized_count_change=bank.absolute_change / votes.size,
            mean_votes_by_coordinate=votes.mean(axis=0).tolist(),
            mean_signed_normalized_change_by_coordinate=(bank.signed_change / len(votes)).tolist(),
            mean_changed_bits_by_stage=dict(zip(names, changes.mean(axis=0).tolist(), strict=True)),
            score_changed_fraction=float(np.any(delta, axis=1).mean()),
            prediction_changed_fraction=float((predicted != predictions).mean()),
            mean_absolute_score_change_by_class=np.abs(delta).mean(axis=0).tolist(),
            baseline_to_bypass_prediction_counts=np.bincount(
                predictions * scores.shape[1] + predicted, minlength=scores.shape[1] ** 2
            ).reshape(scores.shape[1], -1).tolist(),
            accuracy_delta=bypass_metrics["accuracy"] - full_metrics["accuracy"],
            ce_delta=bypass_metrics["ce"] - full_metrics["ce"], bypass=bypass_metrics,
            by_true_class=_changed_by_class(predictions, predicted, labels, scores.shape[1])))
        prefix = f"block_{i + 1}"
        arrays[f"{prefix}_votes"] = votes
        arrays[f"{prefix}_vote_share"] = share
        arrays[f"{prefix}_bypass_scores"] = bypassed
        arrays[f"{prefix}_changed_bits"] = changes
        arrays[f"{prefix}_changed_bit_stages"] = np.asarray(names)
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="saved UD-LCL JSON or JSON.gz executable")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", choices=("validation", "train", "test"), default="validation")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--packed", action="store_true", help="use packed integer execution")
    args = parser.parse_args()
    network = UnifiedProgram.from_payload(read_report(args.model))
    if network.embedding is None or network.embedding.bits.shape[1] != IMAGE_WIDTH:
        parser.error("MNIST inference requires a model with a 784-bit embedding input")
    inputs, labels, indices = load_probe_split(args.data_dir, args.split)
    report, arrays = probe(network, inputs, labels, packed=args.packed)
    report.update(model=str(args.model), split=args.split)
    args.destination.mkdir(parents=True, exist_ok=True)
    write_report(args.destination / "summary.json", report)
    np.savez_compressed(args.destination / "examples.npz", image_indices=indices, **arrays)
    print(f"{args.split} accuracy {report['baseline']['accuracy']:.2%}, CE {report['baseline']['ce']:.5f}")
    for layer in report["layers"]:
        print(f"Residual {layer['layer']} · vote share {layer['mean_share_of_post_layer_ones']:.2%} · "
              f"prediction changes {layer['prediction_changed_fraction']:.2%} · "
              f"bypass accuracy {layer['bypass']['accuracy']:.2%} · "
              f"bypass CE {layer['bypass']['ce']:.5f}")


if __name__ == "__main__":
    main()
