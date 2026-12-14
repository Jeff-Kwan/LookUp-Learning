"""Shared command-line settings, evaluation, and telemetry for training runners."""

from argparse import ArgumentTypeError
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from lcl.count_loss import metrics

from .epoch_data import BATCH, DEFAULT_DATA_DIR


READINESS_QUANTILES = (0, .05, .25, .5, .75, .95, 1)


def _nonnegative_price(value):
    price = float(value)
    if not np.isfinite(price) or price < 0:
        raise ArgumentTypeError("module penalty must be finite and nonnegative")
    return price


def add_module_penalty_argument(parser, *, default):
    parser.add_argument("--module-penalty", type=_nonnegative_price, default=default,
                        help="count CE price per published module (default: %(default)s)")


def add_training_arguments(parser, destination, *, depth=None, depths=(1, 2, 4)):
    parser.add_argument("--depth", type=int, choices=depths, default=depth, required=depth is None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--destination", type=Path, default=Path(destination))


def parse_training_args(parser):
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    return args


def evaluate(network, inputs, targets):
    scores = np.concatenate([network.forward(inputs[start:start + BATCH]).scores
                             for start in range(0, len(inputs), BATCH)])
    return metrics(scores, targets)


def lifecycle_counts(event):
    return dict(commit=len(event.added), retire=len(event.removed), refine=len(event.refinements),
                recycle=event.recycled, restart=len(event.restarted_ages),
                reflected=event.reflected_replacements)


def model_sizes(learner):
    network = learner.network
    widths = [bank.program.width for bank in network.banks]
    bank_bits = [layer.committed_lut_bits for layer in learner.layers]
    embedding = network.embedding
    fixed_bits = 0 if embedding is None else embedding.bits.size
    fixed_bits += sum(reader.tables.size for reader in network.readers)
    return dict(widths=widths, bank_bits=bank_bits, fixed_bits=fixed_bits,
                total_bits=sum(bank_bits) + fixed_bits)



def bit_telemetry(learner, telemetry, steps):
    for stats, layer in zip(telemetry.values(), learner.layers, strict=True):
        readiness, frequency = {}, {}
        for family in ("outgoing", "receiving"):
            values = getattr(layer.inertia, family)
            if values is None:
                continue
            key = "outgoing_flips" if family == "outgoing" else "receiver_flips"
            readiness[family] = dict(
                quantiles=np.quantile(values, READINESS_QUANTILES).tolist(),
                fraction_negative=float(np.mean(values < 0)), fraction_zero=float(np.mean(values == 0)),
            )
            frequency[family] = stats[key] / (steps * values.size)
        stats["readiness"] = readiness
        stats["flip_frequency"] = frequency


def update_workers(count):
    """Keep the same worker pool across training steps."""
    return ThreadPoolExecutor(count) if count > 1 else nullcontext(None)
