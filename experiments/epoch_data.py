"""Shared packed dataset partitions with a predetermined order for each epoch."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
import struct
from time import perf_counter, process_time

from lrp.mnist import Batch, iter_batches, load_mnist, stratified_split

ORDER_METADATA = ("order_seeds", "train_order_sha256", "validation_order_sha256")


@dataclass(frozen=True)
class PreparedEpochs:
    """A tuple of packed epochs and a single read-only validation partition."""

    train: tuple[tuple[Batch, ...], ...]
    validation: tuple[Batch, ...]
    metadata: dict


def _index_digest(indices):
    """Record exact index order as a portable hash of little-endian uint32s."""
    return sha256(struct.pack(f"<{len(indices)}I", *indices)).hexdigest()


def prepare_epochs(
    data_dir: Path,
    *,
    batch_size: int,
    split_seed: int,
    order_seed: int,
    epochs: int,
    download: bool = False,
    train_limit: int | None = None,
    validation_limit: int | None = None,
) -> PreparedEpochs:
    """Shuffle the same training examples afresh with seeds order_seed + epoch."""
    if epochs < 1 or batch_size < 1 or (train_limit is not None and train_limit < 1) or (
        validation_limit is not None and validation_limit < 1
    ):
        raise ValueError("epoch count, batch size, and subset limits must be positive")
    started, wall = process_time(), perf_counter()
    dataset = load_mnist(data_dir, download=download, include_test=False)
    train, validation = stratified_split(dataset.train.labels, seed=split_seed)
    if train_limit is not None and train_limit > len(train):
        raise ValueError("training subset limit exceeds the partition")
    if validation_limit is not None and validation_limit > len(validation):
        raise ValueError("validation subset limit exceeds the partition")
    validation = validation[:validation_limit]
    first = list(train)
    Random(order_seed).shuffle(first)
    first = first[:train_limit]
    available = train if train_limit is None else sorted(first)
    orders = [first]
    seeds = list(range(order_seed, order_seed + epochs))
    for seed in seeds[1:]:
        shuffled = list(available)
        Random(seed).shuffle(shuffled)
        orders.append(shuffled)

    train_counts = Counter(dataset.train.labels[index] for index in first)
    validation_counts = Counter(dataset.train.labels[index] for index in validation)
    majority = max(range(10), key=lambda label: (train_counts[label], -label))
    packed_epochs = tuple(tuple(iter_batches(dataset.train, order, batch_size)) for order in orders)
    validation_batches = tuple(iter_batches(dataset.train, validation, batch_size))
    return PreparedEpochs(packed_epochs, validation_batches, {
        "split_seed": split_seed,
        "order_seed": order_seed,
        "order_seeds": seeds,
        "nominal_batch_size": batch_size,
        "train_examples": len(first),
        "validation_examples": len(validation),
        "train_class_counts": [train_counts[i] for i in range(10)],
        "validation_class_counts": [validation_counts[i] for i in range(10)],
        "train_order_sha256": [_index_digest(order) for order in orders],
        "validation_order_sha256": _index_digest(validation),
        "majority_baseline": {
            "class": majority,
            "train_accuracy": train_counts[majority] / len(first),
            "validation_accuracy": validation_counts[majority] / len(validation),
        },
        "data_cpu_seconds": process_time() - started,
        "data_wall_seconds": perf_counter() - wall,
        "input_encoding": "row-major unsigned grayscale >= 128",
    })
