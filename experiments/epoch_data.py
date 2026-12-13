"""Binarized MNIST split and deterministic minibatch order for UD-LCL."""

from hashlib import sha256
from random import Random
import struct

import numpy as np

from lcl.mnist import _SHA256, load_mnist, stratified_split


BATCH = 512
SPLIT_SEED = 42
ORDER_SEED = 4201


def _index_digest(indices):
    """Record exact index order as a portable hash of little-endian uint32s."""
    return sha256(struct.pack(f"<{len(indices)}I", *indices)).hexdigest()


class Data:
    """Keep only the official training archive, split before constructing the clock."""

    def __init__(self, path):
        source = load_mnist(path, include_test=False).train
        train, val = stratified_split(source.labels, seed=SPLIT_SEED)
        pixels = np.frombuffer(source.pixels, dtype=np.uint8).reshape(-1, 784)
        labels = np.frombuffer(source.labels, dtype=np.uint8)
        self.train = (pixels[list(train)] >= 128).astype(np.float32)
        self.targets = labels[list(train)]
        self.validation = (pixels[list(val)] >= 128).astype(np.float32)
        self.val_targets = labels[list(val)]
        self.metadata = {"batch": BATCH, "input_threshold": 128, "training": len(train), "validation": len(val),
                         "split_seed": SPLIT_SEED, "first_order_seed": ORDER_SEED,
                         "training_archive_sha256": {k: v for k, v in _SHA256.items() if k.startswith("train-")},
                         "validation_order_sha256": _index_digest(val),
                         "first_train_order_sha256": _index_digest(np.asarray(train)[self.order(1)])}

    def order(self, epoch):
        order = list(range(len(self.targets)))
        Random(ORDER_SEED + epoch - 1).shuffle(order)
        return np.asarray(order)
