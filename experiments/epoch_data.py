"""Binarized MNIST split and deterministic minibatch order for ICL experiments."""

from hashlib import sha256
from random import Random
import struct

import numpy as np

from .mnist import PIXELS_PER_IMAGE, PIXEL_THRESHOLD, _SHA256, load_mnist, stratified_split


BATCH = 512
SPLIT_SEED = 42
ORDER_SEED = 4201


def _index_digest(indices):
    """Record exact index order as a portable hash of little-endian uint32s."""
    return sha256(struct.pack(f"<{len(indices)}I", *indices)).hexdigest()


def _binarize(images, indices):
    pixels = np.frombuffer(images.pixels, dtype=np.uint8).reshape(-1, PIXELS_PER_IMAGE)
    labels = np.frombuffer(images.labels, dtype=np.uint8)
    return (pixels[indices] >= PIXEL_THRESHOLD).astype(np.uint8), labels[indices]


class Data:
    """Binarized training and validation splits with deterministic epoch order."""

    def __init__(self, path):
        source = load_mnist(path, include_test=False).train
        train, val = stratified_split(source.labels, seed=SPLIT_SEED)
        self.train, self.targets = _binarize(source, np.asarray(train))
        self.validation, self.val_targets = _binarize(source, np.asarray(val))
        self.metadata = {"batch": BATCH, "input_threshold": PIXEL_THRESHOLD, "training": len(train), "validation": len(val),
                         "split_seed": SPLIT_SEED, "first_order_seed": ORDER_SEED,
                         "training_archive_sha256": {k: v for k, v in _SHA256.items() if k.startswith("train-")},
                         "validation_order_sha256": _index_digest(val),
                         "first_train_order_sha256": _index_digest(np.asarray(train)[self.order(1)])}

    def order(self, epoch):
        order = list(range(len(self.targets)))
        Random(ORDER_SEED + epoch - 1).shuffle(order)
        return np.asarray(order)
