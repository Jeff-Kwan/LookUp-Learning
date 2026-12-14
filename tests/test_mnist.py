"""MNIST tests use small fixtures and require no network or dataset installation."""

from collections import Counter
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments import mnist


def idx_data(pixels, labels):
    return (
        struct.pack(">IIII", 2051, len(labels), 28, 28) + pixels,
        struct.pack(">II", 2049, len(labels)) + labels,
    )


class MNISTTests(unittest.TestCase):
    def test_loads_verified_archives_and_rejects_corruption(self):
        pixels, labels = bytes(mnist.PIXELS_PER_IMAGE * 2), bytes([0, 9])
        image_idx, label_idx = idx_data(pixels, labels)
        names = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
        archives = {name: gzip.compress(idx) for name, idx in zip(names, (image_idx, label_idx))}
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in archives.items()}
        with TemporaryDirectory() as directory, patch.dict(mnist._SHA256, digests):
            cache = Path(directory)
            for name, data in archives.items():
                (cache / name).write_bytes(data)
            self.assertEqual(mnist._load_split(cache, "train", 2, False), mnist.Images(pixels, labels))
            (cache / names[0]).write_bytes(archives[names[0]][:-1])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                mnist._load_split(cache, "train", 2, False)

    def test_idx_checks_shape_magic_label_range_and_length(self):
        image_idx, label_idx = idx_data(bytes(mnist.PIXELS_PER_IMAGE), bytes([3]))
        self.assertEqual(mnist._decode(image_idx, label_idx, 1).labels, b"\x03")
        with self.assertRaisesRegex(ValueError, "image header"):
            mnist._decode(struct.pack(">IIII", 2051, 1, 14, 56) + image_idx[16:], label_idx, 1)
        with self.assertRaisesRegex(ValueError, "label header"):
            mnist._decode(image_idx, struct.pack(">II", 2048, 1) + label_idx[8:], 1)
        with self.assertRaisesRegex(ValueError, "payload length"):
            mnist._decode(image_idx[:-1], label_idx, 1)
        with self.assertRaisesRegex(ValueError, "range|digits"):
            mnist._decode(image_idx, label_idx[:-1] + b"\x0a", 1)

    def test_download_tries_next_mirror_and_writes_only_verified_bytes(self):
        name = "train-labels-idx1-ubyte.gz"
        payload = gzip.compress(struct.pack(">II", 2049, 1) + b"\x04")
        expected = hashlib.sha256(payload).hexdigest()
        with TemporaryDirectory() as directory, patch.dict(mnist._SHA256, {name: expected}):
            cache = Path(directory) / "mnist"
            with self.assertRaisesRegex(FileNotFoundError, "download=True"):
                mnist._archive(cache, name, download=False)
            with patch.object(mnist, "urlopen", side_effect=(BytesIO(b"invalid"), BytesIO(payload))) as open_url:
                self.assertEqual(mnist._archive(cache, name, download=True), payload)
                self.assertEqual(open_url.call_count, 2)
            self.assertEqual((cache / name).read_bytes(), payload)
            self.assertEqual(list(cache.iterdir()), [cache / name])

    def test_training_mode_leaves_official_test_data_unopened(self):
        fixture = mnist.Images(bytes(mnist.PIXELS_PER_IMAGE), bytes([7]))
        with patch.object(mnist, "_load_split", return_value=fixture) as read_split:
            self.assertEqual(mnist.load_mnist("cache", include_test=False), mnist.MNIST(fixture, None))
            read_split.assert_called_once_with(Path("cache"), "train", 60_000, False)

    def test_stratifies_without_overlap_or_dropping_examples(self):
        labels = bytes([0] * 46 + [1] * 31 + [2] * 13 + [3] * 10)
        train, validation = mnist.stratified_split(labels, validation_size=17)
        self.assertEqual((len(train), len(validation)), (83, 17))
        self.assertEqual(set(train) | set(validation), set(range(100)))
        self.assertTrue(set(train).isdisjoint(validation))
        self.assertEqual(Counter(labels[index] for index in validation), {0: 8, 1: 5, 2: 2, 3: 2})
        self.assertEqual((train, validation), mnist.stratified_split(labels, validation_size=17))
        self.assertNotEqual(validation, mnist.stratified_split(labels, seed=43, validation_size=17)[1])


if __name__ == "__main__":
    unittest.main()
