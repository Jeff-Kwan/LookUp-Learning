"""Canonical MNIST archives, deterministic splits, and packed threshold encoding."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
from random import Random
import struct
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.error import URLError
from urllib.request import urlopen

from .bitvectors import _require_int, pack

try:
    import numpy as _numpy
except ImportError:
    _numpy = None


PIXELS_PER_IMAGE = 28 * 28
PIXEL_THRESHOLD = 128
DEFAULT_CACHE = Path("data/mnist")
_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)
_SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


@dataclass(frozen=True)
class Images:
    """Immutable row-major grayscale records and their digit labels."""

    pixels: bytes
    labels: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.pixels, bytes) or not isinstance(self.labels, bytes):
            raise TypeError("MNIST pixels and labels must be immutable bytes")
        if len(self.pixels) != len(self.labels) * PIXELS_PER_IMAGE:
            raise ValueError("each MNIST label must correspond to one complete image")
        if any(label >= 10 for label in self.labels):
            raise ValueError("MNIST labels must be digits 0 through 9")

    def __len__(self) -> int:
        return len(self.labels)


@dataclass(frozen=True)
class MNIST:
    """Original training split and, if requested, the separate official test split."""

    train: Images
    test: Images | None


class Batch(NamedTuple):
    """One packed bitvector per input pixel, with labels in the same example order."""

    inputs: tuple[int, ...]
    labels: bytes


def _checked_archive(name: str, payload: bytes) -> bytes:
    if hashlib.sha256(payload).hexdigest() != _SHA256[name]:
        raise ValueError(f"MNIST archive SHA-256 mismatch: {name}")
    return payload


def _archive(cache: Path, name: str, download: bool) -> bytes:
    path = cache / name
    if path.is_file():
        return _checked_archive(name, path.read_bytes())
    if not download:
        raise FileNotFoundError(f"Missing MNIST archive {path}. Use download=True to fetch it.")

    cache.mkdir(parents=True, exist_ok=True)
    errors = []
    for mirror in _MIRRORS:
        try:
            with urlopen(mirror + name, timeout=30) as stream:
                payload = _checked_archive(name, stream.read())
        except (URLError, TimeoutError, ValueError) as error:
            errors.append(f"{mirror}: {error}")
            continue
        temporary = None
        try:
            with NamedTemporaryFile(dir=cache, prefix=".mnist-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return payload

    raise OSError(f"Could not download {name}: " + " | ".join(errors))


def _decode(images_idx: bytes, labels_idx: bytes, expected_count: int) -> Images:
    if len(images_idx) < 16 or len(labels_idx) < 8:
        raise ValueError("Truncated MNIST IDX header")
    magic, count, rows, columns = struct.unpack_from(">IIII", images_idx)
    if (magic, count, rows, columns) != (2051, expected_count, 28, 28):
        raise ValueError("Unexpected MNIST image header")
    if struct.unpack_from(">II", labels_idx) != (2049, expected_count):
        raise ValueError("Unexpected MNIST label header")
    if len(images_idx) != 16 + expected_count * PIXELS_PER_IMAGE or len(labels_idx) != 8 + expected_count:
        raise ValueError("MNIST payload length does not match its IDX headers")
    return Images(images_idx[16:], labels_idx[8:])


def _load_split(cache: Path, prefix: str, expected_count: int, download: bool) -> Images:
    images = gzip.decompress(_archive(cache, f"{prefix}-images-idx3-ubyte.gz", download))
    labels = gzip.decompress(_archive(cache, f"{prefix}-labels-idx1-ubyte.gz", download))
    return _decode(images, labels, expected_count)


def load_mnist(
    data_dir: str | Path = DEFAULT_CACHE, *, download: bool = False, include_test: bool = True
) -> MNIST:
    """Read checksum-verified IDX archives, fetching missing files on request.

    Set include_test=False for training and validation runs to leave official test data unopened.
    """
    cache = Path(data_dir)
    train = _load_split(cache, "train", 60_000, download)
    test = _load_split(cache, "t10k", 10_000, download) if include_test else None
    return MNIST(train, test)


def stratified_split(
    labels: Sequence[int], *, seed: int = 42, validation_size: int = 5_000
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return disjoint train and validation indices in original dataset order."""
    _require_int(seed, "split seed")
    _require_int(validation_size, "validation size")
    size = len(labels)
    if not 0 < validation_size < size:
        raise ValueError("validation size must be positive and smaller than the dataset")

    classes: list[list[int]] = [[] for _ in range(10)]
    for index, label in enumerate(labels):
        _require_int(label, "digit label")
        if not 0 <= label < len(classes):
            raise ValueError("MNIST labels must be digits 0 through 9")
        classes[label].append(index)
    # Largest remainder preserves the total validation size. Ties follow digit order.
    quotas = [len(rows) * validation_size // size for rows in classes]
    remainders = sorted(range(10), key=lambda digit: (-(len(classes[digit]) * validation_size % size), digit))
    for digit in remainders[:validation_size - sum(quotas)]:
        quotas[digit] += 1

    rng = Random(seed)
    held_out = set()
    for rows, quota in zip(classes, quotas):
        held_out.update(rng.sample(rows, quota))
    return tuple(index for index in range(size) if index not in held_out), tuple(sorted(held_out))


def encode_images(pixels: bytes) -> tuple[int, ...]:
    """Flatten row-major images with pixel >= 128 and pack bit j from image j."""
    if not pixels or len(pixels) % PIXELS_PER_IMAGE:
        raise ValueError("expected a positive number of complete 28×28 images")
    if _numpy is not None:
        rows = _numpy.frombuffer(pixels, dtype=_numpy.uint8).reshape(-1, PIXELS_PER_IMAGE)
        encoded = _numpy.packbits(rows.T >= PIXEL_THRESHOLD, axis=1, bitorder="little")
        return tuple(int.from_bytes(column.tobytes(), "little") for column in encoded)

    rows = [pixels[i:i + PIXELS_PER_IMAGE] for i in range(0, len(pixels), PIXELS_PER_IMAGE)]
    return tuple(pack(pixel >= PIXEL_THRESHOLD for pixel in column) for column in zip(*rows))


def iter_batches(images: Images, indices: Sequence[int], batch_size: int) -> Iterator[Batch]:
    """Pack images in the supplied index order, including the final short batch."""
    _require_int(batch_size, "batch size")
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    for start in range(0, len(indices), batch_size):
        rows = []
        labels = bytearray()
        for index in indices[start:start + batch_size]:
            _require_int(index, "image index")
            if not 0 <= index < len(images):
                raise IndexError(f"MNIST image index out of range: {index}")
            offset = index * PIXELS_PER_IMAGE
            rows.append(images.pixels[offset:offset + PIXELS_PER_IMAGE])
            labels.append(images.labels[index])
        yield Batch(encode_images(b"".join(rows)), bytes(labels))
