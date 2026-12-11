"""Shared result-file conventions and MNIST argument definitions."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_gzip_report(path):
    """Load a gzip-compressed JSON report."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_report(path, data):
    """Save JSON, compressed when the requested suffix is .gz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with NamedTemporaryFile(dir=path.parent, prefix=".report-", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with opener(temporary, "wt", encoding="utf-8") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def add_data_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--download", action="store_true", help="fetch missing MNIST files")
