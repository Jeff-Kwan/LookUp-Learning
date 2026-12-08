"""File and argument conventions for the active MNIST experiments."""

import argparse
import gzip
import json
from pathlib import Path


def write_report(path, data):
    """Save JSON, compressed when the requested suffix is .gz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def add_data_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--download", action="store_true", help="fetch missing MNIST files")
