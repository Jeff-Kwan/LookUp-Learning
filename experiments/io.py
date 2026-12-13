"""Atomic JSON and gzip JSON result files."""


import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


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
