"""Compare fixed fan-out and additive sequential replay in compatible units."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .io import write_report
from .step122_checkpoint import load_checkpoint
from .step123_equivalence import _verified_science


def _load(path, name):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return next(run for run in json.load(stream)["runs"] if run["configuration"]["name"] == name)


def verify(fixed, raw):
    _verified_science(fixed["history"], raw["history"])
    a, b = (load_checkpoint(run["checkpoint_path"]) for run in (fixed, raw))
    if a.model != b.model or a.state != b.state or a.adaptation["rng"] != b.adaptation["rng"]:
        raise AssertionError("sequential replay ended with different executables, pressure, or RNG")

    layers = a.model.hidden_widths
    shifts = {}
    for name, left in a.adaptation["families"].items():
        right = b.adaptation["families"][name]
        shift = 0
        if name.startswith("bank"):
            index = int(name.partition(".")[0][4:])
            for fanout in layers[index + 1:]:
                if fanout & (fanout - 1):
                    raise ValueError("the bitwise assay requires binary-power fan-outs")
                shift += fanout.bit_length() - 1
        adjusted = left["exponent"] + shift * (left["squared"] > 0)
        if not np.array_equal(adjusted, right["exponent"]):
            raise AssertionError(f"numerical scale differs after alignment for {name}")
        for field in ("signed", "squared"):
            if not np.array_equal(left[field].view(np.uint32), right[field].view(np.uint32)):
                raise AssertionError(f"{field} mantissas differ for {name}")
        shifts[name] = shift

    return {"fixed": fixed["configuration"], "additive": raw["configuration"], "examples": fixed["examples"],
            "updates": fixed["updates"], "matched_metrics_and_executable": True,
            "expected_and_verified_exponent_shifts": shifts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", required=True, type=Path)
    parser.add_argument("--additive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    fixed, raw = _load(args.fixed, "four-identity-42"), _load(args.additive, "four-additive-42")
    write_report(args.output, verify(fixed, raw))


if __name__ == "__main__":
    main()
