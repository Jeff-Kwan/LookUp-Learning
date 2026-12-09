"""Compare exact synthetic hard-label learning with the Step 12.5 tag."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def _fingerprints():
    import numpy as np

    from lcl.architecture import build_programmable_classifier, model_to_payload
    from lcl.learner import ArrayTrainer

    x = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.uint8)
    a = x[:, :3].sum(axis=1) >= 2
    b = x[:, 3:].sum(axis=1) % 2
    c = np.isin(x[:, (1, 3, 5)].sum(axis=1), (1, 2))
    y = (a.astype(np.intp) + b + c >= 2).astype(np.intp)
    for width in (8, 16, 32, 64, 128):
        for seed in (42, 43, 44):
            model = build_programmable_classifier(6, (width,), 2, seed)
            learner = ArrayTrainer(model, policy="statistical", objective="count", backward="additive", eta=1, threshold=2)
            digest = sha256()
            for _ in range(100):
                update = learner.step((x, y))
                for family in update.entries.values():
                    digest.update(family.eligible.tobytes())
                    digest.update(family.accepted.tobytes())
            for memory in learner.adaptation.states.values():
                for array in memory.to_payload(arrays=True).values():
                    digest.update(array.tobytes())
            digest.update(json.dumps(model_to_payload(learner.snapshot()[0]), sort_keys=True).encode())
            print(width, seed, digest.hexdigest())


def compare(output):
    from .io import write_report

    root = Path(__file__).resolve().parents[1]
    reference = "step125-research"
    archived = subprocess.check_output(["git", "archive", "--format=zip", reference, "lcl"], cwd=root)
    command = [sys.executable, str(Path(__file__).resolve()), "--fingerprints"]
    with TemporaryDirectory(prefix="lcl-step126-reference-") as directory:
        with ZipFile(BytesIO(archived)) as files:
            files.extractall(directory)
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        current = subprocess.check_output(command, cwd=directory, env={**env, "PYTHONPATH": str(root)})
        previous = subprocess.check_output(command, cwd=directory, env={**env, "PYTHONPATH": directory})
    if current != previous:
        raise AssertionError("Synthetic hard-label fingerprints differ at the Step 12.5 tag.")
    write_report(output, {
        "reference_tag": reference, "task": "overlapping-teacher", "threshold": 2, "updates_per_run": 100,
        "equal": True, "sha256": sha256(current).hexdigest(),
        "runs": [{"width": int(w), "seed": int(s), "sha256": digest}
                 for w, s, digest in (line.split() for line in current.decode().splitlines())],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fingerprints", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fingerprints:
        _fingerprints()
    elif args.output is not None:
        compare(args.output)
    else:
        parser.error("--output is required")


if __name__ == "__main__":
    main()
