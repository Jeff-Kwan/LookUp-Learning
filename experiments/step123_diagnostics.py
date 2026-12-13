"""Shared support for constructive LCL experiments."""

from hashlib import sha256
import json
import numpy as np

def _adaptation_fingerprint(trainer):
    digest = sha256()

    def update(value):
        if isinstance(value, np.ndarray):
            digest.update(json.dumps((value.dtype.str, value.shape)).encode())
            digest.update(value.tobytes())
        elif isinstance(value, dict):
            for key, item in sorted(value.items()):
                digest.update(json.dumps(key).encode())
                update(item)
        else:
            digest.update(json.dumps(value, sort_keys=True).encode())

    if trainer.adaptation is not None:
        update(trainer.adaptation.to_payload(arrays=True))
    return digest.hexdigest()
