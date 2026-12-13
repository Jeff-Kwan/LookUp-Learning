"""Hash the example order for constructive MNIST checkpoints."""

from hashlib import sha256
import struct


def _index_digest(indices):
    """Record exact index order as a portable hash of little-endian uint32s."""
    return sha256(struct.pack(f"<{len(indices)}I", *indices)).hexdigest()
