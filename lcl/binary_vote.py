"""Strict majority and voting-proportion credit for complementary unary votes."""

import numpy as np


def binary_vote(counts, mass):
    """Read one votes against zero votes, with ties and empty votes emitting zero."""
    if not mass:
        return np.zeros_like(counts, dtype=np.uint8)
    return (counts > mass // 2).astype(np.uint8)


def vote_proportion_credit(wish, mass):
    """Differentiate A/(A+B) when each unary vote goes to exactly one side."""
    if not mass:
        return np.zeros_like(wish, dtype=np.float32)
    return wish * np.float32(1 / mass)
