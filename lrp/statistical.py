"""One-sided self-normalized historical evidence for separable LUT addresses."""

from dataclasses import dataclass
from time import process_time

import numpy as np


SUPPORT_THRESHOLD = np.float32(2)


@dataclass(frozen=True)
class StatisticalState:
    """FP32 evidence episodes and their separate diagnostic age counters."""

    signed: np.ndarray
    squared: np.ndarray
    age: np.ndarray

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32),
                   np.zeros(shape, dtype=np.uint32))

    @property
    def evidence_bytes(self):
        return self.signed.nbytes + self.squared.nbytes

    @property
    def diagnostic_bytes(self):
        return self.age.nbytes

    def to_payload(self):
        return {
            "format": "lrp-self-normalized-lut-v1",
            "signed": self.signed.tolist(), "squared": self.squared.tolist(), "age": self.age.tolist(),
        }

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "lrp-self-normalized-lut-v1":
            raise ValueError("unsupported statistical LUT state format")
        signed = np.asarray(payload["signed"], dtype=np.float32)
        squared = np.asarray(payload["squared"], dtype=np.float32)
        raw_age = np.asarray(payload["age"])
        if (signed.ndim != 2 or signed.shape != squared.shape or signed.shape != raw_age.shape
                or not signed.size or not np.isfinite(signed).all() or not np.isfinite(squared).all()
                or np.any(signed < 0) or np.any(squared < 0)
                or raw_age.dtype.kind not in "iu" or np.any(raw_age < 0)
                or np.any(raw_age > np.iinfo(np.uint32).max)
                or np.any((signed == 0) & (squared != 0)) or np.any((signed > 0) != (raw_age > 0))):
            raise ValueError("invalid statistical LUT evidence episode")
        return cls(signed, squared, raw_age.astype(np.uint32))


@dataclass(frozen=True)
class StatisticalFit:
    """A complete proposed transition derived from a single frozen observation."""

    state: StatisticalState
    bits: np.ndarray
    opposing: np.ndarray
    support: np.ndarray
    accepted: np.ndarray
    reset: np.ndarray
    age_before_commit: np.ndarray
    metrics: dict


def fit_statistical(bits, evidence, state, *, ordinary_threshold=32):
    """Apply one aggregated signed observation to each independent address."""
    started = process_time()
    bits = np.asarray(bits, dtype=np.bool_)
    evidence = np.asarray(evidence, dtype=np.float32)
    if (bits.shape != evidence.shape or bits.shape != state.signed.shape
            or bits.shape != state.squared.shape or bits.shape != state.age.shape):
        raise ValueError("LUT, evidence and statistical memory must have matching shapes")
    if not np.isfinite(evidence).all():
        raise ValueError("LUT evidence must be finite")
    opposing = np.where(bits, -evidence, evidence)
    signed = state.signed + opposing
    squared = state.squared + opposing * opposing
    retained = signed > 0
    reset = ~retained & (state.signed > 0)
    signed = np.where(retained, signed, np.float32(0))
    squared = np.where(retained, squared, np.float32(0))
    support = np.zeros_like(signed)
    np.divide(signed, np.sqrt(squared), out=support, where=squared > 0)
    accepted = (support >= SUPPORT_THRESHOLD) & (opposing > 0)
    new_bits = bits ^ accepted
    ages = np.where(retained, state.age + np.uint32(1), np.uint32(0))
    keep = retained & ~accepted
    new_state = StatisticalState(np.where(keep, signed, np.float32(0)),
                                 np.where(keep, squared, np.float32(0)),
                                 np.where(keep, ages, np.uint32(0)))
    elapsed = process_time() - started

    support_below = tuple(int(np.count_nonzero((support > 0) & (support < upper)))
                          for upper in (0.5, 1.0, 1.5, 2.0))
    support_bins = np.diff((0, *support_below, np.count_nonzero(support > 0))).tolist()
    committing_ages = ages[accepted]
    metrics = {
        "positive_observations": int(np.count_nonzero(opposing > 0)),
        "negative_observations": int(np.count_nonzero(opposing < 0)),
        "zero_observations": int(np.count_nonzero(opposing == 0)),
        "nonpositive_episode_resets": int(np.count_nonzero(reset)),
        "commit_resets": int(np.count_nonzero(accepted)),
        "weak_commits": int(np.count_nonzero(accepted & (opposing < ordinary_threshold))),
        "commits_below_one_evidence": int(np.count_nonzero(accepted & (opposing < 1))),
        "zero_support_entries": int(np.count_nonzero(support == 0)),
        "support_positive_bins": support_bins,
        "support_max": support.max(initial=0).item(),
        "retained_signed_sum": new_state.signed.sum().item(),
        "retained_squared_sum": new_state.squared.sum().item(),
        "retained_episodes": int(np.count_nonzero(keep)),
        "commit_age_sum": int(committing_ages.sum()),
        "commit_age_max": int(committing_ages.max(initial=0)),
        "evidence_memory_bytes": new_state.evidence_bytes,
        "diagnostic_age_bytes": new_state.diagnostic_bytes,
        "transition_cpu_seconds": elapsed,
    }
    return StatisticalFit(new_state, new_bits, opposing, support, accepted, reset, ages, metrics)
