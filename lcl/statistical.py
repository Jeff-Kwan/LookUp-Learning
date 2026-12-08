"""Example-level sufficient statistics for signed evidence on LUT entries."""

from dataclasses import dataclass

import numpy as np


_SUPPORT_THRESHOLD = np.float32(2)
_STATE_FORMAT = "lcl-example-moments-v1"


def _fp32(values):
    values = np.asarray(values)
    if values.dtype.kind not in "biuf":
        raise ValueError("statistical moments must be real numbers")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        return values.astype(np.float32, copy=False)


@dataclass(frozen=True)
class StatisticalState:
    """Signed first moments and nonnegative second moments for executable entries."""

    signed: np.ndarray
    squared: np.ndarray

    def __post_init__(self):
        signed, squared = _fp32(self.signed), _fp32(self.squared)
        if not signed.size or signed.shape != squared.shape or not np.isfinite(signed).all() or (
            not np.isfinite(squared).all() or np.any(squared < 0)
        ):
            raise ValueError("require matching finite statistical moments and nonnegative second moments")
        object.__setattr__(self, "signed", signed)
        object.__setattr__(self, "squared", squared)

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32))

    def accumulate(self, signed, squared):
        """Add grouped sums of evidence and its squares without inspecting the sign."""
        first, second = _fp32(signed), _fp32(squared)
        if first.shape != self.signed.shape or second.shape != self.squared.shape or (
            not np.isfinite(first).all() or not np.isfinite(second).all() or np.any(second < 0)
        ):
            raise ValueError("require finite matching evidence moments and nonnegative squared evidence")
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return StatisticalState(self.signed + first, self.squared + second)

    def support(self):
        """Calculate signed M/sqrt(Q), with zero support at zero second moment."""
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return np.divide(self.signed, np.sqrt(self.squared), out=np.zeros_like(self.signed),
                             where=self.squared > 0)

    def reset(self, edited):
        """Discard evidence only for entries whose executable bits were changed."""
        mask = np.asarray(edited)
        if mask.shape != self.signed.shape or mask.dtype != np.bool_:
            raise ValueError("the edit mask must be Boolean and match the evidence shape")
        return StatisticalState(np.where(mask, np.float32(0), self.signed),
                                np.where(mask, np.float32(0), self.squared))

    def to_payload(self):
        return {"format": _STATE_FORMAT, "signed": self.signed.tolist(), "squared": self.squared.tolist()}

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != _STATE_FORMAT:
            raise ValueError("unsupported statistical state format; use its archived code")
        return cls(payload["signed"], payload["squared"])


@dataclass(frozen=True)
class StatisticalFit:
    """One optional statistical proposal, with support evaluated before commitment."""

    state: StatisticalState
    bits: np.ndarray
    support: np.ndarray
    accepted: np.ndarray


def fit_statistical(bits, signed_evidence, squared_evidence, state):
    """Apply the provisional support criterion after accumulating both moments."""
    bits = np.asarray(bits, dtype=np.bool_)
    evidence = _fp32(signed_evidence)
    if bits.shape != evidence.shape:
        raise ValueError("executable and first-moment shapes must match")
    opposing = np.where(bits, -evidence, evidence)
    advanced = state.accumulate(opposing, squared_evidence)
    support = advanced.support()
    accepted = (support >= _SUPPORT_THRESHOLD) & (opposing > 0)
    return StatisticalFit(advanced.reset(accepted), bits ^ accepted, support, accepted)
