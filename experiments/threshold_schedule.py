"""Bit readiness thresholds indexed by the global minibatch update."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ThresholdSchedule:
    start: float
    updates: int
    mode: str = "constant"
    end: float | None = None

    def __post_init__(self):
        if self.updates < 1:
            raise ValueError("the schedule requires at least one update")
        if self.mode not in ("constant", "linear"):
            raise ValueError("unknown threshold schedule")
        if (self.mode == "linear") != (self.end is not None):
            raise ValueError("an ending threshold is required only for a linear schedule")
        thresholds = (self.start,) if self.end is None else (self.start, self.end)
        if any(not isfinite(value) or value <= 0 for value in thresholds):
            raise ValueError("bit thresholds must be positive and finite")

    def __call__(self, update):
        if self.mode == "constant" or self.updates == 1 or update <= 0:
            return self.start
        if update >= self.updates - 1:
            return self.end
        return self.start + (self.end - self.start) * (update / (self.updates - 1))
