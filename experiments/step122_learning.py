"""Shared support for constructive LCL experiments."""

from dataclasses import dataclass
from lcl.learner import ArrayTrainer

@dataclass(frozen=True)
class Condition:
    name: str
    objective: str = "count"
    backward: str = "fanout"
    policy: str = "statistical"
    threshold: float = 4.0
    eta: float = 1 / 64
    batch: int = 128
    depth: int = 1
    width: int = 128
    receiving: str = "threshold"
    match_opportunities: bool = False
    seed: int = 42

    @property
    def rng_seed(self):
        return 122_000 + self.seed

def trainer_for(condition, model, *, state=None, adaptation=None):
    return ArrayTrainer(
        model, state=state, objective=condition.objective, backward=condition.backward,
        policy=condition.policy, threshold=condition.threshold, eta=condition.eta,
        seed=condition.rng_seed, optimizer_state=adaptation,
    )
