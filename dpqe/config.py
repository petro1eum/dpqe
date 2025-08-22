from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class ActionSpace:
    range_min: float = 0.0
    range_max: float = 1.0

    def project(self, value: float) -> float:
        if value < self.range_min:
            return self.range_min
        if value > self.range_max:
            return self.range_max
        return value


@dataclass
class ModelParams:
    """Parameters for the DPQE stochastic game with endogenous types.

    Attributes:
    - N: number of agents
    - alpha: inertia of types in [0,1]
    - beta: strategic complementarity strength
    - gamma: quadratic action cost coefficient (>0)
    - sigma: idiosyncratic noise std for types
    - L: platform aggressiveness level
    - seed: RNG seed
    - action_space: bounded action space X
    """

    N: int = 1000
    alpha: float = 0.1
    beta: float = 0.1
    gamma: float = 1.0
    sigma: float = 0.05
    L: float = 1.0
    seed: Optional[int] = 0
    action_space: ActionSpace = field(default_factory=ActionSpace)

    def action_bounds(self) -> Tuple[float, float]:
        return (self.action_space.range_min, self.action_space.range_max)

