from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class GameState:
    """Container for the current game state (actions and types).

    theta: types, shape (N,)
    x: actions, shape (N,)
    """

    theta: np.ndarray
    x: np.ndarray

    def copy(self) -> "GameState":
        return GameState(theta=self.theta.copy(), x=self.x.copy())

    @property
    def N(self) -> int:
        return self.theta.shape[0]

    @property
    def x_bar(self) -> float:
        return float(np.mean(self.x))

    @property
    def theta_var(self) -> float:
        return float(np.var(self.theta))

