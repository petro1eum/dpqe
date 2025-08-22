from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from .config import ModelParams
from .dynamics import simulate
from .state import GameState


@dataclass
class InvariantEstimator:
    T: int = 5000
    burn_in: int = 1000

    def sample(self, theta0: np.ndarray, params: ModelParams) -> list[GameState]:
        return simulate(theta0, params, T=self.T, burn_in=self.burn_in)

    def empirical_moments(self, traj: list[GameState]) -> dict:
        xbar = np.array([s.x_bar for s in traj])
        theta_mean = np.array([float(np.mean(s.theta)) for s in traj])
        theta_var = np.array([s.theta_var for s in traj])
        return {
            "x_bar_mean": float(xbar.mean()),
            "x_bar_var": float(xbar.var()),
            "theta_mean": float(theta_mean.mean()),
            "theta_var_mean": float(theta_var.mean()),
        }

