from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .config import ModelParams
from .dynamics import simulate
from .invariant import InvariantEstimator
from .welfare import welfare_stats
from .phases import classify_phase


@dataclass
class Simulator:
    params: ModelParams

    def run(self, theta0: np.ndarray, T: int, burn_in: int = 0) -> dict:
        traj = simulate(theta0, self.params, T=T, burn_in=burn_in)
        wstats = welfare_stats(traj, self.params)
        phase = classify_phase(traj, self.params)
        return {"traj": traj, "welfare": wstats, "phase": phase}

    def invariant(self, theta0: np.ndarray, T: int = 5000, burn_in: int = 1000) -> dict:
        est = InvariantEstimator(T=T, burn_in=burn_in)
        traj = est.sample(theta0, self.params)
        return {
            "traj": traj,
            "moments": est.empirical_moments(traj),
        }

