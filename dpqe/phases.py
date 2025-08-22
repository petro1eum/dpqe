from __future__ import annotations

import numpy as np
from .stability import estimate_spectral_radius_numeric, estimate_lyapunov_exponent
from .config import ModelParams
from .state import GameState


def classify_phase(traj: list[GameState], params: ModelParams) -> str:
    if not traj:
        return "unknown"
    # Use last state to approximate local spectral radius
    rho = estimate_spectral_radius_numeric(traj[-1], params)
    xbar_series = np.array([s.x_bar for s in traj])
    lam = estimate_lyapunov_exponent(xbar_series)
    if rho < 1.0 and lam < 0:
        return "stable"
    if abs(rho - 1.0) < 0.05 or abs(lam) < 1e-3:
        return "limit_cycle"
    if rho > 1.0 or lam > 0:
        return "chaos"
    return "unknown"

