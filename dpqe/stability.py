from __future__ import annotations

import numpy as np
from numpy.linalg import eigvals
from .config import ModelParams
from .state import GameState
from .strategies import best_response


def _finite_diff_jacobian(state: GameState, params: ModelParams, eps: float = 1e-5) -> np.ndarray:
    """Numerical Jacobian of the map S -> S' where S=(theta,x) flattened.

    For tractability in large N, we approximate by reduced 2x2 Jacobian on (x_bar, theta_mean).
    """
    x_bar = state.x_bar
    theta_mean = float(np.mean(state.theta))

    def map_reduced(xb: float, th: float) -> tuple[float, float]:
        # One-step update of the reduced moments
        th_next = (1.0 - params.alpha) * th + params.alpha * np.tanh(params.L * xb)
        # actions react to xb via BR
        x_next = (th_next + params.beta * xb) / max(params.gamma, 1e-12)
        # project to action space
        x_next = np.clip(x_next, params.action_space.range_min, params.action_space.range_max)
        return xb, th_next  # keep xb as state proxy (slow manifold assumption)

    base = np.array(map_reduced(x_bar, theta_mean))
    J = np.zeros((2, 2))
    for i in range(2):
        d = np.zeros(2)
        d[i] = eps
        pert = np.array(map_reduced(x_bar + d[0], theta_mean + d[1]))
        J[:, i] = (pert - base) / eps
    return J


def estimate_spectral_radius_numeric(state: GameState, params: ModelParams) -> float:
    J = _finite_diff_jacobian(state, params)
    vals = eigvals(J)
    return float(np.max(np.abs(vals)))


def estimate_lyapunov_exponent(series: np.ndarray, dt: float = 1.0) -> float:
    """Crude largest Lyapunov exponent from a scalar series via Rosenstein-like slope.
    Returns per-step exponent.
    """
    if series.ndim != 1 or series.size < 10:
        return float("nan")
    diffs = np.abs(np.diff(series)) + 1e-12
    logd = np.log(diffs)
    # linear fit of log distance growth
    t = np.arange(1, logd.size + 1) * dt
    A = np.vstack([t, np.ones_like(t)]).T
    slope, _ = np.linalg.lstsq(A, logd, rcond=None)[0]
    return float(slope)


def lcrit_formula(N: int, theta_std: float) -> float:
    if theta_std <= 0:
        return float("inf")
    return (N ** 0.5) / theta_std

