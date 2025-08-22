from __future__ import annotations

import numpy as np
from .config import ModelParams
from .state import GameState


def best_response(theta: np.ndarray, x_bar: float, params: ModelParams) -> np.ndarray:
    """Static best-response for quadratic utility: U_i = theta_i x_i - (gamma/2)x_i^2 + beta x_bar x_i

    Maximizer: x_i* = (theta_i + beta x_bar)/gamma, projected to action space.
    """
    raw = (theta + params.beta * x_bar) / max(params.gamma, 1e-12)
    project = np.clip(raw, params.action_space.range_min, params.action_space.range_max)
    return project


def mean_field_fixed_point(theta: np.ndarray, params: ModelParams, tol: float = 1e-8, max_iter: int = 1000) -> float:
    """Compute fixed point for mean action x_bar given theta via iterated BR averaging.

    Returns x_bar*.
    """
    x_bar = float(np.clip(np.mean(theta) / max(params.gamma, 1e-12), params.action_space.range_min, params.action_space.range_max))
    for _ in range(max_iter):
        x = best_response(theta, x_bar, params)
        new_x_bar = float(np.mean(x))
        if abs(new_x_bar - x_bar) < tol:
            return new_x_bar
        x_bar = new_x_bar
    return x_bar

