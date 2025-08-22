from __future__ import annotations

import numpy as np
from numpy.random import Generator, PCG64

from .config import ModelParams
from .state import GameState
from .strategies import best_response


def _rng(seed: int | None) -> Generator:
    if seed is None:
        return Generator(PCG64())
    return Generator(PCG64(seed))


def step_dynamics(state: GameState, params: ModelParams, rng: Generator) -> GameState:
    """One step update: actions via BR to current mean, types via inertial + platform signal + noise.

    theta_{t+1} = (1-alpha) theta_t + alpha * tanh(L * x_bar_t) + sigma * xi
    x_{t+1} = BR(theta_{t+1}; x_bar_t)
    """
    x_bar = state.x_bar
    noise = rng.normal(loc=0.0, scale=params.sigma, size=state.N)
    theta_next = (1.0 - params.alpha) * state.theta + params.alpha * np.tanh(params.L * x_bar) + noise
    x_next = best_response(theta_next, x_bar, params)
    return GameState(theta=theta_next, x=x_next)


def simulate(theta0: np.ndarray, params: ModelParams, T: int, burn_in: int = 0) -> list[GameState]:
    rng = _rng(params.seed)
    N = theta0.shape[0]
    x0 = best_response(theta0, float(np.mean(theta0)), params)
    state = GameState(theta=theta0.copy(), x=x0)
    traj: list[GameState] = []
    for _ in range(T):
        state = step_dynamics(state, params, rng)
        traj.append(state)
    if burn_in > 0:
        traj = traj[burn_in:]
    return traj

