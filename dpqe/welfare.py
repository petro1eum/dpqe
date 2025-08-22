from __future__ import annotations

import numpy as np
from .config import ModelParams
from .state import GameState


def utility_per_agent(state: GameState, params: ModelParams) -> np.ndarray:
    x = state.x
    theta = state.theta
    return theta * x - 0.5 * params.gamma * (x ** 2) + params.beta * state.x_bar * x


def welfare_aggregate(state: GameState, params: ModelParams) -> float:
    return float(np.sum(utility_per_agent(state, params)))


def welfare_stats(traj: list[GameState], params: ModelParams) -> dict:
    ws = np.array([welfare_aggregate(s, params) for s in traj])
    return {
        "mean": float(ws.mean()),
        "var": float(ws.var()),
        "min": float(ws.min()),
        "max": float(ws.max()),
    }

