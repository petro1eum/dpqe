from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .config import ModelParams
from .invariant import InvariantEstimator
from .welfare import welfare_aggregate
from .stability import lcrit_formula


@dataclass
class PlatformModel:
    """Platform chooses L to maximize profit minus costs/penalties.

    Profit(L) ~ a * E[x_bar] - b * Var(x_bar)
    Reg(L)    ~ c1 * L^2 + c2 * max(0, L - L_cap)^2
    """

    a: float = 1.0
    b: float = 0.0
    c1: float = 0.01
    c2: float = 0.1
    L_cap: float = 10.0
    grid_L: tuple[float, float, int] = (0.0, 20.0, 41)

    # ----- Component evaluators -----
    def _simulate_at(self, L: float, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator):
        p = ModelParams(**{**params.__dict__, "L": L})
        traj = estimator.sample(theta0, p)
        xbar = np.array([s.x_bar for s in traj])
        return traj, xbar

    def profit(self, L: float, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator) -> float:
        _, xbar = self._simulate_at(L, params, theta0, estimator)
        return self.a * float(xbar.mean()) - self.b * float(xbar.var())

    def reg_penalty(self, L: float) -> float:
        return self.c1 * (L ** 2) + self.c2 * max(0.0, L - self.L_cap) ** 2

    def reg_penalty_derivative(self, L: float) -> float:
        base = 2.0 * self.c1 * L
        if L > self.L_cap:
            base += 2.0 * self.c2 * (L - self.L_cap)
        return base

    def objective(self, L: float, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator) -> float:
        return self.profit(L, params, theta0, estimator) - self.reg_penalty(L)

    def objective_decompose(self, L: float, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator) -> dict:
        traj, xbar = self._simulate_at(L, params, theta0, estimator)
        profit = self.a * float(xbar.mean()) - self.b * float(xbar.var())
        reg = self.reg_penalty(L)
        return {
            "profit": float(profit),
            "reg_penalty": float(reg),
            "objective": float(profit - reg),
            "x_bar_mean": float(xbar.mean()),
            "x_bar_var": float(xbar.var()),
            "traj": traj,
        }

    # ----- Optimization -----
    def choose_L(self, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator) -> float:
        Ls = np.linspace(*self.grid_L)
        vals = [self.objective(L, params, theta0, estimator) for L in Ls]
        idx = int(np.argmax(vals))
        return float(Ls[idx])

    def solve_stackelberg(self, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator) -> dict:
        Ls = np.linspace(*self.grid_L)
        values = []
        decomposed = []
        for L in Ls:
            d = self.objective_decompose(L, params, theta0, estimator)
            values.append(d["objective"])
            decomposed.append(d)
        idx = int(np.argmax(values))
        L_star = float(Ls[idx])
        result = decomposed[idx]
        result.update({
            "L_star": L_star,
        })
        return result

    # ----- Derivatives (numeric for Π, analytic for R) -----
    def profit_derivative(self, L: float, params: ModelParams, theta0: np.ndarray, estimator: InvariantEstimator, h: float = 1e-2) -> float:
        L1 = max(self.grid_L[0], L - h)
        L2 = min(self.grid_L[1], L + h)
        if L2 == L1:
            return 0.0
        p1 = self.profit(L1, params, theta0, estimator)
        p2 = self.profit(L2, params, theta0, estimator)
        return float((p2 - p1) / (L2 - L1))


def analyze_regulatory_impossibility(params: ModelParams, theta0: np.ndarray, platform: PlatformModel, estimator: InvariantEstimator, tol: float = 1e-3) -> dict:
    """Evaluate derivative comparison at L_crit to classify regulatory possibility.

    Returns dict with keys: Lcrit, dPi_dL, dR_dL, classification in {risk_of_chaos, exit_risk, knife_edge}.
    """
    theta_std = float(np.std(theta0))
    Lcrit = lcrit_formula(params.N, theta_std)
    dPi = platform.profit_derivative(Lcrit, params, theta0, estimator)
    dR = platform.reg_penalty_derivative(Lcrit)
    if dR + tol < dPi:
        cls = "risk_of_chaos"
    elif dR > dPi + tol:
        cls = "exit_risk"
    else:
        cls = "knife_edge"
    return {
        "Lcrit": float(Lcrit),
        "dPi_dL_at_Lcrit": float(dPi),
        "dR_dL_at_Lcrit": float(dR),
        "classification": cls,
    }

