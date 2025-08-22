from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dpqe import (
    ModelParams,
    Simulator,
    InvariantEstimator,
    lcrit_formula,
    PlatformModel,
    analyze_regulatory_impossibility,
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_repro() -> dict:
    out_dir = Path("outputs")
    ensure_dir(out_dir)

    # 1) Baseline simulation
    N = 1000
    params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=42)
    rng = np.random.default_rng(params.seed)
    theta0 = rng.normal(0.0, 1.0, size=N)

    sim = Simulator(params)
    result = sim.run(theta0, T=3000, burn_in=500)
    traj = result["traj"]

    # Time series
    x_bar = np.array([s.x_bar for s in traj])
    theta_mean = np.array([float(np.mean(s.theta)) for s in traj])
    theta_var = np.array([s.theta_var for s in traj])
    df_ts = pd.DataFrame({
        "t": np.arange(x_bar.size),
        "x_bar": x_bar,
        "theta_mean": theta_mean,
        "theta_var": theta_var,
    })
    df_ts.to_csv(out_dir / "timeseries.csv", index=False)

    # 2) Invariant (ergodic) estimation
    est = InvariantEstimator(T=5000, burn_in=1000)
    traj_inv = est.sample(theta0, params)
    inv_moments = est.empirical_moments(traj_inv)

    # 3) Stability and phase
    Lcrit = lcrit_formula(N, float(theta0.std()))
    phase = result["phase"]
    welfare = result["welfare"]

    # 4) Platform Stackelberg and regulatory diagnostic
    platform = PlatformModel(a=1.0, b=0.1, c1=0.01, c2=0.2, L_cap=8.0, grid_L=(0.0, 16.0, 33))
    stk = platform.solve_stackelberg(params, theta0, est)
    diag = analyze_regulatory_impossibility(params, theta0, platform, est)

    # Plots
    plt.figure(figsize=(9, 4))
    plt.plot(df_ts["t"], df_ts["x_bar"], lw=1.0)
    plt.xlabel("t")
    plt.ylabel("x_bar")
    plt.title("Mean action over time")
    plt.tight_layout()
    plt.savefig(out_dir / "x_bar_timeseries.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.plot(df_ts["t"], df_ts["theta_mean"], lw=1.0, label="theta_mean")
    plt.plot(df_ts["t"], df_ts["theta_var"], lw=1.0, label="theta_var")
    plt.xlabel("t")
    plt.legend()
    plt.title("Type moments over time")
    plt.tight_layout()
    plt.savefig(out_dir / "theta_moments_timeseries.png", dpi=150)
    plt.close()

    summary = {
        "phase": phase,
        "welfare": welfare,
        "Lcrit": float(Lcrit),
        "stk": {k: float(v) if isinstance(v, (np.floating,)) else v for k, v in stk.items() if k != "traj"},
        "diag": {k: float(v) if isinstance(v, (np.floating,)) else v for k, v in diag.items()},
        "inv_moments": inv_moments,
        "outputs": {
            "timeseries_csv": str(out_dir / "timeseries.csv"),
            "x_bar_plot": str(out_dir / "x_bar_timeseries.png"),
            "theta_moments_plot": str(out_dir / "theta_moments_timeseries.png"),
        },
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    s = run_repro()
    print(s)


