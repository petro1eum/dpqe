import numpy as np
from dpqe import ModelParams, Simulator, lcrit_formula, PlatformModel, InvariantEstimator, analyze_regulatory_impossibility

def test_smoke_run():
    N = 200
    params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=123)
    theta0 = np.random.normal(0.0, 1.0, size=N)
    sim = Simulator(params)
    result = sim.run(theta0, T=50, burn_in=5)
    assert "welfare" in result and "phase" in result
    lc = lcrit_formula(N, theta0.std())
    assert lc > 0


def test_stackelberg_and_regulatory_diag():
    N = 150
    params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=321)
    rng = np.random.default_rng(params.seed)
    theta0 = rng.normal(0.0, 1.0, size=N)

    est = InvariantEstimator(T=300, burn_in=50)
    platform = PlatformModel(a=1.0, b=0.1, c1=0.01, c2=0.2, L_cap=8.0, grid_L=(0.0, 12.0, 25))

    res = platform.solve_stackelberg(params, theta0, est)
    assert 0.0 <= res["L_star"] <= 12.0
    assert isinstance(res["objective"], float)

    diag = analyze_regulatory_impossibility(params, theta0, platform, est)
    assert diag["Lcrit"] > 0
    assert diag["classification"] in {"risk_of_chaos", "exit_risk", "knife_edge"}

