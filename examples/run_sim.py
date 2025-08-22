import numpy as np
from dpqe import ModelParams, Simulator, lcrit_formula, PlatformModel, InvariantEstimator, analyze_regulatory_impossibility

N = 1000
params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=42)

rng = np.random.default_rng(42)
theta0 = rng.normal(0.0, 1.0, size=N)

sim = Simulator(params)
result = sim.run(theta0, T=2000, burn_in=200)

print({
    "phase": result["phase"],
    "welfare": result["welfare"],
    "Lcrit": lcrit_formula(N, theta0.std())
})

# Demonstrate Stackelberg solve and impossibility diagnostic
est = InvariantEstimator(T=1000, burn_in=200)
platform = PlatformModel(a=1.0, b=0.1, c1=0.01, c2=0.2, L_cap=8.0, grid_L=(0.0, 16.0, 33))
stk = platform.solve_stackelberg(params, theta0, est)
diag = analyze_regulatory_impossibility(params, theta0, platform, est)

print({
    "L_star": stk["L_star"],
    "objective": stk["objective"],
    "x_bar_mean": stk["x_bar_mean"],
    "reg_impossibility": diag,
})

