import numpy as np
from dpqe import ModelParams, PlatformModel, InvariantEstimator, analyze_regulatory_impossibility


def main() -> None:
    N = 500
    params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=7)
    rng = np.random.default_rng(params.seed)
    theta0 = rng.normal(0.0, 1.0, size=N)

    est = InvariantEstimator(T=1000, burn_in=200)
    platform = PlatformModel(a=1.0, b=0.1, c1=0.01, c2=0.2, L_cap=8.0, grid_L=(0.0, 16.0, 33))

    res = platform.solve_stackelberg(params, theta0, est)
    diag = analyze_regulatory_impossibility(params, theta0, platform, est)

    print({
        "L_star": res["L_star"],
        "objective": res["objective"],
        "x_bar_mean": res["x_bar_mean"],
        "diag": diag,
    })


if __name__ == "__main__":
    main()


