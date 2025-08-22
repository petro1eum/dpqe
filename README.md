# DPQE: Стохастические игры с эндогенными типами и инвариантными мерами

A lightweight library to simulate DPQE equilibria defined via invariant measures, analyze stability and phases, and model platform optimization (Stackelberg). Supports a mean-field interpretation (N large) and a simple regulatory "impossibility" diagnostic.

## Install

```bash
pip install -e .
pip install pandas matplotlib
```

## Quickstart

```python
import numpy as np
from dpqe import ModelParams, Simulator, PlatformModel, InvariantEstimator, analyze_regulatory_impossibility

N = 1000
params = ModelParams(N=N, alpha=0.1, beta=0.1, gamma=1.0, sigma=0.05, L=1.0, seed=42)

theta0 = np.random.normal(0.0, 1.0, size=N)
sim = Simulator(params)
result = sim.run(theta0, T=2000, burn_in=200)
print(result["welfare"])  # mean/var/min/max
print(result["phase"])    # stable/limit_cycle/chaos

# Stackelberg: platform chooses L
est = InvariantEstimator(T=1000, burn_in=200)
platform = PlatformModel(a=1.0, b=0.1, c1=0.01, c2=0.2, L_cap=8.0, grid_L=(0.0, 16.0, 33))
stk = platform.solve_stackelberg(params, theta0, est)
print(stk["L_star"], stk["objective"], stk["x_bar_mean"])  # chosen L and stats

# Regulatory diagnostic at L_crit
diag = analyze_regulatory_impossibility(params, theta0, platform, est)
print(diag)
```

### Repro script (N=1000, CSV/plots)

```bash
python examples/dpqe_repro.py
```
Артефакты будут в папке `outputs/`: `timeseries.csv`, `summary.json`, графики.

## Main concepts
- Invariant measure estimation via long-run ergodic simulation
- Stability analysis: local spectral radius, Lyapunov exponent, L_crit ~ sqrt(N)/sigma_theta
- Phase classification: stable, limit cycle (Neimark–Sacker), chaos
- Platform layer: chooses L to optimize engagement-profit under regulatory penalties

## API
- `ModelParams`, `ActionSpace`
- `Simulator`: `run`, `invariant`
- `InvariantEstimator`: `sample`, `empirical_moments`
- `PlatformModel`: `choose_L`, `solve_stackelberg`, `profit_derivative`, `reg_penalty_derivative`
- `analyze_regulatory_impossibility(params, theta0, platform, estimator)`
- `stability`: `estimate_spectral_radius_numeric`, `estimate_lyapunov_exponent`, `lcrit_formula`

## License
MIT

