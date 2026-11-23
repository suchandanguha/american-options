# american-options

Clear, tested Python implementations of **published** numerical methods for pricing
American options. Each module cites the paper it implements.

| Module | Method | Reference |
|---|---|---|
| `black_scholes` | European prices with dividend yield | Black & Scholes (1973), Merton (1973) |
| `gbm` | Exact geometric Brownian motion paths (optional antithetic variates) | — |
| `lsm` | Least-squares Monte Carlo, weighted Laguerre basis | Longstaff & Schwartz (2001) |
| `decomposition` | European price + early-exercise premium for a given boundary | Kim (1990); Jacka (1991); Carr, Jarrow & Myneni (1992) |
| `binomial` | American price and exercise boundary on a binomial tree | Cox, Ross & Rubinstein (1979) |
| `canonical` | AitSahlia–Lai canonical `(rho, s)` parametrisation | AitSahlia & Lai (1999) |

## Install

```bash
uv add git+https://github.com/suchandanguha/american-options
```

## Example

```python
import numpy as np
import american_options as ao

# Longstaff & Schwartz (2001), Table 1: S=36, K=40, r=6%, sigma=20%, T=1
paths = ao.simulate_gbm(
    36, 0.06, 0.0, 0.2, 1.0, n_steps=50, n_paths=100_000, rng=np.random.default_rng(42)
)
lsm = ao.longstaff_schwartz(paths, strike=40, r=0.06, dt=1 / 50, kind="put")
print(lsm.price, lsm.std_error)  # ≈ 4.47 ± 0.01

tree = ao.crr_american(36, 40, 0.06, 0.0, 0.2, 1.0, n_steps=5000)
print(tree.price)  # ≈ 4.487

# Feed the tree's exercise boundary into the decomposition formula
price = ao.american_price_from_boundary(
    36, 40, 0.06, 0.0, 0.2, tree.times, np.nan_to_num(tree.boundary)
)
print(price)  # ≈ 4.479
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

MIT
