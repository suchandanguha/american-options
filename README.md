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
| `coarse_lsm` | Coarse LSM exercise boundary used in the decomposition formula | AitSahlia, Goswami & Guha (2008) |
| `heston` | Heston model: affine transform, European prices, exceedance probabilities, path simulation | Heston (1993); Albrecher et al. (2007); Glasserman (2004) |
| `heston_decomposition` | Early-exercise premium for a log-linear exercise surface | Chiarella & Ziogas (2005) |
| `coarse_lsm_heston` | Coarse LSM exercise surface under Heston, and the simulation benchmark | AitSahlia, Goswami & Guha (2008) |
| `papers` | Published benchmark tables, for reproduction and tests | see each module |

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

## Notebooks

Interactive [marimo](https://marimo.io) notebooks reproduce published results:

| Notebook | Reproduces |
|---|---|
| `notebooks/aitsahlia_goswami_guha_2008_table1.py` | Table 1 of AitSahlia, Goswami & Guha (2008): coarse LSM boundary + decomposition under constant volatility |
| `notebooks/aitsahlia_goswami_guha_2008_heston.py` | Tables 2–7 and Figures 1–2 of AitSahlia, Goswami & Guha (2008): American calls under Heston |

```bash
uv sync
uv run marimo edit notebooks/aitsahlia_goswami_guha_2008_table1.py
```

## References

- AitSahlia, F., Goswami, M. and Guha, S. (2008). American option pricing under stochastic
  volatility: an efficient numerical approach. *Computational Management Science*.
  [doi:10.1007/s10287-008-0082-3](https://doi.org/10.1007/s10287-008-0082-3)
- Chiarella, C. and Ziogas, A. (2005). Pricing American options under stochastic
  volatility. *Computing in Economics and Finance* 2005, 77.
- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with
  applications to bond and currency options. *Review of Financial Studies* 6(2), 327–343.
- AitSahlia, F. and Lai, T. L. (1999). A canonical optimal stopping problem for American
  options and its numerical solution. *Journal of Computational Finance* 3(2), 33–52.
- Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American options by simulation: a
  simple least-squares approach. *Review of Financial Studies* 14(1), 113–147.
- Kim, I. J. (1990). The analytic valuation of American options. *Review of Financial
  Studies* 3(4), 547–572.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

MIT
