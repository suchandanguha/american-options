"""Exact simulation of geometric Brownian motion paths."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def simulate_gbm(
    s0: ArrayLike,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    antithetic: bool = True,
) -> np.ndarray:
    """Simulate GBM paths on an equidistant grid ``t_i = i * maturity / n_steps``.

    Uses the exact log-normal transition

        S(t + dt) = S(t) * exp((r - q - sigma^2 / 2) dt + sigma * sqrt(dt) * Z).

    Parameters
    ----------
    s0 : starting price. A scalar starts every path at the same point; an array of
        length ``n_paths`` gives each path its own starting price.
    r, q, sigma : risk-free rate, dividend yield and volatility.
    maturity : horizon in years.
    n_steps : number of time steps.
    n_paths : number of paths. Must be even when ``antithetic`` is true.
    rng : a ``numpy.random.Generator``, so results are reproducible from a seed.
    antithetic : pair path ``2k+1`` with path ``2k`` using negated normals.

    Returns
    -------
    Array of shape ``(n_paths, n_steps + 1)``; column 0 is the starting price.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even when antithetic=True")

    dt = maturity / n_steps
    if antithetic:
        half = rng.standard_normal((n_paths // 2, n_steps))
        z = np.empty((n_paths, n_steps))
        z[0::2] = half
        z[1::2] = -half
    else:
        z = rng.standard_normal((n_paths, n_steps))

    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.zeros((n_paths, n_steps + 1))
    log_paths[:, 1:] = np.cumsum(increments, axis=1)

    start = np.broadcast_to(np.asarray(s0, dtype=float), (n_paths,))
    return start[:, None] * np.exp(log_paths)
