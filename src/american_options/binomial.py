"""Cox–Ross–Rubinstein (1979) binomial tree for American options.

Used here mainly as an independent, deterministic benchmark.

Reference
---------
Cox, J. C., Ross, S. A. and Rubinstein, M. (1979). Option pricing: a simplified approach.
*Journal of Financial Economics* 7(3), 229–263.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from american_options.types import OptionKind, payoff


@dataclass(frozen=True)
class BinomialResult:
    """Price and early exercise boundary from :func:`crr_american`.

    ``boundary[j]`` is the critical price at ``times[j]``: the highest exercised node for a
    put, the lowest for a call, or ``nan`` if no node is exercised at that step.
    """

    price: float
    times: np.ndarray
    boundary: np.ndarray


def crr_american(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
    n_steps: int = 2000,
    kind: OptionKind = "put",
) -> BinomialResult:
    """American option price on a CRR tree, with the exercise boundary read off the tree."""
    dt = maturity / n_steps
    up = np.exp(sigma * np.sqrt(dt))
    down = 1.0 / up
    p_up = (np.exp((r - q) * dt) - down) / (up - down)
    if not 0.0 < p_up < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1); increase n_steps")
    disc = np.exp(-r * dt)

    def prices_at(step: int) -> np.ndarray:
        k = np.arange(step + 1)
        return spot * up ** (step - k) * down**k  # node 0 is the highest price

    times = np.linspace(0.0, maturity, n_steps + 1)
    boundary = np.full(n_steps + 1, np.nan)

    s_n = prices_at(n_steps)
    value = payoff(s_n, strike, kind)
    itm = value > 0
    if itm.any():
        boundary[n_steps] = s_n[itm].max() if kind == "put" else s_n[itm].min()

    for step in range(n_steps - 1, -1, -1):
        s = prices_at(step)
        continuation = disc * (p_up * value[:-1] + (1.0 - p_up) * value[1:])
        intrinsic = payoff(s, strike, kind)
        stop = (intrinsic > 0) & (intrinsic >= continuation)
        value = np.where(stop, intrinsic, continuation)
        if stop.any():
            boundary[step] = s[stop].max() if kind == "put" else s[stop].min()

    return BinomialResult(price=float(value[0]), times=times, boundary=boundary)
