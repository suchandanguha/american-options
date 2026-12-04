"""Coarse-LSM exercise boundary plugged into the decomposition formula.

The method of AitSahlia, Goswami & Guha (2008), constant volatility case (their
Section 4.1). Rather than pricing with least-squares Monte Carlo, a small LSM run (a few
thousand paths, about five exercise dates) is used only to *locate* the early exercise
boundary. That rough boundary is then used in the early-exercise-premium decomposition
(Kim 1990), which is not very sensitive to boundary errors (AitSahlia & Lai 1999).

Steps for a put (a call is symmetric):

1. Start each path from a price drawn uniformly over a wide range around the strike, so
   every exercise date, including ``t = 0``, has paths on both sides of the boundary.
2. Simulate GBM paths and run Longstaff–Schwartz backward induction, applying the
   exercise rule at every date including ``t = 0``.
3. At each date ``t_i < T`` the boundary is the highest price at which the rule exercises
   (lowest for a call). At ``T`` it is the known limit ``K min(1, r/q)``.
4. Price with :func:`american_options.decomposition.american_price_from_boundary`.

The boundary does not depend on today's spot price, so one boundary prices every spot.

References
----------
AitSahlia, F., Goswami, M. and Guha, S. (2008). American option pricing under stochastic
volatility: an efficient numerical approach. *Computational Management Science*.
https://doi.org/10.1007/s10287-008-0082-3
Guha, S. (2008). *American Option Pricing under Stochastic Volatility: Efficient
Numerical Approaches*. PhD thesis, University of Florida, Chapter 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from american_options.decomposition import american_price_from_boundary, boundary_at_maturity
from american_options.gbm import simulate_gbm
from american_options.lsm import BasisFunction, laguerre_basis, longstaff_schwartz
from american_options.types import OptionKind


@dataclass(frozen=True)
class CoarseBoundary:
    """Early exercise boundary ``values[i]`` at calendar times ``times[i]``, ``0 <= t <= T``."""

    times: np.ndarray
    values: np.ndarray
    n_paths: int
    n_steps: int
    kind: OptionKind


def default_start_range(strike: float, kind: OptionKind) -> tuple[float, float]:
    """Range of the uniformly distributed starting prices used by the authors."""
    return (0.3 * strike, 1.4 * strike) if kind == "put" else (0.8 * strike, 2.6 * strike)


def coarse_lsm_boundary(
    strike: float,
    r: float,
    q: float,
    sigma: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    kind: OptionKind = "put",
    start_range: tuple[float, float] | None = None,
    basis: BasisFunction | None = None,
) -> CoarseBoundary:
    """Estimate the exercise boundary with a coarse least-squares Monte Carlo run.

    Parameters
    ----------
    strike, r, q, sigma, maturity : contract and Black–Scholes model parameters.
    n_paths, n_steps : simulation size; the paper uses 1 000–100 000 paths and 5–25 steps.
    rng : random generator; pass ``np.random.default_rng(seed)`` for reproducibility.
    kind : ``"put"`` or ``"call"``.
    start_range : ``(low, high)`` for the uniform starting prices; see
        :func:`default_start_range`.
    basis : LSM regression basis; defaults to constant + weighted Laguerre ``L0..L3``
        of ``S / K``.
    """
    low, high = start_range or default_start_range(strike, kind)
    starts = rng.uniform(low, high, n_paths)
    paths = simulate_gbm(starts, r, q, sigma, maturity, n_steps, n_paths, rng, antithetic=True)
    lsm = longstaff_schwartz(
        paths,
        strike,
        r,
        maturity / n_steps,
        kind,
        basis=basis or laguerre_basis(3),
        decide_at_start=True,
    )

    values = np.empty(n_steps + 1)
    no_exercise = 0.0 if kind == "put" else np.inf
    for j in range(n_steps):
        exercised = paths[lsm.exercise[:, j], j]
        if exercised.size == 0:
            values[j] = no_exercise
        else:
            values[j] = exercised.max() if kind == "put" else exercised.min()
    values[n_steps] = boundary_at_maturity(strike, r, q, kind)

    return CoarseBoundary(
        times=np.linspace(0.0, maturity, n_steps + 1),
        values=values,
        n_paths=n_paths,
        n_steps=n_steps,
        kind=kind,
    )


def price_with_coarse_boundary(
    spot: ArrayLike,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    boundary: CoarseBoundary,
) -> np.ndarray:
    """American prices for one or more spots from a single coarse boundary.

    The premium integral uses the trapezoidal rule on the boundary's own time grid.
    """
    spots = np.atleast_1d(np.asarray(spot, dtype=float))
    return np.array(
        [
            american_price_from_boundary(
                s, strike, r, q, sigma, boundary.times, boundary.values, boundary.kind
            )
            for s in spots
        ]
    )
