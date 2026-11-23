"""Early-exercise premium decomposition of an American option under Black–Scholes.

Given the early exercise boundary ``B(s)``, ``0 <= s <= T``, the American price at time 0
equals the European price plus an early-exercise premium (Kim 1990; Jacka 1991;
Carr, Jarrow & Myneni 1992). For a put:

    P(S) = p(S) + ∫_0^T [ r K e^{-r s} N(-d2(S, B(s), s)) - q S e^{-q s} N(-d1(S, B(s), s)) ] ds

and for a call:

    C(S) = c(S) + ∫_0^T [ q S e^{-q s} N(d1(S, B(s), s)) - r K e^{-r s} N(d2(S, B(s), s)) ] ds

where ``d1`` and ``d2`` are the Black–Scholes terms with ``B(s)`` in place of the strike.
The value at maturity is (Kim 1990): ``B(T) = K min(1, r/q)`` for a put and
``B(T) = K max(1, r/q)`` for a call.

References
----------
Kim, I. J. (1990). The analytic valuation of American options. *Review of Financial
Studies* 3(4), 547–572.
Jacka, S. D. (1991). Optimal stopping and the American put. *Mathematical Finance* 1(2), 1–14.
Carr, P., Jarrow, R. and Myneni, R. (1992). Alternative characterizations of American put
options. *Mathematical Finance* 2(2), 87–106.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from american_options.black_scholes import d1, d2, european_price
from american_options.types import OptionKind


def boundary_at_maturity(strike: float, r: float, q: float, kind: OptionKind = "put") -> float:
    """Limit of the early exercise boundary as time approaches maturity (Kim 1990)."""
    if q == 0.0:
        ratio = np.inf
    else:
        ratio = r / q
    if kind == "put":
        return strike * min(1.0, ratio)
    if kind == "call":
        return strike * max(1.0, ratio)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def premium_integrand(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    s: ArrayLike,
    boundary: ArrayLike,
    kind: OptionKind = "put",
) -> np.ndarray:
    """Integrand of the early-exercise premium at times ``s`` with boundary values ``boundary``."""
    s = np.asarray(s, dtype=float)
    boundary = np.asarray(boundary, dtype=float)
    with np.errstate(divide="ignore"):
        a = d1(spot, boundary, r, q, sigma, s)
        b = d2(spot, boundary, r, q, sigma, s)
    disc_r = r * strike * np.exp(-r * s)
    disc_q = q * spot * np.exp(-q * s)
    if kind == "put":
        return disc_r * ndtr(-b) - disc_q * ndtr(-a)
    if kind == "call":
        return disc_q * ndtr(a) - disc_r * ndtr(b)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def early_exercise_premium(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    times: ArrayLike,
    boundary: ArrayLike,
    kind: OptionKind = "put",
) -> float:
    """Early-exercise premium by the trapezoidal rule on the grid where the boundary is known.

    Parameters
    ----------
    times : increasing times ``0 = s_0 < s_1 < ... < s_n = T`` (years from today).
    boundary : boundary values ``B(s_i)`` at those times.
    """
    times = np.asarray(times, dtype=float)
    boundary = np.asarray(boundary, dtype=float)
    if times.shape != boundary.shape or times.ndim != 1 or times.size < 2:
        raise ValueError("times and boundary must be 1-D arrays of the same length (>= 2)")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")
    values = premium_integrand(spot, strike, r, q, sigma, times, boundary, kind)
    return float(np.trapezoid(values, times))


def american_price_from_boundary(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    times: ArrayLike,
    boundary: ArrayLike,
    kind: OptionKind = "put",
) -> float:
    """American price = European price + early-exercise premium for a given boundary.

    ``times[-1]`` is taken as the option's maturity.
    """
    maturity = float(np.asarray(times)[-1])
    european = float(european_price(spot, strike, r, q, sigma, maturity, kind))
    return european + early_exercise_premium(spot, strike, r, q, sigma, times, boundary, kind)
