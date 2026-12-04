"""Early-exercise premium decomposition of an American option under Heston (1993).

Chiarella & Ziogas (2005) show that, if the log exercise boundary is (approximately)
linear in the variance near its long-run level (Broadie, Detemple, Ghysels & Torrès 2000),

    ln b(v, s) ≈ b0(s) + b1(s) v,

then the American call price at time 0 is the European price plus

    ∫_0^T [ q S e^{-q s} P1(s) - r K e^{-r s} P2(s) ] ds,

where ``P1(s)`` and ``P2(s)`` are the probabilities, under the stock and risk-neutral
measures, that ``ln S_s - b1(s) V_s > b0(s)`` — i.e. that ``(S_s, V_s)`` lies in the
exercise region at time ``s``. For a put the exercise region is below the boundary and
the integrand is ``r K e^{-r s} (1 - P2) - q S e^{-q s} (1 - P1)``.

The probabilities come from :func:`american_options.heston.exceedance_probabilities`.

Reference
---------
Chiarella, C. and Ziogas, A. (2005). Pricing American options under stochastic
volatility. *Computing in Economics and Finance* 2005, 77 (Society for Computational
Economics).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import simpson

from american_options.heston import HestonModel, european_price, exceedance_probabilities
from american_options.types import OptionKind

TimeRule = Literal["trapezoid", "simpson"]


def premium_integrand(
    model: HestonModel,
    spot: float,
    v0: float,
    strike: float,
    times: ArrayLike,
    b0: ArrayLike,
    b1: ArrayLike,
    kind: OptionKind = "call",
) -> np.ndarray:
    """Early-exercise premium integrand at times ``s`` (years from today).

    ``b0[i]`` and ``b1[i]`` describe the boundary at time ``times[i]``. ``b0 = +inf``
    (call) or ``-inf`` (put) means "no exercise at that time".
    """
    s, b0, b1 = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (times, b0, b1)))
    p1 = np.zeros_like(s)
    p2 = np.zeros_like(s)

    # At s = 0 the probabilities are indicators of today's state.
    now = s <= 0.0
    in_region = np.log(spot) - b1[now] * v0 > b0[now]
    p1[now] = p2[now] = in_region.astype(float)

    later = ~now & np.isfinite(b0)
    if later.any():
        p1[later], p2[later] = exceedance_probabilities(
            model, spot, v0, s[later], b0[later], b1[later]
        )
    # Infinite levels: +inf means never above, -inf means always above.
    p1[~now & (b0 == -np.inf)] = p2[~now & (b0 == -np.inf)] = 1.0

    dividend = model.q * spot * np.exp(-model.q * s)
    interest = model.r * strike * np.exp(-model.r * s)
    if kind == "call":
        return dividend * p1 - interest * p2
    if kind == "put":
        return interest * (1.0 - p2) - dividend * (1.0 - p1)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def american_price_from_surface(
    model: HestonModel,
    spot: float,
    v0: float,
    strike: float,
    times: ArrayLike,
    b0: ArrayLike,
    b1: ArrayLike,
    kind: OptionKind = "call",
    rule: TimeRule = "trapezoid",
) -> float:
    """American price = Heston European price + early-exercise premium.

    Parameters
    ----------
    times : increasing grid ``0 = s_0 < ... < s_n = T``; ``times[-1]`` is the maturity.
    b0, b1 : log-linear boundary coefficients at those times.
    rule : quadrature for the time integral, ``"trapezoid"`` or ``"simpson"``.
    """
    times = np.asarray(times, dtype=float)
    maturity = float(times[-1])
    european = european_price(model, spot, strike, v0, maturity, kind)
    values = premium_integrand(model, spot, v0, strike, times, b0, b1, kind)
    if rule == "trapezoid":
        premium = np.trapezoid(values, times)
    elif rule == "simpson":
        premium = simpson(values, x=times)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return european + float(premium)
