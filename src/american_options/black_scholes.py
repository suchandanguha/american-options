"""Black–Scholes (1973) / Merton (1973) European option prices with a continuous dividend yield.

The underlying follows geometric Brownian motion under the risk-neutral measure

    dS_t = (r - q) S_t dt + sigma S_t dW_t.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from american_options.types import OptionKind


def d1(
    spot: ArrayLike, strike: ArrayLike, r: float, q: float, sigma: float, tau: ArrayLike
) -> np.ndarray:
    """The Black–Scholes ``d1`` term.

    ``tau`` is the time to maturity. At ``tau == 0`` the limit is returned: ``+inf`` when
    ``spot > strike``, ``-inf`` when ``spot < strike`` and ``0`` at the money.
    """
    spot, strike, tau = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (spot, strike, tau))
    )
    log_moneyness = np.log(spot / strike)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (log_moneyness + (r - q + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    limit = np.where(log_moneyness > 0, np.inf, np.where(log_moneyness < 0, -np.inf, 0.0))
    return np.where(tau <= 0.0, limit, out)


def d2(
    spot: ArrayLike, strike: ArrayLike, r: float, q: float, sigma: float, tau: ArrayLike
) -> np.ndarray:
    """The Black–Scholes ``d2 = d1 - sigma * sqrt(tau)`` term."""
    tau_arr = np.asarray(tau, dtype=float)
    return d1(spot, strike, r, q, sigma, tau) - sigma * np.sqrt(np.maximum(tau_arr, 0.0))


def european_price(
    spot: ArrayLike,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    tau: ArrayLike,
    kind: OptionKind = "put",
) -> np.ndarray | float:
    """European call or put price.

    Parameters
    ----------
    spot, strike : current asset price and strike.
    r, q : continuously compounded risk-free rate and dividend yield.
    sigma : volatility.
    tau : time to maturity in years.
    kind : ``"call"`` or ``"put"``.
    """
    spot_arr = np.asarray(spot, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)
    a = d1(spot_arr, strike, r, q, sigma, tau_arr)
    b = d2(spot_arr, strike, r, q, sigma, tau_arr)
    disc_r = np.exp(-r * tau_arr)
    disc_q = np.exp(-q * tau_arr)
    if kind == "call":
        price = spot_arr * disc_q * ndtr(a) - strike * disc_r * ndtr(b)
    elif kind == "put":
        price = strike * disc_r * ndtr(-b) - spot_arr * disc_q * ndtr(-a)
    else:
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return price.item() if price.ndim == 0 else price
