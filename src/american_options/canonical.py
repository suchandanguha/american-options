"""Canonical parametrisation of the American put used by AitSahlia & Lai.

With no dividends, the put price divided by the strike depends only on

    rho = r / sigma^2     and     s = -sigma^2 * T     (s < 0),

after the change of variables of AitSahlia & Lai (1999). Their benchmark tables are
reported on this ``(rho, s)`` grid.

Reference
---------
AitSahlia, F. and Lai, T. L. (1999). A canonical optimal stopping problem for American
options and its numerical solution. *Journal of Computational Finance* 3(2), 33–52.
"""

from __future__ import annotations


def from_canonical(rho: float, s: float, sigma: float) -> tuple[float, float]:
    """Convert canonical ``(rho, s)`` to the rate ``r`` and maturity ``T`` for a given ``sigma``."""
    if s >= 0:
        raise ValueError("canonical time s must be negative")
    return sigma**2 * rho, -s / sigma**2


def to_canonical(r: float, maturity: float, sigma: float) -> tuple[float, float]:
    """Convert ``(r, T)`` to canonical ``(rho, s)`` for a given ``sigma``."""
    return r / sigma**2, -(sigma**2) * maturity
