"""Least-squares Monte Carlo (LSM) for American options — Longstaff & Schwartz (2001).

Reference
---------
Longstaff, F. A. and Schwartz, E. S. (2001). Valuing American options by simulation:
a simple least-squares approach. *Review of Financial Studies* 14(1), 113–147.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from american_options.types import OptionKind, payoff

BasisFunction = Callable[..., np.ndarray]
"""Maps ``S / K`` (and any extra state variables) at in-the-money paths to a design matrix."""


def laguerre_basis(degree: int = 3) -> BasisFunction:
    """Constant plus weighted Laguerre polynomials ``exp(-x/2) L_n(x)`` for ``n = 0..degree``.

    This is the basis suggested by Longstaff & Schwartz (2001, eq. 2). Apply it to a
    normalised price such as ``S / K`` so that the exponential weight is well scaled.
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")

    def basis(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        weight = np.exp(-x / 2)
        columns = [np.ones_like(x)]
        # Three-term recurrence: (n+1) L_{n+1} = (2n+1-x) L_n - n L_{n-1}.
        l_prev, l_curr = np.zeros_like(x), np.ones_like(x)
        for n in range(degree + 1):
            columns.append(weight * l_curr)
            l_prev, l_curr = l_curr, ((2 * n + 1 - x) * l_curr - n * l_prev) / (n + 1)
        return np.column_stack(columns)

    return basis


def heston_basis(theta: float) -> BasisFunction:
    """Basis of AitSahlia, Goswami & Guha (2008, eq. 7) for ``(S/K, V)``:
    ``1, L0(S/K), L1(S/K), L0(S V / (K theta))`` with weighted Laguerre ``L0``, ``L1``.
    """

    def basis(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        y = x * np.asarray(v, dtype=float) / theta
        return np.column_stack(
            [np.ones_like(x), np.exp(-x / 2), np.exp(-x / 2) * (1 - x), np.exp(-y / 2)]
        )

    return basis


def monomial_basis(degree: int = 3) -> BasisFunction:
    """Powers ``1, x, x^2, ..., x^degree``."""

    def basis(x: np.ndarray) -> np.ndarray:
        return np.vander(np.asarray(x, dtype=float), degree + 1, increasing=True)

    return basis


@dataclass(frozen=True)
class LSMResult:
    """Output of :func:`longstaff_schwartz`.

    Attributes
    ----------
    price : Monte Carlo estimate of the option value at time 0.
    std_error : standard error of ``price`` (treats antithetic pairs as independent, so
        it is slightly conservative).
    exercise : boolean array shaped like ``paths``. ``exercise[i, j]`` is true when the
        estimated rule says "exercise now" at date ``j`` on path ``i``, whether or not
        that path would already have stopped earlier.
    stopping_index : first date on each path at which the rule exercises, or ``-1`` if
        the path is never exercised.
    """

    price: float
    std_error: float
    exercise: np.ndarray
    stopping_index: np.ndarray


def longstaff_schwartz(
    paths: np.ndarray,
    strike: float,
    r: float,
    dt: float,
    kind: OptionKind = "put",
    basis: BasisFunction | None = None,
    decide_at_start: bool = False,
    states: Sequence[np.ndarray] = (),
) -> LSMResult:
    """Price an American (Bermudan) option on simulated paths by least-squares regression.

    Exercise is allowed at every column of ``paths`` after the first, and also at the
    first column when ``decide_at_start`` is true. Working backwards, the discounted
    realised cash flows of in-the-money paths are regressed on ``basis(S / strike)`` to
    estimate the continuation value; a path is exercised when its immediate payoff
    exceeds that estimate (Longstaff & Schwartz 2001, Section 1).

    Parameters
    ----------
    paths : array ``(n_paths, n_dates)`` of asset prices; column ``j`` is time ``j * dt``.
    strike : option strike.
    r : risk-free rate used for discounting between dates.
    dt : spacing between exercise dates.
    kind : ``"call"`` or ``"put"``.
    basis : regression basis; defaults to :func:`laguerre_basis` with degree 3.
    decide_at_start : also apply the exercise rule at column 0. Leave false for the usual
        case where every path starts at the same spot (the regression is then degenerate
        and the option value is simply the continuation value). Set true when paths start
        from a spread of prices.
    states : extra state variables shaped like ``paths`` (e.g. the variance under a
        stochastic volatility model). Their in-the-money values are passed to ``basis``
        after ``S / strike``: ``basis(S / K, *states)``.
    """
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths must have shape (n_paths, n_dates) with n_dates >= 2")
    basis = basis or laguerre_basis(3)
    n_paths, n_dates = paths.shape
    last = n_dates - 1
    discount = np.exp(-r * dt)

    exercise = np.zeros_like(paths, dtype=bool)
    stopping_index = np.full(n_paths, -1)

    # At maturity: exercise whenever in the money.
    cash = payoff(paths[:, last], strike, kind)
    exercise[:, last] = cash > 0
    stopping_index[exercise[:, last]] = last

    first_decision = 0 if decide_at_start else 1
    for j in range(last - 1, first_decision - 1, -1):
        cash *= discount  # value of future cash flows as of date j
        immediate = payoff(paths[:, j], strike, kind)
        itm = immediate > 0
        x = basis(paths[itm, j] / strike, *(state[itm, j] for state in states))
        if x.shape[0] <= x.shape[1]:
            continue  # too few in-the-money paths to regress; keep continuing
        coef, *_ = np.linalg.lstsq(x, cash[itm], rcond=None)
        continuation = x @ coef
        stop = np.zeros(n_paths, dtype=bool)
        stop[itm] = immediate[itm] > continuation
        exercise[:, j] = stop
        cash[stop] = immediate[stop]
        stopping_index[stop] = j

    if not decide_at_start:
        cash *= discount  # bring date-1 values back to time 0
    price = float(cash.mean())
    std_error = float(cash.std(ddof=1) / np.sqrt(n_paths))
    return LSMResult(
        price=price,
        std_error=std_error,
        exercise=exercise,
        stopping_index=stopping_index,
    )
