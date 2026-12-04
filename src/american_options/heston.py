"""The Heston (1993) stochastic volatility model: transforms, European prices, simulation.

Under the risk-neutral measure

    dS = (r - q) S dt + sqrt(V) S dW_1
    dV = kappa (theta - V) dt + sigma_v sqrt(V) (rho dW_1 + sqrt(1 - rho^2) dW_2)

with ``V`` the variance. Pricing uses the affine transform

    E[exp(u X_T + w V_T)] = exp(A(T) + u X_0 + B(T) V_0),     X = ln S,

whose Riccati equations have a closed-form solution for any complex ``u`` and ``w``.
Allowing ``w != 0`` gives the probability that ``ln S_T - b1 V_T`` exceeds a level, which
is what the decomposition formula of Chiarella & Ziogas (2005) needs.

References
----------
Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with
applications to bond and currency options. *Review of Financial Studies* 6(2), 327–343.
Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). The little Heston trap.
*Wilmott Magazine*, January, 83–92.
Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*, Section 6.2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad_vec

from american_options.types import OptionKind


@dataclass(frozen=True)
class HestonModel:
    """Heston model parameters (``theta`` is the long-run *variance*)."""

    kappa: float
    theta: float
    sigma_v: float
    rho: float
    r: float
    q: float

    def feller_satisfied(self) -> bool:
        """True when ``2 kappa theta >= sigma_v^2``, so the variance stays positive."""
        return 2 * self.kappa * self.theta >= self.sigma_v**2


def log_transform(
    model: HestonModel,
    u: ArrayLike,
    w: ArrayLike,
    tau: ArrayLike,
    x0: ArrayLike,
    v0: float,
) -> np.ndarray:
    """``log E[exp(u X_tau + w V_tau)]`` for complex ``u``, ``w`` (broadcasts over inputs).

    The Riccati equation ``B' = (u^2 - u)/2 + (rho sigma_v u - kappa) B + sigma_v^2 B^2 / 2``,
    ``B(0) = w``, is solved with the root choice of Albrecher et al. (2007), which keeps the
    complex logarithm on its principal branch.
    """
    u = np.asarray(u, dtype=complex)
    w = np.asarray(w, dtype=complex)
    tau = np.asarray(tau, dtype=float)
    k, th, sv, rho = model.kappa, model.theta, model.sigma_v, model.rho
    c = 0.5 * sv**2
    b = rho * sv * u - k
    d = np.sqrt(b * b - sv**2 * (u * u - u))  # principal root, Re(d) >= 0
    beta_plus = (-b - d) / (2 * c)  # B -> beta_plus as tau -> infinity
    beta_minus = (-b + d) / (2 * c)
    g = (w - beta_plus) / (w - beta_minus)
    e = np.exp(-d * tau)
    ge = g * e
    big_b = (beta_plus - beta_minus * ge) / (1.0 - ge)
    integral_b = beta_plus * tau - np.log((1.0 - ge) / (1.0 - g)) / c
    big_a = (model.r - model.q) * u * tau + k * th * integral_b
    return big_a + u * np.asarray(x0, dtype=float) + big_b * v0


def exceedance_probabilities(
    model: HestonModel,
    spot: float,
    v0: float,
    tau: ArrayLike,
    level: ArrayLike,
    slope: ArrayLike = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities that ``ln S_tau - slope * V_tau > level``.

    Returns ``(P1, P2)``: ``P2`` under the risk-neutral measure and ``P1`` under the
    measure that uses the discounted stock as numeraire, both from the Gil-Pelaez
    inversion ``P = 1/2 + (1/pi) ∫_0^∞ Re[e^{-i phi level} f(phi) / (i phi)] dphi``.
    ``tau``, ``level`` and ``slope`` broadcast together; ``tau`` must be positive.
    """
    tau, level, slope = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (tau, level, slope))
    )
    if np.any(tau <= 0):
        raise ValueError("tau must be positive; handle tau = 0 by the payoff directly")
    x0 = np.log(spot)
    log_forward = log_transform(model, 1.0, 0.0, tau, x0, v0).real

    def integrand(phi: float) -> np.ndarray:
        iphi = 1j * phi
        w = -iphi * slope
        f2 = np.exp(log_transform(model, iphi, w, tau, x0, v0) - iphi * level)
        f1 = np.exp(log_transform(model, 1.0 + iphi, w, tau, x0, v0) - log_forward - iphi * level)
        return np.stack([(f1 / iphi).real, (f2 / iphi).real])

    # Small phi: the integrand tends to a finite limit; start just above 0.
    values, _ = quad_vec(integrand, 1e-10, np.inf, epsabs=1e-10, epsrel=1e-8, limit=400)
    p1 = 0.5 + values[0] / np.pi
    p2 = 0.5 + values[1] / np.pi
    return np.clip(p1, 0.0, 1.0), np.clip(p2, 0.0, 1.0)


def european_price(
    model: HestonModel,
    spot: float,
    strike: float,
    v0: float,
    maturity: float,
    kind: OptionKind = "call",
) -> float:
    """European call or put price under Heston (1993)."""
    p1, p2 = exceedance_probabilities(model, spot, v0, maturity, np.log(strike))
    disc_q = spot * np.exp(-model.q * maturity)
    disc_r = strike * np.exp(-model.r * maturity)
    if kind == "call":
        return float(disc_q * p1 - disc_r * p2)
    if kind == "put":
        return float(disc_r * (1.0 - p2) - disc_q * (1.0 - p1))
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


Scheme = Literal["second_order", "log_euler"]


def simulate_heston(
    model: HestonModel,
    s0: ArrayLike,
    v0: ArrayLike,
    maturity: float,
    n_steps: int,
    n_paths: int,
    rng: np.random.Generator,
    scheme: Scheme = "log_euler",
    antithetic: bool = True,
    v_floor: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Heston price and variance paths on an equidistant grid.

    Parameters
    ----------
    s0, v0 : starting price and variance, scalars or one value per path.
    scheme : ``"log_euler"`` — Euler on ``ln S`` with full truncation of the variance
        (Lord, Koekkoek & van Dijk 2010), robust and simple; or ``"second_order"`` — the
        second-order scheme of Milstein and Talay as given in Glasserman (2004, eq. 6.37)
        and used by AitSahlia, Goswami & Guha (2008).
    antithetic : pair path ``2k+1`` with path ``2k`` using negated normals.
    v_floor : lower bound applied to the simulated variance (second-order scheme only;
        the scheme divides by ``sqrt(V)``).

    Returns
    -------
    ``(S, V)``, each of shape ``(n_paths, n_steps + 1)``.
    """
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even when antithetic=True")
    h = maturity / n_steps
    k, th, sv, rho, mu = model.kappa, model.theta, model.sigma_v, model.rho, model.r - model.q
    rho_bar = np.sqrt(1.0 - rho**2)

    def normals() -> np.ndarray:
        if not antithetic:
            return rng.standard_normal(n_paths)
        half = rng.standard_normal(n_paths // 2)
        out = np.empty(n_paths)
        out[0::2], out[1::2] = half, -half
        return out

    s = np.empty((n_paths, n_steps + 1))
    v = np.empty((n_paths, n_steps + 1))
    s[:, 0] = np.broadcast_to(np.asarray(s0, dtype=float), (n_paths,))
    v[:, 0] = np.broadcast_to(np.asarray(v0, dtype=float), (n_paths,))
    sq_h = np.sqrt(h)
    for j in range(n_steps):
        dw1 = normals() * sq_h
        dw2 = normals() * sq_h
        sj, vj = s[:, j], v[:, j]
        if scheme == "log_euler":
            vp = np.maximum(vj, 0.0)
            sqv = np.sqrt(vp)
            s[:, j + 1] = sj * np.exp((mu - 0.5 * vp) * h + sqv * dw1)
            v[:, j + 1] = vj + k * (th - vp) * h + sv * sqv * (rho * dw1 + rho_bar * dw2)
        elif scheme == "second_order":
            sqv = np.sqrt(vj)
            s1, s2 = rho * sv, rho_bar * sv
            xi = np.where(rng.random(n_paths) < 0.5, -h, h)
            dz = s1 * dw1 + s2 * dw2
            s[:, j + 1] = (
                sj * (1 + mu * h + sqv * dw1)
                + 0.5 * mu**2 * sj * h**2
                + ((mu + (s1 - k) / 4) * sj * sqv + (k * th / 4 - sv**2 / 16) * sj / sqv) * dw1 * h
                + 0.5 * sj * (vj + s1 / 2) * (dw1**2 - h)
                + 0.25 * s2 * sj * (dw1 * dw2 + xi)
            )
            v[:, j + 1] = np.maximum(
                k * th * h
                + (1 - k * h) * vj
                + sqv * dz
                - 0.5 * k**2 * (th - vj) * h**2
                + ((k * th / 4 - sv**2 / 16) / sqv - 1.5 * k * sqv) * dz * h
                + 0.25 * s1**2 * (dw1**2 - h)
                + 0.25 * s2**2 * (dw2**2 - h)
                + 0.5 * s1 * s2 * dw1 * dw2,
                v_floor,
            )
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
    if scheme == "log_euler":
        np.maximum(v, 0.0, out=v)
    return s, v
