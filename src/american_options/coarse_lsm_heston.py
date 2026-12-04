"""Coarse-LSM exercise surface + Chiarella–Ziogas decomposition under Heston.

The stochastic volatility method of AitSahlia, Goswami & Guha (2008, Sections 3–4):

1. Simulate a *small* number of Heston paths (thousands, ~5–25 dates), starting from
   uniformly spread prices and variances so every date sees both regions.
2. Run Longstaff–Schwartz with the basis ``1, L0(S/K), L1(S/K), L0(SV/(K theta))``
   (their eq. 7), applying the exercise rule at every date.
3. Split the variance range into ``n_classes`` equal classes. At each date the boundary
   for a class is the lowest exercised price for a call (highest for a put).
4. Regress the log class boundaries on the class midpoints to get the log-linear surface
   ``ln b(v, t) ≈ b0(t) + b1(t) v`` (their eq. 8).
5. Price with the decomposition formula
   (:func:`american_options.heston_decomposition.american_price_from_surface`).

Also provides the paper's simulation benchmark (Section 4.2): estimate the class
boundaries with a large LSM run, then stop a fresh set of paths at them.

Reference
---------
AitSahlia, F., Goswami, M. and Guha, S. (2008). American option pricing under stochastic
volatility: an efficient numerical approach. *Computational Management Science*.
https://doi.org/10.1007/s10287-008-0082-3
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from american_options.coarse_lsm import default_start_range
from american_options.decomposition import boundary_at_maturity
from american_options.heston import HestonModel, Scheme, simulate_heston
from american_options.heston_decomposition import TimeRule, american_price_from_surface
from american_options.lsm import heston_basis, longstaff_schwartz
from american_options.types import OptionKind, payoff


@dataclass(frozen=True)
class BoundarySurface:
    """Exercise surface estimated on a time grid and a set of variance classes.

    Attributes
    ----------
    times : dates ``t_0 = 0 < ... < t_n = T``.
    b0, b1 : log-linear fit ``ln b(v, t_i) ≈ b0[i] + b1[i] v``. ``b0 = ±inf`` marks a date
        with no exercise (``+inf`` for a call, ``-inf`` for a put).
    class_edges : ``n_classes + 1`` variance class edges.
    class_boundary : ``(n_dates, n_classes)`` boundary price per class, ``nan`` where a
        class had too few exercised paths.
    kind : ``"call"`` or ``"put"``.
    """

    times: np.ndarray
    b0: np.ndarray
    b1: np.ndarray
    class_edges: np.ndarray
    class_boundary: np.ndarray
    kind: OptionKind

    @property
    def class_midpoints(self) -> np.ndarray:
        return 0.5 * (self.class_edges[:-1] + self.class_edges[1:])

    def boundary(self, v: ArrayLike) -> np.ndarray:
        """Log-linear boundary ``exp(b0 + b1 v)`` at every date, shape ``(n_dates, len(v))``."""
        v = np.atleast_1d(np.asarray(v, dtype=float))
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.b0[:, None] + self.b1[:, None] * v[None, :])


def _class_index(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Variance class of each value, or ``-1`` outside ``[edges[0], edges[-1])``."""
    idx = np.searchsorted(edges, v, side="right") - 1
    idx[(v < edges[0]) | (v >= edges[-1])] = -1
    return idx


def coarse_lsm_surface(
    model: HestonModel,
    strike: float,
    maturity: float,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    kind: OptionKind = "call",
    n_classes: int = 10,
    variance_range: tuple[float, float] = (0.0, 0.7),
    start_range: tuple[float, float] | None = None,
    min_exercised: int | None = None,
    scheme: Scheme = "second_order",
) -> BoundarySurface:
    """Estimate the exercise surface with a coarse LSM run (see module docstring).

    Parameters
    ----------
    n_classes, variance_range : variance classes; the paper uses 10 classes on
        ``[0, 0.7]``.
    start_range : range of the uniform starting prices (default as for constant volatility).
    min_exercised : a class needs at least this many exercised paths at a date to count;
        default ``max(1, n_paths // 100)`` as in the original code.
    scheme : path discretisation, see :func:`american_options.heston.simulate_heston`.
    """
    low, high = start_range or default_start_range(strike, kind)
    v_low, v_high = variance_range
    s_start = rng.uniform(low, high, n_paths)
    v_start = rng.uniform(v_low, v_high, n_paths)
    s, v = simulate_heston(model, s_start, v_start, maturity, n_steps, n_paths, rng, scheme=scheme)
    lsm = longstaff_schwartz(
        s,
        strike,
        model.r,
        maturity / n_steps,
        kind,
        basis=heston_basis(model.theta),
        decide_at_start=True,
        states=(v,),
    )

    edges = np.linspace(v_low, v_high, n_classes + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    threshold = max(1, n_paths // 100) if min_exercised is None else min_exercised
    class_boundary = np.full((n_steps + 1, n_classes), np.nan)
    b0 = np.empty(n_steps + 1)
    b1 = np.zeros(n_steps + 1)
    no_exercise = np.inf if kind == "call" else -np.inf

    for j in range(n_steps):
        ex = lsm.exercise[:, j]
        cls = _class_index(v[ex, j], edges)
        prices = s[ex, j]
        for c in range(n_classes):
            in_class = prices[cls == c]
            if in_class.size >= threshold:
                class_boundary[j, c] = in_class.min() if kind == "call" else in_class.max()
        ok = np.isfinite(class_boundary[j])
        if ok.sum() >= 2:
            design = np.column_stack([np.ones(ok.sum()), mids[ok]])
            (b0[j], b1[j]), *_ = np.linalg.lstsq(design, np.log(class_boundary[j, ok]), rcond=None)
        elif ok.sum() == 1:
            b0[j] = np.log(class_boundary[j, ok][0])
        else:
            b0[j] = no_exercise

    at_maturity = boundary_at_maturity(strike, model.r, model.q, kind)
    class_boundary[n_steps] = at_maturity
    b0[n_steps] = np.log(at_maturity)

    return BoundarySurface(
        times=np.linspace(0.0, maturity, n_steps + 1),
        b0=b0,
        b1=b1,
        class_edges=edges,
        class_boundary=class_boundary,
        kind=kind,
    )


def price_with_coarse_surface(
    model: HestonModel,
    spot: ArrayLike,
    v0: float,
    strike: float,
    surface: BoundarySurface,
    rule: TimeRule = "trapezoid",
) -> np.ndarray:
    """American prices for one or more spots from one surface (decomposition formula)."""
    spots = np.atleast_1d(np.asarray(spot, dtype=float))
    return np.array(
        [
            american_price_from_surface(
                model,
                s,
                v0,
                strike,
                surface.times,
                surface.b0,
                surface.b1,
                surface.kind,
                rule,
            )
            for s in spots
        ]
    )


@dataclass(frozen=True)
class StoppingResult:
    price: float
    std_error: float

    @property
    def confidence_interval(self) -> tuple[float, float]:
        """95% confidence interval."""
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def price_by_stopping(
    model: HestonModel,
    spot: float,
    v0: float,
    strike: float,
    surface: BoundarySurface,
    n_paths: int,
    rng: np.random.Generator,
    scheme: Scheme = "second_order",
    batch_size: int = 200_000,
) -> StoppingResult:
    """Simulation benchmark: stop fresh paths at the surface's *class* boundaries.

    A path is exercised at the first date ``t_k > 0`` where its price is beyond the
    boundary of its current variance class (above for a call, below for a put); at
    maturity it is exercised if in the money. Because the stopping rule is fixed and
    sub-optimal, the price is a lower bound on the American value (AitSahlia, Goswami &
    Guha 2008, Section 4.2).
    """
    times = surface.times
    n_steps = len(times) - 1
    maturity = float(times[-1])
    edges = surface.class_edges
    total, total_sq, done = 0.0, 0.0, 0
    while done < n_paths:
        m = min(batch_size, n_paths - done)
        m += m % 2
        s, v = simulate_heston(model, spot, v0, maturity, n_steps, m, rng, scheme=scheme)
        value = np.zeros(m)
        alive = np.ones(m, dtype=bool)
        for j in range(1, n_steps):
            cls = _class_index(v[:, j], edges)
            bound = np.where(cls >= 0, surface.class_boundary[j, np.maximum(cls, 0)], np.nan)
            beyond = s[:, j] >= bound if surface.kind == "call" else s[:, j] <= bound
            stop = alive & beyond & (payoff(s[:, j], strike, surface.kind) > 0)
            value[stop] = np.exp(-model.r * times[j]) * payoff(s[stop, j], strike, surface.kind)
            alive &= ~stop
        value[alive] = np.exp(-model.r * maturity) * payoff(s[alive, -1], strike, surface.kind)
        total += value.sum()
        total_sq += (value**2).sum()
        done += m
    mean = total / done
    var = total_sq / done - mean**2
    return StoppingResult(price=mean, std_error=float(np.sqrt(var * done / (done - 1) / done)))
