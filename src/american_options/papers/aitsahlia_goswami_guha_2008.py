"""Published numbers from AitSahlia, Goswami & Guha (2008).

AitSahlia, F., Goswami, M. and Guha, S. (2008). American option pricing under stochastic
volatility: an efficient numerical approach. *Computational Management Science*.
https://doi.org/10.1007/s10287-008-0082-3

``TABLE_1`` — American put prices under constant volatility (Section 4.1), strike 100,
``sigma = 0.4``, ``rho = r / sigma^2 = 1.22``, no dividends. Maturities come from the
canonical times ``s = -sigma^2 T`` of AitSahlia & Lai (1999, Table 2, last three rows).
BM (Bernoulli method) and SA (spline approximation) are AitSahlia & Lai's values; the
``MkN`` columns are the paper's coarse-LSM prices with ``M x 1000`` paths and ``N`` steps.
"""

from __future__ import annotations

from dataclasses import dataclass

METHOD_COLUMNS: tuple[str, ...] = ("1k5", "10k5", "10k10", "50k10", "100k5", "100k10", "100k25")
"""Column labels ``MkN``: ``M`` thousand sample paths, ``N`` time steps."""

CONFIGS: dict[str, tuple[int, int]] = {
    label: (int(label.split("k")[0]) * 1000, int(label.split("k")[1])) for label in METHOD_COLUMNS
}
"""Map ``"MkN"`` to ``(n_paths, n_steps)``."""


@dataclass(frozen=True)
class PriceTable:
    """A published price table: parameters plus rows ``(T, S0, BM, SA, *MkN prices)``."""

    name: str
    strike: float
    sigma: float
    rho: float
    canonical_s: tuple[float, ...]
    columns: tuple[str, ...]
    rows: tuple[tuple[float, ...], ...]


TABLE_1 = PriceTable(
    name="Table 1",
    strike=100.0,
    sigma=0.4,
    rho=1.22,
    canonical_s=(-0.00336, -0.0133, -0.0233),
    columns=("T", "S0", "BM", "SA", *METHOD_COLUMNS),
    rows=(
        (0.021, 80, 20.002, 20.000, 19.951, 19.960, 19.980, 19.980, 19.960, 19.980, 19.992),
        (0.021, 90, 10.000, 10.017, 9.845, 9.972, 9.937, 9.958, 9.952, 9.941, 9.927),
        (0.021, 100, 2.138, 2.151, 2.122, 2.123, 2.114, 2.112, 2.121, 2.112, 2.106),
        (0.021, 120, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001),
        (0.083, 80, 20.002, 20.002, 19.850, 19.897, 19.943, 19.961, 19.895, 19.947, 19.969),
        (0.083, 90, 10.354, 10.377, 10.433, 10.523, 10.408, 10.487, 10.502, 10.428, 10.356),
        (0.083, 100, 3.942, 3.992, 4.011, 4.008, 3.971, 3.974, 4.007, 3.964, 3.937),
        (0.083, 120, 0.190, 0.226, 0.228, 0.227, 0.223, 0.223, 0.227, 0.223, 0.221),
        (0.146, 80, 20.002, 20.075, 19.904, 20.009, 20.007, 20.052, 19.980, 20.017, 20.006),
        (0.146, 90, 10.842, 10.924, 11.056, 11.205, 11.007, 11.072, 11.150, 11.012, 10.893),
        (0.146, 100, 4.979, 5.028, 5.080, 5.132, 5.049, 5.043, 5.116, 5.038, 4.979),
        (0.146, 120, 0.651, 0.660, 0.670, 0.673, 0.660, 0.659, 0.671, 0.659, 0.650),
    ),
)
