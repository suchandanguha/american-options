"""Reference implementations of published numerical methods for American options."""

from american_options.binomial import BinomialResult, crr_american
from american_options.black_scholes import d1, d2, european_price
from american_options.canonical import from_canonical, to_canonical
from american_options.coarse_lsm import (
    CoarseBoundary,
    coarse_lsm_boundary,
    price_with_coarse_boundary,
)
from american_options.decomposition import (
    american_price_from_boundary,
    boundary_at_maturity,
    early_exercise_premium,
    premium_integrand,
)
from american_options.gbm import simulate_gbm
from american_options.lsm import (
    LSMResult,
    laguerre_basis,
    longstaff_schwartz,
    monomial_basis,
)
from american_options.types import OptionKind, payoff

__all__ = [
    "BinomialResult",
    "CoarseBoundary",
    "LSMResult",
    "OptionKind",
    "american_price_from_boundary",
    "boundary_at_maturity",
    "coarse_lsm_boundary",
    "crr_american",
    "d1",
    "d2",
    "early_exercise_premium",
    "european_price",
    "from_canonical",
    "laguerre_basis",
    "longstaff_schwartz",
    "monomial_basis",
    "payoff",
    "premium_integrand",
    "price_with_coarse_boundary",
    "simulate_gbm",
    "to_canonical",
]
