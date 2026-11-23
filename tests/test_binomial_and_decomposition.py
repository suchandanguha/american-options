import numpy as np
import pytest

from american_options import (
    american_price_from_boundary,
    boundary_at_maturity,
    crr_american,
    european_price,
    from_canonical,
    to_canonical,
)

# Accurate American put value for S=36, K=40, r=6%, sigma=20%, T=1 (no dividends),
# widely reported as 4.4867; Longstaff & Schwartz (2001, Table 1) list 4.478 from a
# coarser finite-difference grid.
REFERENCE_PUT = 4.4867


def test_crr_matches_reference_put():
    assert crr_american(36, 40, 0.06, 0.0, 0.2, 1.0, 2000).price == pytest.approx(
        REFERENCE_PUT, abs=1e-3
    )


def test_american_call_without_dividends_equals_european():
    american = crr_american(100, 100, 0.05, 0.0, 0.25, 1.0, 2000, kind="call").price
    assert american == pytest.approx(
        european_price(100, 100, 0.05, 0.0, 0.25, 1.0, "call"), abs=2e-3
    )


def test_zero_boundary_gives_european_put():
    times = np.linspace(0, 1, 11)
    price = american_price_from_boundary(36, 40, 0.06, 0.0, 0.2, times, np.zeros_like(times))
    assert price == pytest.approx(european_price(36, 40, 0.06, 0.0, 0.2, 1.0))


def test_decomposition_with_tree_boundary_recovers_american_price():
    tree = crr_american(36, 40, 0.06, 0.0, 0.2, 1.0, 5000)
    boundary = np.nan_to_num(tree.boundary)
    price = american_price_from_boundary(36, 40, 0.06, 0.0, 0.2, tree.times, boundary)
    assert price == pytest.approx(tree.price, abs=1e-2)
    # The tree's boundary sits on a node at or below the true put boundary, and the next
    # node up sits above it, so the two prices must bracket the American value.
    step_up = np.exp(0.2 * np.sqrt(1 / 5000))
    upper = american_price_from_boundary(36, 40, 0.06, 0.0, 0.2, tree.times, boundary * step_up)
    assert price < tree.price < upper


def test_call_decomposition_with_dividends():
    tree = crr_american(100, 100, 0.03, 0.07, 0.3, 1.0, 5000, kind="call")
    price = american_price_from_boundary(
        100,
        100,
        0.03,
        0.07,
        0.3,
        tree.times,
        np.nan_to_num(tree.boundary, nan=np.inf),
        kind="call",
    )
    assert price == pytest.approx(tree.price, abs=2e-2)


def test_boundary_at_maturity():
    assert boundary_at_maturity(100, 0.06, 0.0, "put") == 100
    assert boundary_at_maturity(100, 0.03, 0.06, "put") == 50
    assert boundary_at_maturity(100, 0.06, 0.03, "call") == 200
    assert boundary_at_maturity(100, 0.03, 0.06, "call") == 100


def test_canonical_round_trip():
    r, maturity = from_canonical(0.375, -0.0133, 0.3)
    assert r == pytest.approx(0.03375)
    assert maturity == pytest.approx(0.14778, abs=1e-5)
    assert to_canonical(r, maturity, 0.3) == pytest.approx((0.375, -0.0133))
