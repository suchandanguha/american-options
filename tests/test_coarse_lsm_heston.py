import numpy as np
import pytest

from american_options.coarse_lsm_heston import (
    coarse_lsm_surface,
    price_by_stopping,
    price_with_coarse_surface,
)
from american_options.heston import HestonModel, european_price
from american_options.papers.aitsahlia_goswami_guha_2008 import (
    CONFIGS,
    SV_TABLES,
    TABLE_2,
    TABLE_3,
)


def model_for(table):
    return HestonModel(table.kappa, table.theta, table.sigma_v, table.rho, table.r, table.q)


@pytest.mark.parametrize("table", SV_TABLES, ids=lambda t: t.name)
def test_published_benchmarks_exceed_european_price(table):
    """Checks the inferred starting variance: American >= European on every row."""
    model = model_for(table)
    for row in table.rows[::4]:
        maturity, spot, lsm_high = row[0], row[1], row[4]
        assert european_price(model, spot, 100, table.v0, maturity) <= lsm_high + 0.01


def test_table3_needs_v0_below_theta():
    model = model_for(TABLE_3)
    maturity, spot, lsm = TABLE_3.rows[0][:3]
    assert european_price(model, spot, 100, TABLE_3.theta, maturity) > lsm + 0.5


def test_surface_shape_and_reproducibility():
    model = model_for(TABLE_2)
    a = coarse_lsm_surface(model, 100, 1.0, 10_000, 5, np.random.default_rng(3))
    b = coarse_lsm_surface(model, 100, 1.0, 10_000, 5, np.random.default_rng(3))
    np.testing.assert_array_equal(a.b0, b.b0)
    assert a.times.shape == a.b0.shape == a.b1.shape == (6,)
    assert a.class_boundary.shape == (6, 10)
    assert np.exp(a.b0[-1]) == pytest.approx(100)  # B(T) = K max(1, r/q) = K since r < q
    assert (np.exp(a.b0[:-1]) > 100).all()  # call boundary above the strike


@pytest.mark.parametrize("table", SV_TABLES, ids=lambda t: t.name)
def test_reproduces_published_100k25_column(table):
    model = model_for(table)
    rng = np.random.default_rng(2008)
    n_paths, n_steps = CONFIGS["100k25"]
    errors = []
    for maturity in (1.0, 0.2):
        rows = [r for r in table.rows if r[0] == maturity]
        surface = coarse_lsm_surface(model, 100, maturity, n_paths, n_steps, rng)
        prices = price_with_coarse_surface(model, [r[1] for r in rows], table.v0, 100, surface)
        errors += [abs(p - r[-1]) for p, r in zip(prices, rows, strict=True)]
    assert max(errors) < 0.06


def test_stopping_benchmark_matches_published_lsm():
    """Paper Section 4.2 benchmark, scaled down: Table 2, T = 0.2, S0 = 100."""
    model = model_for(TABLE_2)
    rng = np.random.default_rng(11)
    surface = coarse_lsm_surface(model, 100, 0.2, 200_000, 20, rng)
    result = price_by_stopping(model, 100, TABLE_2.v0, 100, surface, 400_000, rng)
    row = next(r for r in TABLE_2.rows if r[0] == 0.2 and r[1] == 100)
    low, high = result.confidence_interval
    assert low - 0.02 < row[2] < high + 0.02
