import numpy as np
import pytest

from american_options import (
    coarse_lsm_boundary,
    crr_american,
    from_canonical,
    price_with_coarse_boundary,
)
from american_options.papers.aitsahlia_goswami_guha_2008 import CONFIGS, TABLE_1


def test_boundary_shape_and_value_at_maturity():
    b = coarse_lsm_boundary(100, 0.05, 0.0, 0.3, 0.5, 2_000, 5, np.random.default_rng(0))
    assert b.times.tolist() == pytest.approx([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert b.values[-1] == 100  # B(T) = K min(1, r/q) with q = 0
    assert (b.values[:-1] < 100).all() and (b.values[:-1] > 50).all()


def test_boundary_is_reproducible_from_seed():
    a = coarse_lsm_boundary(100, 0.05, 0.0, 0.3, 0.5, 2_000, 5, np.random.default_rng(7))
    b = coarse_lsm_boundary(100, 0.05, 0.0, 0.3, 0.5, 2_000, 5, np.random.default_rng(7))
    np.testing.assert_array_equal(a.values, b.values)


def test_boundary_tracks_binomial_tree():
    r, maturity = from_canonical(0.375, -0.04, 0.3)
    coarse = coarse_lsm_boundary(100, r, 0.0, 0.3, maturity, 100_000, 10, np.random.default_rng(1))
    tree = crr_american(100, 100, r, 0.0, 0.3, maturity, 4000)
    known = np.isfinite(tree.boundary)
    inner = slice(1, -1)  # the tree has a single node at t = 0
    exact = np.interp(coarse.times[inner], tree.times[known], tree.boundary[known])
    # Taking the highest exercised price makes the coarse boundary sit a little high.
    assert np.abs(coarse.values[inner] - exact).max() < 5.0


def test_prices_decrease_with_spot():
    b = coarse_lsm_boundary(100, 0.05, 0.0, 0.3, 0.5, 2_000, 5, np.random.default_rng(0))
    prices = price_with_coarse_boundary([90, 100, 110], 100, 0.05, 0.0, 0.3, b)
    assert prices.shape == (3,) and (np.diff(prices) < 0).all()


def _rows_by_maturity():
    t = TABLE_1
    for s in t.canonical_s:
        r, maturity = from_canonical(t.rho, s, t.sigma)
        rows = [row for row in t.rows if row[0] == round(maturity, 3)]
        yield r, maturity, rows


def test_table1_benchmarks_match_binomial_tree():
    """The transcribed BM column agrees with an independent tree (checks rho, sigma, T)."""
    for r, maturity, rows in _rows_by_maturity():
        for row in rows:
            tree = crr_american(row[1], 100, r, 0.0, 0.4, maturity, 2000).price
            assert tree == pytest.approx(row[2], abs=0.035)


def test_table1_reproduced_within_paper_accuracy():
    rng = np.random.default_rng(2008)
    n_paths, n_steps = CONFIGS["100k25"]
    errors = []
    for r, maturity, rows in _rows_by_maturity():
        b = coarse_lsm_boundary(100, r, 0.0, 0.4, maturity, n_paths, n_steps, rng)
        spots = [row[1] for row in rows]
        prices = price_with_coarse_boundary(spots, 100, r, 0.0, 0.4, b)
        errors += [abs(p - row[2]) for p, row in zip(prices, rows, strict=True)]
    # The paper's 100k25 column is within 0.073 of BM, 0.020 on average.
    assert max(errors) < 0.25
    assert np.mean(errors) < 0.06
