import numpy as np
import pytest

from american_options import (
    crr_american,
    laguerre_basis,
    longstaff_schwartz,
    monomial_basis,
    simulate_gbm,
)


def test_gbm_mean_and_antithetic_pairs():
    rng = np.random.default_rng(0)
    paths = simulate_gbm(100, 0.05, 0.02, 0.2, 1.0, 4, 200_000, rng)
    assert paths.shape == (200_000, 5)
    np.testing.assert_allclose(paths[:, 0], 100)
    assert paths[:, -1].mean() == pytest.approx(100 * np.exp(0.03), rel=2e-3)
    # Antithetic partners have log-returns of opposite noise around the same drift.
    drift = (0.05 - 0.02 - 0.02) * 1.0
    log_ret = np.log(paths[:, -1] / 100)
    np.testing.assert_allclose(log_ret[0::2] + log_ret[1::2], 2 * drift)


def test_gbm_accepts_one_start_per_path():
    starts = np.linspace(50, 150, 10)
    paths = simulate_gbm(starts, 0.05, 0.0, 0.2, 1.0, 3, 10, np.random.default_rng(1))
    np.testing.assert_allclose(paths[:, 0], starts)


def test_laguerre_basis_matches_closed_forms():
    x = np.array([0.3, 1.0, 2.5])
    w = np.exp(-x / 2)
    expected = np.column_stack([np.ones_like(x), w, w * (1 - x), w * (1 - 2 * x + x**2 / 2)])
    np.testing.assert_allclose(laguerre_basis(2)(x), expected)


# Longstaff & Schwartz (2001), Table 1 settings: K=40, r=6%, 50 exercise dates per year.
@pytest.mark.parametrize(
    ("spot", "sigma", "maturity"), [(36, 0.2, 1.0), (40, 0.2, 1.0), (44, 0.4, 2.0)]
)
def test_lsm_close_to_tree(spot, sigma, maturity):
    n_steps = int(50 * maturity)
    paths = simulate_gbm(
        spot, 0.06, 0.0, sigma, maturity, n_steps, 100_000, np.random.default_rng(42)
    )
    result = longstaff_schwartz(paths, 40, 0.06, maturity / n_steps, "put")
    tree = crr_american(spot, 40, 0.06, 0.0, sigma, maturity, 2000).price
    # LSM on 50 dates is a Bermudan, low-biased estimate: allow noise plus a small bias.
    assert abs(result.price - tree) < 4 * result.std_error + 0.03


def test_lsm_exercise_bookkeeping():
    paths = simulate_gbm(36, 0.06, 0.0, 0.2, 1.0, 10, 2_000, np.random.default_rng(3))
    result = longstaff_schwartz(paths, 40, 0.06, 0.1, "put", basis=monomial_basis(2))
    assert result.exercise.shape == paths.shape
    assert not result.exercise[:, 0].any()  # no decision at time 0 by default
    stopped = result.stopping_index >= 0
    first = result.exercise.argmax(axis=1)
    np.testing.assert_array_equal(result.stopping_index[stopped], first[stopped])
    assert (paths[result.exercise] < 40).all()  # only in-the-money exercise
