import numpy as np
import pytest

from american_options import european_price as bs_price
from american_options.heston import (
    HestonModel,
    european_price,
    exceedance_probabilities,
    simulate_heston,
)
from american_options.heston_decomposition import american_price_from_surface

MODEL = HestonModel(kappa=2.0, theta=0.04, sigma_v=0.6, rho=-0.7, r=0.03, q=0.01)


def test_near_constant_volatility_matches_black_scholes():
    model = HestonModel(kappa=4.0, theta=0.09, sigma_v=0.01, rho=0.0, r=0.03, q=0.05)
    heston = european_price(model, 90, 100, 0.09, 1.0, "call")
    assert heston == pytest.approx(bs_price(90, 100, 0.03, 0.05, 0.3, 1.0, "call"), abs=1e-3)


def test_put_call_parity():
    call = european_price(MODEL, 95, 100, 0.05, 0.7, "call")
    put = european_price(MODEL, 95, 100, 0.05, 0.7, "put")
    assert call - put == pytest.approx(95 * np.exp(-0.01 * 0.7) - 100 * np.exp(-0.03 * 0.7))


@pytest.mark.parametrize("slope", [-3.0, 0.0, 4.0])
def test_exceedance_probabilities_match_simulation(slope):
    """P(ln S - slope * V > level) under both measures, against Monte Carlo."""
    taus = np.array([0.1, 0.5, 1.0])
    p1, p2 = exceedance_probabilities(MODEL, 100, 0.04, taus, np.log(100), slope)
    s, v = simulate_heston(MODEL, 100, 0.04, 1.0, 200, 100_000, np.random.default_rng(5))
    for i, j in enumerate([20, 100, 200]):
        inside = np.log(s[:, j]) - slope * v[:, j] > np.log(100)
        weight = s[:, j] / s[:, j].mean()  # change to the stock measure
        assert p2[i] == pytest.approx(inside.mean(), abs=0.01)
        assert p1[i] == pytest.approx((weight * inside).mean(), abs=0.01)


@pytest.mark.parametrize("scheme", ["log_euler", "second_order"])
def test_simulated_european_price(scheme):
    model = HestonModel(kappa=4.0, theta=0.09, sigma_v=0.1, rho=0.0, r=0.03, q=0.05)
    s, _ = simulate_heston(model, 90, 0.09, 1.0, 50, 200_000, np.random.default_rng(1), scheme)
    mc = np.exp(-0.03) * np.maximum(s[:, -1] - 100, 0)
    exact = european_price(model, 90, 100, 0.09, 1.0)
    assert mc.mean() == pytest.approx(exact, abs=4 * mc.std() / np.sqrt(len(mc)) + 0.03)


def test_no_exercise_surface_gives_european_price():
    times = np.linspace(0, 1, 6)
    price = american_price_from_surface(
        MODEL, 100, 0.04, 100, times, np.full(6, np.inf), np.zeros(6), "call"
    )
    assert price == pytest.approx(european_price(MODEL, 100, 100, 0.04, 1.0, "call"))
