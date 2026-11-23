import numpy as np
import pytest

from american_options import european_price


def test_textbook_values():
    # S = K = 100, r = 5%, sigma = 20%, T = 1, no dividend (Hull, standard example).
    assert european_price(100, 100, 0.05, 0.0, 0.2, 1.0, "call") == pytest.approx(10.4506, abs=1e-4)
    assert european_price(100, 100, 0.05, 0.0, 0.2, 1.0, "put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    spot = np.array([80.0, 100.0, 120.0])
    call = european_price(spot, 100, 0.04, q, 0.3, 0.5, "call")
    put = european_price(spot, 100, 0.04, q, 0.3, 0.5, "put")
    np.testing.assert_allclose(call - put, spot * np.exp(-q * 0.5) - 100 * np.exp(-0.04 * 0.5))


def test_value_at_expiry_is_payoff():
    spot = np.array([90.0, 100.0, 110.0])
    np.testing.assert_allclose(
        european_price(spot, 100, 0.05, 0.0, 0.2, 0.0, "put"), [10.0, 0.0, 0.0]
    )
