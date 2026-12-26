import numpy as np
import pytest
from scipy.stats import norm

from deltahedge import Market, black_scholes, implied_vol, mc_price
from deltahedge.engine import fastmath


@pytest.mark.parametrize("name,x,truth,tol", [
    ("exp", np.linspace(-700, 700, 200_001), np.exp, 1e-15),
    ("log", np.exp(np.linspace(-300, 300, 200_001)), np.log, 1e-15),
    ("cdf", np.linspace(-37, 37, 200_001), norm.cdf, 1e-15),
    ("sin2pi", np.linspace(0, 1, 200_001)[:-1], lambda u: np.sin(2 * np.pi * u), 2e-15),
    ("cos2pi", np.linspace(0, 1, 200_001)[:-1], lambda u: np.cos(2 * np.pi * u), 2e-15),
])
def test_vector_math_matches_libm(name, x, truth, tol):
    want = truth(x)
    assert np.max(np.abs(fastmath(name, x) - want) / np.maximum(1, np.abs(want))) < tol


def test_black_scholes_textbook_value():
    # Hull, Options, Futures and Other Derivatives: S=42 K=40 r=10% sigma=20% T=0.5
    assert black_scholes(42, 40, 0.5, 0.1, 0.2)["price"] == pytest.approx(4.76, abs=0.005)
    assert black_scholes(42, 40, 0.5, 0.1, 0.2, call=False)["price"] == pytest.approx(0.81, abs=0.005)


def test_put_call_parity_and_greeks_by_finite_difference():
    a = (105.0, 100.0, 0.7, 0.03, 0.25)
    c, p = black_scholes(*a), black_scholes(*a, call=False)
    assert c["price"] - p["price"] == pytest.approx(105 - 100 * np.exp(-0.03 * 0.7), abs=1e-10)
    f = lambda **k: black_scholes(k.get("S", 105.0), 100.0, k.get("T", 0.7), 0.03, k.get("v", 0.25))["price"]
    h = 1e-2
    assert c["delta"] == pytest.approx((f(S=105 + h) - f(S=105 - h)) / (2 * h), abs=1e-6)
    assert c["gamma"] == pytest.approx((f(S=105 + h) - 2 * f() + f(S=105 - h)) / h**2, abs=1e-6)
    assert c["vega"] == pytest.approx((f(v=0.2501) - f(v=0.2499)) / 2e-4, abs=1e-4)
    assert c["theta"] == pytest.approx(-(f(T=0.7001) - f(T=0.6999)) / 2e-4, abs=1e-4)


@pytest.mark.parametrize("K", [60, 90, 100, 130])
@pytest.mark.parametrize("vol", [0.08, 0.3, 1.2])
def test_implied_vol_round_trip(K, vol):
    b = black_scholes(100, K, 0.5, 0.02, vol)
    if b["vega"] < 1e-4:
        pytest.skip("price carries no information about volatility here")
    assert implied_vol(b["price"], 100, K, 0.5, 0.02) == pytest.approx(vol, abs=1e-6)


@pytest.mark.parametrize("call", [True, False])
def test_monte_carlo_agrees_with_closed_form(call):
    m = Market(is_call=call, paths=2_000_000)
    truth = black_scholes(m.S0, m.K, m.T, m.r, m.sigma, call)["price"]
    res = mc_price(m)
    for price, se in res.values():
        assert abs(price - truth) < 4 * se
    assert res["antithetic + control variate"][1] < res["antithetic"][1] < res["plain"][1]
