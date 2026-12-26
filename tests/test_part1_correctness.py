"""Part 1: is the simulator right? Expected values come from theory.py (SciPy only).

Tolerances
----------
Random results   4 standard errors. A correct program fails one such check with
                 probability 6e-5, so ~100 of them give a false alarm under 1% of the time.
Closed forms     a few units of floating-point rounding at the size of the numbers involved.
Finite bumps     the bump's own truncation error, measured by halving the bump.
Seeds are fixed, so every run gives the same answer.
"""
import numpy as np
import pytest

import theory
from deltahedge import Market, black_scholes, mc_price, replay, simulate

Z = 4.0
# Sell a 3-month at-the-money call. mu = r here, and no costs unless a test adds them.
BASE = Market(S0=100, K=100, T=0.25, r=0.02, mu=0.02, sigma=0.2, sigma_h=0.2, cost=0.0,
              policy="fixed", steps=63, paths=200_000, seed=2024)

CONTRACTS = [(S, K, T, r, v) for S in (60.0, 100.0, 170.0) for K in (100.0,)
             for T in (0.02, 0.5, 5.0) for r in (-0.03, 0.0, 0.05) for v in (0.05, 0.2, 0.8)]


def rounding(S, K, T, r, ulps=16):
    return ulps * theory.EPS * (S + K * np.exp(-r * T))


# --- Black-Scholes ---------------------------------------------------------------------------

@pytest.mark.parametrize("S,K,T,r,v", CONTRACTS)
def test_put_call_parity(S, K, T, r, v):
    c, p = (black_scholes(S, K, T, r, v, call)["price"] for call in (True, False))
    assert abs((c - p) - (S - K * np.exp(-r * T))) <= rounding(S, K, T, r)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("S,K,T,r,v", CONTRACTS)
def test_price_matches_independent_formula(S, K, T, r, v, call):
    assert abs(black_scholes(S, K, T, r, v, call)["price"] - theory.bs(S, K, T, r, v, call)) <= rounding(S, K, T, r)


@pytest.mark.parametrize("source", ["independent price", "engine price"])
@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("S,T,r,v", [(100., .25, .02, .2), (80., .5, .05, .3), (125., 1., -.02, .25), (100., 3., 0., .6)])
def test_delta_and_gamma_match_bump_and_reprice(S, T, r, v, call, source):
    K = 100.0
    price = (lambda s: theory.bs(s, K, T, r, v, call)) if source == "independent price" else \
            (lambda s: black_scholes(s, K, T, r, v, call)["price"])
    delta = lambda h: (price(S + h) - price(S - h)) / (2 * h)
    gamma = lambda h: (price(S + h) - 2 * price(S) + price(S - h)) / h**2
    g, h = black_scholes(S, K, T, r, v, call), 0.01 * S * v * np.sqrt(T)
    for name, bump, order_h in (("delta", delta, h), ("gamma", gamma, h**2)):
        # Halving the bump cuts a second-order error to a quarter, so the change is 3/4 of it.
        truncation = 4 / 3 * abs(bump(h) - bump(h / 2))
        assert abs(g[name] - bump(h)) <= 1.5 * truncation + rounding(S, K, T, r) / order_h, name


# --- Monte Carlo price -----------------------------------------------------------------------

ESTIMATORS = ("plain", "antithetic", "antithetic + control variate")


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("K,r,v", [(100., .02, .2), (120., .05, .4), (80., -.02, .3)])
def test_monte_carlo_price_within_standard_error(K, r, v, call):
    m = BASE.with_(K=K, r=r, sigma=v, is_call=call, paths=1_000_000)
    for name, (price, se) in mc_price(m).items():
        assert abs(price - theory.bs(100., K, .25, r, v, call)) < Z * se, name


@pytest.mark.parametrize("name", ESTIMATORS)
def test_monte_carlo_standard_error_is_honest(name):
    # If the reported error is right, z-scores over many seeds have variance 1. Their sum of squares
    # is chi-squared with n degrees of freedom: mean n, standard deviation sqrt(2n).
    n, truth = 400, theory.bs(100., 100., .25, .02, .2)
    z = [(p - truth) / se for p, se in (mc_price(BASE.with_(paths=51_200, seed=s))[name] for s in range(n))]
    assert abs(np.sum(np.square(z)) - n) < Z * np.sqrt(2 * n)


# --- Hedging error ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(), dict(is_call=False), dict(position=1.0), dict(K=90.0), dict(K=115.0), dict(every=5),
    dict(r=-0.02, mu=-0.02), dict(r=0.08, mu=0.08), dict(sigma=0.6, sigma_h=0.6), dict(steps=1),
    dict(policy="band", width=0.1), dict(policy="unhedged"),
], ids=str)
def test_average_hedging_error_is_zero(kw):
    # With mu = r the discounted stock is a martingale, so any hedge that cannot see the future
    # earns exactly zero on average, and the premium equals the expected payoff. This holds for
    # any number of rebalances, not just in the limit.
    r = simulate(BASE.with_(**kw))
    assert abs(r.mean) < Z * r.pnl.std(ddof=1) / np.sqrt(r.pnl.size)


STEPS = (8, 16, 32, 64, 128, 256, 512)


@pytest.fixture(scope="module")
def spread():
    runs = {n: simulate(BASE.with_(steps=n, seed=100 + n)).pnl for n in STEPS}
    return {n: (p.std(ddof=1), theory.se_of_sd(p), theory.sd_pnl_call(100, 100, .25, .02, .2, n))
            for n, p in runs.items()}


@pytest.mark.parametrize("n", STEPS)
def test_spread_of_hedging_error_matches_exact_theory(spread, n):
    sd, se, exact = spread[n]
    assert abs(sd - exact) < Z * se


def test_spread_falls_with_slope_minus_one_half(spread):
    x = np.log(STEPS) - np.mean(np.log(STEPS))
    sd, se, exact = map(np.array, zip(*spread.values()))
    slope = x @ np.log(sd) / (x @ x)
    slope_se = np.sqrt(np.sum((x * se / sd) ** 2)) / (x @ x)
    # -1/2 is the large-N limit. Theory gives the exact slope at these finite N, so the allowance
    # for not being at the limit is calculated, not chosen.
    finite_n = abs(x @ np.log(exact) / (x @ x) + 0.5)
    print(f"\nslope {slope:.4f} +/- {slope_se:.4f}; finite-N allowance {finite_n:.4f}")
    assert finite_n < 0.02, "these N are too small for the test to mean anything"
    assert abs(slope + 0.5) < finite_n + Z * slope_se


@pytest.mark.parametrize("mu", [-0.20, -0.05, 0.02, 0.10, 0.30])
def test_drift_does_not_move_average_pnl(mu):
    r = simulate(BASE.with_(mu=mu))
    exact = theory.mean_pnl_short_call(100, 100, .25, .02, .2, mu, 63)
    print(f"\nmu {mu:+.2f}: mean {r.mean:+.5f}, exact theory {exact:+.5f}, se {r.se:.5f}")
    assert abs(r.mean - exact) < Z * r.se
    # "Materially" = 1% of the premium. An unhedged seller would move by about delta*S0*(mu-r)*T.
    assert abs(exact) < 0.01 * theory.bs(100, 100, .25, .02, .2)


# --- Cash account ----------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    dict(), dict(cost=0.005), dict(cost=0.005, every=7), dict(is_call=False, cost=0.002),
    dict(position=1.0, cost=0.002), dict(r=-0.05, cost=0.002), dict(policy="corrected", cost=0.002),
    dict(world="heston", cost=0.002),
], ids=str)
def test_pnl_equals_an_explicit_cash_account(kw):
    m = BASE.with_(**{"r": 0.10, "T": 1.0, "paths": 200, **kw})
    result = simulate(m)
    premium = theory.bs(m.S0, m.K, m.T, m.r, m.sigma_h, m.is_call)
    interest = 0.0
    for i in range(200):
        t = replay(m, i)
        ledger = lambda r: theory.cash_account(t["S"], t["y"], m.K, m.T, r, premium, m.cost, m.is_call, m.position)
        # 63 steps of adding numbers around $100: allow a rounding unit or so per operation.
        assert abs(result.pnl[i] * np.exp(m.r * m.T) - ledger(m.r)) < 1e3 * theory.EPS * 100
        interest = max(interest, abs(ledger(m.r) - ledger(0.0)))
    assert interest > 0.5, "interest is too small here for the test to notice if it were missing"


def test_reported_costs_match_the_trades():
    m = BASE.with_(cost=0.005, paths=100)
    r = simulate(m)
    D = np.exp(-m.r * m.T * np.arange(64) / 63)
    for i in range(100):
        t = replay(m, i)
        shares = np.append(np.abs(np.diff(t["y"][:-1], prepend=0.0)), abs(t["y"][-2]))
        assert r.costs[i] == pytest.approx(m.cost * np.sum(D * t["S"] * shares), rel=1e-12)


def test_hedged_call_and_put_cancel_on_every_path():
    # Short call + long put is a short forward, which its hedge replicates exactly: zero, path by path.
    short_call, long_put = simulate(BASE).pnl, simulate(BASE.with_(is_call=False, position=1.0)).pnl
    assert np.max(np.abs(short_call + long_put)) < 1e3 * theory.EPS * 100


def test_summary_statistics_match_their_definitions():
    r = simulate(BASE.with_(paths=20_000))
    worst = np.sort(r.pnl)
    assert r.mean == pytest.approx(worst.mean(), abs=1e-12)
    assert r.std == pytest.approx(worst.std(), rel=1e-10)
    assert r.cvar95 == pytest.approx(-worst[:1000].mean(), rel=1e-12)
    assert r.var95 == pytest.approx(-worst[999], rel=1e-12)
