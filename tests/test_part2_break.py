"""Part 2: try to break it. Edge cases, invalid inputs, and random inputs (hypothesis).

Tolerances follow test_part1_correctness.py: 4 standard errors for random results and a few
rounding units for closed forms. Properties such as "gamma is never negative" get no tolerance.
"""
import copy
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

import theory
from deltahedge import Market, black_scholes, hedge_paths, mc_price, replay, simulate, solve_optimal

ROOT = Path(__file__).resolve().parents[1]
BASE = Market(S0=100, K=100, T=0.25, r=0.02, mu=0.02, sigma=0.2, sigma_h=0.2, cost=0.0,
              policy="fixed", steps=63, paths=100_000, seed=2024)


def rounding(S, K, T, r, ulps=16):
    return ulps * theory.EPS * (S + K * np.exp(-r * T))


# --- Edge cases: Black-Scholes ---------------------------------------------------------------

@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("S", [80.0, 125.0])
@pytest.mark.parametrize("T,v", [(1e-6, .2), (1e-12, .2), (0.0, .2), (.5, 1e-4), (.5, 1e-10), (.5, 0.0)])
def test_price_and_delta_tend_to_intrinsic(S, T, v, call):
    # With no time or no randomness left the option is worth its forward intrinsic value.
    w, r, K = (1 if call else -1), 0.02, 100.0
    forward = w * (S - K * np.exp(-r * T))
    g = black_scholes(S, K, T, r, v, call)
    assert abs(g["price"] - max(forward, 0.0)) <= rounding(S, K, T, r)
    assert g["delta"] == pytest.approx(w if forward > 0 else 0.0, abs=1e-12)
    assert g["gamma"] == pytest.approx(0.0, abs=1e-12) and g["vega"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("total_vol", [1e-3, 1e-6, 1e-9])
def test_at_the_money_forward_price_at_tiny_volatility(total_vol):
    # When S = K e^{-rT}, the price is exactly S (2 N(s/2) - 1), about 0.4 S s, for s = sigma sqrt(T).
    from scipy.special import erf
    exact = 100.0 * erf(total_vol / 2 / np.sqrt(2))
    assert abs(black_scholes(100.0, 100.0, 1.0, 0.0, total_vol)["price"] - exact) <= rounding(100, 100, 1, 0)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("T,v", [(.5, 1e-6), (.5, 0.0), (1e-9, .2), (0.0, .2)])
def test_theta_of_in_the_money_option_without_randomness(T, v, call):
    # The option is then a forward, worth w (S - K e^{-rT}), so theta = -w r K e^{-rT}.
    w, r, K = (1 if call else -1), 0.05, 100.0
    S = 130.0 if call else 70.0
    assert black_scholes(S, K, T, r, v, call)["theta"] == pytest.approx(-w * r * K * np.exp(-r * T), rel=1e-9)


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("K", [1.0, 20.0, 500.0, 10_000.0])
@pytest.mark.parametrize("r", [-0.05, 0.0, 0.05])
def test_deep_in_and_out_of_the_money(K, r, call):
    w, T = (1 if call else -1), 0.25
    g = black_scholes(100.0, K, T, r, 0.2, call)
    forward = w * (100.0 - K * np.exp(-r * T))
    assert abs(g["price"] - max(forward, 0.0)) <= rounding(100, K, T, r) + theory.bs(100., K, T, r, .2, not (forward > 0) == call)
    assert g["price"] >= -rounding(100, K, T, r) and np.isfinite(list(g.values())).all()


# --- Edge cases: simulation ------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["fixed", "ww", "corrected"])
@pytest.mark.parametrize("kw", [
    dict(T=1e-6), dict(T=1e-10), dict(sigma=1e-3, sigma_h=1e-3), dict(sigma=1e-8, sigma_h=1e-8),
    dict(K=50.0), dict(K=70.0), dict(K=150.0), dict(K=200.0),
    dict(r=0.0, mu=0.0), dict(r=-0.05, mu=-0.05), dict(sigma=2.0, sigma_h=2.0)], ids=str)
def test_average_hedging_error_is_zero_at_the_edges(kw, policy):
    m = BASE.with_(policy=policy, **kw)
    r = simulate(m)
    assert np.isfinite(r.pnl).all()
    # Far from the strike almost no path pays off, so the sample cannot see the option's time value
    # and its standard error is too small. Allow for that value; near the strike the term is dropped.
    otm = theory.bs(m.S0, m.K, m.T, m.r, m.sigma, call=m.K > m.S0)
    unseen = otm if otm < 1e-3 else 0.0
    assert abs(r.mean) < 4 * r.se + unseen + 1e3 * theory.EPS * 100


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("kw", [
    dict(), dict(T=1e-6), dict(T=1e-10), dict(sigma_h=1e-3), dict(sigma_h=1e-6), dict(sigma_h=1e-8),
    dict(K=50.0), dict(K=70.0), dict(K=150.0), dict(K=200.0), dict(r=0.0), dict(r=-0.05),
    dict(sigma=2.0, sigma_h=2.0)], ids=str)
def test_shares_held_match_theoretical_delta(kw, call):
    # The zero-mean test above cannot see a wrong delta: with mu = r every hedge averages zero.
    m = BASE.with_(is_call=call, **kw)
    tau = m.T * (1 - np.arange(m.steps) / m.steps)
    for path in range(20):
        t = replay(m, path)
        S = t["S"][:-1]
        x = np.log(S / m.K)
        # d1 divides a rounded log-price by sigma sqrt(tau); a slope of 0.4 turns that into delta.
        tol = 1e-14 + 0.4 * 16 * theory.EPS * np.log(m.K) / (m.sigma_h * np.sqrt(tau))
        assert np.all(np.abs(t["y"][:-1] - theory.bs_delta(S, m.K, tau, m.r, m.sigma_h, call)) <= tol), x[:3]


@pytest.mark.parametrize("kw", [dict(sigma=0.0, sigma_h=0.0), dict(T=0.0)], ids=str)
def test_exactly_zero_volatility_or_expiry(kw):
    # Nothing random happens, so the hedge is perfect and P&L is 0. A clear error is also fine.
    # The drift differs from r so that a wrong number of shares would show up.
    try:
        r = simulate(BASE.with_(paths=1000, K=90.0, mu=0.10, **kw))
    except ValueError:
        return
    assert np.max(np.abs(r.pnl)) < 1e3 * theory.EPS * 100, f"P&L is {r.pnl[:3]}"


@pytest.mark.parametrize("sigma", [1e-3, 1e-8, 0.0])
def test_monte_carlo_price_at_tiny_volatility(sigma):
    exact = 100.0 - 90.0 * np.exp(-0.02 * 0.25)  # in the money, no randomness: forward value
    for name, (price, se) in mc_price(BASE.with_(sigma=sigma, K=90.0)).items():
        assert abs(price - exact) < 4 * se + 1e3 * theory.EPS * 100, f"{name}: {price} +/- {se}"


@pytest.mark.parametrize("r", [-0.05, 0.0])
def test_optimal_solver_at_zero_and_negative_rates(r):
    m = Market(r=r, mu=r, steps=63, paths=200_000)
    opt = solve_optimal(m)
    assert opt.price > theory.bs(100, 100, .25, r, .2)  # trading costs can only add to a seller's price
    assert np.all(opt.lo <= opt.hi + 1e-9)


# --- Invalid inputs --------------------------------------------------------------------------
# "Clear error" = a Python exception whose message names the bad parameter or the bad value.
# A returned number, a crash of the interpreter, or an unrelated internal error all fail.

M = "Market(steps=10, paths=512, {})"
INVALID = [
    # call, words that would make the message clear
    ("black_scholes(-100, 100, 1, 0.02, 0.2)", ["S", "-100"]),
    ("black_scholes(100, -100, 1, 0.02, 0.2)", ["K", "-100"]),
    ("black_scholes(100, 100, -1, 0.02, 0.2)", ["T", "-1"]),
    ("black_scholes(100, 100, 1, 0.02, -0.2)", ["sigma", "-0.2"]),
    ("black_scholes(float('nan'), 100, 1, 0.02, 0.2)", ["S", "nan"]),
    ("simulate(" + M.format("S0=-100") + ")", ["S0", "-100"]),
    ("simulate(" + M.format("K=0") + ")", ["K"]),
    ("simulate(" + M.format("T=-1") + ")", ["T", "-1"]),
    ("simulate(" + M.format("sigma=-0.2") + ")", ["sigma", "-0.2"]),
    ("simulate(" + M.format("sigma_h=-0.2") + ")", ["sigma_h", "-0.2"]),
    ("simulate(" + M.format("sigma=float('nan')") + ")", ["sigma", "nan"]),
    ("simulate(" + M.format("cost=-0.01") + ")", ["cost", "-0.01"]),
    ("simulate(" + M.format("gamma=0, policy='ww'") + ")", ["gamma"]),
    ("simulate(" + M.format("every=0") + ")", ["every"]),
    ("simulate(" + M.format("policy='band', width=-0.1") + ")", ["width", "-0.1"]),
    ("simulate(" + M.format("world='heston', rho=1.5") + ")", ["rho", "1.5"]),
    ("simulate(" + M.format("world='merton', jump_rate=-1") + ")", ["jump_rate", "-1"]),
    ("simulate(" + M.format("seed=-1") + ")", ["seed", "-1"]),
    ("simulate(" + M.format("policy='bogus'") + ")", ["policy", "bogus"]),
    ("simulate(" + M.format("world='bogus'") + ")", ["world", "bogus"]),
    ("simulate(Market(steps=0, paths=512))", ["steps"]),
    ("simulate(Market(steps=-5, paths=512))", ["steps", "-5"]),
    ("simulate(Market(steps=10.7, paths=512))", ["steps", "10.7"]),
    ("simulate(Market(steps=10, paths=0))", ["paths"]),
    ("simulate(Market(steps=10, paths=-1))", ["paths", "-1"]),
    ("simulate(Market(steps=10, paths=512, policy='optimal'))", ["optimal"]),
    ("simulate(Market(steps=10, paths=512, policy='optimal', K=120), solve_optimal(Market(steps=10, K=100)))", ["K", "optimal"]),
    ("replay(Market(steps=10, policy='optimal'), 0)", ["optimal"]),
    ("replay(Market(steps=10), -1)", ["path", "-1"]),
    ("mc_price(" + M.format("sigma=-0.2") + ")", ["sigma", "-0.2"]),
    ("mc_price(Market(paths=0))", ["paths"]),
    ("mc_price(Market(world='heston'))", ["world", "heston"]),
    ("solve_optimal(Market(steps=0))", ["steps"]),
    ("solve_optimal(Market(steps=10, sigma_h=0))", ["sigma_h"]),
    ("solve_optimal(Market(steps=10, gamma=0))", ["gamma"]),
    ("solve_optimal(Market(steps=10, cost=-0.01))", ["cost", "-0.01"]),
]
RUNNER = """
import sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, {path!r})
from deltahedge import *
try:
    r = {call}
except Exception as e:
    print("RAISED", type(e).__name__ + ":", e)
else:
    show = {{k: v for k, v in vars(r).items() if k in ("mean", "std", "ce", "price")}} if hasattr(r, "__dict__") else r
    if isinstance(show, dict): show = {{k: v for k, v in list(show.items())[:3] if k != "S"}}
    print("RETURNED", show)
"""


def outcome(call):
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER.format(path=str(ROOT / "python"), call=call)],
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "HUNG for 30 s"
    if p.returncode < 0:
        return f"CRASHED the interpreter (signal {-p.returncode})"
    return p.stdout.strip() or f"exit {p.returncode}: {p.stderr.strip()[-200:]}"


@pytest.mark.parametrize("call,words", INVALID, ids=[c for c, _ in INVALID])
def test_invalid_input_raises_a_clear_error(call, words):
    got = outcome(call)
    assert got.startswith("RAISED") and any(w in got for w in words), got


# --- Random inputs ---------------------------------------------------------------------------

spots = st.floats(0.01, 1e5)
expiries = st.floats(1e-8, 30.0)
rates = st.floats(-0.10, 0.30)
vols = st.floats(1e-6, 4.0)
many = settings(max_examples=2000, deadline=None, derandomize=True)
some = settings(max_examples=150, deadline=None, derandomize=True)


@many
@given(spots, spots, expiries, rates, vols)
def test_random_price_bounds(S, K, T, r, v):
    df, tol = np.exp(-r * T), rounding(S, K, T, r)
    call, put = (black_scholes(S, K, T, r, v, c)["price"] for c in (True, False))
    assert max(S - K * df, 0.0) - tol <= call <= S + tol
    assert max(K * df - S, 0.0) - tol <= put <= K * df + tol


@many
@given(spots, spots, expiries, rates, vols)
def test_random_delta_and_gamma_ranges(S, K, T, r, v):
    call, put = (black_scholes(S, K, T, r, v, c) for c in (True, False))
    assert 0.0 <= call["delta"] <= 1.0
    assert -1.0 <= put["delta"] <= 0.0
    assert call["gamma"] >= 0.0 and put["gamma"] >= 0.0


@many
@given(spots, spots, expiries, rates, vols, st.booleans())
def test_random_price_is_never_negative(S, K, T, r, v, call):
    assert black_scholes(S, K, T, r, v, call)["price"] >= 0.0


@many
@given(spots, spots, expiries, rates, vols, st.booleans())
def test_random_doubling_spot_and_strike_doubles_price(S, K, T, r, v, call):
    one, two = black_scholes(S, K, T, r, v, call), black_scholes(2 * S, 2 * K, T, r, v, call)
    assert abs(two["price"] - 2 * one["price"]) <= rounding(2 * S, 2 * K, T, r)
    assert two["delta"] == pytest.approx(one["delta"], abs=1e-12)


markets = st.builds(
    Market, S0=st.floats(1, 1000), K=st.floats(1, 1000), T=st.floats(0.01, 3), r=st.floats(-0.05, 0.15),
    is_call=st.booleans(), position=st.sampled_from([-1.0, 1.0]), sigma_h=st.floats(0.02, 1.5),
    world=st.sampled_from(["gbm", "heston", "merton"]), mu=st.floats(-0.3, 0.3), sigma=st.floats(0.02, 1.5),
    jump_rate=st.floats(0, 1 / 3),  # with T <= 3, at most one expected jump per step
    jump_mean=st.floats(-0.2, 0.2), jump_std=st.floats(0, 0.2),
    cost=st.floats(0, 0.02), gamma=st.floats(0.01, 5),
    policy=st.sampled_from(["unhedged", "fixed", "leland", "band", "ww", "recentred", "corrected"]),
    every=st.integers(1, 10), width=st.floats(0, 1), steps=st.integers(1, 80), paths=st.just(300),
    seed=st.integers(0, 2**31))


@some
@given(markets)
def test_random_same_seed_gives_same_result(m):
    a, b = simulate(m), simulate(m.with_(threads=2))
    assert np.array_equal(a.pnl, b.pnl) and np.array_equal(a.costs, b.costs)


@some
@given(markets, st.integers(1, 1000))
def test_random_different_seed_gives_different_paths(m, shift):
    # Compare stock paths, not P&L: an unhedged option that always expires worthless earns the
    # same premium on every path, so its P&L is rightly identical for all seeds.
    assert not np.array_equal(replay(m, 0)["S"], replay(m.with_(seed=m.seed + shift), 0)["S"])


@some
@given(markets)
def test_random_simulation_is_sane(m):
    r = simulate(m)
    assert np.isfinite(r.pnl).all() and np.isfinite(r.costs).all()
    assert (r.costs >= 0).all() and (r.n_trades <= m.steps).all()


@some
@given(markets)
def test_random_doubling_spot_and_strike_doubles_pnl(m):
    # Risk aversion is per dollar, so it halves when every dollar amount doubles.
    assume(m.policy != "band" or m.width > 0)
    one, two = simulate(m), simulate(m.with_(S0=2 * m.S0, K=2 * m.K, gamma=m.gamma / 2))
    # Rounding in the log-price can flip nothing here, but it builds up over the steps.
    size = np.abs(one.pnl).max() + m.S0 + m.K
    assert np.max(np.abs(two.pnl - 2 * one.pnl)) < 1e-9 * size


# --- Added with the fixes --------------------------------------------------------------------

@pytest.mark.parametrize("policy", ["fixed", "leland", "band", "ww", "recentred", "corrected"])
@pytest.mark.parametrize("K,call", [(90.0, True), (110.0, True), (90.0, False), (110.0, False)])
def test_every_rule_hedges_correctly_at_zero_volatility(policy, K, call):
    # In the money at sale: hold one share (call) or minus one (put). Out of the money: none.
    m = BASE.with_(sigma=0.0, sigma_h=0.0, mu=0.02, K=K, is_call=call, policy=policy, cost=0.001, width=0.0, paths=300)
    shares = (1.0 if call else -1.0) if (K < 100) == call else 0.0
    assert np.allclose(replay(m, 0)["y"][:-1], shares, atol=1e-12)
    r = simulate(m)
    # Costs: one trade in and one out, both on a discounted price of 100.
    assert np.allclose(r.pnl, -0.001 * 100 * 2 * abs(shares), atol=1e3 * theory.EPS * 100)


def test_believing_in_zero_volatility_still_gives_a_real_hedge():
    m = BASE.with_(sigma_h=0.0, K=90.0)
    t = replay(m, 0)
    tau = m.T * (1 - np.arange(m.steps) / m.steps)
    in_the_money = t["S"][:-1] > m.K * np.exp(-m.r * tau)
    assert np.allclose(t["y"][:-1], in_the_money, atol=1e-12)


def test_fast_functions_do_not_hide_nan():
    from deltahedge.engine import fastmath
    assert np.isnan(fastmath("cdf", [np.nan, 0.0])).tolist() == [True, False]
    assert np.isnan(fastmath("exp", [np.nan, 0.0])).tolist() == [True, False]


@pytest.mark.parametrize("kw", [dict(seed=2**53 + 2), dict(seed=1.5), dict(threads=-1), dict(gamma=-1), dict(T=0),
                                dict(r=float("inf")), dict(S0="100x"), dict(is_call=2), dict(theta=-0.01), dict(steps=None),
                                dict(position=-2), dict(position=0), dict(jump_rate=253, world="merton", T=1, steps=252)],
                         ids=str)
def test_more_invalid_markets_are_rejected(kw):
    with pytest.raises(ValueError, match=next(iter(kw))):
        Market(**kw)


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, pickle.dumps])
def test_an_optimal_policy_cannot_be_duplicated(duplicate):
    with pytest.raises(TypeError, match="solve_optimal"):
        duplicate(solve_optimal(Market(steps=10)))


def test_solver_rejects_a_grid_too_coarse_for_the_drift():
    m = Market(sigma_h=0.001, r=0.05, mu=0.05, T=1.0, steps=12)
    with pytest.raises(ValueError, match="sigma_h=0.001.*refine"):
        solve_optimal(m)
    # A seller pays costs on top of the riskless price, at most one share in and one out.
    price, riskless = solve_optimal(m, refine=800, ny=50).price, 100 - 100 * np.exp(-0.05)
    assert riskless < price < riskless + 2 * m.cost * 100


def test_boundary_values_are_still_accepted():
    m = Market(sigma=0, sigma_h=0, cost=0, width=0, seed=0, rho=-1, r=-0.05, steps=1, paths=1, every=np.int64(1))
    assert np.isfinite(simulate(m).mean)
    assert np.isfinite(simulate(m.with_(world="heston", v0=0, xi=0)).mean)


def test_optimal_policy_can_face_a_different_real_world_but_not_a_different_contract():
    m = Market(steps=10, paths=512, policy="optimal")
    opt = solve_optimal(m)
    assert np.isfinite(simulate(m.with_(sigma=0.3, mu=0.1), opt).mean)
    for run in (simulate, lambda m, o: replay(m, 0, o), lambda m, o: hedge_paths(m, np.full((1, 11), 100.0), optimal=o)):
        with pytest.raises(ValueError, match="solved for cost"):
            run(m.with_(cost=0.01), opt)
