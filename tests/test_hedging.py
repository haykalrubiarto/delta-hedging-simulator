import numpy as np
import pytest

from deltahedge import Market, black_scholes, replay, simulate, solve_optimal
from reference import hedge_pnl

BASE = Market(steps=100, paths=200_000)


@pytest.mark.parametrize("kw", [
    dict(), dict(policy="ww"), dict(every=10), dict(is_call=False, policy="ww"),
    dict(position=1.0, sigma=0.3, mu=0.1), dict(K=110.0, cost=0.01),
])
def test_engine_agrees_with_independent_numpy_version(kw):
    m = BASE.with_(**kw)
    ours, ref = simulate(m), hedge_pnl(m, 100_000)
    se = np.hypot(ours.se, ref.std() / np.sqrt(ref.size))
    assert abs(ours.mean - ref.mean()) < 4 * se
    assert ours.std == pytest.approx(ref.std(), rel=0.02)
    assert ours.cvar95 == pytest.approx(-np.sort(ref)[: ref.size // 20].mean(), rel=0.03)


def test_results_do_not_depend_on_thread_count_or_batch():
    m = BASE.with_(paths=10_000, policy="ww")
    one, many = simulate(m.with_(threads=1)), simulate(m.with_(threads=7))
    assert np.array_equal(one.pnl, many.pnl)
    assert np.array_equal(simulate(m.with_(paths=777)).pnl, one.pnl[:777])


@pytest.mark.parametrize("world", ["gbm", "heston", "merton"])
def test_replay_reproduces_the_simulated_path(world):
    m = BASE.with_(paths=1000, policy="corrected", world=world, jump_rate=2.0, jump_std=0.05)
    r = simulate(m)
    for i in (0, 300, 999):
        assert replay(m, i)["pnl"][-1] == r.pnl[i]


@pytest.mark.parametrize("n", [50, 200, 800])
def test_discrete_hedging_error_follows_derman_kamal(n):
    # Without costs, sd(P&L) ~ sqrt(pi/4) * vega * sigma / sqrt(n).
    r = simulate(BASE.with_(cost=0.0, steps=n))
    vega = black_scholes(100, 100, 0.25, 0.02, 0.2)["vega"]
    assert abs(r.mean) < 4 * r.se
    assert r.std == pytest.approx(np.sqrt(np.pi / 4) * vega * 0.2 / np.sqrt(n), rel=0.06)


@pytest.mark.parametrize("world", [
    dict(world="heston"), dict(world="merton", jump_rate=2.0, jump_mean=-0.05, jump_std=0.05),
    dict(world="merton", jump_rate=20.0, jump_mean=-0.1, jump_std=0.1, T=1.0, steps=63)])
def test_other_worlds_are_martingales_under_risk_neutral_drift(world):
    # A sold call that always pays is a short share, which earns nothing on average if the drift is
    # right. It must stay unhedged: a hedge would cancel any drift error too.
    m = BASE.with_(**{"cost": 0.0, "policy": "unhedged", "K": 1.0, "steps": 250, **world})
    r = simulate(m)
    assert abs(r.mean) < 4 * r.se + 1e-9


def test_pnl_explain_adds_up():
    r = simulate(BASE.with_(steps=1000, policy="ww", sigma=0.25, sigma_h=0.2, paths=50_000), explain=True)
    explained = r.gamma_pnl + r.slippage - r.costs
    assert np.corrcoef(explained, r.pnl)[0, 1] > 0.995
    assert explained.mean() == pytest.approx(r.mean, abs=0.02)


# --- the optimal hedge ---------------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(), dict(is_call=False), dict(position=1.0), dict(steps=63), dict(steps=13)])
def test_solver_value_is_achieved_by_simulating_its_policy(kw):
    # The dynamic programme predicts the certainty equivalent; the simulator, which
    # knows nothing about it, must reproduce that number by following the policy.
    m = Market(paths=400_000).with_(**kw)
    opt = solve_optimal(m)
    predicted = opt.price + m.position * black_scholes(100, 100, 0.25, 0.02, 0.2, m.is_call)["price"]
    assert simulate(m.with_(policy="optimal"), opt).ce == pytest.approx(predicted, rel=0.012)


def test_reservation_price_tends_to_black_scholes_as_costs_vanish():
    bs = black_scholes(100, 100, 0.25, 0.02, 0.2)["price"]
    gaps = [solve_optimal(Market(cost=c), ny=800).price - bs for c in (1e-2, 1e-3, 1e-4, 1e-6)]
    assert gaps == sorted(gaps, reverse=True)
    assert 0 < gaps[-1] < 0.01


def test_solver_converges_in_price_and_inventory_grids():
    p = [solve_optimal(Market(steps=63), refine, ny).price
         for refine, ny in ((8, 200), (16, 400), (32, 800))]
    assert abs(p[2] - p[1]) < abs(p[1] - p[0]) < 0.005


@pytest.mark.parametrize("kw", [dict(), dict(steps=63), dict(cost=0.005), dict(gamma=4.0), dict(K=110.0)])
def test_no_rule_beats_the_optimum_and_the_correction_helps(kw):
    m = Market(paths=200_000).with_(**kw)
    opt = simulate(m.with_(policy="optimal"), solve_optimal(m)).ce
    ww, ours = (simulate(m.with_(policy=p)).ce for p in ("ww", "corrected"))
    assert opt < ours < ww
    for every in (1, 5, 20):
        assert opt < simulate(m.with_(policy="fixed", every=every)).ce
