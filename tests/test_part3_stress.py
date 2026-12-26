"""Part 3: stress the strategy, one change at a time.

If simulated losses match the theory of a *correct* delta hedge in the same market, the loss is a
real risk of the strategy. If they did not match, it would be a bug. Tolerance: 4 standard errors.
"""
import numpy as np
import pytest

import scenarios as sc
import theory
from deltahedge import hedge_paths, simulate, replay


@pytest.fixture(scope="module")
def results():
    return {s.name: s for s in sc.run()}


NAMES = ["Baseline: everything as assumed", "Volatility is 40%, not 20%", "One-day 20% crash",
         "One-day 20% jump up", "Finishes pinned at the strike", "Heston volatility",
         "Misses 4 rebalances, normal market", "20% fall over 5 days, hedged daily",
         "Same fall, misses the 4 rebalances"]


@pytest.mark.parametrize("name", NAMES)
def test_average_loss_is_what_theory_predicts(results, name):
    s = results[name]
    assert abs(s.pnl.mean() - s.predicted) < 4 * s.pnl.std() / np.sqrt(s.pnl.size)


@pytest.mark.parametrize("name", [NAMES[0], NAMES[6]])
def test_spread_is_what_theory_predicts(results, name):
    s = results[name]
    assert abs(s.pnl.std() - s.predicted_sd) < 4 * theory.se_of_sd(s.pnl)


def test_every_scenario_was_covered(results):
    assert list(results) == NAMES and all(s.pnl.size >= 10_000 for s in results.values())


@pytest.mark.parametrize("bps", [5, 10, 50])
def test_best_rebalancing_frequency_matches_theory(bps):
    runs, best, _ = sc.cost_study(bps)
    near = min(runs, key=lambda n: abs(np.log(n / best)))
    low = min(runs, key=lambda n: runs[n].ce)

    def se(r):  # delta method for (1/g) log E[exp(-g pnl)] with g = 1 at expiry
        g = np.exp(sc.BASE.r * sc.BASE.T)
        w = np.exp(-g * (r.pnl - r.pnl.min()))
        return np.std(w / w.mean()) / g / np.sqrt(w.size)
    # The curve is flat near its minimum, so compare its height there, not the location.
    assert runs[near].ce - runs[low].ce < 4 * np.hypot(se(runs[near]), se(runs[low]))
    assert runs[near].ce < runs[min(runs)].ce and runs[near].ce < runs[max(runs)].ce


def test_with_no_costs_more_rebalancing_is_always_better():
    ce = [r.ce for r in sc.cost_study(0)[0].values()]
    assert ce == sorted(ce, reverse=True)


# --- The path input added for these scenarios --------------------------------------------------

@pytest.mark.parametrize("cost", [0.0, 0.003])
@pytest.mark.parametrize("missed", [(), sc.MISSED, (0, 1, 62)])
def test_supplied_paths_match_a_ledger_with_independent_deltas(cost, missed):
    S = sc.prices(sc.log_returns(50, sigma=0.35))
    mask = np.ones(63)
    mask[list(missed)] = 0
    out = hedge_paths(sc.BASE.with_(cost=cost), S, can_trade=mask)
    T, premium = sc.BASE.T, theory.bs(100, 100, .25, .02, .2)
    for path, pnl in zip(S, out["pnl"]):
        y = [theory.bs_delta(path[i], 100, T * (1 - i / 63), .02, .2) if mask[i] else np.nan for i in range(63)]
        held, shares = 0.0, []
        for v in y:
            held = held if np.isnan(v) else v
            shares.append(held)
        wealth = theory.cash_account(path, shares, 100, T, .02, premium, cost, True, -1)
        assert pnl * np.exp(.02 * T) == pytest.approx(wealth, abs=1e-10)


def test_supplied_paths_reproduce_the_engines_own_simulation():
    m = sc.BASE.with_(paths=300, policy="corrected", cost=0.002)
    S = np.array([replay(m, i)["S"] for i in range(300)])
    # exp(log(S)) may differ from S in the last digit, hence rounding rather than equality.
    assert np.max(np.abs(hedge_paths(m, S)["pnl"] - simulate(m).pnl)) < 1e-11


@pytest.mark.parametrize("S,kw,word", [
    ([[100.0]], {}, "shape"), ([[100.0, -1.0]], {}, "positive"), ([[100.0, np.nan]], {}, "finite"),
    ([[90.0, 100.0]], {}, "S0"), ([[100.0, 101.0]], dict(can_trade=[1, 1]), "can_trade")])
def test_path_input_rejects_bad_data(S, kw, word):
    with pytest.raises(ValueError, match=word):
        hedge_paths(sc.BASE, S, **kw)


@pytest.mark.parametrize("K", [85.0, 115.0])
def test_heston_skew_matches_the_fourier_price(K):
    # Added after Part 5: flipping the sign of rho passed every other test, because correlation
    # hardly moves at-the-money prices. It shows up away from the strike, as skew.
    h = sc.HESTON
    m = sc.BASE.with_(K=K, world="heston", steps=63 * sc.FINE, every=sc.FINE, paths=200_000, seed=2024, **h)
    r = simulate(m)
    bs, right = theory.bs(100., K, .25, .02, .2), theory.heston_call(100, K, .25, .02, **h)
    flipped = theory.heston_call(100, K, .25, .02, **{**h, "rho": -h["rho"]})
    assert abs(right - flipped) > 10 * r.se, "the test could not tell the two signs apart"
    assert abs(r.mean - (bs - right)) < 4 * r.se
