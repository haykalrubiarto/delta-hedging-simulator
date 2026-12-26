"""Part 3 scenarios: a sold 3-month at-the-money call, delta hedged daily, one change at a time.

Paths come from NumPy, not from the engine's own generator. Each scenario pairs simulated P&L
with a prediction from tests/theory.py, which never calls the engine.
"""
from dataclasses import dataclass

import numpy as np

import theory
from deltahedge import Market, hedge_paths, simulate

BASE = Market(S0=100, K=100, T=0.25, r=0.02, mu=0.02, sigma=0.2, sigma_h=0.2, cost=0.0,
              policy="fixed", steps=63)
ARGS = (BASE.S0, BASE.K, BASE.T, BASE.r, BASE.sigma_h, BASE.steps)
START, DAYS = 30, 5                      # the crash and the missed days begin on day 30
MISSED = tuple(range(START + 1, START + DAYS))
HESTON = dict(v0=0.04, kappa=3.0, theta=0.04, xi=0.5, rho=-0.7)
FINE = 16                                # Heston price steps per hedging day


@dataclass
class Scenario:
    name: str
    pnl: np.ndarray
    predicted: float          # expected P&L from theory
    predicted_sd: float | None = None


def log_returns(n, sigma=0.2, seed=2024):
    dt = BASE.T / BASE.steps
    z = np.random.default_rng(seed).standard_normal((n, BASE.steps))
    return (BASE.r - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * z


def prices(returns):
    x = np.cumsum(returns, axis=1)
    return BASE.S0 * np.exp(np.hstack([np.zeros((len(x), 1)), x]))


def forced(returns, factors):
    r = returns.copy()
    r[:, START:START + len(factors)] = np.log(factors)
    return prices(r)


def pinned(n, seed=2024):
    """Brownian bridge: paths that finish exactly at the strike."""
    S = prices(log_returns(n, seed=seed))
    x, t = np.log(S), np.arange(BASE.steps + 1) / BASE.steps
    S = np.exp(x - t * (x[:, -1:] - np.log(BASE.K)))
    S[:, 0] = BASE.S0
    return S


def run(n=200_000):
    r = log_returns(n)
    hedge = lambda S, **kw: hedge_paths(BASE, S, **kw)["pnl"]
    mask = np.ones(BASE.steps)
    mask[list(MISSED)] = 0
    slide = [0.8 ** (1 / DAYS)] * DAYS
    fair = theory.bs(100, 100, .25, .02, .2)
    heston = simulate(BASE.with_(world="heston", steps=63 * FINE, every=FINE, paths=n, seed=2024, **HESTON))
    return [
        Scenario("Baseline: everything as assumed", hedge(prices(r)), 0.0, theory.sd_pnl_call(*ARGS)),
        Scenario("Volatility is 40%, not 20%", hedge(prices(log_returns(n, 0.4))), fair - theory.bs(100, 100, .25, .02, .4)),
        Scenario("One-day 20% crash", hedge(forced(r, [0.8])), theory.mean_forced_moves(*ARGS, START, [0.8])),
        Scenario("One-day 20% jump up", hedge(forced(r, [1.2])), theory.mean_forced_moves(*ARGS, START, [1.2])),
        Scenario("Finishes pinned at the strike", hedge(pinned(n)), theory.mean_pinned(*ARGS)),
        Scenario("Heston volatility", heston.pnl, fair - theory.heston_call(100, 100, .25, .02, **HESTON)),
        Scenario("Misses 4 rebalances, normal market", hedge(prices(r), can_trade=mask), 0.0,
                 theory.sd_pnl_call(*ARGS, missed=MISSED)),
        Scenario("20% fall over 5 days, hedged daily", hedge(forced(r, slide)), theory.mean_forced_moves(*ARGS, START, slide)),
        Scenario("Same fall, misses the 4 rebalances", hedge(forced(r, slide), can_trade=mask),
                 theory.mean_forced_moves(*ARGS, START, slide, rebalance=False)),
    ]


def shortfall(pnl, level):
    """Average loss in the worst (1 - level) of outcomes, as a positive number."""
    k = max(1, int(round(len(pnl) * (1 - level))))
    return -np.partition(pnl, k - 1)[:k].mean()


# --- Costs against rebalancing frequency ------------------------------------------------------

FREQUENCIES = (4, 6, 9, 13, 18, 26, 37, 53, 63, 85, 120, 170, 252, 504)  # rebalances in 3 months


def cost_study(bps, n=400_000, risk_aversion=1.0):
    """Risk-adjusted cost for each number of rebalances, and the best number according to theory."""
    m = BASE.with_(cost=bps / 1e4, gamma=risk_aversion, paths=n, seed=7)
    runs = {N: simulate(m.with_(steps=N)) for N in FREQUENCIES}
    fixed, a, b = theory.cost_and_variance(100, 100, .25, .02, .2, bps / 1e4)
    # Minimise a sqrt(N) + (g/2) b / N.
    best = (risk_aversion * b / a) ** (2 / 3) if a else np.inf
    return runs, best, (fixed, a, b)
