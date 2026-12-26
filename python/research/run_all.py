"""Runs every experiment behind the README. Writes results/results.json and results/*.png.

    make research
"""
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from deltahedge import Market, black_scholes, mc_price, simulate, solve_optimal  # noqa: E402
from reference import hedge_pnl  # noqa: E402

OUT = ROOT / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b5b5b5"
plt.rcParams.update({
    "figure.dpi": 160, "font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 10,
    "axes.edgecolor": GREY, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "text.color": INK, "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True})

# Sell a 3-month at-the-money call; look once a trading day; pay 20bp per trade.
DAILY = Market(steps=63, paths=1_000_000)
TUNE, TEST = 1, 2  # parameters are tuned on one set of paths and scored on another


def bs_price(m):
    return black_scholes(m.S0, m.K, m.T, m.r, m.sigma_h, m.is_call)["price"]


def tuned(m, policy, field, grid):
    best = min(grid, key=lambda v: simulate(m.with_(policy=policy, seed=TUNE, **{field: v})).ce)
    return m.with_(policy=policy, seed=TEST, **{field: best}), best


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def validation():
    m = Market(paths=2**21)
    mc = mc_price(m)
    truth = bs_price(m)
    out = {"bs": truth, "mc": {k: {"price": p, "se": s} for k, (p, s) in mc.items()}}
    plain = mc["plain"][1]
    out["variance_reduction"] = {k: (plain / s) ** 2 for k, (_, s) in mc.items()}
    # A delta hedge is itself a control variate: it removes payoff variance at zero expected cost.
    r = simulate(m.with_(cost=0.0, steps=63))
    out["variance_reduction"]["delta-hedge control variate (63 rebalances)"] = (plain / r.se) ** 2
    ns = [8, 16, 32, 63, 126, 252, 504, 1008]
    vega = black_scholes(m.S0, m.K, m.T, m.r, m.sigma)["vega"]
    sd = [simulate(m.with_(cost=0.0, steps=n, paths=400_000)).std for n in ns]
    theory = [np.sqrt(np.pi / 4) * vega * m.sigma / np.sqrt(n) for n in ns]
    out["derman_kamal"] = {"n": ns, "simulated": sd, "theory": theory}
    return out


def league_table():
    m = DAILY
    opt = solve_optimal(m)
    best = simulate(m.with_(policy="optimal", seed=TEST), opt)
    clocks = [1, 2, 3, 5, 7, 9, 21]
    rows = [("Optimal (numerical control)", m.with_(policy="optimal", seed=TEST), None)]
    rows.append(("Corrected band (this project), untuned", m.with_(policy="corrected", seed=TEST), None))
    rows.append(("Whalley-Wilmott band, untuned", m.with_(policy="ww", seed=TEST), None))
    for label, pol, field, grid in [
        ("Whalley-Wilmott band, width tuned", "ww", "width", np.arange(0.3, 1.31, 0.1)),
        ("Fixed delta band, width tuned", "band", "width", np.arange(0.01, 0.16, 0.01)),
        ("Leland on a clock, interval tuned", "leland", "every", clocks),
        ("Black-Scholes on a clock, interval tuned", "fixed", "every", clocks)]:
        mm, v = tuned(m, pol, field, grid)
        rows.append((label, mm, float(v)))
    rows.append(("Black-Scholes every day", m.with_(policy="fixed", seed=TEST), None))
    out = []
    for label, mm, v in rows:
        r = best if mm.policy == "optimal" else simulate(mm)
        out.append(dict(rule=label, tuned=v, ce=r.ce, regret=100 * (r.ce / best.ce - 1), std=r.std,
                        cvar95=r.cvar95, cost=r.cost, trades=r.trades))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    show = out[1:]
    y = np.arange(len(show))[::-1]
    ax.barh(y, [d["regret"] for d in show], height=0.62,
            color=[BLUE if "this project" in d["rule"] else GREY for d in show])
    for yy, d in zip(y, show):
        ax.text(d["regret"] + 1.2, yy, f"{d['regret']:.1f}%", va="center")
    ax.set_yticks(y, [d["rule"] for d in show], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Extra hedging cost over the mathematical optimum (%)")
    ax.set_title("How much each hedging rule leaves on the table")
    save(fig, "regret.png")
    return {"premium": bs_price(m), "solver_value": opt.price - bs_price(m), "rows": out}, opt


def region_figure():
    m = Market(steps=1000)
    opt = solve_optimal(m)
    i, tau = 500, m.T / 2
    keep = (opt.S > 82) & (opt.S < 118)
    S = opt.S[keep]
    g = [black_scholes(s, m.K, tau, m.r, m.sigma_h) for s in S]
    d, gam = np.array([x["delta"] for x in g]), np.array([x["gamma"] for x in g])
    H = (1.5 * np.exp(-m.r * tau) * m.cost * S * gam**2 / m.gamma) ** (1 / 3)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(S, opt.lo[i][keep], opt.hi[i][keep], color=BLUE, alpha=0.22, lw=0,
                    label="Optimal no-trade region")
    ax.plot(S, opt.lo[i][keep], color=BLUE), ax.plot(S, opt.hi[i][keep], color=BLUE)
    ax.plot(S, d - H, color=ORANGE, ls=(0, (4, 2)), lw=1.6, label="Whalley-Wilmott band")
    ax.plot(S, d + H, color=ORANGE, ls=(0, (4, 2)), lw=1.6)
    ax.plot(S, d, color=INK, lw=1.2, label="Black-Scholes delta")
    ax.grid(color=GRID, lw=0.8), ax.legend(loc="upper left")
    ax.set_xlabel("Stock price ($), strike 100, six weeks to expiry"), ax.set_ylabel("Shares held")
    ax.set_title("The optimal hedge is a region, and it is not centred on delta")
    save(fig, "no_trade_region.png")


def frontier(opt):
    m = DAILY.with_(seed=TEST, paths=400_000)
    curves = {
        "Black-Scholes clock": [m.with_(policy="fixed", every=k) for k in (1, 2, 3, 5, 7, 9, 21)],
        "Whalley-Wilmott band": [m.with_(policy="ww", width=w) for w in np.arange(0.2, 2.01, 0.2)],
        "Corrected band": [m.with_(policy="corrected", gamma=g) for g in np.geomspace(0.12, 60, 10)]}
    pts = {k: [(r.cost, r.std) for r in map(simulate, v)] for k, v in curves.items()}
    o = simulate(m.with_(policy="optimal"), opt)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, p), c in zip(pts.items(), (GREY, ORANGE, BLUE)):
        x, y = zip(*p)
        ax.plot(x, y, "o-", color=c, ms=5, mec="white", mew=0.8, label=name)
    ax.plot(o.cost, o.std, "D", color=INK, ms=8, mec="white", label="Optimal at risk aversion 1")
    ax.grid(color=GRID, lw=0.8), ax.legend()
    ax.set_xlabel("Average transaction cost ($ per option)"), ax.set_ylabel("Standard deviation of P&L ($)")
    ax.set_title("Bands buy the same risk reduction for less")
    save(fig, "frontier.png")
    return {k: [list(q) for q in v] for k, v in pts.items()} | {"optimal": [o.cost, o.std]}


def random_contracts(n=200):
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(n):
        T = rng.uniform(1 / 12, 1.0)
        vol = rng.uniform(0.10, 0.50)
        m = Market(
            T=T, sigma=vol, sigma_h=vol, K=100 * np.exp(rng.uniform(-1, 1) * vol * np.sqrt(T)),
            r=0.02, mu=0.02, cost=10 ** rng.uniform(np.log10(2e-4), np.log10(5e-3)),
            gamma=10 ** rng.uniform(-1, np.log10(3)), is_call=bool(rng.integers(2)),
            position=float(rng.choice([-1, 1])), steps=int(round(252 * T)), paths=200_000, seed=TEST)
        o = solve_optimal(m)
        best = simulate(m.with_(policy="optimal"), o).ce
        rows.append([100 * (simulate(m.with_(policy=p)).ce / best - 1) for p in ("ww", "recentred", "corrected", "fixed")])
    a = np.array(rows)
    names = ("whalley_wilmott", "recentred_only", "corrected", "daily_delta")
    return {"n": n, "corrected_beats_ww": int((a[:, 2] < a[:, 0]).sum()),
            "median_regret": dict(zip(names, np.median(a, 0))),
            "p90_regret": dict(zip(names, np.percentile(a, 90, axis=0))),
            "min_regret": dict(zip(names, a.min(0))),
            "scatter": a[:, [0, 2]].round(3).tolist()}


def scatter_figure(rc):
    a = np.array(rc["scatter"]).clip(0.02)
    fig, ax = plt.subplots(figsize=(5.4, 5))
    lim = (0.1, 1.3 * a.max())
    ax.plot(lim, lim, color=GREY, lw=1.2)
    ax.plot(a[:, 0], a[:, 1], "o", color=BLUE, ms=6, mec="white", mew=0.7, alpha=0.9)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    for ax_ in (ax.xaxis, ax.yaxis):
        ax_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.text(0.97, 0.05, "below the line:\ncorrected rule is better", transform=ax.transAxes, ha="right", color=MUTED)
    ax.set_xlabel("Whalley-Wilmott: cost over optimum"), ax.set_ylabel("Corrected band: cost over optimum")
    ax.set_title(f"{rc['n']} random contracts")
    ax.grid(color=GRID, lw=0.8)
    save(fig, "random_contracts.png")


def wrong_model(opt):
    """The hedger believes 20% vol and GBM. What if the market disagrees?"""
    worlds = {
        "As assumed (20% vol)": {},
        "Vol is really 25%": dict(sigma=0.25),
        "Vol is really 15%": dict(sigma=0.15),
        "Heston stochastic vol": dict(world="heston"),
        "Merton jumps": dict(world="merton", sigma=0.17, jump_rate=2.0, jump_mean=-0.03, jump_std=0.07)}
    rules = {"Daily delta": dict(policy="fixed"), "Weekly delta": dict(policy="fixed", every=5),
             "Whalley-Wilmott": dict(policy="ww"), "Corrected band": dict(policy="corrected"),
             "Optimal for assumed model": dict(policy="optimal")}
    out = {}
    for w, kw in worlds.items():
        out[w] = {}
        for name, rk in rules.items():
            r = simulate(DAILY.with_(seed=TEST, **kw, **rk), opt if rk["policy"] == "optimal" else None)
            out[w][name] = dict(mean=r.mean, std=r.std, cvar95=r.cvar95, ce=r.ce)
    return out


def pnl_explain():
    m = DAILY.with_(policy="corrected", sigma=0.25, seed=TEST)
    r = simulate(m, explain=True)
    parts = {"Gamma: realised minus implied variance": r.gamma_pnl, "Slippage: being off delta": r.slippage,
             "Transaction costs": -r.costs}
    resid = r.pnl - sum(parts.values())
    return {"mean_pnl": r.mean, "parts": {k: float(v.mean()) for k, v in parts.items()},
            "residual_mean": float(resid.mean()), "r_squared": float(1 - resid.var() / r.pnl.var())}


def speed():
    m = Market(steps=252, paths=1_000_000)
    def best(f, k=5):
        ts = []
        for _ in range(k):
            t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
        return min(ts)
    n_ref = 100_000
    cpp, one = best(lambda: simulate(m)), best(lambda: simulate(m.with_(threads=1, paths=n_ref))) * 1e6 / n_ref
    ref = best(lambda: hedge_pnl(m, n_ref), 2) * 1e6 / n_ref
    solve = best(lambda: solve_optimal(DAILY))
    return {"paths": 1_000_000, "steps": 252, "cpp_seconds": cpp, "cpp_1_thread_seconds": one,
            "numpy_seconds": ref, "speedup_vs_numpy": ref / cpp, "speedup_1_thread": ref / one,
            "million_path_steps_per_second": 252 / cpp, "optimal_solver_seconds": solve}


def main():
    OUT.mkdir(exist_ok=True)
    res = {"validation": validation()}
    res["league_table"], opt = league_table()
    region_figure()
    res["frontier"] = frontier(opt)
    res["wrong_model"] = wrong_model(opt)
    res["pnl_explain"] = pnl_explain()
    res["random_contracts"] = random_contracts()
    scatter_figure(res["random_contracts"])
    res["speed"] = speed()
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    show = {k: v for k, v in res.items() if k != "frontier"}
    show["random_contracts"] = {k: v for k, v in res["random_contracts"].items() if k != "scatter"}
    print(json.dumps(show, indent=1, default=lambda v: round(float(v), 5)))


if __name__ == "__main__":
    main()
