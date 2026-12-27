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
from deltahedge import Market, black_scholes, mc_price, replay, simulate, solve_optimal  # noqa: E402
from reference import hedge_pnl  # noqa: E402

OUT = ROOT / "results"
# Same colors as web/index.html. Blue is the better hedge, red is hedging on a clock, yellow marks a result.
INK, MUTED, GRID, GREY = "#17171c", "#4a4a50", "#17171c24", "#9fa3a4"
BLUE, RED, YELLOW, SHADE = "#1846b8", "#b81f36", "#ffe04a", "#bccaf0"
STONE, PALE, COOL = "#dddcd7", "#ecebe7", "#d2d8da"
plt.rcParams.update({
    "figure.dpi": 170, "font.family": ["Avenir Next", "Helvetica Neue", "Arial", "sans-serif"], "font.size": 12,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": "none", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.9,
    **{f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")},
    **{f"{axis}tick.{kind}.size": 0 for axis in "xy" for kind in ("major", "minor")},
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False})

# Sell a 3-month at-the-money call; look once a trading day; pay 20bp per trade.
DAILY = Market(steps=63, paths=1_000_000)
TUNE, TEST = 1, 2  # parameters are tuned on one set of paths and scored on another


def bs_price(m):
    return black_scholes(m.S0, m.K, m.T, m.r, m.sigma_h, m.is_call)["price"]


def tuned(m, policy, field, grid):
    best = min(grid, key=lambda v: simulate(m.with_(policy=policy, seed=TUNE, **{field: v})).ce)
    return m.with_(policy=policy, seed=TEST, **{field: best}), best


def panel(width, height, color, title="", note=""):
    """A colored card with its heading. Sizes are in inches."""
    fig = plt.figure(figsize=(width, height), facecolor=color)
    write(fig, 0.4, 0.38, title, fontsize=18, weight=600)
    write(fig, 0.4, 0.82, note, color=MUTED)
    return fig


def write(fig, x, y, text, **style):
    """Text whose top left corner is x, y inches from the top left of the card."""
    w, h = fig.get_size_inches()
    return fig.text(x / w, 1 - y / h, text, va="top", **style)


def plot_area(fig, x, y, width, height):
    w, h = fig.get_size_inches()
    return fig.add_axes((x / w, 1 - (y + height) / h, width / w, height / h))


def percent_axis(axis, ticks):
    axis.set_ticks(ticks, [f"{t:g}%" for t in ticks])
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, name):
    fig.savefig(OUT / name)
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
    return {"premium": bs_price(m), "solver_value": opt.price - bs_price(m), "rows": out}, opt


def sentence_figure(opt, rows, path=157):
    """The headline as a sentence, above one simulated path hedged both ways."""
    m = DAILY.with_(seed=TEST, paths=path + 1)
    best, daily = m.with_(policy="optimal"), m.with_(policy="fixed")
    a, b = replay(best, path, opt), replay(daily, path)
    trades = [int(simulate(x, o).n_trades[path]) for x, o in ((daily, None), (best, opt))]
    extra = next(d["regret"] for d in rows if d["rule"] == "Black-Scholes every day")

    fig = panel(10, 5.7, STONE)
    lines = [[("Hedging to", INK, None), (" delta every day ", RED, "#f0ccd0"), ("costs", INK, None)],
             [(f" {extra:.1f}% more ", INK, YELLOW), ("than", INK, None),
              (" the best possible hedge ", BLUE, "#c9d4ee")]]
    for y, line in zip((0.45, 1.19), lines):
        t = None
        for text, color, fill in line:
            box = dict(fc=fill or "none", ec="none", boxstyle="round,pad=0.02,rounding_size=0.12")
            style = dict(fontsize=29, weight=500, color=color, bbox=box)
            t = write(fig, 0.4, y, text, **style) if t is None else fig.axes[0].annotate(
                text, (1, 0), (10, 0), xycoords=t, textcoords="offset points", va="bottom", **style)
            if not fig.axes:
                plot_area(fig, 0.8, 2.25, 6.9, 2.7)
    ax, day = fig.axes[0], np.arange(m.steps)
    ax.fill_between(day, a["lo"][:-1], a["hi"][:-1], color=SHADE, lw=0)
    ax.plot(day, b["delta"][:-1], color=RED, lw=1.5)
    ax.step(day, a["y"][:-1], where="post", color=BLUE, lw=2.2)
    ax.set(xlim=(0, day[-1]), ylim=(-0.03, 1.06))
    ax.set_xticks([0, 20, 40, 60], ["Day 0", "20", "40", "60"]), ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.grid(axis="y")
    for y, name, color, note in ((2.35, "Delta every day", RED, f"{trades[0]} trades"),
                                 (3.15, "Optimal", BLUE, f"{trades[1]} trades"),
                                 (3.95, "Shaded: do nothing", INK, "Trading here costs\nmore than it saves")):
        write(fig, 7.95, y, name, color=color, fontsize=13, weight="bold")
        write(fig, 7.95, y + 0.27, note, color=MUTED, linespacing=1)
    write(fig, 0.8, 5.28, "Shares held against one sold call, on one simulated path", color=MUTED, fontsize=11)
    save(fig, "hedge_path.png")


def regret_figure(rows):
    show = sorted((d for d in rows if d["regret"] > 0), key=lambda d: -d["regret"])
    ours = next(d["regret"] for d in show if "this project" in d["rule"])
    fig = panel(10, 4.7, PALE, f"The corrected band gets within {ours:.1f}%, with nothing tuned",
                "Extra cost of each rule over the best possible hedge")
    ax = plot_area(fig, 3.95, 1.35, 5.7, 3)
    colors = {"Corrected band (this project), untuned": BLUE, "Black-Scholes every day": RED}
    bars = ax.barh([d["rule"].replace("Whalley-", "Whalley–").replace("Black-", "Black–") for d in show],
                   [d["regret"] for d in show], height=0.5, color=[colors.get(d["rule"], GREY) for d in show])
    ax.bar_label(bars, fmt="%.1f%%", padding=6, fontsize=13, weight="bold", color=INK)
    ax.tick_params(axis="y", labelsize=13, labelcolor=INK, pad=8)
    ax.set_xticks([]), ax.margins(x=0.12, y=0.02)
    save(fig, "regret.png")


def region_figure():
    m = Market(steps=1000)
    opt = solve_optimal(m)
    i, tau = 500, m.T / 2
    keep = (opt.S > 82) & (opt.S < 118)
    S = opt.S[keep]
    g = [black_scholes(s, m.K, tau, m.r, m.sigma_h) for s in S]
    d, gam = np.array([x["delta"] for x in g]), np.array([x["gamma"] for x in g])
    H = (1.5 * np.exp(-m.r * tau) * m.cost * S * gam**2 / m.gamma) ** (1 / 3)
    fig = panel(5, 5.3, COOL, "Where the best hedge does nothing")
    ax = plot_area(fig, 0.95, 1.55, 3.65, 3)
    ax.fill_between(S, opt.lo[i][keep], opt.hi[i][keep], color="#8fa9e6", lw=0, label="Optimal region")
    ax.plot(S, d - H, color=INK, lw=1.6, label="Whalley–Wilmott"), ax.plot(S, d + H, color=INK, lw=1.6)
    ax.plot(S, opt.lo[i][keep], color=BLUE), ax.plot(S, opt.hi[i][keep], color=BLUE)
    ax.plot(S, d, color="white", lw=1.6, label="Delta")
    ax.set_xticks([85, 95, 105, 115], ["$85", "$95", "$105", "$115"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1 share"]), ax.grid(axis="y")
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.835), ncols=3, fontsize=11, borderpad=0, borderaxespad=0,
               handlelength=1.1, handletextpad=0.5, columnspacing=1.1)
    ax.set_xlabel("Stock price, strike $100, six weeks to expiry", fontsize=11, loc="left")
    save(fig, "no_trade_region.png")


def frontier(opt):
    m = DAILY.with_(seed=TEST, paths=400_000)
    curves = {
        "Black-Scholes clock": [m.with_(policy="fixed", every=k) for k in (1, 2, 3, 5, 7, 9, 21)],
        "Whalley-Wilmott band": [m.with_(policy="ww", width=w) for w in np.arange(0.2, 2.01, 0.2)],
        "Corrected band": [m.with_(policy="corrected", gamma=g) for g in np.geomspace(0.12, 60, 10)]}
    pts = {k: [(r.cost, r.std) for r in map(simulate, v)] for k, v in curves.items()}
    o = simulate(m.with_(policy="optimal"), opt)
    return {k: [list(q) for q in v] for k, v in pts.items()} | {"optimal": [o.cost, o.std]}


def frontier_figure(pts):
    fig = panel(10, 5.4, COOL, "Bands buy the same risk reduction for less",
                "Each dot is one setting of a rule. Down and to the left is better.")
    ax = plot_area(fig, 1, 1.4, 8.6, 3.2)
    for name, label, color in (("Black-Scholes clock", "Delta on a clock", RED),
                               ("Whalley-Wilmott band", "Whalley–Wilmott band", INK),
                               ("Corrected band", "Corrected band", BLUE)):
        ax.plot(*zip(*pts[name]), "o-", color=color, ms=7, mec=COOL, mew=1.2, label=label)
    ax.plot(*pts["optimal"], "D", color=YELLOW, ms=10, mec=INK, mew=1.4, label="Optimal at risk aversion 1")
    ax.xaxis.set_major_formatter("${x:.2f}"), ax.yaxis.set_major_formatter("${x:.2f}")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.grid(axis="y"), ax.legend(fontsize=13, frameon=True, facecolor=COOL, edgecolor="none", framealpha=1)
    ax.set_xlabel("Average transaction cost per option", loc="left")
    ax.set_ylabel("Standard deviation of P&L", loc="bottom")
    save(fig, "frontier.png")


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
    a = np.array(rc["scatter"])
    fig = panel(5, 5.3, STONE, f"Better on {rc['corrected_beats_ww']} of {rc['n']} contracts",
                "Below the line, the corrected band wins")
    ax = plot_area(fig, 0.95, 1.55, 3.65, 3)
    ax.set(xscale="log", yscale="log", xlim=(2, 400), ylim=(0.18, 400))
    ax.plot((2, 400), (2, 400), color=INK, lw=1.4)
    ax.scatter(*a.T, s=44, color=BLUE, edgecolor=STONE, lw=0.8, zorder=3)
    percent_axis(ax.xaxis, [3, 10, 30, 100, 300]), percent_axis(ax.yaxis, [0.3, 1, 3, 10, 30, 100, 300])
    ax.grid()
    ax.set_xlabel("Whalley–Wilmott, cost over optimum", fontsize=11, loc="left")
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
    sentence_figure(opt, res["league_table"]["rows"])
    regret_figure(res["league_table"]["rows"])
    region_figure()
    res["frontier"] = frontier(opt)
    frontier_figure(res["frontier"])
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
