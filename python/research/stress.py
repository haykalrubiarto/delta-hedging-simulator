"""Stress results: scenario table, cost study, hedging-error chart and S&P 500 replay.

    make stress        # after `make data`; without the prices, the S&P part is skipped
"""
import json

import numpy as np

import realdata as rd
import scenarios as sc
import theory
from deltahedge import simulate
from run_all import BLUE, GREY, INK, MUTED, OUT, plt, save


def scenario_table():
    rows = []
    for s in sc.run():
        rows.append(dict(name=s.name, paths=int(s.pnl.size), mean=s.pnl.mean(), theory=float(s.predicted),
                         z=(s.pnl.mean() - s.predicted) / (s.pnl.std() / np.sqrt(s.pnl.size)), sd=s.pnl.std(),
                         worst=-s.pnl.min(), es95=sc.shortfall(s.pnl, .95), es99=sc.shortfall(s.pnl, .99)))
    print("| Scenario | Mean P&L | Theory | Std dev | Worst loss | 95% ES | 99% ES |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['mean']:.2f} | {r['theory']:.2f} | {r['sd']:.2f} | {r['worst']:.2f} "
              f"| {r['es95']:.2f} | {r['es99']:.2f} |")
    return rows


def cost_table():
    rows = []
    print("\n| Cost | Best rebalances (simulated) | Best (theory) | Trading cost | P&L std dev | Within 2% of best |")
    print("|---|---|---|---|---|---|")
    for bps in (0, 5, 10, 50):
        runs, best, _ = sc.cost_study(bps)
        n = min(runs, key=lambda k: runs[k].ce)
        near = [k for k in runs if runs[k].ce <= 1.02 * runs[n].ce]
        rows.append(dict(bps=bps, best=n, theory=best if np.isfinite(best) else None, cost=runs[n].cost,
                         sd=runs[n].std, ce={k: r.ce for k, r in runs.items()}, within_2pct=near))
        print(f"| {bps} bp | {n} | {best:.0f} | {runs[n].cost:.2f} | {runs[n].std:.2f} | {near[0]}-{near[-1]} |"
              if bps else f"| 0 bp | {n} (most tested) | no limit | 0 | {runs[n].std:.2f} | {near[0]} |")
    return rows


def slope_chart():
    ns = np.array([8, 16, 32, 64, 128, 256, 512])
    runs = [simulate(sc.BASE.with_(steps=int(n), paths=400_000, seed=11)).pnl for n in ns]
    sd, se = np.array([p.std() for p in runs]), np.array([theory.se_of_sd(p) for p in runs])
    exact = np.array([theory.sd_pnl_call(100, 100, .25, .02, .2, int(n)) for n in ns])
    slope = lambda y: float(np.polyfit(np.log(ns), np.log(y), 1)[0])
    x = np.log(ns) - np.log(ns).mean()
    slope_se = float(np.sqrt(np.sum((x * se / sd) ** 2)) / np.sum(x**2))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ns, exact, color=GREY, zorder=1, label=f"Exact theory (slope {slope(exact):.3f})")
    ax.scatter(ns, sd, s=52, color=BLUE, edgecolor="white", linewidth=1.5, zorder=2,
               label=f"Simulated, 400,000 paths each (slope {slope(sd):.3f})")
    ax.set_xscale("log", base=2), ax.set_yscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ticks = [0.15, 0.3, 0.6, 1.2]
    ax.set_yticks(ticks, [f"${t:.2f}" for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_xlabel("Rebalances over 3 months (log scale)")
    ax.set_ylabel("Std dev of hedging error (log scale)")
    ax.set_title("Hedging four times as often halves the error", color=INK)
    ax.legend(loc="upper right", labelcolor=MUTED)
    save(fig, "hedging_error.png")
    print(f"\nslope {slope(sd):.4f} +/- {slope_se:.4f}, exact theory over the same range {slope(exact):.4f}")
    return dict(n=ns.tolist(), sd=sd.tolist(), exact=exact.tolist(), slope=slope(sd), slope_se=slope_se,
                exact_slope=slope(exact))


def real_table():
    rows = []
    print("\n| Period | Sales | Volatility charged | Realised | Mean P&L | Std dev | Worst | Losers |\n|---|---|---|---|---|---|---|---|")
    for name, span in rd.periods().items():
        g = rd.study(*span)
        p = np.array([s.pnl for s in g])
        r = dict(name=name, sales=len(g), vol=np.mean([s.vol for s in g]), realised=np.mean([s.realised for s in g]),
                 mean=p.mean(), sd=p.std(ddof=1), worst=p.min(), worst_date=str(g[p.argmin()].date),
                 losers=int((p < 0).sum()), gamma_theory=np.mean([s.gamma_pnl() for s in g]),
                 mean_5bp=np.mean([s.pnl for s in rd.study(*span, cost=5e-4)]))
        rows.append(r)
        print(f"| {name} | {r['sales']} | {r['vol']:.0%} | {r['realised']:.0%} | {r['mean']:.2f} | {r['sd']:.2f} "
              f"| {r['worst']:.2f} ({r['worst_date']}) | {r['losers']} |")
    return rows


if __name__ == "__main__":
    out = dict(scenarios=scenario_table(), costs=cost_table(), slope=slope_chart())
    if (rd.DATA / "SP500.csv").exists():
        out["sp500"] = real_table()
    else:
        print("\nNo price data: run `make data` for the S&P 500 part.")
    (OUT / "stress.json").write_text(json.dumps(out, indent=1, default=float))
