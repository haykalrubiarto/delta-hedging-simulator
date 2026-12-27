# How close to optimal is your delta hedge?

[![Hedging to delta every day costs 40.5% more than the best possible hedge. On one simulated path, daily delta trades 63 times and the optimal hedge 40.](results/hedge_path.png)](https://haykalrubiarto.github.io/delta-hedging-simulator/)

Most delta-hedging simulators compare rebalancing rules with each other. This one also solves for the
**best possible hedge under transaction costs** and measures how much each rule loses against it.

**[Try the live demo](https://haykalrubiarto.github.io/delta-hedging-simulator/)**: the C++ engine running in your browser.

## Results

![Extra cost of each rule over the best possible hedge: corrected band 2.4%, Whalley–Wilmott 11.9%, daily Black–Scholes 40.5%](results/regret.png)

*Selling a 3-month at-the-money call on a $100 stock at 20% volatility, checking once a day, paying
0.20% per trade, risk aversion 1. One million paths. "Tuned" rules had their parameter chosen on a
separate set of paths.*

- **Hedging to the Black–Scholes delta every day costs 40.5% more than the optimum.**
- **The standard closed-form fix (Whalley–Wilmott, 1997) costs 11.9% more.** It is centred in the wrong
  place and too wide.
- **Two corrections with no fitted constants bring that to 2.4%.** On 200 random contracts, the
  corrected rule beat Whalley–Wilmott in 199, and the median gap to the optimum fell from 15.7% to 3.5%.

<img src="results/no_trade_region.png" width="49%" alt="The optimal no-trade region is narrower than the Whalley–Wilmott band and not centred on delta"> <img src="results/random_contracts.png" width="49%" alt="Cost over the optimum on 200 random contracts: the corrected band beats Whalley–Wilmott on 199">

## The idea

Trade too often and costs eat you; trade too rarely and you carry risk. With proportional costs the best
policy is a **no-trade region**: do nothing while your holding is inside it, and when it drifts out,
trade only back to the edge.

**The benchmark.** Following Hodges & Neuberger (1989) and Davis, Panas & Zariphopoulou (1993), a hedger
with exponential utility minimises the certainty-equivalent cost of the position.
[`cpp/optimal.hpp`](cpp/optimal.hpp) solves this by dynamic programming over time, stock price and shares
held. Edges are located between grid points by interpolating slopes. A daily problem takes about a
quarter of a second.

**The corrected rule.** Whalley and Wilmott's band is Δ ± H, with
H = (3/2 · e^(−rτ) · λSΓ²/γ)^(1/3). The no-trade chart above shows two problems with it, and each has a cause:

1. *Centre.* Inside the band, risk and trading together cost ½γσ²S²H² per unit time. That is the same as
   extra variance, so a seller should use the delta at volatility **σ√(1 + γH²/Γ)**.
2. *Width.* Markets are checked at discrete times, so the hedge overshoots the edge before anyone acts. The
   average overshoot is **0.5826 · ΓSσ√Δt**, the constant Broadie, Glasserman & Kou (1997) use for barrier
   options. The band is narrowed by that much, but never by more than half.

This is in the spirit of Leland's (1985) adjusted volatility and Zakamouline's (2006) fitted band. I'm not
claiming a new theorem; the contribution is a simple version, tested against the exact solution.

## Try it

```bash
make setup    # virtual environment and packages (needs uv)
make          # C++ engine
make test
make lab      # interactive lab at http://localhost:8765
make research # the optimal-hedging results, about 4 minutes
make data     # S&P 500 and Treasury data from FRED (keeps files already there)
make stress   # the stress tests
```

The lab is the same C++ engine compiled to WebAssembly. It solves for the optimal hedge and simulates
160,000 hedged options in about half a second. After `make wasm`, `web/index.html` also opens
straight from disk.

```python
from deltahedge import Market, simulate, solve_optimal

m = Market(K=105, T=0.5, sigma=0.25, sigma_h=0.25, cost=0.001, steps=126)
best = simulate(m.with_(policy="optimal"), solve_optimal(m))
daily = simulate(m.with_(policy="fixed"))
print(best.ce, daily.ce)   # risk-adjusted cost of hedging, in dollars
```

## Is it right?

| Check | Result |
|---|---|
| Solver against simulator | The solver predicts a hedging cost of $0.612; simulating its policy gives $0.612 |
| Costs → 0 | The optimal price converges to Black–Scholes |
| Discrete hedging error, no costs | Within 1.2% of √(π/4)·vega·σ/√N at 252 or more rebalances |
| Independent implementation | Matches a separate NumPy simulator within sampling error |
| Monte Carlo pricing | Agrees with Black–Scholes; a control variate cuts variance 18×, and using the delta hedge as the control cuts it 217× |
| P&L explain | Gamma, slippage and costs account for 97% of P&L variance when volatility is misjudged |
| Reproducibility | Bit-identical results for any number of threads |

One of these tests caught a real mistake: the solver first used one price step per monitoring date, which was
too coarse for daily hedging and put the benchmark off by 3%.

## Stress tests

A sold 3-month at-the-money call ($4.23 premium on a $100 stock), hedged daily at 20% volatility with no
trading costs. One thing changes at a time; 200,000 paths each. "Theory" is computed without the engine.

| Scenario | Mean P&L | Theory | Std dev | Worst loss | 95% ES | 99% ES |
|---|---|---|---|---|---|---|
| Baseline | 0.00 | 0.00 | 0.43 | 3.32 | 1.00 | 1.47 |
| Volatility is 40%, not 20% | −3.97 | −3.97 | 2.19 | 16.76 | 9.25 | 11.12 |
| One-day 20% crash | −6.60 | −6.61 | 3.02 | 12.66 | 10.38 | 10.67 |
| One-day 20% jump up | −5.59 | −5.59 | 2.42 | 11.33 | 8.60 | 8.94 |
| Finishes exactly at the strike | +0.51 | +0.52 | 0.56 | 2.69 | 0.76 | 1.22 |
| Heston volatility | +0.15 | +0.15 | 1.02 | 9.05 | 2.37 | 3.69 |
| Misses 4 rebalances in a row | 0.00 | 0.00 | 0.48 | 3.75 | 1.16 | 1.73 |
| 20% fall over 5 days, hedged daily | −1.05 | −1.05 | 0.59 | 4.13 | 2.16 | 2.47 |
| Same fall, missing the 4 rebalances | −6.61 | −6.61 | 3.02 | 12.23 | 10.38 | 10.66 |

Expected shortfall (ES) is the average loss in the worst 5% or 1% of paths. Every mean is within 4 standard
errors of theory, so these losses are risks of delta hedging rather than bugs. Missing the rebalances during
a slow fall costs as much as an overnight crash.

![Hedging error against number of rebalances: the simulation matches exact theory, and four times as many rebalances halve the error](results/hedging_error.png)

**S&P 500.** A 21-day at-the-money call sold at every close, scaled to a $100 index, priced and hedged at the
volatility of the previous 21 days:

| Sold in | Sales | Volatility charged | Realised | Mean P&L | Worst |
|---|---|---|---|---|---|
| 2017 | 213 | 7% | 7% | −0.09 | −1.03 |
| February 2020 | 19 | 15% | 72% | −1.52 | −5.22 |
| March 2020 | 22 | 69% | 69% | +0.53 | −6.20 |

All 19 February sales lost money. March's average hides losses early in the month and gains later, once the
volatility estimate had caught up. The sales overlap heavily, so they are far fewer independent observations
than the counts suggest. Real sellers charge implied volatility, which I did not have. FRED serves only the last
ten years of index prices, so a later download will contain fewer 2017 sales.

**What the tests found.** The suite has 606 tests: 605 pass and one is skipped. The first run had 40 failures, all since
fixed. Most were invalid inputs that returned believable numbers or crashed Python; they now raise an error naming the
input. The rest were at zero volatility or expiry, where the hedger held no shares, theta was zero and the Monte Carlo
price could be wrong. No result here changed. Five bugs planted in a copy of the code were all caught, one of them only
after I added a test for it.

## Speed

One million paths of 252 steps take about **0.5 s** on an Apple M3: about 15× faster than the vectorised NumPy version, or 4×
on a single thread. The hot loop has no library calls or branches, so the compiler vectorises it. Working in
log-price removes the logarithm, and each path has its own random stream.

## Limits

- The benchmark assumes constant volatility and proportional costs. If the market has jumps or random
  volatility, nothing here is provably optimal. In those simulations the bands still had smaller tail losses
  than hedging on a clock. When volatility turned out *lower* than assumed, daily delta hedging had the
  smallest tail loss.
- In the hardest tenth of random contracts, the corrected rule was still more than 27% above the optimum.
- On average cost against standard deviation alone, the corrected and Whalley–Wilmott bands trace the
  [same frontier](results/frontier.png). The correction helps by choosing a better point on it without tuning.
- The S&P 500 test covers one crash and one calm year, trades at closing prices and ignores dividends. All other
  results are simulated. Not trading advice.

## Layout

| Path | What it holds |
|---|---|
| [`cpp/simulator.hpp`](cpp/simulator.hpp) | One kernel for every rule; GBM, Heston and Merton markets |
| [`cpp/optimal.hpp`](cpp/optimal.hpp) | The optimal-hedge solver |
| [`cpp/fastmath.hpp`](cpp/fastmath.hpp), [`cpp/rng.hpp`](cpp/rng.hpp) | Vectorised maths and per-path random numbers |
| [`python/deltahedge`](python/deltahedge) | NumPy interface |
| [`python/research/run_all.py`](python/research/run_all.py) | Experiments, writing to [`results/`](results) |
| [`python/research/stress.py`](python/research/stress.py) | Stress scenarios and the S&P 500 test |
| [`tests/`](tests) | Tests, including the independent NumPy simulator |
| [`web/`](web) | The interactive lab |

## References

- Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Leland (1985), *Option Pricing and Replication with Transactions Costs*
- Hodges & Neuberger (1989), *Optimal Replication of Contingent Claims under Transactions Costs*
- Davis, Panas & Zariphopoulou (1993), *European Option Pricing with Transaction Costs*
- Whalley & Wilmott (1997), *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*
- Broadie, Glasserman & Kou (1997), *A Continuity Correction for Discrete Barrier Options*
- Zakamouline (2006), *Efficient Analytic Approximation of the Optimal Hedging Strategy for a European Call Option with Transaction Costs*
