# How close to optimal is your delta hedge?

[![Tests](https://github.com/haykalrubiarto/delta-hedging-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/haykalrubiarto/delta-hedging-simulator/actions/workflows/tests.yml)

A trader who sells an option can lose far more than they were paid for it. To limit that, they keep buying and
selling the stock underneath, which is called delta hedging. Every trade costs money, so hedging too often is
expensive and hedging too rarely is risky.

Most hedging simulators compare a few rules with each other. This one also works out the **best possible hedge**, so
each rule can be scored by how much it loses against it.

**[Try the live demo](https://haykalrubiarto.github.io/delta-hedging-simulator/)**: change the option, the trading cost
or the hedging rule, and the C++ engine runs the comparison again in your browser.

[![Hedging to delta every day costs 40.5% more than the best possible hedge. On one simulated path, daily delta trades 63 times and the optimal hedge 40.](results/hedge_path.png)](https://haykalrubiarto.github.io/delta-hedging-simulator/)

## What I found

- **Hedging every day costs 40.5% more than it needs to:** $0.86 per option, against $0.61 for the best possible hedge.
- **A well-known formula for trading less (Whalley-Wilmott, 1997) still costs 11.9% more.** Its no-trade zone is centred
  in the wrong place and too wide.
- **Two corrections I derived bring that down to 2.4%,** with nothing fitted to the data. On 200 random contracts the
  corrected rule beat the original on 199, and the median gap to the best hedge fell from 15.7% to 3.5%.
- **On real S&P 500 prices, all 19 simulated sales in February 2020 lost money.** They were priced for 15% volatility on
  average, and the market delivered 72%.

"Cost" means trading costs plus a charge for the risk left over (the certainty equivalent, in dollars).

![Extra cost of each rule over the best possible hedge: corrected band 2.4%, Whalley-Wilmott 11.9%, daily Black-Scholes 40.5%](results/regret.png)

*One million simulated paths of a sold 3-month at-the-money call on a $100 stock (premium $4.23), with 20% volatility,
one look at the market a day, 0.20% cost per trade and risk aversion 1. "Tuned" rules had their setting chosen on a
separate set of paths.*

## What's inside

| Part | What it does | Code |
|---|---|---|
| Optimal hedge | Solves for the best hedge by dynamic programming, in about a quarter of a second | [`cpp/optimal.hpp`](cpp/optimal.hpp) |
| Simulator | Multithreaded C++20 Monte Carlo, with constant volatility, Heston and jump markets | [`cpp/simulator.hpp`](cpp/simulator.hpp) |
| Python package | Runs the engine from NumPy | [`python/deltahedge`](python/deltahedge) |
| Analysis | Produces every number and chart here, including the S&P 500 study | [`python/research`](python/research), [`results`](results) |
| Tests | 606 tests, including a second simulator written separately in NumPy | [`tests`](tests) |
| Live demo | The same C++ compiled to WebAssembly, with no server behind it | [`web`](web) |

## How it works

With costs proportional to the size of each trade, the best policy is a no-trade zone. While your holding is inside it,
do nothing. When it drifts out, trade only back to the edge.

<img src="results/no_trade_region.png" width="49%" alt="The optimal no-trade region is narrower than the Whalley-Wilmott band and not centred on delta"> <img src="results/random_contracts.png" width="49%" alt="Cost over the optimum on 200 random contracts: the corrected band beats Whalley-Wilmott on 199">

**The benchmark.** Following Hodges and Neuberger (1989) and Davis, Panas and Zariphopoulou (1993), the hedger has
exponential utility and minimises the certainty-equivalent cost of the position. The solver works backwards from expiry
over stock price and shares held, and interpolates slopes to find the edges of the zone between grid points.

**The corrections.** Whalley and Wilmott hold the hedge within $\Delta \pm H$, where

```math
H = \left(\frac{3}{2} \cdot \frac{e^{-r\tau} \lambda S \Gamma^2}{\gamma}\right)^{1/3}
```

The left chart shows two problems with that band, and each has a cause:

1. *It is off centre.* Inside the band, risk and trading together cost $\frac{1}{2}\gamma\sigma^2S^2H^2$ per unit time.
   That acts like extra variance, so a seller should use the delta at volatility $\sigma\sqrt{1+\gamma H^2/\Gamma}$.
2. *It is too wide.* The market is checked only at set times, so the hedge overshoots the edge before anyone acts, by
   $0.5826 \Gamma S\sigma\sqrt{\Delta t}$ on average. Broadie, Glasserman and Kou (1997) use the same constant for barrier
   options. The band is narrowed by that much, but never by more than half.

Leland (1985) adjusted volatility for costs, and Zakamouline (2006) fitted a similar band numerically. My version is a
simple one with no fitted constants, tested against the exact solution. It is not a new theorem.

## Real prices: 2017 and the 2020 crash

This study replays real S&P 500 closing prices. It sells a 21-day at-the-money call at every close, scaled to a $100
index, then prices and hedges it using the volatility of the previous 21 days.

| Sold in | Sales | Volatility charged | Volatility that followed | Mean P&L | Worst |
|---|---:|---:|---:|---:|---:|
| 2017 | 213 | 7% | 7% | −0.09 | −1.03 |
| February 2020 | 19 | 15% | 72% | −1.52 | −5.22 |
| March 2020 | 22 | 69% | 69% | +0.53 | −6.20 |

March's positive average hides losses early in the month and gains later, once the volatility estimate had caught up.
The sales overlap heavily, so they hold far less independent evidence than the counts suggest. Real sellers charge
implied volatility, which I did not have.

## What breaks a hedge

I changed one thing at a time and ran 200,000 paths each, hedging daily with no trading costs. Every average landed
within two standard errors of a theoretical value computed without the engine, so these losses come from delta hedging
itself. Missing four daily hedges during a slow 20% fall lost $6.61 on average, about the same as a 20% crash in a single day.

<details>
<summary>All nine scenarios</summary>
<br>

| Scenario | Mean P&L | Theory | Std dev | Worst loss | 95% ES | 99% ES |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.00 | 0.00 | 0.43 | 3.32 | 1.00 | 1.47 |
| Volatility is 40%, not 20% | −3.97 | −3.97 | 2.19 | 16.76 | 9.25 | 11.12 |
| One-day 20% crash | −6.60 | −6.61 | 3.02 | 12.66 | 10.38 | 10.67 |
| One-day 20% jump up | −5.59 | −5.59 | 2.42 | 11.33 | 8.60 | 8.94 |
| Finishes exactly at the strike | +0.51 | +0.52 | 0.56 | 2.69 | 0.76 | 1.22 |
| Heston volatility | +0.15 | +0.15 | 1.02 | 9.05 | 2.37 | 3.69 |
| Misses 4 rebalances in a row | 0.00 | 0.00 | 0.48 | 3.75 | 1.16 | 1.73 |
| 20% fall over 5 days, hedged daily | −1.05 | −1.05 | 0.59 | 4.13 | 2.16 | 2.47 |
| Same fall, missing the 4 rebalances | −6.61 | −6.61 | 3.02 | 12.23 | 10.38 | 10.66 |

Expected shortfall (ES) is the average loss in the worst 5% or 1% of paths.

</details>

## Is it right?

| Check | Result |
|---|---|
| Solver against simulator | The solver predicts a hedging cost of $0.612, and simulating its policy gives $0.612 |
| No trading costs | The optimal price converges to Black-Scholes |
| Hedging error, no costs | Within 1.2% of the theoretical √(π/4)·vega·σ/√N at 252 or more rebalances |
| Separate NumPy simulator | Matches within sampling error |
| Monte Carlo pricing | Agrees with Black-Scholes, and using the delta hedge as a control variate cuts variance 217 times |
| P&L explain | Gamma, slippage and costs account for 97% of P&L variance when volatility is misjudged |
| Reproducibility | Bit-identical results for any number of threads |

![Hedging error against number of rebalances: the simulation matches exact theory, and four times as many rebalances halve the error](results/hedging_error.png)

The first check caught a real mistake. The solver originally took one price step per day, which was too coarse and put
the benchmark off by 3%. Other tests found invalid inputs that returned believable numbers or crashed Python. Those now
raise an error that names the input.

## Speed

One million paths of 252 steps take about 0.5 seconds on an Apple M3. That is about 15 times faster than the vectorised
NumPy version, or 4 times on a single thread. The inner loop has no library calls or branches, so the compiler can
vectorise it, and each path has its own random stream.

## Limits

- The benchmark assumes constant volatility and proportional costs. With jumps or random volatility, nothing here is
  provably optimal. The bands still had smaller tail losses than hedging on a clock in those simulations, but when
  volatility came in lower than assumed, daily hedging had the smallest.
- In the hardest tenth of the random contracts, the corrected rule was still more than 27% above the optimum.
- On average trading cost against standard deviation alone, the corrected and original bands sit on the
  [same frontier](results/frontier.png). The correction picks a better point on it without tuning.
- The S&P 500 study covers one calm year and one crash, trades at closing prices and ignores dividends. Everything else
  is simulated. None of this is trading advice.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and a C++20 compiler. Node.js is optional, for the test of the demo's engine.

```bash
make setup    # virtual environment and packages
make          # C++ engine
make test     # about a minute
make lab      # the demo, at http://localhost:8765
make research # the main results and charts, about 4 minutes
make data     # S&P 500 and Treasury data from FRED
make stress   # the stress tests and the S&P 500 study
```

```python
from deltahedge import Market, simulate, solve_optimal

m = Market(K=105, T=0.5, sigma=0.25, sigma_h=0.25, cost=0.001, steps=126)
best = simulate(m.with_(policy="optimal"), solve_optimal(m))
daily = simulate(m.with_(policy="fixed"))
print(best.ce, daily.ce)   # 0.505 and 0.655: cost in dollars, including risk
```

To use the package from your own script, set `PYTHONPATH=python`. The S&P 500 tests are skipped until you run `make data`.
FRED serves only the last ten years of index prices, so a later download will contain fewer 2017 sales.

## References

- Black and Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Leland (1985), *Option Pricing and Replication with Transactions Costs*
- Hodges and Neuberger (1989), *Optimal Replication of Contingent Claims under Transactions Costs*
- Davis, Panas and Zariphopoulou (1993), *European Option Pricing with Transaction Costs*
- Whalley and Wilmott (1997), *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*
- Broadie, Glasserman and Kou (1997), *A Continuity Correction for Discrete Barrier Options*
- Zakamouline (2006), *Efficient Analytic Approximation of the Optimal Hedging Strategy for a European Call Option with Transaction Costs*
