# Details

The full tables behind the [README](../README.md).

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

![Hedging error against number of rebalances: the simulation matches exact theory, and four times as many rebalances halve the error](../results/hedging_error.png)

The first check caught a real mistake. The solver originally took one price step per day, which was too coarse and put
the benchmark off by 3%. Other tests found invalid inputs that returned believable numbers or crashed Python. Those now
raise an error that names the input.

## Speed

One million paths of 252 steps take about 0.5 seconds on an Apple M3. That is about 15 times faster than the vectorised
NumPy version, or 4 times on a single thread. The inner loop has no library calls or branches, so the compiler can
vectorise it, and each path has its own random stream.

## References

- Black and Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Leland (1985), *Option Pricing and Replication with Transactions Costs*
- Hodges and Neuberger (1989), *Optimal Replication of Contingent Claims under Transactions Costs*
- Davis, Panas and Zariphopoulou (1993), *European Option Pricing with Transaction Costs*
- Whalley and Wilmott (1997), *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*
- Broadie, Glasserman and Kou (1997), *A Continuity Correction for Discrete Barrier Options*
- Zakamouline (2006), *Efficient Analytic Approximation of the Optimal Hedging Strategy for a European Call Option with Transaction Costs*
