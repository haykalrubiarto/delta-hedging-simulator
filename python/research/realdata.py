"""Part 4: sell a 21-trading-day at-the-money call on the S&P 500 at every close and hedge it daily.

Prices and the 3-month Treasury rate come from FRED (`make data`). On each sale date:
  volatility = root-mean-square of the last 21 daily log returns, annualised, ending that day;
  rate       = the latest Treasury rate from an *earlier* day, since it is published with a lag.
Every contract is rescaled to a $100 stock price.
"""
import csv
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import theory
from deltahedge import Market, hedge_paths

DATA = Path(__file__).resolve().parents[2] / "data"
LIFE = LOOKBACK = 21
T = LIFE / 252
PERIODS = {"Calm: sold in 2017": ("2017-01-01", "2017-12-31"),
           "Sold in February 2020": ("2020-02-01", "2020-02-29"),
           "Sold in March 2020": ("2020-03-01", "2020-03-31")}


def load():
    def read(name):
        with open(DATA / f"{name}.csv") as f:
            return [(r["observation_date"], float(r[name])) for r in csv.DictReader(f) if r[name]]
    px, rate = read("SP500"), read("DGS3MO")
    return (np.array([d for d, _ in px]), np.array([p for _, p in px]),
            np.array([d for d, _ in rate]), np.array([v / 100 for _, v in rate]))


def periods():
    """The periods the prices cover. FRED serves only the last ten years, so 2017 will drop out."""
    first = load()[0][0]
    for name, (start, _) in PERIODS.items():
        if first > start:
            warnings.warn(f"{name!r} is skipped: the prices start on {first}")
    return {name: span for name, span in PERIODS.items() if first <= span[0]}


def known_on(i, dates, px, rate_dates, rates):
    """Volatility and rate available at the close of day i."""
    vol = np.sqrt(252 * np.mean(np.diff(np.log(px[i - LOOKBACK:i + 1])) ** 2))
    return vol, rates[np.searchsorted(rate_dates, dates[i]) - 1]


@dataclass
class Sale:
    date: str
    S: np.ndarray            # 22 closes, rescaled to start at 100
    vol: float               # used to price and hedge
    rate: float
    realised: float          # what volatility turned out to be
    pnl: float
    hindsight: float         # P&L had the realised volatility been known: impossible in practice

    def gamma_pnl(self):
        """Second-order theory: -1/2 sum Gamma S^2 (return^2 - vol^2 dt), in time-0 dollars."""
        total, dt = 0.0, T / LIFE
        for k in range(LIFE):
            s, tau = self.S[k], T - k * dt
            sq = self.vol * np.sqrt(tau)
            d1 = (np.log(s / 100) + (self.rate + self.vol**2 / 2) * tau) / sq
            dollar_gamma = s * np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi) / sq
            ret = self.S[k + 1] * np.exp(-self.rate * dt) / s - 1
            total -= 0.5 * np.exp(-self.rate * k * dt) * dollar_gamma * (ret**2 - self.vol**2 * dt)
        return total


def sell(S, vol, rate, cost=0.0):
    m = Market(S0=100, K=100, T=T, r=rate, sigma_h=vol, cost=cost, policy="fixed")
    return float(hedge_paths(m, S)["pnl"][0])


def study(start, end, cost=0.0):
    data = load()
    dates, px = data[:2]
    out = []
    for i in range(LOOKBACK, len(px) - LIFE):
        if start <= dates[i] <= end and not (end == "2017-12-31" and dates[i + LIFE] > end):
            S = 100 * px[i:i + LIFE + 1] / px[i]
            S[0] = 100.0
            vol, rate = known_on(i, *data)
            realised = np.sqrt(252 * np.mean(np.diff(np.log(S)) ** 2))
            out.append(Sale(dates[i], S, vol, rate, realised, sell(S, vol, rate, cost), sell(S, realised, rate, cost)))
    return out
