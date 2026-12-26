"""A deliberately plain NumPy hedging simulator, written separately from the C++.

It uses SciPy's normal CDF and NumPy's generator and shares no code with the engine, so agreement
between the two is evidence rather than tautology. It is also the baseline for the speed benchmark.
"""
import numpy as np
from scipy.stats import norm


def hedge_pnl(m, n_paths, seed=0):
    rng = np.random.default_rng(seed)
    n, dt = int(m.steps), m.T / m.steps
    w = 1.0 if m.is_call else -1.0
    sig = m.sigma_h

    def d1(S, tau):
        return (np.log(S / m.K) + (m.r + sig**2 / 2) * tau) / (sig * np.sqrt(tau))

    a = d1(m.S0, m.T)
    premium = w * (m.S0 * norm.cdf(w * a) - m.K * np.exp(-m.r * m.T) * norm.cdf(w * (a - sig * np.sqrt(m.T))))
    S = np.full(n_paths, m.S0)
    cash = np.full(n_paths, -m.position * premium)
    y = np.zeros(n_paths)
    for i in range(n):
        tau = m.T - i * dt
        if m.policy == "ww" or i % int(m.every) == 0:
            x = d1(S, tau)
            target = -m.position * w * norm.cdf(w * x)
            if m.policy == "ww":
                gam = norm.pdf(x) / (S * sig * np.sqrt(tau))
                half = m.width * (1.5 * np.exp(-m.r * tau) * m.cost * S * gam**2 / m.gamma) ** (1 / 3)
                target = np.clip(y, target - half, target + half)
            cash -= (target - y) * S + m.cost * S * np.abs(target - y)
            y = target
        cash *= np.exp(m.r * dt)
        S = S * np.exp((m.mu - m.sigma**2 / 2) * dt + m.sigma * np.sqrt(dt) * rng.standard_normal(n_paths))
    cash += y * S - m.cost * S * np.abs(y) + m.position * np.maximum(w * (S - m.K), 0)
    return cash * np.exp(-m.r * m.T)
