"""Expected values from theory. Imports SciPy only: nothing here calls the engine."""
import numpy as np
from scipy.special import ndtr

EPS = np.finfo(float).eps


def bs(S, K, T, r, sigma, call=True, carry=None):
    """Discounted E[payoff] when log S_T is normal with drift `carry` (default r)."""
    b = r if carry is None else carry
    w = 1.0 if call else -1.0
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (b + sigma**2 / 2) * T) / sq
    return np.exp(-r * T) * w * (S * np.exp(b * T) * ndtr(w * d1) - K * ndtr(w * (d1 - sq)))


def bs_delta(S, K, tau, r, sigma, call=True):
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * tau) / (sigma * np.sqrt(tau))
    return ndtr(d1) - (0.0 if call else 1.0)


def _normal_grid(n, width=8.5):
    """Trapezoid nodes and weights for E[f(Z)]; spectrally accurate for smooth f."""
    z = np.linspace(-width, width, n)
    w = np.exp(-z**2 / 2)
    return z, w / w.sum()


def mean_pnl_short_call(S0, K, T, r, sigma, mu, steps):
    """Exact expected P&L of a sold call hedged at N(d1) every step, no costs, right volatility.

    E[P&L] = premium - e^{-rT} E[payoff] + sum_i E[Delta_i e^{-r t_i} S_i] (e^{(mu-r) dt} - 1):
    the next stock move is independent of today's delta, so each step needs only a
    one-dimensional integral over the lognormal S_i.
    """
    dt = T / steps
    z, w = _normal_grid(4001)
    gain = 0.0
    for i in range(steps):
        t = i * dt
        S = S0 * np.exp((mu - sigma**2 / 2) * t + sigma * np.sqrt(t) * z)
        gain += np.exp(-r * t) * (w @ (bs_delta(S, K, T - t, r, sigma) * S))
    return bs(S0, K, T, r, sigma) - bs(S0, K, T, r, sigma, carry=mu) + gain * np.expm1((mu - r) * dt)


def step_pnl(S, S1, t, t1, K, T, r, sigma):
    """P&L, in time-0 dollars, of a sold call held with N(d1) shares from (t, S) to (t1, S1)."""
    d0, d1 = np.exp(-r * t), np.exp(-r * t1)
    V1 = np.maximum(S1 - K, 0.0) if t1 >= T - 1e-12 else bs(S1, K, T - t1, r, sigma)
    return d0 * bs(S, K, T - t, r, sigma) - d1 * V1 + bs_delta(S, K, T - t, r, sigma) * (d1 * S1 - d0 * S)


def sd_pnl_call(S0, K, T, r, sigma, steps, missed=()):
    """Exact standard deviation of the delta-hedged P&L, no costs, drift = r, right volatility.

    The P&L is a sum of martingale differences (one per holding period), which are uncorrelated, so
    Var = sum E[step^2]: a two-dimensional integral over (S_i, next shock). `missed` lists dates
    without a rebalance; they just make a holding period longer.
    """
    dates = [i for i in range(steps + 1) if i not in set(missed)]
    z, wz = _normal_grid(1601)
    e, we = _normal_grid(201)
    var = 0.0
    for i, j in zip(dates, dates[1:]):
        t, t1 = i * T / steps, j * T / steps
        S = S0 * np.exp((r - sigma**2 / 2) * t + sigma * np.sqrt(t) * z)[:, None]
        S1 = S * np.exp((r - sigma**2 / 2) * (t1 - t) + sigma * np.sqrt(t1 - t) * e)
        var += wz @ (step_pnl(S, S1, t, t1, K, T, r, sigma)**2 @ we)
    return np.sqrt(var)


def mean_forced_moves(S0, K, T, r, sigma, steps, start, factors, rebalance=True):
    """Expected P&L when the returns after date `start` are forced to `factors`, one per day.

    Every other day contributes zero on average, so only the forced days matter. Given the price
    on date `start` they are deterministic, which leaves one integral over that price.
    """
    z, w = _normal_grid(4001)
    t = start * T / steps
    S = S0 * np.exp((r - sigma**2 / 2) * t + sigma * np.sqrt(t) * z)
    if not rebalance:
        return w @ step_pnl(S, S * np.prod(factors), t, t + len(factors) * T / steps, K, T, r, sigma)
    total = 0.0
    for k, f in enumerate(factors):
        total += w @ step_pnl(S, S * f, t + k * T / steps, t + (k + 1) * T / steps, K, T, r, sigma)
        S = S * f
    return total


def mean_pinned(S0, K, T, r, sigma, steps):
    """Expected P&L given that the stock ends exactly at the strike (a Brownian bridge in log S)."""
    dt = T / steps
    z, wz = _normal_grid(1601)
    e, we = _normal_grid(201)
    x0, xT, total = np.log(S0), np.log(K), 0.0
    for i in range(steps):
        t, tau = i * dt, T - i * dt
        x = (x0 + (xT - x0) * t / T + sigma * np.sqrt(t * tau / T) * z)[:, None]
        left = max(tau - dt, 0.0)
        x1 = x + (xT - x) * dt / tau + sigma * np.sqrt(dt * left / tau) * e
        if i == steps - 1:
            x1 = np.full_like(x1, xT)
        total += wz @ (step_pnl(np.exp(x), np.exp(x1), t, t + dt, K, T, r, sigma) @ we)
    return total


def heston_call(S, K, T, r, v0, kappa, theta, xi, rho):
    """Heston (1993) call price from its characteristic function, by Lewis's single integral."""
    from scipy.integrate import quad
    k = np.log(S / K) + r * T

    def integrand(u):
        w = u - 0.5j
        beta = kappa - 1j * rho * xi * w
        d = np.sqrt(beta**2 + xi**2 * (1j * w + w**2))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * T)
        C = kappa * theta / xi**2 * ((beta - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
        D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
        return (np.exp(1j * u * k + C + D * v0)).real / (u**2 + 0.25)

    integral = quad(integrand, 0, 200, limit=500, epsabs=1e-11, epsrel=1e-11)[0]
    return S - np.sqrt(S * K) * np.exp(-r * T / 2) / np.pi * integral


def cost_and_variance(S0, K, T, r, sigma, cost):
    """Large-N formulas: mean trading cost = fixed + a sqrt(N), P&L variance = b / N.

    a: each rebalance trades about Gamma |dS|. Discounted dollar gamma S^2 Gamma is a martingale, so
    its average over the option's life is just today's value. b: Derman & Kamal (1999).
    fixed: buying the first hedge and selling the last one.
    """
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / sq
    dollar_gamma = S0 * np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi) / sq
    vega = dollar_gamma * sigma * T
    fixed = 2 * cost * S0 * ndtr(d1)                # at expiry E[e^{-rT} S_T; exercised] = S0 N(d1)
    return fixed, cost * np.sqrt(2 / np.pi) * sq * dollar_gamma, np.pi / 4 * (vega * sigma) ** 2


def se_of_sd(x):
    """Standard error of a sample standard deviation, allowing for fat tails (delta method)."""
    d = x - x.mean()
    m2, m4 = np.mean(d**2), np.mean(d**4)
    return np.sqrt((m4 - m2**2) / (4 * m2 * x.size))


def cash_account(S, y, K, T, r, premium, cost, call, position):
    """Final wealth of a plain bank account that funds the hedge, in time-T dollars.

    S and y are the stock price and the shares held after trading at each step.
    """
    n = len(S) - 1
    grow = np.exp(r * T / n)
    cash, held = -position * premium, 0.0
    for i in range(n):
        trade = y[i] - held
        cash -= trade * S[i] + cost * S[i] * abs(trade)
        held = y[i]
        cash *= grow                                           # interest, or its cost if overdrawn
    cash += held * S[n] - cost * S[n] * abs(held)              # sell the hedge
    payoff = max(S[n] - K, 0.0) if call else max(K - S[n], 0.0)
    return cash + position * payoff
