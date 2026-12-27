"""Thin NumPy wrapper around the C++ engine (cpp/capi.cpp)."""
from __future__ import annotations

import ctypes as C
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

_LIB = Path(__file__).resolve().parents[2] / "build" / "libdeltahedge.so"
if not _LIB.exists():
    raise ImportError(f"{_LIB} not found: run `make` first")
_lib = C.CDLL(str(_LIB))

WORLDS = {"gbm": 0, "heston": 1, "merton": 2}
POLICIES = {"unhedged": 0, "fixed": 1, "leland": 2, "band": 3, "ww": 4, "optimal": 5,
            "recentred": 6, "corrected": 7}


def _check(name, value, low=None, *, above=None, high=None, whole=False) -> None:
    """Raise a ValueError naming the input unless it is a finite number in range."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if whole and v != int(v):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    if above is not None and v <= above:
        raise ValueError(f"{name} must be greater than {above}, got {value!r}")
    if low is not None and v < low:
        raise ValueError(f"{name} must be at least {low}, got {value!r}")
    if high is not None and v > high:
        raise ValueError(f"{name} must be at most {high}, got {value!r}")


@dataclass(frozen=True)
class Market:
    """One experiment. Field order must match `struct Params` in cpp/params.hpp."""
    S0: float = 100.0
    K: float = 100.0
    T: float = 0.25
    r: float = 0.02
    is_call: bool = True
    position: float = -1.0       # -1 sold, +1 bought
    sigma_h: float = 0.20        # volatility the hedger believes and charges
    world: str = "gbm"
    mu: float = 0.02             # real drift
    sigma: float = 0.20          # real volatility
    v0: float = 0.04
    kappa: float = 3.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7
    jump_rate: float = 0.0
    jump_mean: float = 0.0
    jump_std: float = 0.0
    cost: float = 0.002          # proportional cost per dollar traded
    gamma: float = 1.0           # absolute risk aversion, per dollar
    policy: str = "fixed"
    every: float = 1
    width: float = 1.0           # band half-width (band) or multiplier (ww, recentred, corrected)
    steps: float = 1000
    paths: float = 100_000
    seed: float = 1
    threads: float = 0           # 0 = all cores

    def __post_init__(self):
        for name, options in (("world", WORLDS), ("policy", POLICIES)):
            if getattr(self, name) not in options:
                raise ValueError(f"{name} must be one of {', '.join(options)}, got {getattr(self, name)!r}")
        for name in ("S0", "K", "T", "gamma"):
            _check(name, getattr(self, name), above=0)
        for name in ("sigma_h", "sigma", "v0", "kappa", "theta", "xi", "jump_rate", "jump_std", "cost", "width"):
            _check(name, getattr(self, name), 0)
        for name in ("r", "mu", "position", "jump_mean"):
            _check(name, getattr(self, name))
        if abs(self.position) != 1:
            raise ValueError(f"position must be -1 (sold) or 1 (bought), got {self.position!r}")
        _check("rho", self.rho, -1, high=1)
        _check("is_call", self.is_call, 0, high=1, whole=True)
        for name in ("every", "steps", "paths"):
            _check(name, getattr(self, name), 1, whole=True)
        # The engine receives doubles, which hold every whole number only up to 2^53.
        _check("seed", self.seed, 0, high=2**53, whole=True)
        _check("threads", self.threads, 0, whole=True)
        # The engine draws at most one jump per step.
        if self.world == "merton" and self.jump_rate * self.T > self.steps:
            raise ValueError(f"jump_rate={self.jump_rate!r} means more than one jump per step: use more steps")

    def with_(self, **kw) -> "Market":
        return replace(self, **kw)

    def _pack(self) -> C.Array:
        vals = []
        for f in fields(self):
            v = getattr(self, f.name)
            v = WORLDS[v] if f.name == "world" else POLICIES[v] if f.name == "policy" else v
            vals.append(float(v))
        return (C.c_double * len(vals))(*vals)


_D = C.POINTER(C.c_double)
_SUMMARY = ("mean", "std", "se", "ce", "var95", "cvar95", "skew", "cost", "trades", "turnover")


def _sig(name, res, *args):
    fn = getattr(_lib, name)
    fn.restype, fn.argtypes = res, args
    return fn


_bs = _sig("dh_black_scholes", None, *[C.c_double] * 5, C.c_int, _D)
_iv = _sig("dh_implied_vol", C.c_double, *[C.c_double] * 5, C.c_int)
_fm = _sig("dh_fastmath", None, C.c_int, _D, _D, C.c_int)
_mc = _sig("dh_mc_price", None, _D, _D)
_solve = _sig("dh_solve", C.c_void_p, _D, C.c_int, C.c_int, C.c_int)
_pfree = _sig("dh_policy_free", None, C.c_void_p)
_pinfo = _sig("dh_policy_info", None, C.c_void_p, _D)
_plo = _sig("dh_policy_lo", _D, C.c_void_p)
_phi = _sig("dh_policy_hi", _D, C.c_void_p)
_sim = _sig("dh_simulate", None, _D, C.c_void_p, _D, _D, _D, _D, _D, _D)
_hp = _sig("dh_hedge_paths", None, _D, C.c_void_p, _D, _D, _D, _D, _D, _D)
_rep = _sig("dh_replay", None, _D, C.c_void_p, C.c_double, _D)


def _ptr(a):
    return None if a is None else a.ctypes.data_as(_D)


def _check_contract(S, K, T, r) -> None:
    _check("S", S, above=0)
    _check("K", K, above=0)
    _check("T", T, 0)
    _check("r", r)


def black_scholes(S, K, T, r, sigma, call=True) -> dict:
    """Price and Greeks. T = 0 and sigma = 0 are allowed and give the limiting values."""
    _check_contract(S, K, T, r)
    _check("sigma", sigma, 0)
    out = np.empty(5)
    _bs(S, K, T, r, sigma, int(call), _ptr(out))
    return dict(zip(("price", "delta", "gamma", "vega", "theta"), out.tolist()))


def implied_vol(price, S, K, T, r, call=True) -> float:
    """Volatility that reproduces the price, or NaN if none does."""
    _check("price", price)
    _check_contract(S, K, T, r)
    return _iv(price, S, K, T, r, int(call))


def fastmath(which: str, x) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=float)
    y = np.empty_like(x)
    _fm(["exp", "log", "cdf", "sin2pi", "cos2pi"].index(which), _ptr(x), _ptr(y), x.size)
    return y


def mc_price(m: Market) -> dict:
    """{estimator: (price, standard error)}; each uses m.paths payoffs in blocks of 256, at least 512."""
    if m.world != "gbm":
        raise ValueError(f"mc_price only supports world='gbm', got {m.world!r}")
    out = np.empty(6)
    _mc(m._pack(), _ptr(out))
    return {k: (out[2 * i], out[2 * i + 1])
            for i, k in enumerate(("plain", "antithetic", "antithetic + control variate"))}


class OptimalPolicy:
    """No-trade band [lo, hi] over (time, log-price) from the control problem."""

    def __init__(self, m: Market, refine: int, ny: int):
        self.market = m
        self._h = _solve(m._pack(), int(m.steps), refine, ny)
        info = np.empty(5)
        _pinfo(self._h, _ptr(info))
        self.nt, self.nx = int(info[0]), int(info[1])
        self.price = float(info[4])  # reservation price J(0, S0, 0)
        self.S = np.exp(info[2] + info[3] * np.arange(self.nx))
        self.t = np.arange(self.nt) * m.T / self.nt
        shape = (self.nt, self.nx)
        self.lo = np.ctypeslib.as_array(_plo(self._h), shape).copy()
        self.hi = np.ctypeslib.as_array(_phi(self._h), shape).copy()

    def __reduce_ex__(self, protocol):  # a copy would free the same C++ memory twice
        raise TypeError("an OptimalPolicy cannot be copied or pickled: call solve_optimal() again")

    def __del__(self):
        if getattr(self, "_h", None):
            _pfree(self._h)


def solve_optimal(m: Market, refine: int | None = None, ny: int = 400) -> OptimalPolicy:
    """Best policy for a hedger who looks at the market m.steps times.

    `refine` is the number of price-lattice steps per look (default: at least
    1000 lattice steps in all); `ny` is the number of inventory nodes per share.
    """
    _check("sigma_h", m.sigma_h, above=0)
    if refine is None:
        refine = max(1, -(-1000 // int(m.steps)))
    _check("refine", refine, 1, whole=True)
    _check("ny", ny, 10, whole=True)
    # Otherwise the drift in one lattice step outruns the grid and a branch gets negative probability.
    if abs(m.r - m.sigma_h**2 / 2) * math.sqrt(3 * m.T / (int(m.steps) * int(refine))) > m.sigma_h:
        raise ValueError(f"sigma_h={m.sigma_h!r} is too small for r={m.r!r} on this grid: use a larger refine")
    return OptimalPolicy(m, int(refine), int(ny))


def _check_policy(m: Market, optimal: OptimalPolicy | None) -> None:
    """An optimal policy only applies to the problem it was solved for."""
    if m.policy != "optimal":
        return
    if optimal is None:
        raise ValueError("policy='optimal' needs the result of solve_optimal()")
    for name in ("S0", "K", "T", "r", "is_call", "position", "sigma_h", "cost", "gamma", "steps"):
        solved, used = getattr(optimal.market, name), getattr(m, name)
        if solved != used:
            raise ValueError(f"the optimal policy was solved for {name}={solved!r}, not {name}={used!r}")


@dataclass
class Result:
    mean: float
    std: float
    se: float
    ce: float
    var95: float
    cvar95: float
    skew: float
    cost: float
    trades: float
    turnover: float
    pnl: np.ndarray
    costs: np.ndarray
    n_trades: np.ndarray
    gamma_pnl: np.ndarray | None = None
    slippage: np.ndarray | None = None


def simulate(m: Market, optimal: OptimalPolicy | None = None, explain: bool = False) -> Result:
    _check_policy(m, optimal)
    n = int(m.paths)
    s, pnl, cost, tr = np.empty(10), np.empty(n), np.empty(n), np.empty(n)
    g, sl = (np.empty(n), np.empty(n)) if explain else (None, None)
    _sim(m._pack(), optimal._h if optimal else None, _ptr(s), _ptr(pnl), _ptr(cost), _ptr(tr),
         _ptr(g), _ptr(sl))
    return Result(**dict(zip(_SUMMARY, s.tolist())), pnl=pnl, costs=cost, n_trades=tr,
                  gamma_pnl=g, slippage=sl)


def replay(m: Market, path: int, optimal: OptimalPolicy | None = None) -> dict:
    _check("path", path, 0, whole=True)
    _check_policy(m, optimal)
    out = np.empty((6, int(m.steps) + 1))
    _rep(m._pack(), optimal._h if optimal else None, float(path), _ptr(out))
    return dict(zip(("S", "lo", "hi", "y", "delta", "pnl"), out))


def hedge_paths(m: Market, S, can_trade=None, optimal: OptimalPolicy | None = None) -> dict:
    """Hedge along your own prices. S has shape (paths, steps + 1) and starts at m.S0.

    can_trade (length steps) marks the dates the hedger is able to trade; missed dates leave the
    holding unchanged. Dates are evenly spaced over m.T. m.world, mu, sigma and seed are ignored.
    Returns arrays, one value per path: pnl (time-0 dollars), costs, n_trades, turnover.
    """
    S = np.ascontiguousarray(np.atleast_2d(np.asarray(S, dtype=float)))
    if S.ndim != 2 or S.shape[0] < 1 or S.shape[1] < 2:
        raise ValueError(f"S must have shape (paths, steps + 1), got {S.shape}")
    if not (np.isfinite(S).all() and (S > 0).all()):
        raise ValueError("S must contain only positive, finite prices")
    if not np.allclose(S[:, 0], m.S0, rtol=1e-12, atol=0):
        raise ValueError("every path in S must start at m.S0, where the option is priced")
    n, steps = S.shape[0], S.shape[1] - 1
    m = m.with_(steps=steps, paths=n)
    _check_policy(m, optimal)
    if can_trade is not None:
        can_trade = np.ascontiguousarray(can_trade, dtype=float)
        if can_trade.shape != (steps,):
            raise ValueError(f"can_trade must have length {steps}, got shape {can_trade.shape}")
    out = np.empty((4, n))
    _hp(m._pack(), optimal._h if optimal else None, _ptr(S),
        _ptr(can_trade), *(_ptr(row) for row in out))
    return dict(zip(("pnl", "costs", "n_trades", "turnover"), out))
