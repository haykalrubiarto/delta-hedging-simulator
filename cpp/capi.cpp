// C interface shared by the Python package and the WebAssembly build.
#include <algorithm>
#include <cstdlib>
#include <vector>
#include "black_scholes.hpp"
#include "optimal.hpp"
#include "simulator.hpp"

using namespace dh;

#if defined(__wasm__)
#define API(name) extern "C" __attribute__((export_name(#name)))
#else
#define API(name) extern "C" __attribute__((visibility("default")))
#endif

API(dh_alloc) double* dh_alloc(int n) { return static_cast<double*>(std::malloc(sizeof(double) * size_t(n))); }
API(dh_free) void dh_free(void* p) { std::free(p); }

// out: price, delta, gamma, vega, theta
API(dh_black_scholes)
void dh_black_scholes(double S, double K, double T, double r, double sigma, int call, double* out) {
  const BsResult b = black_scholes(S, K, T, r, sigma, call != 0);
  out[0] = b.price, out[1] = b.delta, out[2] = b.gamma, out[3] = b.vega, out[4] = b.theta;
}

API(dh_implied_vol)
double dh_implied_vol(double price, double S, double K, double T, double r, int call) {
  return implied_vol(price, S, K, T, r, call != 0);
}

// which: 0 exp, 1 log, 2 cdf, 3 sin(2 pi u), 4 cos(2 pi u). For the accuracy tests.
API(dh_fastmath)
void dh_fastmath(int which, const double* x, double* y, int n) {
  for (int i = 0; i < n; ++i) {
    double s, c;
    switch (which) {
      case 0: y[i] = fexp(x[i]); break;
      case 1: y[i] = flog(x[i]); break;
      case 2: y[i] = fcdf(x[i]); break;
      default: fsincos2pi(x[i], s, c); y[i] = which == 3 ? s : c;
    }
  }
}

// European price by Monte Carlo on the terminal price, risk-neutral drift.
// out: {price, standard error} for plain, antithetic, and antithetic + control
// variate (S_T, whose mean is known). `paths` counts simulated payoffs, so the
// three rows cost the same.
API(dh_mc_price) void dh_mc_price(const Params* p, double* out) {
  const long blocks = std::max(2L, long(p->paths) / kBlock);
  const double w = p->is_call > 0.5 ? 1.0 : -1.0, df = std::exp(-p->r * p->T);
  const double x0 = std::log(p->S0) + (p->r - 0.5 * p->sigma * p->sigma) * p->T;
  const double s = p->sigma * std::sqrt(p->T);
  // Payoffs are measured from the one at z = 0. Otherwise E[f^2] - E[f]^2 is pure rounding
  // error when volatility is tiny.
  const double f0 = df * max_(w * (fexp(x0) - p->K), 0.0);
  struct Acc { double f = 0, ff = 0, a = 0, aa = 0, c = 0, cc = 0, ac = 0; };
  std::vector<Acc> acc(blocks);
  parallel_for(blocks, int(p->threads), [&](long b) {
    BlockRng rng(uint64_t(p->seed), uint64_t(b) * kBlock);
    alignas(64) double z[kBlock];
    rng.normal(z);
    Acc t;
    for (int j = 0; j < kBlock; ++j) {
      const double S1 = fexp(x0 + s * z[j]), S2 = fexp(x0 - s * z[j]);
      const double f1 = df * max_(w * (S1 - p->K), 0.0) - f0;
      const double f2 = df * max_(w * (S2 - p->K), 0.0) - f0;
      t.f += f1, t.ff += f1 * f1;
      if (j < kBlock / 2) {  // pairs: half as many draws, same number of payoffs
        const double a = 0.5 * (f1 + f2), c = 0.5 * df * (S1 + S2) - p->S0;
        t.a += a, t.aa += a * a, t.c += c, t.cc += c * c, t.ac += a * c;
      }
    }
    acc[b] = t;
  });
  Acc t;
  for (const Acc& a : acc)
    t.f += a.f, t.ff += a.ff, t.a += a.a, t.aa += a.aa, t.c += a.c, t.cc += a.cc, t.ac += a.ac;
  const double n = double(blocks) * kBlock, m = n / 2;
  const double mf = t.f / n, ma = t.a / m, mc = t.c / m;
  const double va = t.aa / m - ma * ma, vc = t.cc / m - mc * mc, cov = t.ac / m - ma * mc;
  // A control that varies by no more than rounding error carries no information.
  const double noise = 16 * 2.2e-16 * p->S0;
  const double beta = vc > noise * noise ? cov / vc : 0.0;
  out[0] = f0 + mf, out[1] = std::sqrt(std::max(t.ff / n - mf * mf, 0.0) / n);
  out[2] = f0 + ma, out[3] = std::sqrt(std::max(va, 0.0) / m);
  out[4] = f0 + ma - beta * mc, out[5] = std::sqrt(std::max(va - beta * cov, 0.0) / m);
}

API(dh_solve)
OptimalPolicy* dh_solve(const Params* p, int decisions, int refine, int ny_per_share) {
  return new OptimalPolicy(OptimalSolver(*p, decisions, refine, ny_per_share).solve(int(p->threads)));
}
API(dh_policy_free) void dh_policy_free(OptimalPolicy* o) { delete o; }
// out: nt, nx, x0, h, reservation price
API(dh_policy_info) void dh_policy_info(const OptimalPolicy* o, double* out) {
  out[0] = o->nt, out[1] = o->nx, out[2] = o->x0, out[3] = o->h, out[4] = o->reservation_price;
}
API(dh_policy_lo) const double* dh_policy_lo(const OptimalPolicy* o) { return o->lo.data(); }
API(dh_policy_hi) const double* dh_policy_hi(const OptimalPolicy* o) { return o->hi.data(); }

// Fills any non-null per-path array, and the summary.
API(dh_simulate)
void dh_simulate(const Params* p, const OptimalPolicy* opt, Summary* sum, double* pnl_out,
                 double* cost_out, double* trades_out, double* gamma_out, double* slip_out) {
  const size_t n = size_t(p->paths);
  std::vector<double> pnl(n), cost(n), trades(n), turn(n);
  PathOutputs o{pnl.data(), cost.data(), trades.data(), turn.data(), gamma_out, slip_out};
  Simulator(*p, opt).run(o);
  if (pnl_out) std::copy(pnl.begin(), pnl.end(), pnl_out);
  if (cost_out) std::copy(cost.begin(), cost.end(), cost_out);
  if (trades_out) std::copy(trades.begin(), trades.end(), trades_out);

  double m = 0, c = 0, tr = 0, tu = 0, worst = 1e300;
  for (size_t i = 0; i < n; ++i)
    m += pnl[i], c += cost[i], tr += trades[i], tu += turn[i], worst = std::min(worst, pnl[i]);
  m /= n;
  // P&L is in time-0 money, so risk aversion is carried back from expiry.
  const double g = p->gamma * std::exp(p->r * p->T);
  double m2 = 0, m3 = 0, e = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = pnl[i] - m;
    m2 += d * d, m3 += d * d * d;
    e += std::exp(-g * (pnl[i] - worst));
  }
  m2 /= n, m3 /= n;
  sum->mean = m;
  sum->std = std::sqrt(m2);
  sum->se = std::sqrt(m2 / n);
  sum->skew = m2 > 0 ? m3 / std::pow(m2, 1.5) : 0.0;
  sum->ce = std::log(e / n) / g - worst;
  sum->mean_cost = c / n, sum->mean_trades = tr / n, sum->mean_turnover = tu / n;
  const size_t k = std::max<size_t>(1, n / 20);
  std::nth_element(pnl.begin(), pnl.begin() + (k - 1), pnl.end());
  double tail = 0;
  for (size_t i = 0; i < k; ++i) tail += pnl[i];
  sum->var95 = -pnl[k - 1];
  sum->cvar95 = -tail / k;
}

// Step-by-step record of one path; out holds 6 arrays of length steps + 1.
API(dh_replay)
void dh_replay(const Params* p, const OptimalPolicy* opt, double path, double* out) {
  const int m = int(p->steps) + 1;
  Trace t{out, out + m, out + 2 * m, out + 3 * m, out + 4 * m, out + 5 * m};
  Simulator(*p, opt).replay(uint64_t(path), t);
}

// Band [lo, hi] of the rule at step i for n <= 256 stock prices.
API(dh_band)
void dh_band(const Params* p, const OptimalPolicy* opt, int i, const double* S, int n, double* lo,
             double* hi) {
  Simulator(*p, opt).band_at(i, S, n, lo, hi);
}

// Hedge along prices supplied by the caller. S is [paths][steps + 1] and every path
// must start at p->S0, where the option is priced. can_trade [steps] may be null.
API(dh_hedge_paths)
void dh_hedge_paths(const Params* p, const OptimalPolicy* opt, const double* S,
                    const double* can_trade, double* pnl, double* cost, double* trades,
                    double* turnover) {
  PathOutputs o{pnl, cost, trades, turnover};
  Simulator(*p, opt).run(o, GivenPaths{S, can_trade});
}
