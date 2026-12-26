// Monte Carlo of a hedged option position.
//
// Every hedging rule is reduced to one idea: at each step it names an interval
// [lo, hi], and the position is clamped into it. Delta hedging on a clock is the
// special case lo = hi = delta. One kernel therefore runs every strategy.
#pragma once
#include <vector>
#include "black_scholes.hpp"
#include "optimal.hpp"
#include "params.hpp"
#include "rng.hpp"

namespace dh {

struct PathOutputs {  // any pointer may be null
  double *pnl = nullptr, *cost = nullptr, *trades = nullptr, *turnover = nullptr;
  double *gamma_pnl = nullptr, *slippage = nullptr;  // P&L explain
};

struct Trace {  // one path, step by step; arrays of length steps + 1
  double *S, *lo, *hi, *y, *delta, *pnl;
};

// Prices supplied by the caller instead of simulated. S is [paths][steps + 1], row by
// row. can_trade is [steps] and may be null; 0 means the hedger misses that date.
struct GivenPaths {
  const double* S = nullptr;
  const double* can_trade = nullptr;
};

class Simulator {
 public:
  Simulator(const Params& p, const OptimalPolicy* opt) : p_(p), opt_(opt), n_(int(p.steps)) {
    const double dt = p.T / n_, w = p.is_call > 0.5 ? 1.0 : -1.0;
    side_ = -p.position * w;                   // sign of the hedge
    shift_ = w > 0 ? 0.0 : 1.0;                // N(d1) - shift*1 turns a call delta into a put delta
    premium_ = black_scholes(p.S0, p.K, p.T, p.r, p.sigma_h, w > 0).price;
    // At zero volatility d1 would be inf - inf. Keep sigma * sqrt(time left) at 1e-12 or more, so
    // the delta becomes 0 or 1 as it should.
    vol_ = std::max(p.sigma_h, 1e-12 / std::sqrt(dt));
    double sig = vol_;
    if (int(p.policy) == kLeland) {
      // Costs make a short-gamma hedger's effective volatility higher.
      const double le = std::sqrt(8.0 / (M_PI * dt * p.every)) * p.lambda / vol_;
      sig *= std::sqrt(std::max(1.0 - p.position * le, 0.01));
    }
    a_.resize(n_), b_.resize(n_), ah_.resize(n_), bh_.resize(n_);
    disc_.resize(n_ + 1), ww_.resize(n_), lgam_.resize(n_);
    for (int i = 0; i <= n_; ++i) disc_[i] = std::exp(-p.r * i * dt);
    for (int i = 0; i < n_; ++i) {
      const double tau = p.T - i * dt;
      // d1 = a*x + b with x = log S: no logarithm needed inside the loop.
      a_[i] = 1.0 / (sig * std::sqrt(tau));
      b_[i] = (-std::log(p.K) + (p.r + 0.5 * sig * sig) * tau) * a_[i];
      ah_[i] = 1.0 / (vol_ * std::sqrt(tau));
      bh_[i] = (-std::log(p.K) + (p.r + 0.5 * vol_ * vol_) * tau) * ah_[i];
      // Whalley-Wilmott half-width: (3/2 * e^{-r tau} * lambda * S * Gamma^2 / g)^(1/3).
      ww_[i] = p.width * std::cbrt(1.5 * std::exp(-p.r * tau) * p.lambda / p.gamma);
      lgam_[i] = -std::log(2.0 * M_PI * vol_ * vol_ * tau);
    }
  }

  // Simulates paths [first, first + count), count <= kBlock.
  template <bool Explain>
  void block(uint64_t first, int count, const PathOutputs& out, size_t at, const Trace* tr,
             const GivenPaths& given = {}) const {
    const int B = kBlock;
    const double dt = p_.T / n_;
    const int policy = int(p_.policy), every = std::max(1, int(p_.every));
    const bool clock = policy == kFixedTime || policy == kLeland;
    const double lam = p_.lambda;
    BlockRng rng(uint64_t(p_.seed), first);
    alignas(64) double x[B], S[B], y[B], v[B], lo[B], hi[B], delta[B], z[B], S2[B];
    alignas(64) double gain[B], cost[B], trades[B], turn[B], gpnl[B], slip[B], hd[B], hg[B];
    for (int j = 0; j < B; ++j) {
      x[j] = std::log(p_.S0), S[j] = p_.S0, v[j] = p_.v0;
      y[j] = gain[j] = cost[j] = trades[j] = turn[j] = gpnl[j] = slip[j] = 0.0;
      lo[j] = hi[j] = delta[j] = 0.0;
    }
    // Unused lanes of a part-filled block repeat its last path.
    auto given_price = [&](int j, int i) {
      return given.S[(first + size_t(std::min(j, count - 1))) * size_t(n_ + 1) + size_t(i)];
    };
    if (given.S)
      for (int j = 0; j < B; ++j) S[j] = given_price(j, 0), x[j] = std::log(S[j]);

    for (int i = 0; i < n_; ++i) {
      const bool present = !given.can_trade || given.can_trade[i] != 0.0;
      if (present && policy != kUnhedged && (!clock || i % every == 0)) {
        band(i, policy, x, S, delta, lo, hi);
        const double dc = disc_[i] * lam;
        for (int j = 0; j < B; ++j) {
          const double target = min_(max_(y[j], lo[j]), hi[j]);
          const double traded = std::fabs(target - y[j]);
          cost[j] += dc * S[j] * traded;
          turn[j] += traded;
          trades[j] += traded > 0.0 ? 1.0 : 0.0;
          y[j] = target;
        }
      }
      if (tr) record(*tr, i, x[0], S[0], y[0], lo[0], hi[0], gain[0] - cost[0]);
      if constexpr (Explain) greeks(i, x, S, hd, hg);

      if (given.S)
        for (int j = 0; j < B; ++j) x[j] = std::log(given_price(j, i + 1));
      else
        advance(rng, dt, x, v, z);
      const double d0 = disc_[i], d1 = disc_[i + 1];
      for (int j = 0; j < B; ++j) {
        S2[j] = fexp(x[j]);
        gain[j] += y[j] * (d1 * S2[j] - d0 * S[j]);
      }
      if constexpr (Explain) {
        const double var = p_.sigma_h * p_.sigma_h * dt, q = p_.position;
        for (int j = 0; j < B; ++j) {
          const double dS = d1 * S2[j] - d0 * S[j], ret = dS / (d0 * S[j]);
          gpnl[j] += q * 0.5 * d0 * hg[j] * S[j] * S[j] * (ret * ret - var);
          slip[j] += (y[j] + q * hd[j]) * dS;
        }
      }
      for (int j = 0; j < B; ++j) S[j] = S2[j];
    }

    const double w = p_.is_call > 0.5 ? 1.0 : -1.0, dT = disc_[n_], K = p_.K;
    alignas(64) double pnl[B];
    for (int j = 0; j < B; ++j) {
      cost[j] += dT * lam * S[j] * std::fabs(y[j]);  // unwind the hedge
      turn[j] += std::fabs(y[j]);
      const double payoff = max_(w * (S[j] - K), 0.0);
      pnl[j] = p_.position * (dT * payoff - premium_) + gain[j] - cost[j];
    }
    if (tr) {
      tr->S[n_] = S[0], tr->y[n_] = tr->lo[n_] = tr->hi[n_] = y[0];
      tr->delta[n_] = side_ * (w * (S[0] - K) > 0 ? 1.0 : 0.0);
      tr->pnl[n_] = pnl[0];
    }
    auto put = [&](double* dst, const double* src) {
      if (dst) for (int j = 0; j < count; ++j) dst[at + j] = src[j];
    };
    put(out.pnl, pnl), put(out.cost, cost), put(out.trades, trades), put(out.turnover, turn);
    if constexpr (Explain) put(out.gamma_pnl, gpnl), put(out.slippage, slip);
  }

  void run(const PathOutputs& out, const GivenPaths& given = {}) const {
    const long n = long(p_.paths);
    const bool explain = out.gamma_pnl || out.slippage;
    parallel_for((n + kBlock - 1) / kBlock, int(p_.threads), [&](long b) {
      const long first = b * kBlock;
      const int count = int(std::min<long>(kBlock, n - first));
      if (explain) block<true>(uint64_t(first), count, out, size_t(first), nullptr, given);
      else block<false>(uint64_t(first), count, out, size_t(first), nullptr, given);
    });
  }

  void replay(uint64_t path, const Trace& tr) const {
    block<false>(path, 0, PathOutputs{}, 0, &tr);
  }

  // The band the rule would use at step i for up to kBlock stock prices.
  void band_at(int i, const double* S, int count, double* lo, double* hi) const {
    alignas(64) double x[kBlock], s[kBlock], d[kBlock], l[kBlock], h[kBlock];
    for (int j = 0; j < kBlock; ++j) s[j] = S[std::min(j, count - 1)], x[j] = std::log(s[j]);
    band(i, int(p_.policy), x, s, d, l, h);
    for (int j = 0; j < count; ++j) lo[j] = l[j], hi[j] = h[j];
  }

 private:
  void band(int i, int policy, const double* __restrict x, const double* __restrict S,
            double* __restrict delta, double* __restrict lo, double* __restrict hi) const {
    const double a = a_[i], b = b_[i], q = -p_.position, sh = shift_;
    if (policy == kOptimal) {
      const int t = std::min(opt_->nt - 1, int(double(i) * opt_->nt / n_ + 0.5));
      const double* L = &opt_->lo[size_t(t) * opt_->nx];
      const double* H = &opt_->hi[size_t(t) * opt_->nx];
      for (int j = 0; j < kBlock; ++j) {
        const double u = min_(max_((x[j] - opt_->x0) / opt_->h, 0.0), opt_->nx - 1.000001);
        const int k = int(u);
        const double f = u - k;
        lo[j] = L[k] + f * (L[k + 1] - L[k]);
        hi[j] = H[k] + f * (H[k + 1] - H[k]);
      }
      return;
    }
    if (policy == kWhalleyWilmott) {
      // (Gamma^2 S)^(1/3) = exp((-d1^2 - x - log(2 pi sigma^2 tau)) / 3).
      const double c = ww_[i], lg = lgam_[i];
      for (int j = 0; j < kBlock; ++j) {
        const double d1 = a * x[j] + b;
        delta[j] = q * (fcdf(d1) - sh);
        const double half = c * fexp((lg - d1 * d1 - x[j]) * (1.0 / 3.0));
        lo[j] = delta[j] - half, hi[j] = delta[j] + half;
      }
      return;
    }
    if (policy == kRecentred || policy == kCorrected) {
      // Inside a band of half-width H, the running cost of risk plus trading is
      // g/2 * sigma^2 S^2 H^2. Matching it to 1/2 (s^2 - sigma^2) S^2 Gamma, the
      // cost of extra variance, gives s^2 = sigma^2 (1 + g H^2 / Gamma) for a
      // seller. Centre the band on the delta at volatility s.
      const double tau = p_.T - i * p_.T / n_, sqt = std::sqrt(tau);
      const double c = ww_[i], lg = lgam_[i], v0 = vol_ * vol_;
      const double h1 = std::cbrt(1.5 * std::exp(-p_.r * tau) * p_.lambda / p_.gamma);
      const double k1 = -p_.position * p_.gamma * std::exp(p_.r * tau) * h1 * h1;
      const double lk = std::log(p_.K), rt = p_.r * tau;
      // Between looks the hedge overshoots the edge by 0.5826 standard deviations
      // of one step's delta move, Gamma*S*sigma*sqrt(dt), on average (Broadie,
      // Glasserman & Kou, 1997). Pull the edge in by that much, at most by half.
      const double over = policy == kCorrected ? 0.5826 * vol_ * std::sqrt(p_.T / n_) : 0.0;
      for (int j = 0; j < kBlock; ++j) {
        const double d1 = a * x[j] + b;
        // cube = (Gamma^2 S)^(1/3); H = h1*cube; H^2/Gamma = h1^2 (Gamma S^2)^(1/3).
        const double cube = fexp((lg - d1 * d1 - x[j]) * (1.0 / 3.0));
        const double adj = fexp((0.5 * (lg - d1 * d1) + x[j]) * (1.0 / 3.0));
        const double s = std::sqrt(v0 * max_(1.0 + k1 * adj, 0.05)) * sqt;
        delta[j] = q * (fcdf((x[j] - lk + rt) / s + 0.5 * s) - sh);
        const double half = c * cube, step = over * fexp(0.5 * (lg - d1 * d1));
        const double H = max_(half - step, 0.5 * half);
        lo[j] = delta[j] - H, hi[j] = delta[j] + H;
      }
      return;
    }
    const double half = policy == kDeltaBand ? p_.width : 0.0;
    for (int j = 0; j < kBlock; ++j) {
      delta[j] = q * (fcdf(a * x[j] + b) - sh);
      lo[j] = delta[j] - half, hi[j] = delta[j] + half;
    }
    (void)S;
  }

  // Option delta and gamma at the hedger's volatility.
  void greeks(int i, const double* __restrict x, const double* __restrict S,
              double* __restrict d, double* __restrict g) const {
    const double a = ah_[i], b = bh_[i];
    for (int j = 0; j < kBlock; ++j) {
      const double d1 = a * x[j] + b;
      d[j] = fcdf(d1) - shift_;
      g[j] = fpdf(d1) * a / S[j];
    }
  }

  void advance(BlockRng& rng, double dt, double* __restrict x, double* __restrict v,
               double* __restrict z) const {
    const int B = kBlock;
    const double sq = std::sqrt(dt);
    rng.normal(z);
    if (int(p_.world) == kGbm) {
      const double m = (p_.mu - 0.5 * p_.sigma * p_.sigma) * dt, s = p_.sigma * sq;
      for (int j = 0; j < B; ++j) x[j] += m + s * z[j];
    } else if (int(p_.world) == kHeston) {
      // Full-truncation Euler (Lord et al., 2010).
      alignas(64) double z2[B];
      rng.normal(z2);
      const double rho = p_.rho, rc = std::sqrt(1.0 - rho * rho);
      for (int j = 0; j < B; ++j) {
        const double vp = max_(v[j], 0.0), sv = std::sqrt(vp) * sq;
        x[j] += (p_.mu - 0.5 * vp) * dt + sv * z[j];
        v[j] += p_.kappa * (p_.theta - vp) * dt + p_.xi * sv * (rho * z[j] + rc * z2[j]);
      }
    } else {
      // Merton jumps; at most one per step, which is accurate for small dt.
      alignas(64) double u[B], zj[B];
      rng.uniform(u);
      rng.normal(zj);
      const double comp = p_.jump_rate * (std::exp(p_.jump_mean + 0.5 * p_.jump_std * p_.jump_std) - 1.0);
      const double m = (p_.mu - comp - 0.5 * p_.sigma * p_.sigma) * dt, s = p_.sigma * sq;
      const double prob = p_.jump_rate * dt;
      for (int j = 0; j < B; ++j)
        x[j] += m + s * z[j] + (u[j] < prob ? p_.jump_mean + p_.jump_std * zj[j] : 0.0);
    }
  }

  void record(const Trace& t, int i, double x, double S, double y, double lo, double hi,
              double hedge_pnl) const {
    const bool call = p_.is_call > 0.5;
    const double tau = p_.T * (1.0 - double(i) / n_);
    const BsResult bs = black_scholes(S, p_.K, tau, p_.r, p_.sigma_h, call);
    t.S[i] = S, t.y[i] = y, t.lo[i] = lo, t.hi[i] = hi;
    t.delta[i] = -p_.position * bs.delta;
    t.pnl[i] = p_.position * (disc_[i] * bs.price - premium_) + hedge_pnl;  // marked to model
    (void)x;
  }

  Params p_;
  const OptimalPolicy* opt_;
  int n_;
  double side_, shift_, premium_, vol_;
  std::vector<double> a_, b_, ah_, bh_, disc_, ww_, lgam_;
};

}  // namespace dh
