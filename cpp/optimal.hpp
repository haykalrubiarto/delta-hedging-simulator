// The optimal hedge under proportional transaction costs.
//
// Hodges & Neuberger (1989), Davis, Panas & Zariphopoulou (1993): a hedger with
// exponential utility who pays `lambda` per dollar traded picks trades to
// minimise the certainty-equivalent cost of the position. Exponential utility
// removes wealth from the state, leaving J(t, S, y), y = shares held:
//
//   J(T,S,y) = -q * payoff(S) + lambda*S*|y|                     (unwind at expiry)
//   C(t,S,y) = 1/g_t * log E[ exp( g_t * ( e^{-r dt} J(t+dt,S',y)
//                                          - y (e^{-r dt} S' - S) ) ) ]
//   J(t,S,y) = min_{y'}  lambda*S*|y'-y| + C(t,S,y'),   g_t = g * e^{r(T-t)}
//
// C is convex in y, so the solution is a no-trade interval [lo, hi]: buy up to
// lo where C' = -lambda*S, sell down to hi where C' = +lambda*S, and otherwise
// sit still. J(0, S0, 0) is the hedger's break-even (reservation) price.
//
// The stock is a martingale after discounting (drift = r), so the hedger has no
// reason to hold shares other than to hedge.
//
// Trading is only allowed at `decisions` dates, the times the hedger looks at the
// market; the price lattice takes `refine` smaller steps between them. (Iterating
// C over the small steps with y fixed is exact, because log-E-exp composes.)
#pragma once
#include <vector>
#include "black_scholes.hpp"
#include "parallel.hpp"
#include "params.hpp"
#if !defined(__wasm__)
#include <barrier>
#endif

namespace dh {

struct OptimalPolicy {
  int nt = 0, nx = 0;               // decision dates, price nodes
  double x0 = 0, h = 0, T = 0;      // log-price grid: x_k = x0 + k*h
  double reservation_price = 0;     // J(0, S0, 0)
  std::vector<double> lo, hi;       // [nt][nx]
};

class OptimalSolver {
 public:
  OptimalSolver(const Params& p, int decisions, int refine, int ny_per_share)
      : p_(p), nt_(decisions * refine), refine_(refine), dt_(p.T / nt_), h_(p.sigma_h * std::sqrt(3.0 * dt_)) {
    half_ = int(std::ceil(6.0 * p.sigma_h * std::sqrt(p.T) / h_)) + 1;
    nx_ = 2 * half_ + 1;
    // The frictionless hedge lies in [0,1] or [-1,0]; leave room for the band.
    const double sign = -p.position * (p.is_call > 0.5 ? 1.0 : -1.0);
    dy_ = 1.0 / ny_per_share;
    const int margin = int(0.3 * ny_per_share);
    zero_ = margin + (sign < 0 ? ny_per_share : 0);  // index of y = 0
    ny_ = ny_per_share + 2 * margin + 1;
    y_.resize(ny_);
    for (int j = 0; j < ny_; ++j) y_[j] = (j - zero_) * dy_;
    // Trinomial weights matching the mean and variance of S'/S exactly.
    const double u = std::exp(h_) - 1.0, d = std::exp(-h_) - 1.0;
    const double m1 = std::exp(p.r * dt_) - 1.0;
    const double m2 = std::exp((2 * p.r + p.sigma_h * p.sigma_h) * dt_) - 2 * std::exp(p.r * dt_) + 1.0;
    pu_ = (m2 - d * m1) / (u * (u - d));
    pd_ = (m2 - u * m1) / (d * (d - u));
    pm_ = 1.0 - pu_ - pd_;
  }

  OptimalPolicy solve(int threads) {
    OptimalPolicy out;
    out.nt = nt_ / refine_, out.nx = nx_, out.h = h_, out.T = p_.T;
    out.x0 = std::log(p_.S0) - half_ * h_;
    out.lo.resize(size_t(out.nt) * nx_);
    out.hi.resize(size_t(out.nt) * nx_);
    // Rows are padded by one node each side for the lattice boundary.
    next_.resize(size_t(nx_ + 2) * ny_);
    cur_.resize(next_.size());
    for (int k = 0; k < nx_; ++k) {
      const double S = std::exp(out.x0 + k * h_);
      const double payoff = std::max((p_.is_call > 0.5 ? 1.0 : -1.0) * (S - p_.K), 0.0);
      for (int j = 0; j < ny_; ++j)
        row(next_, k)[j] = -p_.position * payoff + p_.lambda * S * std::fabs(y_[j]);
    }
    extrapolate(next_);

    if (threads <= 0) threads = hardware_threads();
    int i = nt_ - 1;
    std::atomic<int> k_next{0};
    auto finish_step = [&]() noexcept {
      extrapolate(cur_);
      cur_.swap(next_);
      --i;
      k_next.store(0, std::memory_order_relaxed);
    };
    auto do_step = [&](std::vector<double>& scratch) {
      for (int k; (k = k_next.fetch_add(1, std::memory_order_relaxed)) < nx_;)
        node(i, k, out, scratch.data());
    };
#if !defined(__wasm__)
    if (threads > 1) {
      std::barrier sync(threads, finish_step);
      auto work = [&] {
        std::vector<double> scratch(ny_);
        for (int s = 0; s < nt_; ++s) {
          do_step(scratch);
          sync.arrive_and_wait();
        }
      };
      std::vector<std::thread> pool;
      for (int t = 1; t < threads; ++t) pool.emplace_back(work);
      work();
      for (auto& t : pool) t.join();
      out.reservation_price = row(next_, half_)[zero_];
      return out;
    }
#endif
    std::vector<double> scratch(ny_);
    for (int s = 0; s < nt_; ++s) {
      do_step(scratch);
      finish_step();
    }
    out.reservation_price = row(next_, half_)[zero_];
    return out;
  }

 private:
  double* row(std::vector<double>& g, int k) { return g.data() + size_t(k + 1) * ny_; }

  // Beyond the grid the option is a straight line in S, so J is too.
  void extrapolate(std::vector<double>& g) {
    const double wl = std::exp(-h_), wr = std::exp(h_);
    double *a = row(g, -1), *b = row(g, 0), *c = row(g, 1);
    double *f = row(g, nx_), *e = row(g, nx_ - 1), *d = row(g, nx_ - 2);
    for (int j = 0; j < ny_; ++j) {
      a[j] = b[j] + (b[j] - c[j]) * (1.0 - wl) / (wr - 1.0);
      f[j] = e[j] + (e[j] - d[j]) * (wr - 1.0) / (1.0 - wl);
    }
  }

  // Index of the first midpoint whose slope exceeds `level` (slopes increase).
  static int first_above(const double* C, int ny, double dy, double level) {
    int lo = 0, hi = ny - 1;
    while (lo < hi) {
      const int m = (lo + hi) / 2;
      if (C[m + 1] - C[m] > level * dy) hi = m; else lo = m + 1;
    }
    return lo;
  }

  // Solve C'(y) = level by interpolating slopes between midpoints; also return
  // C there, to second order, so the band is not quantised to the grid.
  void crossing(const double* C, double level, double& y, double& value) const {
    const int m = first_above(C, ny_, dy_, level);
    if (m <= 0) { y = y_[0]; value = C[0]; return; }
    if (m >= ny_ - 1) { y = y_[ny_ - 1]; value = C[ny_ - 1]; return; }
    const double s0 = (C[m] - C[m - 1]) / dy_, s1 = (C[m + 1] - C[m]) / dy_;
    const double w = (level - s0) / (s1 - s0);      // 0 at midpoint m-1/2
    const double off = (w - 0.5) * dy_;             // distance from node m
    y = y_[m] + off;
    value = C[m] + 0.5 * (s0 + s1) * off + 0.5 * (s1 - s0) / dy_ * off * off;
  }

  void node(int i, int k, OptimalPolicy& out, double* __restrict C) {
    const double S = std::exp(out.x0 + k * h_);
    const double g = p_.gamma * std::exp(p_.r * (p_.T - i * dt_));
    const double e = std::exp(-p_.r * dt_), ig = 1.0 / g;
    const double mu = e * S * std::exp(h_) - S, mm = e * S - S, md = e * S * std::exp(-h_) - S;
    const double* __restrict Ju = row(next_, k + 1);
    const double* __restrict Jm = row(next_, k);
    const double* __restrict Jd = row(next_, k - 1);
    const double* __restrict y = y_.data();
    const double pu = pu_, pm = pm_, pd = pd_;
    for (int j = 0; j < ny_; ++j) {
      const double m = e * Jm[j] - y[j] * mm;
      const double a = g * (e * Ju[j] - y[j] * mu - m);
      const double b = g * (e * Jd[j] - y[j] * md - m);
      C[j] = m + ig * flog(pm + pu * fexp(a) + pd * fexp(b));
    }
    double* __restrict J = row(cur_, k);
    if (i % refine_ != 0) {  // not a trading date: just carry the position
      for (int j = 0; j < ny_; ++j) J[j] = C[j];
      return;
    }
    const double cost = p_.lambda * S;
    double lo, hi, Clo, Chi;
    crossing(C, -cost, lo, Clo);
    crossing(C, +cost, hi, Chi);
    out.lo[size_t(i / refine_) * nx_ + k] = lo;
    out.hi[size_t(i / refine_) * nx_ + k] = hi;
    for (int j = 0; j < ny_; ++j) {
      const double buy = Clo + cost * (lo - y[j]), sell = Chi + cost * (y[j] - hi);
      J[j] = y[j] < lo ? buy : (y[j] > hi ? sell : C[j]);
    }
  }

  Params p_;
  int nt_, refine_, nx_, ny_, half_, zero_;
  double dt_, h_, dy_, pu_, pm_, pd_;
  std::vector<double> y_, next_, cur_;
};

}  // namespace dh
