#pragma once
#include <cmath>
#include "fastmath.hpp"

namespace dh {

struct BsResult {
  double price, delta, gamma, vega, theta;
};

inline double norm_cdf(double x) { return 0.5 * std::erfc(-x * 0.7071067811865476); }
inline double norm_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }

inline BsResult black_scholes(double S, double K, double T, double r, double sigma, bool call) {
  const double w = call ? 1.0 : -1.0;
  if (T <= 0.0 || sigma <= 0.0) {
    // Nothing random is left: the option is a forward if it is in the money, else worthless.
    const double pv = K * std::exp(-r * std::max(T, 0.0)), fwd = w * (S - pv);
    const double n = fwd > 0.0 ? 1.0 : (fwd < 0.0 ? 0.0 : 0.5);  // limit of N(d1) and N(d2)
    return {std::max(fwd, 0.0), w * n, 0.0, 0.0, -w * r * pv * n};
  }
  const double sq = sigma * std::sqrt(T), df = std::exp(-r * T);
  const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / sq, d2 = d1 - sq;
  BsResult o;
  o.price = w * (S * norm_cdf(w * d1) - K * df * norm_cdf(w * d2));
  o.delta = w * norm_cdf(w * d1);
  o.gamma = norm_pdf(d1) / (S * sq);
  o.vega = S * norm_pdf(d1) * std::sqrt(T);
  o.theta = -S * norm_pdf(d1) * sigma / (2.0 * std::sqrt(T)) - w * r * K * df * norm_cdf(w * d2);
  return o;
}

// Newton steps, falling back to bisection whenever Newton leaves the bracket.
inline double implied_vol(double price, double S, double K, double T, double r, bool call) {
  double lo = 1e-6, hi = 5.0;
  if (price <= black_scholes(S, K, T, r, lo, call).price ||
      price >= black_scholes(S, K, T, r, hi, call).price)
    return NAN;
  double v = 0.2;
  for (int i = 0; i < 100; ++i) {
    const BsResult b = black_scholes(S, K, T, r, v, call);
    const double diff = b.price - price;
    if (std::fabs(diff) < 1e-12 * S) break;
    (diff > 0 ? hi : lo) = v;
    const double next = v - diff / b.vega;
    v = (next > lo && next < hi) ? next : 0.5 * (lo + hi);
  }
  return v;
}

}  // namespace dh
