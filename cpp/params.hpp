#pragma once

namespace dh {

enum World { kGbm = 0, kHeston = 1, kMerton = 2 };

enum Policy {
  kUnhedged = 0,
  kFixedTime = 1,  // trade to the BS delta every `every` steps
  kLeland = 2,     // same clock, delta computed at Leland's cost-adjusted vol
  kDeltaBand = 3,  // trade only when more than `width` shares away from delta
  kWhalleyWilmott = 4,  // band from the small-cost asymptotics, scaled by `width`
  kOptimal = 5,    // band from the numerical control problem (optimal.hpp)
  kRecentred = 6,  // Whalley-Wilmott band around a cost-adjusted delta
  kCorrected = 7,  // kRecentred, with the band narrowed for discrete monitoring
};

// Every field is a double so the struct is trivially a float64 array for the
// Python (ctypes) and JavaScript (Float64Array) callers. Keep the three in
// sync: python/deltahedge/engine.py and web/engine.js list the same names.
struct Params {
  // Contract. position: -1 = we sold the option, +1 = we bought it.
  double S0, K, T, r, is_call, position;
  // What the hedger believes: sets the premium, the deltas and the bands.
  double sigma_h;
  // What the market actually does.
  double world, mu, sigma;
  double v0, kappa, theta, xi, rho;             // Heston
  double jump_rate, jump_mean, jump_std;        // Merton
  // Frictions and preferences. lambda: cost per dollar traded. gamma: absolute
  // risk aversion, per dollar.
  double lambda, gamma;
  // Hedging rule.
  double policy, every, width;
  // Simulation.
  double steps, paths, seed, threads;
};

struct Summary {
  double mean, std, se;    // of discounted P&L
  double ce;               // certainty equivalent: (1/g) log E[exp(-g * P&L)]
  double var95, cvar95;    // losses, reported as positive numbers
  double skew;
  double mean_cost, mean_trades, mean_turnover;
};

}  // namespace dh
