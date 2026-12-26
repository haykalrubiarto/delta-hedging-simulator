// Branch-free exp / log / sincos / normal CDF.
//
// libm calls cannot be auto-vectorised, and they dominate a hedging loop (one
// exp and one CDF per path per step). These versions have no branches or
// lookups, so the compiler turns a plain `for` over them into SIMD code on
// NEON, AVX and wasm-simd128 alike. Accuracy is checked against SciPy in
// tests/test_pricing.py.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>

namespace dh {

inline constexpr double kMagic = 0x1.8p52;  // adding this rounds to an integer
inline constexpr double kLn2Hi = 0x1.62e42fee00000p-1;
inline constexpr double kLn2Lo = 0x1.a39ef35793c76p-33;
inline constexpr double kTwoPi = 6.283185307179586;
inline constexpr double kInvSqrt2Pi = 0.3989422804014327;

inline double min_(double a, double b) { return a < b ? a : b; }
inline double max_(double a, double b) { return a > b ? a : b; }

// e^x = 2^n * e^r with |r| <= ln2/2, and a Taylor polynomial for e^r.
inline double fexp(double x) {
  x = min_(709.0, max_(-708.0, x));  // this order lets NaN through
  const double k = x * 1.4426950408889634 + kMagic;
  const double n = k - kMagic;
  const double r = (x - n * kLn2Hi) - n * kLn2Lo;
  double p = 1.0 / 479001600.0;
  p = p * r + 1.0 / 39916800.0;
  p = p * r + 1.0 / 3628800.0;
  p = p * r + 1.0 / 362880.0;
  p = p * r + 1.0 / 40320.0;
  p = p * r + 1.0 / 5040.0;
  p = p * r + 1.0 / 720.0;
  p = p * r + 1.0 / 120.0;
  p = p * r + 1.0 / 24.0;
  p = p * r + 1.0 / 6.0;
  p = p * r + 0.5;
  p = p * r + 1.0;
  p = p * r + 1.0;
  const uint64_t two_n = (std::bit_cast<uint64_t>(k) + 1023u) << 52;
  return p * std::bit_cast<double>(two_n);
}

// log x for positive normal x: split off the exponent, then 2*atanh(s).
inline double flog(double x) {
  const uint64_t b = std::bit_cast<uint64_t>(x);
  // Shift so the mantissa lands in [sqrt(1/2), sqrt(2)).
  const uint64_t t = b - 0x3fe6a09e667f3bcdULL;
  const uint64_t e = (t >> 52) ^ 0x800u;  // biased by 2048 to stay unsigned
  const double n = std::bit_cast<double>(e | 0x4330000000000000ULL) - (0x1p52 + 2048.0);
  const double m = std::bit_cast<double>(b - ((t >> 52) << 52));
  const double s = (m - 1.0) / (m + 1.0);
  const double z = s * s;
  double p = 1.0 / 21.0;
  p = p * z + 1.0 / 19.0;
  p = p * z + 1.0 / 17.0;
  p = p * z + 1.0 / 15.0;
  p = p * z + 1.0 / 13.0;
  p = p * z + 1.0 / 11.0;
  p = p * z + 1.0 / 9.0;
  p = p * z + 1.0 / 7.0;
  p = p * z + 1.0 / 5.0;
  p = p * z + 1.0 / 3.0;
  return n * kLn2Hi + (2.0 * s + (2.0 * s * z * p + n * kLn2Lo));
}

// sin and cos of 2*pi*u for u in [0, 1).
inline void fsincos2pi(double u, double& sn, double& cs) {
  const double k = u * 4.0 + kMagic;
  const uint64_t q = std::bit_cast<uint64_t>(k);
  const double r = (u - (k - kMagic) * 0.25) * kTwoPi;  // |r| <= pi/4
  const double z = r * r;
  double s = 1.0 / 355687428096000.0;
  s = s * z - 1.0 / 1307674368000.0;
  s = s * z + 1.0 / 6227020800.0;
  s = s * z - 1.0 / 39916800.0;
  s = s * z + 1.0 / 362880.0;
  s = s * z - 1.0 / 5040.0;
  s = s * z + 1.0 / 120.0;
  s = s * z - 1.0 / 6.0;
  s = r + r * z * s;
  double c = 1.0 / 20922789888000.0;
  c = c * z - 1.0 / 87178291200.0;
  c = c * z + 1.0 / 479001600.0;
  c = c * z - 1.0 / 3628800.0;
  c = c * z + 1.0 / 40320.0;
  c = c * z - 1.0 / 720.0;
  c = c * z + 1.0 / 24.0;
  c = c * z - 0.5;
  c = 1.0 + z * c;
  // Rotate by the quadrant: swap on odd q, then flip signs via the sign bit.
  const uint64_t odd = 0 - (q & 1);
  const uint64_t sb = std::bit_cast<uint64_t>(s), cb = std::bit_cast<uint64_t>(c);
  const uint64_t s2 = (sb & ~odd) | (cb & odd);
  const uint64_t c2 = (cb & ~odd) | (sb & odd);
  sn = std::bit_cast<double>(s2 ^ ((q & 2) << 62));
  cs = std::bit_cast<double>(c2 ^ (((q + 1) & 2) << 62));
}

inline double fpdf(double x) { return kInvSqrt2Pi * fexp(-0.5 * x * x); }

// Normal CDF: Hart's rational approximation (as given by West, 2005).
inline double fcdf(double x) {
  const double a = min_(37.0, std::fabs(x));  // this order lets NaN through
  double p = 3.52624965998911e-02;
  p = p * a + 0.700383064443688;
  p = p * a + 6.37396220353165;
  p = p * a + 33.912866078383;
  p = p * a + 112.079291497871;
  p = p * a + 221.213596169931;
  p = p * a + 220.206867912376;
  double q = 8.83883476483184e-02;
  q = q * a + 1.75566716318264;
  q = q * a + 16.064177579207;
  q = q * a + 86.7807322029461;
  q = q * a + 296.564248779674;
  q = q * a + 637.333633378831;
  q = q * a + 793.826512519948;
  q = q * a + 440.413735824752;
  const double tail = fexp(-0.5 * a * a) * p / q;
  return x > 0.0 ? 1.0 - tail : tail;
}

}  // namespace dh
