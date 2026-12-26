// One independent xoshiro256+ stream per path, stored as structure-of-arrays.
//
// Path i is seeded only by (seed, i). Results are therefore identical for any
// thread count, every strategy sees the same market (common random numbers),
// and any single path can be replayed on its own.
#pragma once
#include "fastmath.hpp"

namespace dh {

inline constexpr int kBlock = 256;  // paths advanced together

inline uint64_t splitmix64(uint64_t& s) {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

class BlockRng {
 public:
  BlockRng(uint64_t seed, uint64_t first_path) {
    for (int j = 0; j < kBlock; ++j) {
      uint64_t a = seed, b = first_path + uint64_t(j);
      uint64_t s = splitmix64(a) ^ (splitmix64(b) * 0xd1342543de82ef95ULL);
      s0_[j] = splitmix64(s);
      s1_[j] = splitmix64(s);
      s2_[j] = splitmix64(s);
      s3_[j] = splitmix64(s);
    }
  }

  // Uniform on [0, 1) from the top 52 bits (the low bits of xoshiro+ are weak).
  void uniform(double* __restrict u) {
    for (int j = 0; j < kBlock; ++j) {
      const uint64_t r = s0_[j] + s3_[j];
      const uint64_t t = s1_[j] << 17;
      s2_[j] ^= s0_[j];
      s3_[j] ^= s1_[j];
      s1_[j] ^= s2_[j];
      s0_[j] ^= s3_[j];
      s2_[j] ^= t;
      s3_[j] = (s3_[j] << 45) | (s3_[j] >> 19);
      u[j] = std::bit_cast<double>((r >> 12) | 0x3ff0000000000000ULL) - 1.0;
    }
  }

  // Box-Muller makes normals in pairs; the second of each pair is kept.
  void normal(double* __restrict z) {
    if (have_spare_) {
      for (int j = 0; j < kBlock; ++j) z[j] = spare_[j];
      have_spare_ = false;
      return;
    }
    alignas(64) double u[kBlock], v[kBlock];
    uniform(u);
    uniform(v);
    for (int j = 0; j < kBlock; ++j) {
      const double rad = std::sqrt(-2.0 * flog(1.0 - u[j]));
      double s, c;
      fsincos2pi(v[j], s, c);
      z[j] = rad * c;
      spare_[j] = rad * s;
    }
    have_spare_ = true;
  }

 private:
  alignas(64) uint64_t s0_[kBlock], s1_[kBlock], s2_[kBlock], s3_[kBlock];
  alignas(64) double spare_[kBlock];
  bool have_spare_ = false;
};

}  // namespace dh
