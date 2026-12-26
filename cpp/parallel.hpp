#pragma once
#include <algorithm>
#include <atomic>
#if !defined(__wasm__)
#include <thread>
#include <vector>
#endif

namespace dh {

inline int hardware_threads() {
#if defined(__wasm__)
  return 1;
#else
  return std::max(1u, std::thread::hardware_concurrency());
#endif
}

// Calls fn(i) for i in [0, n). Work is handed out dynamically, which matters on
// chips with both fast and slow cores.
template <class F>
void parallel_for(long n, int threads, F&& fn) {
  if (threads <= 0) threads = hardware_threads();
  threads = int(std::min<long>(threads, n));
#if !defined(__wasm__)
  if (threads > 1) {
    std::atomic<long> next{0};
    auto work = [&] {
      for (long i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) fn(i);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    return;
  }
#endif
  for (long i = 0; i < n; ++i) fn(i);
}

}  // namespace dh
