#include "abl10.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using namespace b70;
struct Bufs { float *Q,*K,*V,*g,*b,*st,*out; };
template <class F> double timeit(sycl::queue& q, F&& f) {
  double best = 1e30;
  for (int rep = 0; rep < 4; ++rep) {
    std::vector<sycl::event> ev; f(ev); q.wait();
    if (rep == 0) continue;
    double t0 = ev.front().get_profiling_info<sycl::info::event_profiling::command_start>();
    double t1 = ev.back().get_profiling_info<sycl::info::event_profiling::command_end>();
    best = std::min(best, (t1 - t0) * 1e-6);
  }
  return best;
}
int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const int ABLSEL = argc > 1 ? atoi(argv[1]) : -1;
  sycl::device dev{sycl::gpu_selector_v}; sycl::context ctx{dev};
  sycl::queue q{ctx, dev, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}}};
  const int M = 2048, H_k = 16, H_v = 32, nch = M / 16;
  std::vector<Bufs> L(30); std::vector<uint8_t*> scr(30);
  std::vector<float> h(std::max(size_t(M) * 32 * 128, size_t(32) * 128 * 128));
  unsigned x = 12345; auto rnd = [&]() { x = x * 1664525u + 1013904223u; return (x >> 8) * (1.0f / 16777216.0f); };
  for (int l = 0; l < 30; ++l) { auto& b = L[l];
    auto al = [&](size_t n) { return sycl::malloc_device<float>(n, q); };
    b = {al(size_t(M)*H_k*128), al(size_t(M)*H_k*128), al(size_t(M)*H_v*128), al(size_t(M)*H_v), al(size_t(M)*H_v), al(size_t(H_v)*128*128), al(size_t(M)*H_v*128)};
    for (size_t i = 0; i < size_t(M)*H_k*128; ++i) h[i] = (rnd()-0.5f)*0.15f; q.memcpy(b.Q, h.data(), size_t(M)*H_k*128*4).wait();
    for (size_t i = 0; i < size_t(M)*H_k*128; ++i) h[i] = (rnd()-0.5f)*0.15f; q.memcpy(b.K, h.data(), size_t(M)*H_k*128*4).wait();
    for (size_t i = 0; i < size_t(M)*H_v*128; ++i) h[i] = (rnd()-0.5f)*2.f; q.memcpy(b.V, h.data(), size_t(M)*H_v*128*4).wait();
    for (size_t i = 0; i < size_t(M)*H_v; ++i) h[i] = -0.5f*rnd(); q.memcpy(b.g, h.data(), size_t(M)*H_v*4).wait();
    for (size_t i = 0; i < size_t(M)*H_v; ++i) h[i] = rnd(); q.memcpy(b.b, h.data(), size_t(M)*H_v*4).wait();
    for (size_t i = 0; i < size_t(H_v)*128*128; ++i) h[i] = (rnd()-0.5f); q.memcpy(b.st, h.data(), size_t(H_v)*128*128*4).wait();
    q.memset(b.out, 0, size_t(M)*H_v*128*4).wait();
    scr[l] = sycl::malloc_device<uint8_t>(size_t(nch) * H_v * gdnx_detail::ITEM_BYTES, q);
    using KA = GdnXmxChunkPrepKernel<1>;
    const int n_items = nch * H_v;
    q.parallel_for(sycl::nd_range<1>(size_t((n_items + 15) / 16) * 16, 16), KA{b.Q, b.K, b.g, b.b, scr[l], M, H_k, H_v, 0, 2, n_items, 0.0883883f}).wait();
  }
  auto RB = [&](auto abl_c) {
    constexpr int A = decltype(abl_c)::value;
    using KB = GdnXmxSeqKernel<16, 1, A>;
    return timeit(q, [&](std::vector<sycl::event>& ev) {
      for (int l = 0; l < 30; ++l) { auto& b = L[l];
        ev.push_back(q.parallel_for(sycl::nd_range<1>(size_t(H_v) * KB::WPH * KB::NT, KB::NT),
          KB{b.Q, b.K, b.V, scr[l], b.st, b.st, b.out, M, H_k, H_v, 0, 2, 0.0883883f})); }
    });
  };
  #define T(a, name) if (ABLSEL < 0 || ABLSEL == a) printf("  B fp16x3 %-34s %.3f\n", name, RB(std::integral_constant<int, a>{}));
  printf("P2048 H_v=32, kernel B only, 30 layers (ms)\n");
  T(0, "full");
  T(32, "no W^T FMA sum");
  T(64, "no U^T FMA sum");
  T(96, "no W^T, no U^T sums");
  T(1, "no K-side build");
  T(2, "no Q/V-side build");
  T(3, "no build at all");
  T(16, "no prefetch");
  T(4, "no finish (xmx)");
  T(8, "no start (xmx)");
  T(12, "no xmx at all");
  T(15, "barriers only (+prefetch)");
  T(31, "barriers only");
  T(128, "builders read chunk 0 only (L1 hits)");
  T(144, "builders chunk 0, no prefetch");
  T(132, "builders chunk 0, no finish");
  return 0;
}
