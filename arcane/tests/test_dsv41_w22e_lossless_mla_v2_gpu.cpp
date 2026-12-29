// Wave-22E Track C: gate for Dsv41LosslessMlaH16V2Kernel<24> in xe2_dsv41_lossless_mla_fast.hpp.
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dsv41_attn.hpp"
#endif
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_mla_fast.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef B70_SHARED_HOST_ONLY
int main() {
    using namespace b70::dsv41_attn;
    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            std::exit(1);
        }
    };
    size_t checks = 0;
    auto req = [&](bool ok, const char* msg) { ++checks; check(ok, msg); };
    unsetenv("B70_DSV41_LOSSLESS_MLA_W22E");
    req(lossless_mla_w22e_enabled(b70::kernel_plan::dsv41_plan()), "w22e env unset -> true");
    setenv("B70_DSV41_LOSSLESS_MLA_W22E", "0", 1);
    req(!lossless_mla_w22e_enabled(b70::kernel_plan::dsv41_plan()), "w22e env 0 -> false");
    setenv("B70_DSV41_LOSSLESS_MLA_W22E", "1", 1);
    req(lossless_mla_w22e_enabled(b70::kernel_plan::dsv41_plan()), "w22e env 1 -> true");
    unsetenv("B70_DSV41_LOSSLESS_MLA_W22E");
    alignas(16) unsigned char qbuf[16]{};
    alignas(16) unsigned char cbuf[16]{};
    req(!try_launch_attend_and_update_window_lossless_fast(
            *reinterpret_cast<sycl::queue*>(qbuf), *reinterpret_cast<RawWindowCache*>(cbuf), nullptr, nullptr,
            nullptr, nullptr, nullptr, 512, 0, 32, 2, nullptr, nullptr, true),
        "host stub returns false");
    std::printf("CPU W22E MLA host checks=%zu failures=0\n", checks);
    return 0;
}
#else

namespace {
using namespace b70::dsv41_attn;
constexpr size_t kRingHalfs = size_t(kSwa) * kHeadDim;
constexpr size_t kMaxOut = size_t(512) * kHeads * kHeadDim;

void require_ok(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
uint32_t xorshift(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
float random_float(uint32_t& s, float scale) { return float(int32_t(xorshift(s) >> 8) - 8388608) * (scale / 8388608.0f); }
float edge_float(size_t i, float v) {
    if (i % 509 == 0) return -0.0f;
    if (i % 521 == 0) return std::numeric_limits<float>::denorm_min();
    if (i % 523 == 0) return -std::numeric_limits<float>::denorm_min();
    return v;
}

template <class T>
struct DevBuf {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& q_, size_t count) : q(q_), n(count) {
        p = sycl::aligned_alloc_device<T>(64, std::max<size_t>(1, count), q);
        if (!p) throw std::bad_alloc();
    }
    ~DevBuf() { if (p) sycl::free(p, q); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> read(size_t count) const {
        q.wait_and_throw();
        std::vector<T> h(count);
        if (count) q.memcpy(h.data(), p, count * sizeof(T)).wait();
        return h;
    }
};

template <class T>
void exact(const std::vector<T>& want, const std::vector<T>& got, const std::string& what) {
    require_ok(want.size() == got.size(), what + " size mismatch");
    if (!want.empty() && std::memcmp(want.data(), got.data(), want.size() * sizeof(T)) != 0)
        throw std::runtime_error(what + " memcmp != 0");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || std::string(argv[1]) != "--gpu")
        throw std::runtime_error("usage: test_dsv41_w22e_lossless_mla_v2_gpu --gpu");
    const sycl::device dev{sycl::gpu_selector_v};
    require_ok(dev.get_backend() == sycl::backend::ext_oneapi_level_zero &&
               dev.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
               "expected B70 Level Zero device");
    sycl::queue q(dev, sycl::property::queue::in_order{});

    DevBuf<float> query(q, kMaxOut), kv(q, size_t(512) * kHeadDim), sinks(q, kHeads);
    DevBuf<float> out_ref(q, kMaxOut), out_fast(q, kMaxOut);
    DevBuf<sycl::half> comp(q, size_t(4608) * kCompRowHalfs), initial(q, kRingHalfs);
    DevBuf<sycl::half> ring_ref(q, kRingHalfs), ring_fast(q, kRingHalfs);
    DevBuf<sycl::half> scratch_ref(q, size_t(512 + kSwa) * kHeadDim), scratch_fast(q, size_t(512 + kSwa) * kHeadDim);
    DevBuf<int32_t> topk(q, size_t(512) * kTopK);

    uint32_t state = 0x22eu;
    std::vector<sycl::half> init_h(kRingHalfs);
    for (size_t i = 0; i < init_h.size(); ++i) init_h[i] = sycl::half(edge_float(i, random_float(state, 2.0f)));
    q.memcpy(initial.p, init_h.data(), init_h.size() * sizeof(sycl::half)).wait();
    std::vector<float> s(kHeads);
    for (size_t i = 0; i < s.size(); ++i) s[i] = edge_float(i, random_float(state, 4.0f));
    q.memcpy(sinks.p, s.data(), s.size() * sizeof(float)).wait();

    size_t cases = 0, exact_cases = 0, out_vals = 0;
    for (int M : {16, 24, 32, 256, 512}) {
        for (int ratio : {0, 1, 2}) {
            for (int k_sel : {0, 256, 512}) {
                const int pos0 = 4096;
                const int selected = ratio ? k_sel : 0;
                const int n_comp = selected ? (pos0 + M) / ratio : 0;
                const size_t out_n = size_t(M) * kHeads * kHeadDim;
                std::vector<float> f(out_n);
                for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 0.375f));
                q.memcpy(query.p, f.data(), out_n * sizeof(float)).wait();
                f.resize(size_t(M) * kHeadDim);
                for (size_t i = 0; i < f.size(); ++i) f[i] = edge_float(i, random_float(state, 1.5f));
                q.memcpy(kv.p, f.data(), f.size() * sizeof(float)).wait();
                std::vector<sycl::half> ch(size_t(n_comp) * kCompRowHalfs);
                for (size_t i = 0; i < ch.size(); ++i) ch[i] = sycl::half(edge_float(i, random_float(state, 1.5f)));
                if (!ch.empty()) q.memcpy(comp.p, ch.data(), ch.size() * sizeof(sycl::half)).wait();
                std::vector<int32_t> ids(size_t(M) * selected);
                for (int m = 0; m < M; ++m) {
                    const int visible = ratio ? (pos0 + m + 1) / ratio : 0;
                    for (int j = 0; j < selected; ++j)
                        ids[size_t(m) * selected + j] = (j & 3) == 2 ? -1 : (visible ? int(uint32_t(j * 37 + m * 11) % uint32_t(visible)) : -1);
                }
                if (!ids.empty()) q.memcpy(topk.p, ids.data(), ids.size() * sizeof(int32_t)).wait();
                const sycl::half* comp_p = ratio ? comp.p : nullptr;
                const int32_t* topk_p = ratio ? topk.p : nullptr;

                q.memcpy(ring_ref.p, initial.p, kRingHalfs * sizeof(sycl::half));
                RawWindowCache rcache{ring_ref.p, kRingHalfs * sizeof(sycl::half)};
                attend_and_update_window(q, rcache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, M, ratio,
                                         scratch_ref.p, out_ref.p, true);
                const auto want_out = out_ref.read(out_n);
                const auto want_ring = ring_ref.read(kRingHalfs);

                setenv("B70_DSV41_LOSSLESS_MLA_W22B", "1", 1);
                setenv("B70_DSV41_LOSSLESS_MLA_W22E", "1", 1);
                q.memcpy(ring_fast.p, initial.p, kRingHalfs * sizeof(sycl::half));
                RawWindowCache fcache{ring_fast.p, kRingHalfs * sizeof(sycl::half)};
                const bool launched = try_launch_attend_and_update_window_lossless_fast(
                    q, fcache, query.p, kv.p, sinks.p, comp_p, topk_p, k_sel, pos0, M, ratio, scratch_fast.p,
                    out_fast.p, true, b70::kernel_plan::dsv41_plan());
                require_ok(launched, "try_launch must succeed for M>=16 with W22E=1");
                exact(want_out, out_fast.read(out_n), "W22E out M=" + std::to_string(M));
                exact(want_ring, ring_fast.read(kRingHalfs), "W22E ring M=" + std::to_string(M));
                ++cases;
                ++exact_cases;
                out_vals += out_n;
            }
        }
    }
    std::printf("GPU_W22E_MLA_V2_PASS cases=%zu exact=%zu out_vals=%zu memcmp=0\n", cases, exact_cases, out_vals);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#endif
