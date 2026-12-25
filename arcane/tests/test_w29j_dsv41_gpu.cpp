// Wave-29J (Card 4): the 16-byte FP16 wire combine (B70_DSV41_EP_VEC8_COMBINE) against the Vec4 one, and dual_qkv in teams of
// 8 row tiles at 129..256 rows (B70_DSV41_DUAL_QKV_M256) against 16, bit for bit.  Modes: gate (default) | abba (cold DRAM).
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
// The rank buffers are local to one card, so abba does not cover PCIe peer reads.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include "deepseek41_q6k5k_int8_fast.hpp"
#include "dsv41_ep.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
namespace ep = b70::dsv41_ep;
namespace i8 = b70::dsv41_q8p_int8;
namespace q6 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;
namespace {
constexpr int K = ep::kTopK, L = 4;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    template <class T> T* noise(size_t n, uint32_t seed, float scale) {
        T* p = get<T>(n);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            uint32_t x = uint32_t(i) * 0x9E3779B9u ^ seed;
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            p[i] = T((float(x & 0xffffff) / 8388608.f - 1.f) * scale * float(1u << (x >> 29)));
        });
        return p;
    }
    bool same(const float* a, const float* b, size_t n) {
        q.wait_and_throw();
        std::vector<uint32_t> x(n), y(n);
        q.memcpy(x.data(), a, n * 4).wait();
        q.memcpy(y.data(), b, n * 4).wait();
        // Not vacuous: some value is nonzero and none is Inf or NaN.
        return x == y && std::any_of(x.begin(), x.end(), [](uint32_t u) { return (u << 1) != 0; }) &&
               std::none_of(x.begin(), x.end(), [](uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u; });
    }
};
// Random routes: rows of a rank in slot order, one in `hole` slots empty (0: none).
std::vector<uint16_t> routes(int M, int topk, int hole, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<uint16_t> m(size_t(M) * topk);
    uint16_t n[6] = {};
    for (auto& e : m) {
        if (hole && int(g() % unsigned(hole)) == 0) { e = ep::kEmptyDirectSlot; continue; }
        const unsigned r = g() % 6;
        e = uint16_t(n[r]++ << 3 | r);
    }
    return m;
}
struct Combine {
    const hf* p[6];
    const float* sh;
    uint16_t* dmap;
    int M, D;
    std::vector<uint16_t> map;
    template <int TopK> void run(sycl::queue& q, float* out, bool ptr, bool v8) const {
        if (ptr) {
            ep::launch_direct_combine_ptr<TopK, true>(q, p[0], p[1], p[2], p[3], p[4], p[5], sh, out, dmap, map.data(), M, D, 512, true, nullptr, v8);
        } else if (M * TopK <= 96) {
            inline_map<TopK, ep::EpDirectSlotMap96>(q, out, v8);
        } else {
            inline_map<TopK, ep::EpDirectSlotMap192>(q, out, v8);
        }
    }
    template <int TopK, class S> void inline_map(sycl::queue& q, float* out, bool v8) const {
        S s{};
        for (size_t i = 0; i < map.size(); ++i) s.set(int(i), map[i]);
        ep::launch_direct_combine<TopK, true, S>(q, p[0], p[1], p[2], p[3], p[4], p[5], sh, out, s, M, D, nullptr, v8);
    }
};
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") throw std::invalid_argument("unknown mode: " + mode);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    Rig r{q, {}};
    constexpr int E = i8::kEmbd, Q = i8::kQLora, V = i8::kKv, MX = 512;
    constexpr size_t EV = (96u << 20) / 4;
    uint32_t *ev = r.get<uint32_t>(EV), *sink = r.get<uint32_t>(16);
    q.memset(ev, 0, EV * 4).wait();
    using Fn = std::function<void(int)>;   // argument: layer
    const auto us = [&](const Fn& f) {     // read-only eviction, then L layers with buffers of their own
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t j = i[0]; j < EV / 16; j += 4096) s += ev[j * 16]; if (s == 0x12345678u) *sink = s; }).wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < L; ++l) f(l);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
    };
    const auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const auto abba = [&](const std::string& what, const Fn& a, const Fn& b) {
        std::vector<double> x, y;
        for (int k = 0; k < 6; ++k) us(a), us(b);
        for (int k = 0; k < 25; ++k) { x.push_back(us(a)); y.push_back(us(b)); y.push_back(us(b)); x.push_back(us(a)); }
        const double ma = med(x), mb = med(y);
        printf("%-44s %8.1f -> %8.1f us  %.3fx  (p25 %.3fx p75 %.3fx)\n", what.c_str(), ma, mb, ma / mb,
               x[x.size() / 4] / y[y.size() / 4], x[x.size() * 3 / 4] / y[y.size() * 3 / 4]);
        fflush(stdout);
    };

    if (mode == "gate") {
        std::vector<const hf*> w;
        for (uint32_t k = 0; k < 6; ++k) w.push_back(r.noise<hf>(size_t(MX) * K * E / 4 + 64, 100 + k, 1.f));
        auto* sh = r.noise<float>(size_t(MX) * E + 16, 7, .1f);
        auto *y4 = r.get<float>(size_t(MX) * E + 16), *y8 = r.get<float>(size_t(MX) * E + 16);
        auto* dmap = r.get<uint16_t>(size_t(MX) * K);
        // ofs: which pointer leaves 16-byte alignment. 0 none, 1 a rank by 8 B (Vec4), 2 a rank by 2 B (scalar), 3 out, 4 shexp by 4 B.
        const auto one = [&]<int T>(int M, int D, bool has, int hole, int ofs) {
            Combine c{{}, has ? sh + (ofs == 4) : nullptr, dmap, M, D, routes(M, T, hole, uint32_t(M * 31 + D + hole))};
            for (size_t k = 0; k < 6; ++k) c.p[k] = w[k] + (k == 2 ? (ofs == 1 ? 4 : ofs == 2 ? 1 : 0) : 0);
            q.wait_and_throw();   // NEO 26.44: drain prior noise kernels before pageable upload
            q.memcpy(dmap, c.map.data(), c.map.size() * 2).wait();
            float *a = y4 + (ofs == 3), *b = y8 + (ofs == 3);
            for (bool ptr : {false, true}) {
                if (!ptr && M * T > 192) continue;
                q.memset(y4, 0x5a, (size_t(M) * D + 16) * 4); q.memset(y8, 0x5a, (size_t(M) * D + 16) * 4);
                q.memset(a, 0x11, size_t(M) * D * 4); q.memset(b, 0x22, size_t(M) * D * 4);
                c.run<T>(q, a, ptr, false);
                c.run<T>(q, b, ptr, true);
                // The whole buffers, so that a write past M * D shows too.
                check(r.same(y4, y8, size_t(M) * D + 16), "combine top" + std::to_string(T) + (ptr ? " ptr" : " inline") + " M=" + std::to_string(M) +
                      " D=" + std::to_string(D) + " shexp=" + std::to_string(has) + " hole=" + std::to_string(hole) + " ofs=" + std::to_string(ofs));
            }
        };
        for (int M : {1, 3, 6, 16, 32, 33, 128, 512})
            for (int D : {5120, 256, 192, 100})   // 192 / 8 is not whole sub-groups, 100 is not a multiple of 8
                for (bool has : {false, true})
                    for (int hole : {0, 4})
                        for (int ofs = 0; ofs < 5; ++ofs)
                            if (ofs != 4 || has) {
                                one.operator()<K>(M, D, has, hole, ofs);
                                if (M <= 32) one.operator()<ep::kDsparkTopK>(M, D, has, hole, ofs);
                            }
        // The comparison itself: one flipped bit must show.
        q.memcpy(y8, y4, 1024 * 4);
        check(r.same(y4, y8, 1024), "control: equal");
        q.single_task([=] { y8[777] = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(y8[777]) ^ 1u); });
        check(!r.same(y4, y8, 1024), "control: one bit");
        printf("combine: %d cases, %d failed\n", cases, fails);
    }

    // Both formats read any bytes as weights; the FP16 scales get small finite values. The rounded rows are shared.
    struct Fmt { const char* name; std::vector<uint8_t*> wq, wkv; bool q6k; };
    std::vector<Fmt> fmts{{"Q8_0_P", {}, {}, false}, {"Q6_K", {}, {}, true}};
    const auto weights = [&](int N, bool q6k, uint32_t seed) {
        const size_t n = q6k ? q6::weight_bytes<q6::Q6>(N, E) : size_t(N) * E / 32 * 34;
        auto* p = r.get<uint8_t>(n);
        q.parallel_for(sycl::range<1>(n / 2), [=](sycl::id<1> i) {
            // Any half here is finite and small: exponent bits limited, sign and mantissa random.
            uint32_t x = uint32_t(i) * 0x9E3779B9u ^ seed; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            const uint16_t v = uint16_t((x & 0x83ffu) | (((x >> 10) % 12u + 1u) << 10));
            std::memcpy(p + i[0] * 2, &v, 2);
        });
        return p;
    };
    const int nl = mode == "gate" ? 1 : L;
    for (auto& f : fmts)
        for (int l = 0; l < nl; ++l) f.wq.push_back(weights(Q, f.q6k, 20 + l)), f.wkv.push_back(weights(V, f.q6k, 30 + l));
    auto* x = r.noise<float>(size_t(256) * E, 5, 1.f);
    float *yq[2], *yv[2];
    for (int i = 0; i < 2; ++i) yq[i] = r.get<float>(size_t(256) * Q), yv[i] = r.get<float>(size_t(256) * V);
    const int c0 = cases, f0 = fails;
    for (int M : {129, 160, 192, 224, 256}) {
        const auto rows = i8::rows_at(r.get<uint8_t>(i8::rows_bytes(M, E)), M, E);
        i8::launch_quant(q, i8::FromRows<float>{x}, rows, M, E);
        for (auto& f : fmts) {
            // arm: 0 <16, 2>, 1 <8, 2> as shipped, 2 <8, 2> with 128 K per folding thread (Q6_K)
            const auto run = [&, M, rows](int arm, int l, int o) {
                i8::dual_qkv_m256() = arm != 0;
                q6::unit_stage() = arm == 2 ? 128 : 1;
                const bool ok = f.q6k ? q6::try_dual_qkv_prequant(q, f.wq[size_t(l)], f.wkv[size_t(l)], rows, yq[o], yv[o], M)
                                      : i8::try_dual_qkv_prequant(q, f.wq[size_t(l)], f.wkv[size_t(l)], rows, yq[o], yv[o], M);
                if (!ok) throw std::runtime_error("dual_qkv declined");
            };
            const std::string at = std::string("dual_qkv ") + f.name + " M=" + std::to_string(M);
            for (int arm = 1; arm <= (f.q6k ? 2 : 1); ++arm) {
                const std::string what = at + (arm == 2 ? " <8,2> SK128" : " <8,2>");
                if (mode == "gate") {
                    for (int o = 0; o < 2; ++o) q.memset(yq[o], 0x11 * (o + 1), size_t(M) * Q * 4), q.memset(yv[o], 0x11 * (o + 1), size_t(M) * V * 4);
                    run(0, 0, 0); run(arm, 0, 1);
                    check(r.same(yq[0], yq[1], size_t(M) * Q) && r.same(yv[0], yv[1], size_t(M) * V), what);
                } else {
                    abba(what, [&](int l) { run(0, l, 0); }, [&](int l) { run(arm, l, 0); });
                }
            }
        }
    }
    if (mode == "gate") printf("dual_qkv: %d cases, %d failed\n", cases - c0, fails - f0);
    if (mode == "abba") {
        for (int M : {6, 32, 128, 512}) {
            Rig b{q, {}};
            std::vector<Combine> c;
            std::vector<float*> out;
            for (int l = 0; l < L; ++l) {
                Combine o{{}, b.noise<float>(size_t(M) * E, 7, .1f), b.get<uint16_t>(size_t(M) * K), M, E, routes(M, K, 0, uint32_t(l + M))};
                uint16_t top = 0;
                for (uint16_t e : o.map) top = std::max(top, uint16_t(e >> 3));
                for (uint32_t k = 0; k < 6; ++k) o.p[k] = b.noise<hf>((size_t(top) + 1) * E, k + 50, 1.f);
                q.wait_and_throw();   // NEO 26.44: drain prior noise kernels before pageable upload
                q.memcpy(o.dmap, o.map.data(), o.map.size() * 2).wait();
                c.push_back(o);
                out.push_back(b.get<float>(size_t(M) * E));
            }
            for (bool ptr : {false, true}) {
                if (!ptr && M * K > 192) continue;
                abba("combine " + std::string(ptr ? "ptr" : "inline") + " M=" + std::to_string(M),
                     [&](int l) { c[size_t(l)].run<K>(q, out[size_t(l)], ptr, false); },
                     [&](int l) { c[size_t(l)].run<K>(q, out[size_t(l)], ptr, true); });
            }
        }
        return 0;
    }
    printf("%s w29j: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
