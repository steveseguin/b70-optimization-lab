// Muse Glimmer 1.5 on one B70, Wave 2AA: FA2-128 on the Q8_0 KV cache. Wave 2T V2 and Wave 2P against an FP64 reference and FP16.
//   --verify (default)   accuracy, blind rows bit for bit, poison, zero mass, rollback
//   --bench [--rounds n] cold-DRAM ABBA of 13 layers, M=512, 128 MiB flush before every sample
// MUSE_2AA_SWEEP adds the kernel of Wave 2AA, which was measured and not taken. Its --verify FAILs on the error bound: that is a result.
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
#include "../src/models/muse_glimmer_fa2_128.hpp"
#include <cstdio>
int main() {
    std::puts("SKIPPED: needs a B70 (Xe2-HPG)");
    return 0;
}
#else
#include "../src/models/muse_glimmer_fa2_128.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef MUSE_2AA_SWEEP
// ---------------------------------------------------------------------------------------------------------------------
// Wave 2AA, measured and not taken: Wave 2T with a leaner tile where all eight rows see all 32 keys (one mask branch, weights quantized in FP16
// with one step per group instead of one per row and group). It needs 1.12x over V2 at pos=64K and has 1.06x, with a larger error.
// BQ=16 x HD=64 and K/V shared in SLM were NOT built, only bounded: ablations of this tile at M=512, pos=64K (12.09 ms V2, 11.56 ms this one),
// each with one part replaced by a constant, wrong results and all:
//   V loads 11.21   Q codes from SLM 11.17   exp2 11.13   the 8 DPAS of V 10.31 ms
// BQ=16 halves the loads of K and V only. DPAS, conversions and reductions per row stay, and it adds two barriers and an exchange per tile.
// V2 with keys wrapped to 256 so that every load hits the cache: 0.996x. So the loads do not wait for memory.
// Not settled: the ablations without the loads of K, and those with K or V read from SLM, were slower than V2, but variants in those builds
// needed a thread buffer, which costs time itself. One of the four above may have had one too, and would then save more than it shows.
// ---------------------------------------------------------------------------------------------------------------------
namespace b70::muse {
namespace q8s8w {
using q8s8::Cache;
using q8s8::QSteps;
using q8s8::Run;
using q8s8::kGroups;
using q8s8::kQHalf;
inline constexpr int kByRow = 1;                               // the step of a row from its own products, else from the scales alone

template <int N>
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, N> mad(sycl::ext::intel::esimd::simd<float, N> a, sycl::ext::intel::esimd::simd<float, N> b,
                                                         sycl::ext::intel::esimd::simd<float, N> c) SYCL_ESIMD_FUNCTION {
    return sycl::ext::intel::experimental::esimd::fma<float, N>(a, b, c);
}

ESIMD_INLINE void add_rows(sycl::ext::intel::esimd::simd<float, 128>& acc, sycl::ext::intel::esimd::simd<int32_t, 128>& z,
                           const sycl::ext::intel::esimd::simd<float, 8>& step) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) = mad<16>(es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16))),
                                                     es::simd<float, 16>(float(step[r])), acc.template select<16, 1>(r * 16));
}

// Keys k0 .. k0 + 31, all seen by all rows.
template <int ROW, int OPT>
ESIMD_INLINE void tile(Run& run, const QSteps& q_step, uint32_t slm, const Cache& c, int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using hf = sycl::half;
    es::simd<hf, 128> p[2];
    es::simd<float, 8> rel;
    {
        es::simd<float, 256> s = 0.0f;                         // [row][key]
        es::simd<uint64_t, 32> sc = q8s8v2::scales32<ROW>(c.k_sc, c.sc_row, k0, c.last);
        {
            auto bits = sc.template bit_cast_view<uint16_t>();
            const es::simd<uint16_t, 128> mag = bits & uint16_t(0x7fffu);
            if ((mag >= q8s8::kNotFinite).any()) [[unlikely]] {
                es::simd<uint16_t, 128> fixed = bits;
                fixed.merge(uint16_t(0x7e00u), mag == q8s8::kNotFinite);
                bits = fixed;
            }
        }
        #pragma unroll 1
        for (int g = 0; g < kGroups; ++g) {
            const uint32_t at = slm + uint32_t(g) * 2u * kQHalf;
            const es::simd<int8_t, 256> high = es::slm_block_load<int8_t, 256>(at);
            const es::simd<uint8_t, 256> low = es::slm_block_load<uint8_t, 256>(at + kQHalf);
            const es::simd<float, 8> qst = q8s8v2::step_of(q_step, g);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<int32_t, 128> z;
                {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        c.k, c.pitch, unsigned(c.last), c.pitch, g * 8, k0 + h * 16);
                    es::simd<int8_t, 512> b = w.template bit_cast_view<int8_t>().read();
                    z = xmx::dpas<8, 8, int32_t>(b, high);
                    z <<= 8;
                    z = xmx::dpas<8, 8, int32_t>(z, b, low);
                }
                const es::simd<float, 16> by_key =
                    es::convert<float>(es::simd<hf, 16>(sc.template bit_cast_view<hf>().template select<16, 4>(h * 64)));
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    s.template select<16, 1>(r * 32 + h * 16) =
                        mad<16>(es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16))),
                                es::simd<float, 16>(by_key * float(qst[r])), s.template select<16, 1>(r * 32 + h * 16));
            }
            sc >>= 16;
        }
        es::simd<float, 8> here, mass;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 32> x = s.template select<32, 1>(r * 32);
            const float t = es::hmax<float>(x);
            x = es::exp2(es::simd<float, 32>(x - t));
            here[r] = t;
            mass[r] = es::reduce<float>(x, std::plus<>{});
            p[r >> 2].template select<32, 1>((r & 3) * 32) = es::convert<hf>(x);
        }
        es::simd<float, 8> top = run.top;
        top.merge(here, here > top);                           // not for a NaN
        rel = es::exp2(es::simd<float, 8>(here - top));
        const es::simd<float, 8> alpha = es::exp2(es::simd<float, 8>(run.top - top));
        run.sum = run.sum * alpha + mass * rel;
        run.top = top;
        if ((alpha != 1.0f).any()) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float f = alpha[r];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) run.acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
    }

    es::simd<uint64_t, 32> sc = q8s8v2::scales32<ROW>(c.v_sc, c.sc_row, k0, c.last);
    {
        auto bits = sc.template bit_cast_view<uint16_t>();
        const es::simd<uint16_t, 128> mag = bits & uint16_t(0x7fffu);
        if ((mag >= q8s8::kNotFinite).any()) [[unlikely]] {
            q8s8::v_not_finite(run.acc, p, rel, es::simd<uint32_t, 8>(0xffffffffu), c.v, c.pitch, c.v_sc, c.sc_row, c.last, k0);
            es::simd<uint16_t, 128> fixed = bits;
            fixed.merge(uint16_t(0u), mag >= q8s8::kNotFinite);
            bits = fixed;
        }
    }
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        es::simd<uint8_t, 256> codes;                          // [row][key]
        es::simd<float, 8> step;
        uint32_t negative;                                     // one bit per key
        {
            es::simd<float, 32> by_key = es::convert<float>(es::simd<hf, 32>(sc.template bit_cast_view<hf>().template select<32, 4>(0)));
            sc >>= 16;
            negative = es::pack_mask<32>(by_key < 0.0f);
            by_key = es::abs(by_key);
            const float big = es::hmax<float>(by_key), small = es::hmin<float>(by_key);
            // The choice depends on V alone, which all rows see, so no row moves the bits of another.
            if (!(OPT & 4) && big <= small * ((OPT & kByRow) ? 32.0f : 4.0f) && small > 0.0f) [[likely]] {
                if constexpr ((OPT & kByRow) != 0) {
                    const es::simd<hf, 32> n = es::convert<hf>(es::simd<float, 32>(by_key * (1.0f / big)));
                    es::simd<hf, 8> most;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        most[r] = es::hmax<hf>(es::simd<hf, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32) * n));
                    const es::simd<hf, 8> mul = es::convert<hf>(es::simd<float, 8>(255.0f / es::convert<float>(most)));
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::simd<hf, 32> x = p[r >> 2].template select<32, 1>((r & 3) * 32) * n;
                        x = x * hf(mul[r]);
                        x = x + hf(1024.0f);
                        codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 2>(0);
                    }
                    step = big * rel / es::convert<float>(mul);
                } else {
                    const es::simd<hf, 32> n = es::convert<hf>(es::simd<float, 32>(by_key * (255.0f / big)));
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::simd<hf, 32> x = p[r >> 2].template select<32, 1>((r & 3) * 32) * n;
                        x = x + hf(1024.0f);                   // 1024 .. 1279: the low byte is the integer next to x
                        codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 2>(0);
                    }
                    step = rel * (big * (1.0f / 255.0f));
                }
            } else {                                           // as q8s8v2::tile
                const auto row = [&](int r) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION -> es::simd<float, 32> {
                    return es::convert<float>(es::simd<hf, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32))) * by_key;
                };
                es::simd<float, 8> most;
                #pragma unroll
                for (int r = 0; r < 8; ++r) most[r] = es::hmax<float>(row(r));
                const auto live = most > q8s8::kTiny;
                es::simd<float, 8> denom = most;
                denom.merge(1.0f, !live);
                es::simd<float, 8> mul = 255.0f / denom;
                mul.merge(0.0f, !live);
                step = most * (1.0f / 255.0f);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<float, 32> x = row(r) * float(mul[r]) + q8s8::kMagic;
                    codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 4>(0);
                }
                step *= rel;
            }
        }
        const auto add = [&]() __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const es::simd<int8_t, 512> b = q8s8v2::load_v(c, g, j, k0);
                es::simd<int32_t, 128> z = xmx::dpas<8, 8, int32_t>(b, codes);
                if (g == 0) add_rows(run.acc[j], z, step);
                else if (g == 1) add_rows(run.acc[2 + j], z, step);
                else if (g == 2) add_rows(run.acc[4 + j], z, step);
                else add_rows(run.acc[6 + j], z, step);
            }
        };
        add();
        if (negative != 0u) [[unlikely]] {                     // as in q8s8::tile
            #pragma unroll
            for (int r = 0; r < 8; ++r) codes.template select<32, 1>(r * 32).merge(uint8_t(0), es::unpack_mask<32>(~negative));
            step *= -2.0f;
            add();
        }
    }
}
} // namespace q8s8w

template <int H_WG = 8, int ROW = 0, int OPT = 0>
struct EsimdFa2Attn128Q8S8WKernel {
    static constexpr int HD = 128, BK = q8s8::kKeys, DT = HD / 16, BQ = 8, GRF = 128;
    static_assert((H_WG == 8 || H_WG == 16) && (ROW == 0 || ROW == 16));
    Fa2Q8Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        // As in EsimdFa2Attn128Q8S8V2Kernel.
        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid;
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const uint32_t slm = uint32_t(tid) * q8s8::kThreadSlm;

        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        // All eight rows see the keys from .. to - 1; none if the block has rows from M on.
        const int from = lo[BQ - 1], to = m0 + BQ <= a.M ? a.pos0 + m0 + 1 : 0;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const uint32_t sc_row = ROW ? uint32_t(ROW) : uint32_t(a.n_kv_heads) * 8u;
        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(a.n_kv_heads * HD) - 1u, sc_row, max_k};
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            if (tid > 5 || k0 > max_k) return;
            if (tid > 3) {
                if constexpr (ROW == 16) {
                    if (k0 + BK > max_k) return;
                    const auto* p = reinterpret_cast<const uint8_t*>(tid == 4 ? c.k_sc : c.v_sc) + size_t(k0) * sc_row;
                    es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                                 es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
                }
                return;
            }
            const auto* base = (tid & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (tid & 1) * 16, k0);
        };
        fetch(min_k);
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            fetch(k0 + BK);
            if (k0 >= from && k0 + BK <= to) [[likely]] q8s8w::tile<ROW, OPT>(run, q_step, slm, c, k0);
            else q8s8::tile(run, q_step, slm, c, q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(hi - k0 + 1)), k0);
        }

        q8s8::normalize(run);
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, run.acc[dt]);
    }
};

template <int H_WG, int ROW, int OPT = 0>
inline void submit_fa2_128_q8_s8_w(sycl::queue& q, const Fa2Q8Args& a) {
    if constexpr (ROW != 0) {
        if (a.n_kv_heads != 2) throw std::invalid_argument("FA2 Q8 S8 W: ROW==16 requires n_kv_heads == 2");
    }
    constexpr int BQ = 8;
    const size_t blocks = size_t((a.M + BQ - 1) / BQ);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({blocks * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}),
                                    EsimdFa2Attn128Q8S8WKernel<H_WG, ROW, OPT>{a}));
}
} // namespace b70::muse
#endif

namespace mu = b70::muse;
using half = sycl::half;
namespace {
constexpr int kHd = 128, H = 32, KV = 2;
const float kScale = 1.0f / std::sqrt(float(kHd));
int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t) pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) { q.memcpy(p, v.data(), std::min(n, v.size()) * sizeof(T)).wait_and_throw(); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

// kSpread: scales of V over a factor of 1000 from key to key. kPeaked: queries that are multiples of a key, so one weight is nearly all.
enum Profile { kPlain, kNegative, kSpread, kZeroV, kPeaked, kProfiles };
const char* const kName[] = {"plain", "negative", "spread", "zero-V", "peaked"};
struct Host {
    std::vector<int8_t> k, v;
    std::vector<half> ks, vs;
};
Host make_cache(Profile p, int rows, uint32_t seed = 0) {
    Host h;
    const size_t n = size_t(rows) * KV * kHd;
    h.k.resize(n), h.v.resize(n), h.ks.resize(n / 32), h.vs.resize(n / 32);
    Host* o = &h;
    parallel(size_t(rows) * KV, [=](size_t r) {
        for (int d = 0; d < kHd; ++d) {
            const uint32_t i = uint32_t(r * kHd + d) + seed * 977u;
            o->k[r * kHd + d] = int8_t(std::clamp(40.0f * normal(i * 4u + 3u), -128.0f, 127.0f));
            o->v[r * kHd + d] = int8_t(std::clamp(40.0f * normal(i * 4u + 9u), -128.0f, 127.0f));
        }
        for (int b = 0; b < 4; ++b) {
            const uint32_t i = uint32_t(r * 4 + b) + seed * 131u, u = mix(i + 91u);
            float ks = 0.015f + 0.02f * uniform01(i * 2u), vs = 0.015f + 0.02f * uniform01(i * 2u + 1u);
            if (p == kNegative) { if (u & 1u) ks = -ks; if (u & 2u) vs = -vs; }
            if (p == kSpread) vs *= std::pow(1000.0f, uniform01(i + 5555u) - 0.5f);
            if (p == kZeroV && (u >> 4) % 5u == 0) vs = 0.0f;
            o->ks[r * 4 + b] = half(ks), o->vs[r * 4 + b] = half(vs);
        }
    });
    return h;
}
std::vector<float> make_queries(int M, int pos, const Host* peaked = nullptr) {
    std::vector<float> q(size_t(M) * H * kHd);
    float* o = q.data();
    parallel(size_t(M) * H, [=](size_t i) {
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(pos) * 31u + 5u);
        const int key = peaked ? int(id % uint32_t(pos + int(i / H) + 1)) : 0;
        const size_t row = size_t(key) * KV + (i % H) / (H / KV);
        for (int d = 0; d < kHd; ++d) {
            float x = normal(id + uint32_t(d) * 0x9e3779b9u);
            if (peaked) x = 0.3f * x + float(peaked->ks[row * 4 + d / 32]) * float(peaked->k[row * kHd + d]);
            o[i * kHd + d] = x;
        }
    });
    return q;
}
std::vector<int> pick(int M, int pos) {
    std::vector<int> r;
    for (int m = 0; m < M; ++m)
        if (int64_t(M) * (pos + M) <= 100000 || m < 3 || m >= M - 3 || m == M / 2) r.push_back(m);
    return r;
}
// Relative L2 error to FP64 over rows. fp32: the same sums in FP32.
struct Err { double rel; bool finite; };
struct Ref { std::vector<int> rows; std::vector<double> o; };
template <class T>
Ref reference(const std::vector<float>& q, const Host& hc, int M, int pos, int swa) {
    Ref ref{pick(M, pos), {}};
    ref.o.assign(ref.rows.size() * H * kHd, 0.0);
    Ref* rp = &ref;
    const Host* c = &hc;
    const float* x0 = q.data();
    parallel(ref.rows.size() * H, [=](size_t i) {
        const int m = rp->rows[i / H], h = int(i % H), kvh = h / (H / KV), hi = pos + m, lo = swa > 0 ? std::max(0, hi + 1 - swa) : 0;
        const float* x = x0 + (size_t(m) * H + h) * kHd;
        std::vector<T> s(hi - lo + 1);
        T top = -std::numeric_limits<T>::infinity(), sum = 0;
        for (int t = lo; t <= hi; ++t) {
            const size_t row = size_t(t) * KV + kvh;
            T all = 0;
            for (int d = 0; d < kHd; ++d) all += T(x[d]) * (T(float(c->ks[row * 4 + d / 32])) * T(c->k[row * kHd + d]));
            top = std::max(top, s[t - lo] = all * T(kScale));
        }
        T acc[kHd] = {};
        for (int t = lo; t <= hi; ++t) {
            const size_t row = size_t(t) * KV + kvh;
            const T w = std::exp(s[t - lo] - top);
            sum += w;
            for (int d = 0; d < kHd; ++d) acc[d] += w * (T(float(c->vs[row * 4 + d / 32])) * T(c->v[row * kHd + d]));
        }
        for (int d = 0; d < kHd; ++d) rp->o[i * kHd + d] = double(acc[d] / sum);
    });
    return ref;
}
Err error(const std::vector<float>& got, const Ref& ref) {
    double num = 0, den = 0;
    bool fin = true;
    for (size_t r = 0; r < ref.rows.size(); ++r)
        for (int i = 0; i < H * kHd; ++i) {
            const double g = got[size_t(ref.rows[r]) * H * kHd + i], w = ref.o[r * H * kHd + i];
            fin &= std::isfinite(g);
            num += (g - w) * (g - w), den += w * w;
        }
    return {std::sqrt(num / std::max(den, 1e-300)), fin};
}
bool same_row(const std::vector<float>& a, const std::vector<float>& b, int m) {
    return !std::memcmp(a.data() + size_t(m) * H * kHd, b.data() + size_t(m) * H * kHd, size_t(H) * kHd * 4);
}

using Launch = std::function<void(sycl::queue&, const mu::Fa2Q8Args&)>;
struct Arm { std::string name; Launch go; };
void v2(sycl::queue& q, const mu::Fa2Q8Args& a) { mu::submit_fa2_128_q8_s8_v2<8, 16, 0>(q, a); }
void v3(sycl::queue& q, const mu::Fa2Q8Args& a) { mu::submit_fa2_128_q8_s8_v2<8, 16, mu::q8s8v2::kFold>(q, a); }
std::vector<Arm> arms() {
    return {{"V2", v2},
            {"2P", [](sycl::queue& q, const mu::Fa2Q8Args& a) { mu::submit_fa2_128_q8_s8<8>(q, a); }},
            {"V3", v3},
#ifdef MUSE_2AA_SWEEP
            {"lean", [](sycl::queue& q, const mu::Fa2Q8Args& a) { mu::submit_fa2_128_q8_s8_w<8, 16>(q, a); }},
            {"by-row", [](sycl::queue& q, const mu::Fa2Q8Args& a) { mu::submit_fa2_128_q8_s8_w<8, 16, mu::q8s8w::kByRow>(q, a); }},
#endif
    };
}

struct Rig {
    sycl::queue& q;
    Buffer<int8_t> k, v;
    Buffer<half> ks, vs;
    Buffer<float> x, out;
    Rig(sycl::queue& q, int rows, int M)
        : q(q), k(q, size_t(rows) * KV * kHd), v(q, size_t(rows) * KV * kHd), ks(q, size_t(rows) * KV * 4), vs(q, size_t(rows) * KV * 4),
          x(q, size_t(M) * H * kHd), out(q, size_t(M) * H * kHd + 1024) {}
    void put(const Host& h) { k.put(h.k), v.put(h.v), ks.put(h.ks), vs.put(h.vs); }
    mu::Fa2Q8Args args(int M, int pos, int swa) { return {x.p, k.p, v.p, ks.p, vs.p, out.p, M, pos, H, KV, swa, kScale}; }
    std::vector<float> run(const Launch& go, int M, int pos, int swa) {
        q.fill(out.p, 12345.0f, out.n).wait_and_throw();
        go(q, args(M, pos, swa));
        q.wait_and_throw();
        auto o = out.get(size_t(M) * H * kHd + 1024);
        check(std::all_of(o.end() - 1024, o.end(), [](float f) { return f == 12345.0f; }), "wrote past the end, M=" + std::to_string(M));
        o.resize(size_t(M) * H * kHd);
        return o;
    }
};

void verify(sycl::queue& q) {
    const auto all = arms();
    constexpr int kRows = 8192 + 512 + 64;
    Rig r(q, kRows, 512);
    struct C { int M, pos, swa; };
    for (int p = 0; p < kProfiles; ++p) {
        const Host h = make_cache(Profile(p), kRows);
        r.put(h);
        std::vector<C> cases{{1, 0, 0}, {7, 0, 0}, {9, 100, 0}, {15, 0, 0}, {16, 1000, 0}, {17, 1000, 0}, {33, 2048, 0}, {33, 2048, 512},
                             {511, 0, 0}, {512, 0, 0}, {512, 8192, 0}, {512, 3000, 1024}};
        for (const C& c : cases) {
            const auto x = make_queries(c.M, c.pos, p == kPeaked ? &h : nullptr);
            r.x.put(x);
            const Ref ref = reference<double>(x, h, c.M, c.pos, c.swa);
            const std::string at = std::string(kName[p]) + " M=" + std::to_string(c.M) + " pos=" + std::to_string(c.pos) + " swa=" + std::to_string(c.swa);
            std::string line = "ERR " + at + ":";
            double old = 0;
            for (size_t i = 0; i < all.size(); ++i) {
                const Err e = error(r.run(all[i].go, c.M, c.pos, c.swa), ref);
                char b[64];
                std::snprintf(b, sizeof b, " %s=%.2e", all[i].name.c_str(), e.rel);
                line += b;
                if (!i) old = e.rel;
                check(e.finite && e.rel <= 1.0e-2 && e.rel <= std::max(1.0e-3, 1.5 * old), at + " " + all[i].name + " error");
            }
            std::puts(line.c_str());
        }
    }
    // Poison on keys that only the rows from first on see: the rows before keep their bits, and NaN / Inf reach the rows that see them.
    const Host h = make_cache(kPlain, kRows);
    for (int pos : {0, 777, 4096}) {
        constexpr int M = 64;
        r.x.put(make_queries(M, pos));
        for (size_t i = 0; i < all.size(); ++i) {
            r.put(h);
            const auto clean = r.run(all[i].go, M, pos, 0), again = r.run(all[i].go, M, pos, 0);
            check(!std::memcmp(clean.data(), again.data(), clean.size() * 4), "repeat");
            for (float bad : {INFINITY, -INFINITY, NAN, 512.0f, -512.0f, 60000.0f})
                for (int first : {1, 7, 8, 21, 40, 63})
                    for (int where = 1; where < 4; ++where) {
                        Host b = h;
                        for (int j = 0; j < KV * 4; ++j) {
                            if (where & 1) b.ks[size_t(pos + first) * KV * 4 + j] = half(bad);
                            if (where & 2) b.vs[size_t(pos + first) * KV * 4 + j] = half(bad);
                        }
                        r.ks.put(b.ks), r.vs.put(b.vs);
                        const auto got = r.run(all[i].go, M, pos, 0);
                        const std::string at = all[i].name + " poison " + std::to_string(bad) + " where=" + std::to_string(where) + " pos=" +
                                               std::to_string(pos) + " first=" + std::to_string(first);
                        bool blind = true, reached = true;
                        for (int m = 0; m < M; ++m) {
                            if (m < first) blind &= same_row(clean, got, m);
                            else if (!std::isfinite(bad))
                                reached &= std::any_of(got.begin() + size_t(m) * H * kHd, got.begin() + size_t(m + 1) * H * kHd,
                                                       [](float f) { return !std::isfinite(f); });
                        }
                        check(blind, at + ": a row that does not see the key moved");
                        check(reached, at + ": lost");
                    }
        }
    }
    // Poison deep in the context, in tiles that all rows see: as V2, not finite in the same places; finite values as accurate.
    {
        constexpr int M = 64, pos = 4096;
        const auto x = make_queries(M, pos);
        r.x.put(x);
        for (float bad : {INFINITY, -INFINITY, NAN, 512.0f, -512.0f})
            for (int where = 1; where < 4; ++where) {
                Host b = h;
                for (int j = 0; j < 4; ++j) {                  // one K/V head
                    if (where & 1) b.ks[size_t(1000) * KV * 4 + j] = half(bad);
                    if (where & 2) b.vs[size_t(1000) * KV * 4 + j] = half(bad);
                }
                r.put(b);
                const auto base = r.run(v2, M, pos, 0);
                for (size_t i = 1; i < all.size(); ++i) {
                    const auto got = r.run(all[i].go, M, pos, 0);
                    bool same = true;
                    double num = 0, den = 0;
                    for (size_t j = 0; j < got.size(); ++j) {
                        same &= std::isnan(got[j]) == std::isnan(base[j]) && std::isinf(got[j]) == std::isinf(base[j]);
                        if (std::isfinite(got[j]) && std::isfinite(base[j])) num += std::pow(double(got[j]) - base[j], 2), den += std::pow(double(base[j]), 2);
                    }
                    const std::string at = all[i].name + " deep poison " + std::to_string(bad) + " where=" + std::to_string(where);
                    check(same, at + ": Inf or NaN elsewhere than V2");
                    check(num <= 1e-8 * den, at + ": finite values");
                }
            }
        r.put(h);
        // A query row of Inf or NaN stays in its row; rows of 0 are the mean.
        auto y = x;
        for (int d = 0; d < H * kHd; ++d) y[size_t(5) * H * kHd + d] = NAN, y[size_t(9) * H * kHd + d] = 0.0f;
        for (size_t i = 0; i < all.size(); ++i) {
            r.x.put(x);
            const auto clean = r.run(all[i].go, M, pos, 0);
            r.x.put(y);
            const auto got = r.run(all[i].go, M, pos, 0);
            for (int m = 0; m < M; ++m)
                if (m != 5 && m != 9) check(same_row(clean, got, m), all[i].name + ": a query row moved row " + std::to_string(m));
            bool nan = true, fin = true;
            for (int d = 0; d < H * kHd; ++d) nan &= std::isnan(got[size_t(5) * H * kHd + d]), fin &= std::isfinite(got[size_t(9) * H * kHd + d]);
            check(nan && fin, all[i].name + ": NaN row or zero row");
        }
        // Zero mass on all-zero V: output must be all 0.0f.
        Host z = h;
        std::fill(z.vs.begin(), z.vs.end(), half(0.0f));
        r.put(z), r.x.put(x);
        for (const Arm& arm : all) {
            const auto got = r.run(arm.go, M, pos, 0);
            check(std::all_of(got.begin(), got.end(), [](float f) { return f == 0.0f; }), arm.name + ": V of 0");
        }
    }
    // A finite score below -1e38 must remain eligible for the row maximum. With constant V, every valid output is exactly 1.
    // The SWA=26 case gives both 8-row blocks a second tile whose visible-key counts are [0,0,0,0,0,0,0,1] (keys 71 and 79),
    // with distinguishable V values on keys 71 (3) and 79 (5) so both see[r]=0 masking and tile-1 contribution are verified.
    {
        constexpr int M = 16;
        Host unit = h;
        std::fill(unit.k.begin(), unit.k.end(), int8_t(-127));
        std::fill(unit.v.begin(), unit.v.end(), int8_t(1));
        std::fill(unit.ks.begin(), unit.ks.end(), half(1.0f));
        std::fill(unit.vs.begin(), unit.vs.end(), half(1.0f));
        r.put(unit);
        std::vector<float> extreme(size_t(M) * H * kHd, std::ldexp(1.0f, 116));
        r.x.put(extreme);
        for (const Arm& arm : all) {
            const auto got = r.run(arm.go, M, 0, 0);
            double most = 0;
            bool finite = true;
            for (float f : got) finite &= std::isfinite(f), most = std::max(most, std::abs(double(f) - 1.0));
            check(finite && most <= 1e-5, arm.name + ": extreme finite score lost to the mask sentinel; max_dev=" + std::to_string(most));
        }
        std::fill_n(unit.v.begin() + size_t(71) * KV * kHd, size_t(KV) * kHd, int8_t(3));
        std::fill_n(unit.v.begin() + size_t(79) * KV * kHd, size_t(KV) * kHd, int8_t(5));
        r.put(unit);
        r.x.put(make_queries(M, 64));
        for (const Arm& arm : all) {
            const auto got = r.run(arm.go, M, 64, 26);
            bool ok = true;
            double max_dev = 0;
            for (int m = 0; m < M; ++m) {
                const int lo = 64 + m + 1 - 26, hi = 64 + m;
                const double expect = (26.0 + (71 >= lo && 71 <= hi ? 2.0 : 0.0) + (79 >= lo && 79 <= hi ? 4.0 : 0.0)) / 26.0;
                const double tol = (m == 7 || m == 15) ? 5e-3 : 5e-3;
                for (int d = 0; d < H * kHd; ++d) {
                    const float f = got[size_t(m) * H * kHd + d];
                    const double dev = std::abs(double(f) - expect);
                    max_dev = std::max(max_dev, dev);
                    if (!std::isfinite(f) || dev > tol) ok = false;
                }
            }
            check(ok, arm.name + ": see[r]=0 zero-mass tile (swa=26); max_dev=" + std::to_string(max_dev));
        }
        r.put(h);
    }
    // Wave 2T has the bits of Wave 2P; Wave 2AB V3 matches V2 within 1e-4 relL2; the launcher selects each accurately.
    {
        constexpr int M = 512, pos = 3000;
        r.put(h);
        r.x.put(make_queries(M, pos));
        const auto launch = [](bool on2, bool on3) {
            return [on2, on3](sycl::queue& q, const mu::Fa2Q8Args& a) { check(mu::try_launch_fa2_128_q8_s8(q, a, kHd, on2, on3), "launcher refused"); };
        };
        const auto a = r.run(all[0].go, M, pos, 0), b = r.run(all[1].go, M, pos, 0), c = r.run(launch(true, false), M, pos, 0),
                   d = r.run(launch(false, false), M, pos, 0), e3 = r.run(all[2].go, M, pos, 0), f3 = r.run(launch(true, true), M, pos, 0);
        const size_t nbytes = a.size() * sizeof(float);
        check(std::memcmp(a.data(), b.data(), nbytes) == 0 && std::memcmp(a.data(), c.data(), nbytes) == 0 && std::memcmp(a.data(), d.data(), nbytes) == 0,
              "V2, 2P and the launcher differ bitwise");
        check(std::memcmp(e3.data(), f3.data(), nbytes) == 0, "V3 and the launcher differ bitwise");
        double num = 0, den = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            const double diff = double(e3[j]) - double(a[j]);
            num += diff * diff;
            den += double(a[j]) * double(a[j]);
        }
        check(std::sqrt(num / std::max(den, 1e-300)) < 1e-4, "V3 vs V2 relL2 >= 1e-4");
        const char* const env_v3 = std::getenv("B70_MUSE_FA2_Q8_S8_V3");
        const bool expect_v3 = !env_v3 || !*env_v3 || std::strcmp(env_v3, "0") != 0;
        check(mu::fa2_q8_s8_v3_enabled() == expect_v3, "fa2_q8_s8_v3_enabled() env dispatch");
        const auto env_out = r.run(
            [](sycl::queue& q, const mu::Fa2Q8Args& arg) { check(mu::try_launch_fa2_128_q8_s8(q, arg, kHd), "default launcher refused"); },
            M, pos, 0);
        const auto& want_env = !mu::fa2_q8_s8_v2_enabled() ? b : expect_v3 ? e3 : a;
        check(std::memcmp(env_out.data(), want_env.data(), nbytes) == 0, "default launcher matches B70_MUSE_FA2_Q8_S8_V2/V3");
    }
    // Check ROW=0 (n_kv_heads=4) V3 vs V2 path via launcher.
    {
        constexpr int M = 64, pos = 1000, KV4 = 4;
        Buffer<int8_t> k4(q, size_t(pos + M + 64) * KV4 * kHd), v4(q, size_t(pos + M + 64) * KV4 * kHd);
        Buffer<half> ks4(q, size_t(pos + M + 64) * KV4 * 4), vs4(q, size_t(pos + M + 64) * KV4 * 4);
        std::vector<int8_t> hk4(k4.n), hv4(v4.n);
        std::vector<half> hks4(ks4.n), hvs4(vs4.n);
        for (size_t i = 0; i < hk4.size(); ++i) hk4[i] = int8_t(int((i * 17 + 3) % 127) - 63), hv4[i] = int8_t(int((i * 29 + 5) % 127) - 63);
        for (size_t i = 0; i < hks4.size(); ++i) hks4[i] = half(0.01f * float((i % 7) + 1)), hvs4[i] = half(0.01f * float((i % 5) + 1));
        k4.put(hk4), v4.put(hv4), ks4.put(hks4), vs4.put(hvs4);
        r.x.put(make_queries(M, pos));
        auto run4 = [&](bool on3) {
            q.fill(r.out.p, 12345.0f, r.out.n).wait_and_throw();
            mu::Fa2Q8Args a4{r.x.p, k4.p, v4.p, ks4.p, vs4.p, r.out.p, M, pos, H, KV4, 0, kScale};
            check(mu::try_launch_fa2_128_q8_s8(q, a4, kHd, true, on3), "ROW=0 launcher refused");
            q.wait_and_throw();
            auto o = r.out.get(size_t(M) * H * kHd + 1024);
            check(std::all_of(o.end() - 1024, o.end(), [](float f) { return f == 12345.0f; }), "ROW=0 wrote past the end");
            check(std::none_of(o.begin(), o.begin() + size_t(M) * H * kHd, [](float f) { return f == 12345.0f; }),
                  "ROW=0 retained a sentinel inside valid output");
            o.resize(size_t(M) * H * kHd);
            return o;
        };
        const auto o2 = run4(false), o3 = run4(true);
        double num = 0, den = 0;
        for (size_t j = 0; j < o2.size(); ++j) {
            const double diff = double(o3[j]) - double(o2[j]);
            num += diff * diff;
            den += double(o2[j]) * double(o2[j]);
        }
        check(std::sqrt(num / std::max(den, 1e-300)) < 1e-4, "ROW=0 V3 vs V2 relL2 >= 1e-4");
    }
    std::printf("%s checks=%d failures=%d\n", failures ? "FAILED" : "PASS", checks, failures);
}

void bench(sycl::queue& q, int rounds, const std::vector<int>& at) {
    constexpr int kLayers = 13, M = 512;
    constexpr size_t kFlush = size_t(128) << 20;
    Buffer<uint8_t> flush(q, kFlush);
    const int rows = *std::max_element(at.begin(), at.end()) + M + 64;
    const size_t n = size_t(rows) * KV * kHd;
    const Host h = make_cache(kPlain, rows);
    std::vector<half> f(n);
    std::vector<std::unique_ptr<Rig>> layers;
    std::vector<std::unique_ptr<Buffer<half>>> k16, v16;
    const auto x = make_queries(M, 0);
    for (int l = 0; l < kLayers; ++l) {
        layers.push_back(std::make_unique<Rig>(q, rows, M));
        layers[l]->put(h);
        layers[l]->x.put(x);
        for (int j = 0; j < 2; ++j) {
            if (!l) for (size_t i = 0; i < n; ++i) f[i] = j ? half(float(h.vs[i / 32]) * float(h.v[i])) : half(float(h.ks[i / 32]) * float(h.k[i]));
            auto& to = j ? v16 : k16;
            to.push_back(std::make_unique<Buffer<half>>(q, n));
            if (!l) to[0]->put(f);
            else q.memcpy(to[l]->p, to[0]->p, n * 2).wait_and_throw();
        }
    }
    const auto all = arms();
    const int na = int(all.size()) + 1;
    std::vector<int> order;
    if (const char* e = std::getenv("B70_ARMS")) {
        if (!*e) throw std::runtime_error("B70_ARMS must not be empty");
        for (; *e; ++e) {
            if (*e < '0' || *e >= '0' + na) throw std::runtime_error(std::string("B70_ARMS invalid arm char: ") + *e);
            const int idx = *e - '0';
            if (std::find(order.begin(), order.end(), idx) != order.end())
                throw std::runtime_error(std::string("B70_ARMS duplicate arm: ") + *e);
            order.push_back(idx);
        }
    } else {
        for (int i = 0; i < na; ++i) order.push_back(i);
    }
    const int no = int(order.size());
    for (int pos : at) {
        std::vector<std::vector<double>> t(na);
        for (int round = -1; round < rounds; ++round)
            for (int i = 0; i < 2 * no; ++i) {
                const int a = order[i < no ? i : 2 * no - 1 - i];
                q.memset(flush.p, 0x5a ^ i, kFlush).wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < kLayers; ++l) {
                    if (a < na - 1) all[a].go(q, layers[l]->args(M, pos, 0));
                    else if (!mu::try_launch_fa2_128(q, mu::Fa2Args{layers[l]->x.p, k16[l]->p, v16[l]->p, layers[l]->out.p, M, pos, H, KV, 0, kScale}, kHd))
                        throw std::runtime_error("FP16 refused");
                }
                q.wait_and_throw();
                if (round >= 0) t[a].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kLayers);
            }
        std::vector<double> med(na);
        for (int a : order) {
            std::sort(t[a].begin(), t[a].end());
            med[a] = (t[a][(t[a].size() - 1) / 2] + t[a][t[a].size() / 2]) / 2;
        }
        std::printf("BENCH M=512 pos=%-6d", pos);
        for (int a : order)
            std::printf(" | %s %.3f ms (min %.3f) %.3fx", a < na - 1 ? all[a].name.c_str() : "fp16", med[a], t[a][0], med[order[0]] / med[a]);
        std::puts("");
        std::fflush(stdout);
    }
}
} // namespace

int main(int argc, char** argv) try {
    bool do_verify = false, do_bench = false;
    int rounds = 5;
    std::vector<int> at{8192, 16384, 32768, 65536, 131072};
    auto parse_int = [](const char* arg, const char* name, int lo, int hi) -> int {
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(arg, &end, 10);
        if (errno != 0 || !end || *end != '\0' || v < lo || v > hi)
            throw std::runtime_error(std::string("invalid ") + name + ": " + arg);
        return int(v);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--verify") do_verify = true;
        else if (s == "--bench") do_bench = true;
        else if (s == "--rounds" && i + 1 < argc) rounds = parse_int(argv[++i], "--rounds", 1, 100);
        else if (s == "--pos" && i + 1 < argc) at = {parse_int(argv[++i], "--pos", 0, (1 << 24) - 576)};
        else return std::printf("unknown argument %s\n", s.c_str()), 2;
    }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    if (do_verify || !do_bench) verify(q);
    if (do_bench) bench(q, rounds, at);
    return failures != 0;
} catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
