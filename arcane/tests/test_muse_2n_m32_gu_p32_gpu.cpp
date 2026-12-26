// Muse Glimmer 1.5 on one B70, wave 2N Lever 2: 32-row gate / up on one fold (MT = 4, WM = 1, WN = 2)
// that leaves p32 rows for `down` (P32_OUT), plus MT = 4 down with WK in {3, 4, 6}.
// Decoupled on purpose: the ONLY project header included is muse_glimmer_kq_int8.hpp.
// Compile with the flags of scripts/build.sh, including
//   -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// The bit comparisons mean nothing with other flags. All data is synthetic.
//
// B70_MUSE_KQ_NO_EXACT drops the exact-mode kernels from this test's compilation.
//
// Default build: policy checks, `head` / `split` M=32 row-preservation checks, `try_int8` / `try_int8_p32`
// wiring checks, 0-byte-diff memcmp matrix for WK = 2 and WK = 4 (MT=4 WM=1 WN=2 P32_OUT against
// MT=4 WM=1 WN=1 FP32 rows + quant_p32) plus numeric sanity against the MT=2 close_block kernel,
// down WK=6 vs WK=4 and L1C=0 vs L1C=2 checks, and a small cold-DRAM ABBA benchmark.
//
// -DW2N_SWEEP adds WK = 1 correctness and the full M=32 cold-DRAM / dirty-L2 sweep:
//   Q5_K gate_up (p256 and p32): base vs MT=4 WM=1 WN=2 WK={1,2,4} L1C={0,2} P32_OUT
//   Q6_K gate_up (p256 and p32): base vs MT=4 WM=1 WN=2 WK={1,2,4} L1C=0 P32_OUT (never L2=uncached on Q6_K)
//   Q5_K down M=32 p32: MT=4 WK={4,6} L1C={0,2}
//   Q6_K down M=32 p32: MT=4 WK={3,4,6} L1C=0
//   Dirty-L2 (2 MiB dirty write) gate_up -> down chains vs base WK4 WM2 FP32 + quant_p32 + down.
//
//   (no flag)   everything of the selected build. The last line is GPU_MUSE_2N PASS or FAIL.
//   --only NAME one stage (`policy`, `prod`, `bits`, `bench`)   --no-bench   --rounds N (default 5)
#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_kq_int8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
using namespace b70;

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launcher refused"); }
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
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

constexpr int kE = 6656, kFf = 19968;
constexpr size_t kFlush = size_t(160) << 20;   // 160 MiB > 96 MiB: L2 flush between ABBA samples
constexpr size_t kColdSet = size_t(96) << 20;
constexpr size_t kGuard = 4096;
constexpr double kMostRate = 580.0;            // GB/s. The memory peaks at 608 GB/s.
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr int kMs[] = {2, 7, 15, 16, 17, 24, 25, 31, 32};
static_assert(kq::kPastL2 == 2, "past-L2 cache hint is L1C = 2");

struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};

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
    void put(const void* src, size_t bytes) {
        if (bytes > n * sizeof(T)) throw std::logic_error("Buffer::put overflow");
        q.memcpy(p, src, bytes).wait_and_throw();
    }
    void put(const std::vector<T>& v) { put(v.data(), v.size() * sizeof(T)); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
size_t max_in_bytes(int M, int K) { return std::max(kq::scratch_bytes(M, K), kq::p32_scratch_bytes(M, K)); }

// Relative L2 error ||a - b|| / ||b|| over finite pairs; counts mismatched NaN / +-Inf positions separately.
double rel_l2(const std::vector<float>& a, const std::vector<float>& b, size_t* bad_special = nullptr) {
    double num = 0.0, den = 0.0;
    size_t bs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const bool na = std::isnan(a[i]), nb = std::isnan(b[i]), ia = std::isinf(a[i]), ib = std::isinf(b[i]);
        if (na || nb || ia || ib) {
            if (!((na && nb) || (ia && ib && std::signbit(a[i]) == std::signbit(b[i])))) ++bs;
            continue;
        }
        const double d = double(a[i]) - double(b[i]);
        num += d * d, den += double(b[i]) * double(b[i]);
    }
    if (bad_special) *bad_special = bs;
    const double rn = std::sqrt(num), rd = std::sqrt(den);
    return rd > 0.0 ? rn / rd : rn;
}
// Decode p32 rows ([M, N] int8 followed by [N/32][pad32(M)] float scales) back to FP32.
std::vector<float> decode_p32(const std::vector<uint8_t>& buf, int M, int N) {
    std::vector<float> out(size_t(M) * N);
    const size_t sb = size_t(M) * N;
    const int pad = kq::pad32(M);
    for (int kb = 0; kb < N / 32; ++kb)
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
            std::memcpy(&s, buf.data() + sb + (size_t(kb) * pad + m) * sizeof(float), sizeof(float));
            for (int j = 0; j < 32; ++j)
                out[size_t(m) * N + kb * 32 + j] = float(int8_t(buf[size_t(m) * N + kb * 32 + j])) * s;
        }
    return out;
}

// ---- inputs and tile-layout weights -----------------------------------------------------------------------------------------
// Normal weights with finite signed FP16 scales in the exact in-place tile layout of kq::tile_at; odd=true also puts
// zero, Inf, NaN and subnormal FP16 scales on selected rows. Never needs RepackKernel or host raw-row staging.
void fill_tiles(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed, bool odd) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        const size_t end = std::min(bytes, (c + 1) * 4096);
        for (size_t i = c * 4096; i + 4 <= end; i += 4) {
            const uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            std::memcpy(p + i, &v, 4);
        }
    });
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, tiles = bytes / (words * 4);
    const uint16_t weird[8] = {0x0000u, 0x8000u, 0x7c00u, 0xfc00u, 0x7e00u, 0x0001u, 0x8001u, 0x7bffu};
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const auto half = [&](uint32_t salt, bool sign) {
                return uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));
            };
            if (type == GGML_Q5_K) {
                const uint16_t d[2] = {half(0x5555u, true), half(0x7777u, false)};
                std::memcpy(tile + r * 4, d, 4);
                if (odd && (mix(s ^ 0x1234u) % 5 == 0)) {
                    std::memcpy(tile + r * 4, weird + (mix(s) % 8), 2);
                    std::memcpy(tile + r * 4 + 2, weird + (mix(s ^ 77u) % 8), 2);
                }
            } else {
                uint16_t d = half(0x5555u, true);
                if (odd && (mix(s ^ 0x1234u) % 5 == 0)) d = weird[mix(s) % 8];
                std::memcpy(tile + 832 * 4 + r * 2, &d, 2);
            }
        }
    });
}
void load_tiles(Buffer<uint8_t>& b, uint32_t type, int N, int K, uint32_t seed, bool odd) {
    const size_t bytes = kq::weight_bytes(type, N, K);
    if (b.n < bytes) throw std::logic_error("weight buffer too small");
    std::vector<uint8_t> h(bytes);
    fill_tiles(type, h.data(), bytes, seed, odd);
    b.put(h);
}

std::vector<float> normal_x(int M, int K, uint32_t seed) {
    std::vector<float> v(size_t(M) * K);
    parallel(size_t(M), [&](size_t m) {
        for (int k = 0; k < K; ++k) v[m * K + k] = 0.05f * normal(mix(seed) + uint32_t(m * K + k));
    });
    return v;
}
// NaN, both infinities, subnormals, whole zero rows, constant rows and extreme magnitudes, with specials on the last row.
std::vector<float> edge_x(int M, int K, uint32_t seed) {
    std::vector<float> v(size_t(M) * K);
    const float sub = std::numeric_limits<float>::denorm_min();
    for (int m = 0; m < M; ++m) {
        const int kind = m % 8;
        for (int k = 0; k < K; ++k) {
            float x = 0.05f * normal(mix(seed) + uint32_t(m * K + k));
            if (kind == 0) x = (k & 1) ? -0.0f : 0.0f;             // whole zero row
            else if (kind == 1) x *= 1e30f;                        // extreme large (finite)
            else if (kind == 2) x *= 1e-37f;                       // subnormal / tiny
            else if (kind == 3) x = (k & 2) ? 7.5f : -7.5f;        // exact ties for the row maximum
            v[size_t(m) * K + k] = x;
        }
    }
    for (size_t b = 0; b < size_t(M) * K / 32; ++b) {
        const uint32_t kind = mix(uint32_t(b) + seed) % 16, at = mix(uint32_t(b) * 7u + seed) % 32;
        float* const e = &v[b * 32 + at];
        switch (kind) {
            case 0: *e = kNan; break;
            case 1: *e = kInf; break;
            case 2: *e = -kInf; break;
            case 3: *e = 2.0f * sub; break;
            case 4: *e = -3.0f * sub; break;
            case 5: *e = 1e-30f; break;
            case 6: *e = -1e30f; break;
            default: break;
        }
    }
    float* const last = &v[size_t(M - 1) * K];
    last[0] = kNan, last[1] = kInf, last[2] = -kInf, last[3] = 0.0f, last[4] = -0.0f, last[5] = sub;
    return v;
}

// ---- launch helpers ---------------------------------------------------------------------------------------------------------
template <class Kr>
sycl::event go(sycl::queue& q, const kq::Args& a, int width) {
    const size_t gm = size_t(a.M + Kr::ROWS - 1) / Kr::ROWS;
    return q.parallel_for(sycl::nd_range<2>({gm, size_t(width / Kr::COLS) * Kr::kLocal}, {1, size_t(Kr::kLocal)}), Kr{{}, a});
}
double us_of(const sycl::event& e) {
    using namespace sycl::info;
    return double(e.get_profiling_info<event_profiling::command_end>() - e.get_profiling_info<event_profiling::command_start>()) * 1e-3;
}
double span_us(const sycl::event& a, const sycl::event& b) {
    using namespace sycl::info;
    return double(b.get_profiling_info<event_profiling::command_end>() - a.get_profiling_info<event_profiling::command_start>()) * 1e-3;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
double min_of(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

// ---- 1. bit-exact P32_OUT correctness ---------------------------------------------------------------------------------------
// Same WK, WM = 1 and MT = 4 in Cand and Ref: identical per-thread K partition and SLM fold order, so P32_OUT must equal
// the MT=4 FP32 rows + launch_quant_p32 byte for byte. For P32_IN=false the MT=4 FP32 rows are also checked against the
// MT=2 close_block kernel (relL2 < 1e-4, zero NaN/Inf mismatch: close_block cancels dsum*kBiasF once per 256-K block).
template <class Q, int WK, bool PIN>
void gu_pair_test(sycl::queue& q, const Buffer<uint8_t>& g, const Buffer<uint8_t>& u, const Buffer<float>& x,
                  Buffer<uint8_t>& act256, Buffer<uint8_t>& act32, Buffer<uint8_t>& out_c, Buffer<uint8_t>& out_r,
                  Buffer<float>& y_ref, int M, const std::string& what) {
    using Cand = kq::SplitKernel<Q, WK, 1, 2, true, 0, PIN, true, 4>;
    using Ref = kq::SplitKernel<Q, WK, 1, 1, true, 0, PIN, false, 4>;
    const std::string at = what + " WK=" + std::to_string(WK) + (PIN ? " p32->p32" : " p256->p32") + " M=" + std::to_string(M);
    const void* act = nullptr;
    if constexpr (PIN) {
        kq::launch_quant_p32(q, x.p, act32.p, M, kE);
        act = act32.p;
    } else {
        kq::launch_quant(q, x.p, act256.p, M, kE);
        act = act256.p;
    }
    q.wait_and_throw();

    kq::Mats mc{.type = Q::TYPE};
    mc.add(g.p, reinterpret_cast<float*>(out_c.p), kFf), mc.add(u.p, nullptr, kFf);
    q.memset(out_c.p, 0xA5, out_c.n).wait_and_throw();
    kq::submit<Cand>(q, int8_args(mc, act, kE, M), kFf);

    kq::Mats mr{.type = Q::TYPE};
    mr.add(g.p, y_ref.p, kFf), mr.add(u.p, nullptr, kFf);
    q.memset(y_ref.p, 0x5a, y_ref.n * sizeof(float)).wait_and_throw();
    q.memset(out_r.p, 0xA5, out_r.n).wait_and_throw();
    kq::submit<Ref>(q, int8_args(mr, act, kE, M), kFf);
    kq::launch_quant_p32(q, y_ref.p, out_r.p, M, kFf);
    q.wait_and_throw();

    const size_t need = kq::p32_scratch_bytes(M, kFf);
    const auto got_c = out_c.get(need + kGuard), got_r = out_r.get(need + kGuard);
    size_t diff = 0;
    for (size_t i = 0; i < need; ++i) diff += got_c[i] != got_r[i];
    check(diff == 0, at + ": " + std::to_string(diff) + " of " + std::to_string(need) + " bytes differ vs MT4 WN1 + quant_p32");
    bool guard_c = true, guard_r = true;
    for (size_t i = need; i < need + kGuard; ++i) guard_c = guard_c && got_c[i] == 0xA5, guard_r = guard_r && got_r[i] == 0xA5;
    check(guard_c, at + ": candidate wrote past p32_scratch_bytes(M, FF)");
    check(guard_r, at + ": reference quantizer wrote past p32_scratch_bytes(M, FF)");

    if constexpr (!PIN) {
        const auto fp_cand = y_ref.get(size_t(M) * kFf);   // y_ref still holds Ref's FP32 rows
        using BlockRef = kq::SplitKernel<Q, 1, 2, 1, true, 0, false, false, 2>;
        kq::submit<BlockRef>(q, int8_args(mr, act, kE, M), kFf);
        const auto fp_blk = y_ref.get(size_t(M) * kFf);
        size_t bad = 0;
        const double e = rel_l2(fp_cand, fp_blk, &bad);
        // mac_p32 cancels kBiasF (1.5*2^23) per 32-K block (exact), whereas close_block cancels dsum*kBiasF once per
        // 256-K block (~5e-5 FP32 cancellation noise when block scales vary in sign/magnitude).
        check(e < 1e-4 && bad == 0,
              at + ": vs close_block relL2=" + std::to_string(e) + " special mismatches=" + std::to_string(bad));
        bool hi = false;
        for (int m = 16; m < M; ++m)
            for (int k = 0; k < kFf; ++k) hi = hi || fp_cand[size_t(m) * kFf + k] != 0.0f;
        if (M > 16) check(hi, at + ": rows 16..31 are all zero");
    }
}
template <class Q, bool PIN>
void gu_bits_layout(sycl::queue& q, const Buffer<uint8_t>& g, const Buffer<uint8_t>& u, Buffer<uint8_t>& act256,
                    Buffer<uint8_t>& act32, Buffer<uint8_t>& out_c, Buffer<uint8_t>& out_r, Buffer<float>& y_ref,
                    const std::string& data_kind, bool edge) {
    const std::string what = std::string("bits ") + (Q::TYPE == GGML_Q5_K ? "Q5_K " : "Q6_K ") + data_kind;
    for (int M : kMs) {
        Buffer<float> x(q, size_t(M) * kE);
        x.put(edge ? edge_x(M, kE, 700u + uint32_t(M)) : normal_x(M, kE, 300u + uint32_t(M)));
        gu_pair_test<Q, kq::kGu32Ks, PIN>(q, g, u, x, act256, act32, out_c, out_r, y_ref, M, what);
#ifdef W2N_SWEEP
        gu_pair_test<Q, 2, PIN>(q, g, u, x, act256, act32, out_c, out_r, y_ref, M, what);
        gu_pair_test<Q, 4, PIN>(q, g, u, x, act256, act32, out_c, out_r, y_ref, M, what);
#endif
    }
}
template <class Q, int WK, int L1C>
void run_down(sycl::queue& q, const uint8_t* w, const void* rows, float* y, int M) {
    using Dn = kq::SplitKernel<Q, WK, 1, 1, false, L1C, true, false, 4>;
    kq::Mats md{.type = Q::TYPE};
    md.add(w, y, kE);
    kq::submit<Dn>(q, int8_args(md, rows, kFf, M), kE);
    q.wait_and_throw();
}
template <class Q>
void down_bits_type(sycl::queue& q) {
    const std::string what = std::string("down bits ") + (Q::TYPE == GGML_Q5_K ? "Q5_K" : "Q6_K");
    const size_t mat = kq::weight_bytes(Q::TYPE, kE, kFf);
    Buffer<uint8_t> dw(q, mat), rows(q, kq::p32_scratch_bytes(32, kFf));
    load_tiles(dw, Q::TYPE, kE, kFf, Q::TYPE == GGML_Q5_K ? 81u : 82u, false);
    for (int M : {16, 17, 32}) {
        Buffer<float> x(q, size_t(M) * kFf);
        x.put(normal_x(M, kFf, 83u + uint32_t(M)));
        kq::launch_quant_p32(q, x.p, rows.p, M, kFf);
        q.wait_and_throw();
        const size_t n = size_t(M) * kE;
        Buffer<float> y40(q, n), y60(q, n);
        run_down<Q, 4, 0>(q, dw.p, rows.p, y40.p, M);
        run_down<Q, 6, 0>(q, dw.p, rows.p, y60.p, M);
        const auto h40 = y40.get(n), h60 = y60.get(n);
        size_t bad = 0;
        const double e = rel_l2(h60, h40, &bad);
        check(e < 1e-5 && bad == 0, what + " MT4 WK6 L0 vs WK4 L0 relL2=" + std::to_string(e));
        if constexpr (Q::TYPE == GGML_Q5_K) {
            Buffer<float> y42(q, n), y62(q, n);
            run_down<Q, 4, 2>(q, dw.p, rows.p, y42.p, M);
            run_down<Q, 6, 2>(q, dw.p, rows.p, y62.p, M);
            const auto h42 = y42.get(n), h62 = y62.get(n);
            check(std::memcmp(h40.data(), h42.data(), n * sizeof(float)) == 0, what + " WK4 L1C=0 vs L1C=2 bytes differ");
            check(std::memcmp(h60.data(), h62.data(), n * sizeof(float)) == 0, what + " WK6 L1C=0 vs L1C=2 bytes differ");
        }
    }
}
void gu_bits_type_all(sycl::queue& q) {
    down_bits_type<kq::Q5>(q);
    down_bits_type<kq::Q6>(q);
}
template <class Q>
void gu_bits_type(sycl::queue& q) {
    const size_t mat = kq::weight_bytes(Q::TYPE, kFf, kE);
    Buffer<uint8_t> g(q, mat), u(q, mat), act256(q, kq::scratch_bytes(32, kE) + kGuard), act32(q, kq::p32_scratch_bytes(32, kE) + kGuard);
    Buffer<uint8_t> out_c(q, kq::p32_scratch_bytes(32, kFf) + kGuard), out_r(q, kq::p32_scratch_bytes(32, kFf) + kGuard);
    Buffer<float> y_ref(q, size_t(32) * kFf);
    load_tiles(g, Q::TYPE, kFf, kE, 11, false), load_tiles(u, Q::TYPE, kFf, kE, 12, false);
    gu_bits_layout<Q, false>(q, g, u, act256, act32, out_c, out_r, y_ref, "normal-w normal-x", false);
    gu_bits_layout<Q, false>(q, g, u, act256, act32, out_c, out_r, y_ref, "normal-w edge-x", true);
    gu_bits_layout<Q, true>(q, g, u, act256, act32, out_c, out_r, y_ref, "normal-w edge-x", true);
    // Second weight pair with extreme / non-finite / subnormal scales, paired with the edge activations.
    load_tiles(g, Q::TYPE, kFf, kE, 21, true), load_tiles(u, Q::TYPE, kFf, kE, 22, true);
    gu_bits_layout<Q, true>(q, g, u, act256, act32, out_c, out_r, y_ref, "odd-w edge-x", true);
}
void bits_all(sycl::queue& q) {
    gu_bits_type<kq::Q5>(q);
    gu_bits_type<kq::Q6>(q);
    gu_bits_type_all(q);
}

// ---- 2. policy and launcher / row-preservation safety -----------------------------------------------------------------------
void policy_checks(sycl::queue& q) {
    check(kq::kPastL2 == 2, "kPastL2 == 2");
    check(kq::past_l2(GGML_Q5_K, 16, true) && !kq::past_l2(GGML_Q5_K, 17, true) && !kq::past_l2(GGML_Q5_K, 32, true) &&
          !kq::past_l2(GGML_Q6_K, 16, true) && !kq::past_l2(GGML_Q5_K, 16, false),
          "past_l2 stays Q5_K and M <= 16");
    check(kq::past_l2_m32(GGML_Q5_K, 32, true) && kq::past_l2_m32(GGML_Q5_K, 16, true) &&
          !kq::past_l2_m32(GGML_Q5_K, 33, true) && !kq::past_l2_m32(GGML_Q6_K, 16, true) &&
          !kq::past_l2_m32(GGML_Q5_K, 32, false),
          "past_l2_m32 is Q5_K and M <= 32 only");
    if (!std::getenv("B70_MUSE_KQ_GU32_P32")) check(kq::gu32_p32_env(), "gu32_p32_env defaults to true");

    const size_t mat = kq::weight_bytes(GGML_Q5_K, kFf, kE);
    Buffer<uint8_t> g(q, mat), u(q, mat), act(q, max_in_bytes(32, kE) + kGuard);
    Buffer<float> xb(q, size_t(32) * kE);
    Buffer<uint8_t> out(q, size_t(32) * kFf * 4 + kGuard);
    load_tiles(g, GGML_Q5_K, kFf, kE, 31, false), load_tiles(u, GGML_Q5_K, kFf, kE, 32, false);
    xb.put(normal_x(32, kE, 33));
    float* const xp = xb.p;
    const size_t cap = max_in_bytes(32, kE);
    const auto up = [&](void* dst) {
        kq::Mats m{.type = GGML_Q5_K};
        m.add(g.p, reinterpret_cast<float*>(dst), kFf), m.add(u.p, nullptr, kFf);
        return m;
    };
    const auto ok = [&](int M, bool same, size_t p32_cap, bool p32_in, bool allow, void* s = nullptr, void* dst = nullptr, const float* x = nullptr) {
        auto m = up(dst ? dst : static_cast<void*>(out.p));
        return kq::gate_up_p32_ok(m, x ? x : xp, s ? s : act.p, cap, kE, M, same, p32_cap, p32_in, allow);
    };
    for (int M : {17, 32}) {
        const size_t need = kq::p32_scratch_bytes(M, kFf);
        check(ok(M, false, need, false, true), "gate_up_p32_ok accepts p256 M=" + std::to_string(M) + " with allow_m32=true");
        check(!ok(M, false, need, false, false), "gate_up_p32_ok refuses p256 M=" + std::to_string(M) + " with allow_m32=false");
        check(!ok(M, false, need - 1, false, true) && !ok(M, false, 0, false, true), "gate_up_p32_ok p32_cap = need - 1 refused at M=" + std::to_string(M));
        check(kq::gate_up_p32_ok(up(out.p), xp, act.p, cap, kE, M, false, need, false), "gate_up_p32_ok default allow_m32 compiles and accepts");
        check(!ok(M, false, need, false, true, reinterpret_cast<uint8_t*>(out.p)), "overlap scratch with y refused at M=" + std::to_string(M));
        check(!ok(M, false, need, false, true, nullptr, act.p), "overlap y with scratch refused at M=" + std::to_string(M));
        check(!ok(M, false, need, false, true, nullptr, nullptr, reinterpret_cast<const float*>(act.p + 64)), "overlap x with scratch refused at M=" + std::to_string(M));
        check(!ok(M, false, need, false, true, nullptr, xb.p), "overlap y with x refused (same=false) at M=" + std::to_string(M));
        check(!ok(M, false, need, false, true, g.p), "overlap scratch with gate weights refused at M=" + std::to_string(M));
        check(!ok(M, false, need, false, true, nullptr, u.p), "overlap y with up weights refused at M=" + std::to_string(M));
    }
    for (int M : {2, 16, 17, 32}) {
        const size_t need = kq::p32_scratch_bytes(M, kFf);
        check(ok(M, false, need, true, false), "gate_up_p32_ok accepts p32_in M=" + std::to_string(M) + " with allow_m32=false");
        check((!ok(M, false, need, false, false)) == (M > 16), "allow_m32 only gates p256 M > 16 at M=" + std::to_string(M));
    }
    check(!ok(1, false, kq::p32_scratch_bytes(32, kFf), false, true) && !ok(1, false, kq::p32_scratch_bytes(32, kFf), false, false) &&
          !ok(33, false, kq::p32_scratch_bytes(32, kFf), false, true) && !ok(33, false, kq::p32_scratch_bytes(32, kFf), false, false),
          "gate_up_p32_ok refuses M=1 and M=33");
}

// `head` and `split` at M=32 must compute all 32 rows: full M=32 vs two M=16 launches, every byte equal.
void rows32_via_try_int8(sycl::queue& q, const uint8_t* w, uint32_t type, int N, int K, const char* what) {
    Buffer<uint8_t> act(q, kq::scratch_bytes(32, K) + kGuard);
    Buffer<float> x(q, size_t(32) * K), y(q, size_t(32) * N);
    x.put(normal_x(32, K, 41));
    kq::Mats m{.type = type};
    m.add(w, y.p, N);
    q.memset(y.p, 0, y.n * sizeof(float)).wait_and_throw();
    must(kq::try_int8(q, m, x.p, act.p, act.n - kGuard, K, 32, false, false, 0, false));
    const auto full = y.get(size_t(32) * N);
    q.memset(y.p, 0xff, y.n * sizeof(float)).wait_and_throw();
    m.y[0] = y.p;
    must(kq::try_int8(q, m, x.p, act.p, act.n - kGuard, K, 16, false, false, 0, false));
    m.y[0] = y.p + size_t(16) * N;
    must(kq::try_int8(q, m, x.p + size_t(16) * K, act.p, act.n - kGuard, K, 16, false, false, 0, false));
    const auto half = y.get(size_t(32) * N);
    check(std::memcmp(full.data(), half.data(), size_t(32) * N * sizeof(float)) == 0,
          std::string("rows32 ") + what + ": M=32 differs from M=16 + M=16 (rows 16..31)");
    bool hi_nonzero = false;
    for (size_t i = size_t(16) * N; i < size_t(32) * N; ++i) hi_nonzero = hi_nonzero || full[i] != 0.0f;
    check(hi_nonzero, std::string("rows32 ") + what + ": rows 16..31 are not all zero");
}

template <bool PIN>
void prod_pair(sycl::queue& q, const uint8_t* gp, const uint8_t* up, const uint8_t* dwp, Buffer<uint8_t>& act,
               Buffer<uint8_t>& out, Buffer<uint8_t>& out_ref, float* xp, float* y_refp, float* y_dnp, float* y_dn2p, int M) {
    const size_t cap_in = PIN ? kq::p32_scratch_bytes(M, kE) : kq::scratch_bytes(M, kE);
    const size_t need = kq::p32_scratch_bytes(M, kFf);
    const std::string at = std::string("try_int8 gu32 ") + (PIN ? "p32" : "p256") + " M=" + std::to_string(M);
    if constexpr (PIN) kq::launch_quant_p32(q, xp, act.p, M, kE);
    else kq::launch_quant(q, xp, act.p, M, kE);
    q.wait_and_throw();

    // Numeric reference: FP32 gate_up + quant_p32 (production wiring may pick WK=2 or WK=4, not WK=1 bits).
    kq::Mats mr{.type = GGML_Q5_K};
    mr.add(gp, y_refp, kFf), mr.add(up, nullptr, kFf);
    kq::submit<kq::SplitKernel<kq::Q5, 1, 2, 1, true, 0, PIN, false, 2>>(q, int8_args(mr, act.p, kE, M), kFf);
    q.memset(out_ref.p, 0xA5, out_ref.n).wait_and_throw();
    kq::launch_quant_p32(q, y_refp, out_ref.p, M, kFf);
    q.wait_and_throw();

    kq::Mats mc{.type = GGML_Q5_K};
    mc.add(gp, reinterpret_cast<float*>(out.p), kFf), mc.add(up, nullptr, kFf);
    q.memset(out.p, 0xA5, out.n).wait_and_throw();
    must(kq::try_int8(q, mc, xp, act.p, cap_in, kE, M, true, false, need, PIN));
    const auto got = out.get(need + kGuard), want = out_ref.get(need);
    const double e = rel_l2(decode_p32(got, M, kFf), decode_p32(want, M, kFf));
    check(e < 1e-3, at + ": decoded output relL2=" + std::to_string(e) + " vs WK=1 reference");
    bool guard = true;
    for (size_t i = need; i < need + kGuard; ++i) guard = guard && got[i] == 0xA5;
    check(guard, at + ": writes nothing past p32_scratch_bytes(M, FF)");
    must(kq::try_int8(q, mc, xp, act.p, cap_in, kE, M, true, true, need, PIN));   // same=true: scratch already rounded
    const auto got_same = out.get(need);
    check(std::memcmp(got_same.data(), got.data(), need) == 0, at + ": same=true gives the same bytes");
    check(!kq::try_int8(q, mc, xp, act.p, cap_in, kE, M, true, false, need - 1, PIN), at + ": p32_cap-1 refused by try_int8");

    // `down` on those p32 rows via try_int8_p32.
    kq::Mats md{.type = GGML_Q5_K};
    md.add(dwp, y_dnp, kE);
    must(kq::try_int8_p32(q, md, out.p, need, kFf, M));
    kq::Mats md2{.type = GGML_Q5_K};
    md2.add(dwp, y_dn2p, kE);
    kq::project_p32<kq::Q5>(q, int8_args(md2, out.p, kFf, M), kE);
    q.wait_and_throw();
    auto v1 = std::vector<float>(size_t(M) * kE), v2 = std::vector<float>(size_t(M) * kE);
    q.memcpy(v1.data(), y_dnp, v1.size() * sizeof(float)).wait_and_throw();
    q.memcpy(v2.data(), y_dn2p, v2.size() * sizeof(float)).wait_and_throw();
    check(std::memcmp(v1.data(), v2.data(), v1.size() * sizeof(float)) == 0, at + ": try_int8_p32 down matches project_p32");
    check(std::all_of(v1.begin(), v1.end(), [](float v) { return std::isfinite(v); }), at + ": down outputs finite");
    check(!kq::try_int8_p32(q, md, out.p, need - 1, kFf, M), at + ": down p32 cap-1 refused");
}

void prod_checks(sycl::queue& q) {
    // head and split: separate scopes so the multi-GB head weight is freed before down.
    {
        const int N = 65536, K = kE;
        Buffer<uint8_t> w(q, kq::weight_bytes(GGML_Q5_K, N, K));
        load_tiles(w, GGML_Q5_K, N, K, 51, false);
        rows32_via_try_int8(q, w.p, GGML_Q5_K, N, K, "Q5_K head K=6656 N=65536");
    }
    {
        const int N = 4096, K = kE;
        Buffer<uint8_t> w(q, kq::weight_bytes(GGML_Q5_K, N, K));
        load_tiles(w, GGML_Q5_K, N, K, 52, false);
        rows32_via_try_int8(q, w.p, GGML_Q5_K, N, K, "Q5_K split K=6656 N=4096");
    }

    // Wired Q5_K gate_up -> down through try_int8 (with p32_cap, p256 and p32) and try_int8_p32 at M=17, 24, 32.
    const size_t mat = kq::weight_bytes(GGML_Q5_K, kFf, kE), dmat = kq::weight_bytes(GGML_Q5_K, kE, kFf);
    Buffer<uint8_t> g(q, mat), u(q, mat), dw(q, dmat);
    load_tiles(g, GGML_Q5_K, kFf, kE, 61, false), load_tiles(u, GGML_Q5_K, kFf, kE, 62, false);
    load_tiles(dw, GGML_Q5_K, kE, kFf, 63, false);
    const size_t cap_in_max = max_in_bytes(32, kE);
    Buffer<uint8_t> act(q, cap_in_max + kGuard), out(q, size_t(32) * kFf * 4 + kGuard), out_ref(q, kq::p32_scratch_bytes(32, kFf) + kGuard);
    Buffer<float> x(q, size_t(32) * kE), y_ref(q, size_t(32) * kFf), y_dn(q, size_t(32) * kE), y_dn2(q, size_t(32) * kE);
    x.put(normal_x(32, kE, 64));

    for (int M : {17, 24, 32}) {
        prod_pair<false>(q, g.p, u.p, dw.p, act, out, out_ref, x.p, y_ref.p, y_dn.p, y_dn2.p, M);
        prod_pair<true>(q, g.p, u.p, dw.p, act, out, out_ref, x.p, y_ref.p, y_dn.p, y_dn2.p, M);
    }
}

// ---- 3. cold-DRAM ABBA benchmarks -------------------------------------------------------------------------------------------
struct Arm {
    std::string name;
    std::function<sycl::event(int copy)> run;
};
struct GuArmSpec {
    std::string name;
    const uint8_t* pool;
    size_t set_bytes, mat_bytes;
    const void* act;
    float* out;
    int M;
};
template <class Q, int WK, int WM, int WN, int L1C, bool PIN, bool POUT, int MT>
Arm gu_arm(sycl::queue& q, const GuArmSpec& s) {
    using Kr = kq::SplitKernel<Q, WK, WM, WN, true, L1C, PIN, POUT, MT>;
    return {s.name, [&, base = s.pool, set_bytes = s.set_bytes, mat_bytes = s.mat_bytes, act = s.act, out = s.out, M = s.M, type = Q::TYPE](int c) {
        kq::Mats m{.type = type};
        const uint8_t* g = base + size_t(c) * set_bytes;
        m.add(g, out, kFf), m.add(g + mat_bytes, nullptr, kFf);
        return go<Kr>(q, int8_args(m, act, kE, M), kFf);
    }};
}
template <class Q, int WK, int WM, int L1C, int MT>
Arm dn_arm(sycl::queue& q, const std::string& name, const uint8_t* pool, size_t mat_bytes, const void* rows, float* y, int M) {
    using Kr = kq::SplitKernel<Q, WK, WM, 1, false, L1C, true, false, MT>;
    return {name, [&, pool, mat_bytes, rows, y, M](int c) {
        kq::Mats m{.type = Q::TYPE};
        m.add(pool + size_t(c) * mat_bytes, y, kE);
        return go<Kr>(q, int8_args(m, rows, kFf, M), kE);
    }};
}
template <class Q, int WK, int L1C, bool PIN>
Arm gu_mt4_arm(sycl::queue& q, const GuArmSpec& s) {
    return gu_arm<Q, WK, 1, 2, L1C, PIN, true, 4>(q, s);
}

template <class Q, bool PIN>
std::vector<Arm> gu_bench_arms(sycl::queue& q, const uint8_t* pool, size_t set, size_t mat, const void* actp,
                               float* yf, float* cand_out) {
    std::vector<Arm> arms;
    if constexpr (PIN) {
        arms.push_back(gu_arm<Q, 1, 1, 2, 0, true, true, 4>(q, GuArmSpec{"base MT4 WK1 P32_OUT", pool, set, mat, actp, cand_out, 32}));
    } else {
        arms.push_back(gu_arm<Q, 4, 2, 1, 0, false, false, 2>(q, GuArmSpec{"base WK4 WM2 FP32", pool, set, mat, actp, yf, 32}));
    }
#ifdef W2N_SWEEP
    if constexpr (Q::TYPE == GGML_Q5_K) {
        arms.push_back(gu_mt4_arm<Q, 1, 0, PIN>(q, GuArmSpec{"MT4 WK1 L1C=0", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 1, 2, PIN>(q, GuArmSpec{"MT4 WK1 L1C=2", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 2, 0, PIN>(q, GuArmSpec{"MT4 WK2 L1C=0", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 2, 2, PIN>(q, GuArmSpec{"MT4 WK2 L1C=2", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 4, 0, PIN>(q, GuArmSpec{"MT4 WK4 L1C=0", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 4, 2, PIN>(q, GuArmSpec{"MT4 WK4 L1C=2", pool, set, mat, actp, cand_out, 32}));
    } else {
        // Q6_K never gets L2=uncached hints (L1C >= 2): L1C = 0 only.
        arms.push_back(gu_mt4_arm<Q, 1, 0, PIN>(q, GuArmSpec{"MT4 WK1 L1C=0", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 2, 0, PIN>(q, GuArmSpec{"MT4 WK2 L1C=0", pool, set, mat, actp, cand_out, 32}));
        arms.push_back(gu_mt4_arm<Q, 4, 0, PIN>(q, GuArmSpec{"MT4 WK4 L1C=0", pool, set, mat, actp, cand_out, 32}));
    }
#else
    if constexpr (Q::TYPE == GGML_Q5_K)
        arms.push_back(gu_mt4_arm<Q, kq::kGu32Ks, kq::kPastL2, PIN>(q, GuArmSpec{"MT4 WK" + std::to_string(kq::kGu32Ks) + " kPastL2", pool, set, mat, actp, cand_out, 32}));
    else
        arms.push_back(gu_mt4_arm<Q, kq::kGu32Ks, 0, PIN>(q, GuArmSpec{"MT4 WK" + std::to_string(kq::kGu32Ks) + " L1C=0", pool, set, mat, actp, cand_out, 32}));
#endif
    return arms;
}
template <class Q, bool PIN>
void bench_gu_type(sycl::queue& q, uint8_t* flush, int rounds) {
    const size_t mat = kq::weight_bytes(Q::TYPE, kFf, kE), set = 2 * mat, bytes = set;
    constexpr int kSets = 2;   // two independent weight sets; each gate+up set alone is > 96 MiB
    Buffer<uint8_t> pool(q, kSets * set);
    {
        std::vector<uint8_t> h(set);
        for (int c = 0; c < kSets; ++c) {
            fill_tiles(Q::TYPE, h.data(), mat, 100u + uint32_t(c * 3), false);
            fill_tiles(Q::TYPE, h.data() + mat, mat, 101u + uint32_t(c * 3), false);
            q.memcpy(pool.p + size_t(c) * set, h.data(), set).wait_and_throw();
        }
    }
    Buffer<uint8_t> act(q, max_in_bytes(32, kE)), out(q, kq::p32_scratch_bytes(32, kFf));
    Buffer<float> yf(q, size_t(32) * kFf), x(q, size_t(32) * kE);
    x.put(normal_x(32, kE, Q::TYPE == GGML_Q5_K ? 71u : 72u));
    if constexpr (PIN) kq::launch_quant_p32(q, x.p, act.p, 32, kE);
    else kq::launch_quant(q, x.p, act.p, 32, kE);
    q.wait_and_throw();
    const void* actp = act.p;
    auto arms = gu_bench_arms<Q, PIN>(q, pool.p, set, mat, actp, yf.p, reinterpret_cast<float*>(out.p));
#ifdef W2N_SWEEP
    const std::string cell = std::string("Q") + (Q::TYPE == GGML_Q5_K ? "5_K" : "6_K") + (PIN ? " gate_up p32 M=32" : " gate_up p256 M=32");
#else
    const std::string cell = std::string("Q") + (Q::TYPE == GGML_Q5_K ? "5_K" : "6_K") + (PIN ? " gate_up p32 M=32 (prod)" : " gate_up p256 M=32 (prod)");
#endif
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const sycl::event e = arms[size_t(a)].run(a % kSets);
            q.wait_and_throw();
            if (round >= 0) t[size_t(a)].push_back(us_of(e));
        }
    double base_us = 0;
    for (int a = 0; a < n; ++a) {
        const double med = median(t[size_t(a)]), mn = min_of(t[size_t(a)]);
        if (!a) base_us = med;
        const double rate = double(bytes) / med * 1e-3;
        std::printf("BENCH %-30s %-26s med %9.2f us  min %9.2f us  %6.1f GB/s  x%.4f\n",
                    cell.c_str(), arms[size_t(a)].name.c_str(), med, mn, rate, base_us / med);
        check(rate < kMostRate && double(bytes) / mn * 1e-3 < kMostRate,
              cell + " " + arms[size_t(a)].name + " reads faster than DRAM: " + std::to_string(rate) + " GB/s");
        check(bytes * kSets >= kColdSet, cell + " working set < 96 MiB");
    }
    std::fflush(stdout);
}

#ifdef W2N_SWEEP
template <class Q>
void down_sweep_type(sycl::queue& q, uint8_t* flush, int rounds) {
    const size_t mat = kq::weight_bytes(Q::TYPE, kE, kFf);
    constexpr int kSets = 2;
    Buffer<uint8_t> pool(q, kSets * mat);
    {
        std::vector<uint8_t> h(mat);
        for (int c = 0; c < kSets; ++c) {
            fill_tiles(Q::TYPE, h.data(), mat, 500u + uint32_t(c), false);
            q.memcpy(pool.p + size_t(c) * mat, h.data(), mat).wait_and_throw();
        }
    }
    Buffer<uint8_t> rows(q, kq::p32_scratch_bytes(32, kFf));
    Buffer<float> y(q, size_t(32) * kE);
    q.memset(rows.p, 0x2c, rows.n).wait_and_throw();
    std::vector<Arm> arms;
    if constexpr (Q::TYPE == GGML_Q5_K) {
        arms.push_back(dn_arm<Q, 4, 1, 0, 4>(q, "MT4 WK4 L1C=0", pool.p, mat, rows.p, y.p, 32));
        arms.push_back(dn_arm<Q, 4, 1, 2, 4>(q, "MT4 WK4 L1C=2", pool.p, mat, rows.p, y.p, 32));
        arms.push_back(dn_arm<Q, 6, 1, 0, 4>(q, "MT4 WK6 L1C=0", pool.p, mat, rows.p, y.p, 32));
        arms.push_back(dn_arm<Q, 6, 1, 2, 4>(q, "MT4 WK6 L1C=2", pool.p, mat, rows.p, y.p, 32));
    } else {
        arms.push_back(dn_arm<Q, 3, 1, 0, 4>(q, "MT4 WK3 L1C=0", pool.p, mat, rows.p, y.p, 32));
        arms.push_back(dn_arm<Q, 4, 1, 0, 4>(q, "MT4 WK4 L1C=0", pool.p, mat, rows.p, y.p, 32));
        arms.push_back(dn_arm<Q, 6, 1, 0, 4>(q, "MT4 WK6 L1C=0", pool.p, mat, rows.p, y.p, 32));
    }
    std::vector<std::vector<double>> t(arms.size());
    const int n = int(arms.size());
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const sycl::event e = arms[size_t(a)].run(a % kSets);
            q.wait_and_throw();
            if (round >= 0) t[size_t(a)].push_back(us_of(e));
        }
    const std::string cell = std::string("Q") + (Q::TYPE == GGML_Q5_K ? "5_K" : "6_K") + " down p32 M=32";
    for (int a = 0; a < n; ++a) {
        const double med = median(t[size_t(a)]), mn = min_of(t[size_t(a)]), rate = double(mat) / med * 1e-3;
        std::printf("BENCH %-30s %-26s med %9.2f us  min %9.2f us  %6.1f GB/s  x%.4f\n",
                    cell.c_str(), arms[size_t(a)].name.c_str(), med, mn, rate, median(t[0]) / med);
        check(rate < kMostRate && double(mat) / mn * 1e-3 < kMostRate, cell + " reads faster than DRAM");
        check(mat * kSets >= kColdSet, cell + " working set < 96 MiB");
    }
    std::fflush(stdout);
}

// Paired chain: 2 MiB dirty L2 write -> gate_up -> (launch_quant_p32 for base only) -> down on in-order queue.
// Times the GPU span from the first command of gate_up to the end of down, so the baseline pays for its quant_p32 launch.
struct Chain {
    std::string name;
    std::function<std::pair<sycl::event, sycl::event>(int copy)> run;
};

template <class Q, int DWK>
Chain chain_base(sycl::queue& q, const std::string& name, const uint8_t* gpool, size_t gset, size_t gmat,
                 const uint8_t* dpool, size_t dmat, const void* act256, float* yf, uint8_t* rows, float* y, int M) {
    using GuB = kq::SplitKernel<Q, 4, 2, 1, true, 0, false, false, 2>;
    using DnB = kq::SplitKernel<Q, DWK, 1, 1, false, 0, true, false, 4>;
    return {name, [&q, gpool, gset, gmat, dpool, dmat, act256, yf, rows, y, M](int c) {
        kq::Mats mg{.type = Q::TYPE};
        const uint8_t* g = gpool + size_t(c) * gset;
        mg.add(g, yf, kFf), mg.add(g + gmat, nullptr, kFf);
        const sycl::event ge = go<GuB>(q, int8_args(mg, act256, kE, M), kFf);
        kq::launch_quant_p32(q, yf, rows, M, kFf);
        kq::Mats md{.type = Q::TYPE};
        md.add(dpool + size_t(c) * dmat, y, kE);
        const sycl::event de = go<DnB>(q, int8_args(md, rows, kFf, M), kE);
        return std::make_pair(ge, de);
    }};
}
template <class Q, int GWK, int GL1C, int DWK, int DL1C>
Chain chain_cand(sycl::queue& q, const std::string& name, const uint8_t* gpool, size_t gset, size_t gmat,
                 const uint8_t* dpool, size_t dmat, const void* act256, uint8_t* rows, float* y, int M) {
    using GuC = kq::SplitKernel<Q, GWK, 1, 2, true, GL1C, false, true, 4>;
    using DnC = kq::SplitKernel<Q, DWK, 1, 1, false, DL1C, true, false, 4>;
    return {name, [&q, gpool, gset, gmat, dpool, dmat, act256, rows, y, M](int c) {
        kq::Mats mg{.type = Q::TYPE};
        const uint8_t* g = gpool + size_t(c) * gset;
        mg.add(g, reinterpret_cast<float*>(rows), kFf), mg.add(g + gmat, nullptr, kFf);
        const sycl::event ge = go<GuC>(q, int8_args(mg, act256, kE, M), kFf);
        kq::Mats md{.type = Q::TYPE};
        md.add(dpool + size_t(c) * dmat, y, kE);
        const sycl::event de = go<DnC>(q, int8_args(md, rows, kFf, M), kE);
        return std::make_pair(ge, de);
    }};
}

template <class Q>
void chain_bench_type(sycl::queue& q, uint8_t* flush, int rounds) {
    constexpr int M = 32, kSets = 2;
    const size_t gmat = kq::weight_bytes(Q::TYPE, kFf, kE), dmat = kq::weight_bytes(Q::TYPE, kE, kFf);
    Buffer<uint8_t> gw(q, kSets * 2 * gmat), dw(q, kSets * dmat);
    {
        std::vector<uint8_t> h(2 * gmat), hd(dmat);
        for (int c = 0; c < kSets; ++c) {
            fill_tiles(Q::TYPE, h.data(), gmat, 200u + uint32_t(c * 4), false);
            fill_tiles(Q::TYPE, h.data() + gmat, gmat, 201u + uint32_t(c * 4), false);
            q.memcpy(gw.p + size_t(c) * 2 * gmat, h.data(), 2 * gmat).wait_and_throw();
            fill_tiles(Q::TYPE, hd.data(), dmat, 400u + uint32_t(c), false);
            q.memcpy(dw.p + size_t(c) * dmat, hd.data(), dmat).wait_and_throw();
        }
    }
    Buffer<uint8_t> act256(q, kq::scratch_bytes(M, kE)), rows(q, kq::p32_scratch_bytes(M, kFf)), dirty(q, size_t(2) << 20);
    Buffer<float> x(q, size_t(M) * kE), yf(q, size_t(M) * kFf), y(q, size_t(M) * kE);
    x.put(normal_x(M, kE, Q::TYPE == GGML_Q5_K ? 401u : 402u));
    kq::launch_quant(q, x.p, act256.p, M, kE);
    q.wait_and_throw();

    std::vector<Chain> chains;
    if constexpr (Q::TYPE == GGML_Q5_K) {
        chains.push_back(chain_base<Q, 4>(q, "base WK4WM2+qp32+dnWK4L0", gw.p, 2 * gmat, gmat, dw.p, dmat, act256.p, yf.p, rows.p, y.p, M));
#define Q5_CHAIN_PAIR(GWK, GL, DWK, DL) \
        chains.push_back(chain_cand<Q, GWK, GL, DWK, DL>( \
            q, "MT4 WK" #GWK " L" #GL " P32 + dn WK" #DWK " L" #DL, \
            gw.p, 2 * gmat, gmat, dw.p, dmat, act256.p, rows.p, y.p, M))
        Q5_CHAIN_PAIR(2, 0, 4, 0); Q5_CHAIN_PAIR(2, 0, 4, 2); Q5_CHAIN_PAIR(2, 0, 6, 0); Q5_CHAIN_PAIR(2, 0, 6, 2);
        Q5_CHAIN_PAIR(2, 2, 4, 0); Q5_CHAIN_PAIR(2, 2, 4, 2); Q5_CHAIN_PAIR(2, 2, 6, 0); Q5_CHAIN_PAIR(2, 2, 6, 2);
        Q5_CHAIN_PAIR(4, 0, 4, 0); Q5_CHAIN_PAIR(4, 0, 4, 2); Q5_CHAIN_PAIR(4, 0, 6, 0); Q5_CHAIN_PAIR(4, 0, 6, 2);
        Q5_CHAIN_PAIR(4, 2, 4, 0); Q5_CHAIN_PAIR(4, 2, 4, 2); Q5_CHAIN_PAIR(4, 2, 6, 0); Q5_CHAIN_PAIR(4, 2, 6, 2);
#undef Q5_CHAIN_PAIR
    } else {
        chains.push_back(chain_base<Q, 3>(q, "base WK4WM2+qp32+dnWK3L0", gw.p, 2 * gmat, gmat, dw.p, dmat, act256.p, yf.p, rows.p, y.p, M));
#define Q6_CHAIN_PAIR(GWK, DWK) \
        chains.push_back(chain_cand<Q, GWK, 0, DWK, 0>( \
            q, "MT4 WK" #GWK " L0 P32 + dn WK" #DWK " L0", \
            gw.p, 2 * gmat, gmat, dw.p, dmat, act256.p, rows.p, y.p, M))
        Q6_CHAIN_PAIR(2, 3); Q6_CHAIN_PAIR(2, 4); Q6_CHAIN_PAIR(2, 6);
        Q6_CHAIN_PAIR(4, 3); Q6_CHAIN_PAIR(4, 4); Q6_CHAIN_PAIR(4, 6);
#undef Q6_CHAIN_PAIR
    }

    const int n = int(chains.size());
    std::vector<std::vector<double>> ts(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            q.memset(dirty.p, 0x33 ^ (i & 15), dirty.n);   // 2 MiB dirty write in L2 ahead of gate_up
            const auto ev = chains[size_t(a)].run(a % kSets);
            q.wait_and_throw();
            if (round >= 0) ts[size_t(a)].push_back(span_us(ev.first, ev.second));
        }
    const double base_med = median(ts[0]);
    const size_t tot_bytes = 2 * gmat + dmat;
    const std::string cell = std::string("CHAIN Q") + (Q::TYPE == GGML_Q5_K ? "5_K" : "6_K");
    for (int a = 0; a < n; ++a) {
        const double med = median(ts[size_t(a)]), mn = min_of(ts[size_t(a)]);
        const double rate = double(tot_bytes) / med * 1e-3;
        std::printf("%s %-28s med %8.2f us  min %8.2f us  %6.1f GB/s  delta %+8.2f us  x%.4f\n",
                    cell.c_str(), chains[size_t(a)].name.c_str(), med, mn, rate, med - base_med, base_med / med);
        check(rate < kMostRate && double(tot_bytes) / mn * 1e-3 < kMostRate, cell + " " + chains[size_t(a)].name + " faster than DRAM");
    }
    std::fflush(stdout);
}
#endif   // W2N_SWEEP

void bench_all(sycl::queue& q, const Options& o) {
    Buffer<uint8_t> flush(q, kFlush);
    for (int pin = 0; pin < 2; ++pin) {
        if (pin) {
            bench_gu_type<kq::Q5, true>(q, flush.p, o.rounds);
            bench_gu_type<kq::Q6, true>(q, flush.p, o.rounds);
        } else {
            bench_gu_type<kq::Q5, false>(q, flush.p, o.rounds);
            bench_gu_type<kq::Q6, false>(q, flush.p, o.rounds);
        }
    }
#ifdef W2N_SWEEP
    down_sweep_type<kq::Q5>(q, flush.p, o.rounds);
    down_sweep_type<kq::Q6>(q, flush.p, o.rounds);
    chain_bench_type<kq::Q5>(q, flush.p, o.rounds);
    chain_bench_type<kq::Q6>(q, flush.p, o.rounds);
#endif
}

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                  sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s W2N_SWEEP=%d\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str(),
#ifdef W2N_SWEEP
                1
#else
                0
#endif
    );
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    const auto stage = [&](const char* what, const std::function<void()>& run) {
        if (!o.only.empty() && o.only != what) return;
        ++stages;
        const auto t0 = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), checks, failures);
        std::fflush(stdout);
    };
    stage("policy", [&] { policy_checks(q); });
    stage("prod", [&] { prod_checks(q); });
    stage("bits", [&] { bits_all(q); });
    if (o.bench) stage("bench", [&] { bench_all(q, o); });
}
}   // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    const bool partial = !o.only.empty() || !o.bench;
    std::printf("GPU_MUSE_2N%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
