// Wave-30A. 0-ULP register-tiled Q8_0 / Q5_K Lossless prefill of DeepSeek V4.1 (deepseek41_lossless_pf_fast.hpp).
//
//   gate [fam]   independent M = 1 oracle == shipped M = 1 launchers == previous prefill kernel == new kernel, bit for bit
//                (5 data patterns, 10 row counts, canaries behind row M), then argument guards.
//   abba [fam]   cold DRAM A/B/B/A: A = previous single-launch kernel, B = new kernel; >= 64 MiB read-only scrub before
//                every timed launch; every cell output-compared.
//
// W30A_PART=1 holds the previous kernels and the oracle, W30A_PART=2 the new kernels and main: compile the two parts one
// after the other and link them, or leave W30A_PART out for one object.
#ifndef W30A_PART
#define W30A_PART 3
#endif
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#define B70_DSV41_KQUANT_PF_STANDALONE 1
#endif
#include <sycl/sycl.hpp>
#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace w30a {
enum Fam { WQ_B, WO_B, SH_DOWN, WQ_A, WO_A, SHEXP, DUAL_QKV, Q5_SHEXP, Q5_SH_DOWN, NFAM };
struct FamInfo {
    const char* name;
    int rows0, rows1, K, x_pitch, y0, y1;
    bool q5;
    size_t rb() const { return q5 ? size_t(K / 256) * 176 : size_t(K / 32) * 34; }
};
inline constexpr FamInfo kFam[NFAM] = {
    {"q8_wq_b", 32768, 0, 1280, 1280, 32768, 0, false},   {"q8_wo_b", 5120, 0, 8192, 8192, 5120, 0, false},
    {"q8_sh_down", 5120, 0, 2304, 2304, 5120, 0, false},  {"q8_wq_a", 1280, 0, 5120, 5120, 1280, 0, false},
    {"q8_wo_a", 8192, 0, 4096, 32768, 8192, 0, false},    {"q8_shexp", 2304, 2304, 5120, 5120, 2304, 0, false},
    {"q8_dual_qkv", 1280, 512, 5120, 5120, 1280, 512, false}, {"q5k_shexp", 2304, 2304, 5120, 5120, 2304, 0, true},
    {"q5k_sh_down", 5120, 0, 2304, 2304, 5120, 0, true},
};
inline constexpr int MAXM = 512;
inline constexpr float LIMIT = 10.0f;
struct Slot {
    uint8_t *w0 = nullptr, *w1 = nullptr;
    float* x = nullptr;
};
bool launch_base(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M);
bool launch_m1(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int tok);
void launch_oracle(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M);
void gen_slot(sycl::queue& q, int fam, const Slot& s, uint32_t seed, int pattern);
} // namespace w30a

#if W30A_PART & 1
#include "xe2_dsv41_lossless_q8_0.hpp"
#include "xe2_dsv41_lossless_q5k.hpp"
#include "xe2_dsv41_lossless_shexp.hpp"
namespace w30a {
using namespace b70;
namespace q8 = b70::dsv41_lossless_q8_0;
namespace q5 = b70::dsv41_lossless_q5k;
namespace shx = b70::dsv41_lossless_shexp;

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }
struct Gen30Weights {
    uint8_t* w;
    uint32_t seed;
    int mode;
    bool q5;
    uint16_t scale(uint32_t h) const {
        uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        if (mode == 1) switch ((h >> 12) & 7u) {
            case 0: case 1: d = uint16_t(1u + (h & 0x3feu)); break;        // subnormal
            case 2: d = 0; break;                                          // +-0
            case 5: case 6: d = uint16_t(0x7000u + (h & 0x3ffu)); break;   // 2^13 and up
            case 7: d = 0x7bffu; break;                                    // 65504
            default: break;
        }
        return uint16_t(d | ((h >> 31) << 15));
    }
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]), bb = q5 ? 176 : 34;
        uint8_t* blk = w + size_t(i) * bb;
        for (uint32_t j = 0; j < bb; j += 4) {
            const uint32_t r = hash3(seed, i, j + 1);
            for (uint32_t k = 0; k < 4 && j + k < bb; ++k) blk[j + k] = uint8_t(r >> (8 * k));
        }
        const uint32_t h = hash3(seed, i, 0);
        const uint16_t d = scale(h), m = scale(mix32(h ^ 0x5bd1e995u));
        blk[0] = uint8_t(d); blk[1] = uint8_t(d >> 8);
        if (q5) { blk[2] = uint8_t(m); blk[3] = uint8_t(m >> 8); }
    }
};
// 0 uniform [-2, 2); 1 subnormal / tiny / +-0; 2 large; 3 +-1, +-2^24, -0, negatives; 4 uniform with sparse Inf / -Inf / NaN.
struct Gen30X {
    float* x;
    uint32_t seed;
    int mode, pitch;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]), h = hash3(seed, i, 0x51u), sign = h & 0x80000000u, sel = (h >> 24) & 7u;
        float v = float(h >> 8) * 0x1p-22f - 2.0f;
        if (mode == 1)
            v = (sel & 3) == 0 ? sycl::bit_cast<float>(sign | (h & 0x007fffffu))
              : (sel & 3) == 1 ? sycl::bit_cast<float>(sign | ((1u + (h & 15u)) << 23) | (h & 0x7fffffu))
              : (sel & 3) == 2 ? sycl::bit_cast<float>(sign) : float(int32_t(h & 0xffffu) - 32768) * 0x1p-15f;
        else if (mode == 2)
            v = sycl::bit_cast<float>(sign | ((143u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        else if (mode == 3)
            v = sel == 0 ? 0x1p24f : sel == 1 ? -0x1p24f : sel == 2 ? 1.0f : sel == 3 ? -1.0f : sel == 4 ? -0.0f
                : -float(h & 0xffffu) * 0x1p-12f;
        else if (mode == 4 && hash3(seed, i, 0x77u) % 9001u < 3u) {
            const uint32_t kind = i / uint32_t(pitch) % 4;   // one kind per token, so tokens stay distinguishable
            v = kind == 0 ? std::numeric_limits<float>::infinity() : kind == 1 ? -std::numeric_limits<float>::infinity()
              : kind == 2 ? sycl::bit_cast<float>(0x7fc00000u) : v;
        }
        x[i] = v;
    }
};
// The M = 1 chains, written out independently of the kernels under test.
struct Oracle30 {
    int fam;
    Slot s;
    float *y0, *y1;
    int M;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    static uint32_t u32(const uint8_t* p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }
    static float q8_block(const uint8_t* blk, const float* x, float acc, int i0, int i1) {
        const float d = f16_bits_to_f32(uint16_t(blk[0] | (uint16_t(blk[1]) << 8)));
        return mac(acc, d, float(int8_t(blk[2 + i0])) * x[i0] + float(int8_t(blk[2 + i1])) * x[i1]);
    }
    static float dot_q8(const uint8_t* w, const float* x, int K, int lane) {
        float acc = 0.0f;
        for (int b = 0; b < K / 32; ++b) acc = q8_block(w + size_t(b) * 34, x + b * 32, acc, lane * 2, lane * 2 + 1);
        return acc;
    }
    static float kpar(const sycl::sub_group& sg, const uint8_t* w, const float* x, int K, int lane) {
        float mine = 0.0f;
        for (int s = 0; s < 8; ++s) {
            float acc = 0.0f;
            for (int b = s; b < K / 32; b += 8) acc = q8_block(w + size_t(b) * 34, x + b * 32, acc, lane, lane + 16);
            const float p = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == s) mine = p;
        }
        return sycl::reduce_over_group(sg, mine, sycl::plus<float>()) + 0.0f;
    }
    static float dot_q5(const uint8_t* w, const float* x, int K, int lane) {
        const int g = lane >> 3, l = lane & 7;
        float acc = 0.0f;
        for (int b = 0; b < K / 256; ++b) {
            const uint8_t* blk = w + size_t(b) * 176;
            const float d = f16_bits_to_f32(uint16_t(u32(blk) & 0xffffu)), dm = f16_bits_to_f32(uint16_t(u32(blk) >> 16));
            for (int j = 0; j < 4; ++j) {
                const int h = j / 2, side = j % 2, e = g * 2 + side;
                const uint32_t a = blk[4 + e], c = blk[8 + e], t = blk[12 + e];
                const uint32_t sc = h ? (t & 15u) | ((a & 0xc0u) >> 2) : a & 63u, mn = h ? (t >> 4) | ((c & 0xc0u) >> 2) : c & 63u;
                const float* v = x + b * 256 + h * 128 + g * 64 + side * 32 + l * 4;
                float q[4];
                for (int i = 0; i < 4; ++i)
                    q[i] = float(((blk[48 + h * 64 + lane * 4 + i] >> (4 * side)) & 15u) |
                                 (((blk[16 + l * 4 + i] >> (4 * h + 2 * g + side)) & 1u) << 4));
                const float dot = mac(mac(mac(q[0] * v[0], q[1], v[1]), q[2], v[2]), q[3], v[3]);
                acc = mac(mac(acc, d * float(sc), dot), -(dm * float(mn)), v[0] + v[1] + v[2] + v[3]);
            }
        }
        return acc;
    }
    void operator()(sycl::nd_item<1> it) const {
        const FamInfo& f = kFam[fam];
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), rows = f.rows0 + (fam == DUAL_QKV ? f.rows1 : 0);
        const size_t id = it.get_global_linear_id() / 16, rb = f.rb();
        const int row = int(id % size_t(rows)), tok = int(id / size_t(rows));
        const float* x = s.x + size_t(tok) * f.x_pitch + (fam == WO_A ? size_t(row / 1024) * 4096 : 0);
        const auto sum = [&](const uint8_t* w) {
            return sycl::reduce_over_group(sg, f.q5 ? dot_q5(w, x, f.K, lane) : dot_q8(w, x, f.K, lane), sycl::plus<float>()) + 0.0f;
        };
        if (row >= f.rows0) {
            const float v = kpar(sg, s.w1 + size_t(row - f.rows0) * rb, x, f.K, lane);
            if (lane == 0) y1[size_t(tok) * f.y1 + row - f.rows0] = v;
            return;
        }
        float v = sum(s.w0 + size_t(row) * rb);
        if (fam == SHEXP || fam == Q5_SHEXP) {
            const float u = sum(s.w1 + size_t(row) * rb), gg = sycl::fmin(v, LIMIT), uu = sycl::fmax(-LIMIT, sycl::fmin(u, LIMIT));
            v = (gg / (1.0f + sycl::exp(-gg))) * uu;
        }
        if (lane == 0) y0[size_t(tok) * f.y0 + row] = v;
    }
};
void launch_oracle(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const size_t rows = size_t(kFam[fam].rows0 + (fam == DUAL_QKV ? kFam[fam].rows1 : 0));
    q.parallel_for(sycl::nd_range<1>(rows * M * 16, 128), Oracle30{fam, s, y0, y1, M});
}
void gen_slot(sycl::queue& q, int fam, const Slot& s, uint32_t seed, int pattern) {
    const FamInfo& f = kFam[fam];
    const int smode = pattern == 1 || pattern == 2 ? 1 : 0;
    const size_t nb = f.rb() / (f.q5 ? 176 : 34);
    q.parallel_for(sycl::range<1>(f.rows0 * nb), Gen30Weights{s.w0, seed * 2 + 1, smode, f.q5});
    if (f.rows1) q.parallel_for(sycl::range<1>(f.rows1 * nb), Gen30Weights{s.w1, seed * 2 + 2, smode, f.q5});
    q.parallel_for(sycl::range<1>(size_t(MAXM) * f.x_pitch), Gen30X{s.x, seed * 7 + 3, pattern, f.x_pitch});
}
bool launch_base(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const FamInfo& f = kFam[fam];
    switch (fam) {
        case WQ_A: return q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, s.w0, s.x, y0, M);
        case WO_A: return q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(q, s.w0, s.x, y0, M);
        case SHEXP: return q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, s.w0, s.w1, s.x, y0, LIMIT, M, f.y0, f.K);
        case DUAL_QKV: return q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, s.w0, s.w1, s.x, y0, y1, M);
        case Q5_SHEXP: return shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, s.w0, s.w1, s.x, y0, LIMIT, M, f.y0, f.K);
        case Q5_SH_DOWN: return q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, s.w0, s.x, y0, M, f.y0, f.K);
        default: return q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, s.w0, s.x, y0, M, f.y0, f.K);
    }
}
bool launch_m1(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int tok) {
    const FamInfo& f = kFam[fam];
    const float* x = s.x + size_t(tok) * f.x_pitch;
    float *o0 = y0 + size_t(tok) * f.y0, *o1 = y1 ? y1 + size_t(tok) * f.y1 : nullptr;
    switch (fam) {
        case WQ_A: return false;   // M = 1 wq_a runs on GemvMRKernel in the graph; dual_qkv covers its chain below
        case WO_A: return q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, s.w0, x, o0, 1);
        case SHEXP: return q8::try_launch_dsv41_lossless_dual_shexp_q8_0(q, s.w0, s.w1, x, o0, LIMIT, 1, f.y0, f.K);
        case DUAL_QKV: return q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, s.w0, s.w1, x, o0, o1, 1);
        case Q5_SHEXP: return shx::try_launch_dsv41_lossless_dual_shexp(q, s.w0, s.w1, x, o0, LIMIT, 1, f.y0, f.K);
        case Q5_SH_DOWN: return q5::try_launch_dsv41_lossless_q5k_multi_row(q, s.w0, x, o0, 1, f.y0, f.K);
        default: return q8::try_launch_dsv41_lossless_multirow_q8_0(q, s.w0, x, o0, 1, f.y0, f.K);
    }
}
} // namespace w30a
#endif

#if W30A_PART & 2
#include "deepseek41_lossless_pf_fast.hpp"
namespace w30a {
namespace pf = b70::dsv41_ll_pf_fast;
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
bool launch_fast(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const FamInfo& f = kFam[fam];
    switch (fam) {
        case WO_A: return pf::try_q8_strided_woa(q, s.w0, s.x, y0, M);
        case SHEXP: return pf::try_q8_dual_shexp(q, s.w0, s.w1, s.x, y0, LIMIT, M, f.y0, f.K);
        case DUAL_QKV: return pf::try_q8_dual_qkv(q, s.w0, s.w1, s.x, y0, y1, M);
        case Q5_SHEXP: return pf::try_q5k_dual_shexp(q, s.w0, s.w1, s.x, y0, LIMIT, M, f.y0, f.K);
        case Q5_SH_DOWN: return pf::try_q5k_multirow(q, s.w0, s.x, y0, M, f.y0, f.K);
        default: return pf::try_q8_multirow(q, s.w0, s.x, y0, M, f.y0, f.K);
    }
}
template <class T>
T* dalloc(sycl::queue& q, size_t n) {
    T* p = static_cast<T*>(sycl::aligned_alloc_device(64, n * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return p;
}
struct Buffers {
    sycl::queue& q;
    Slot s;
    float* y[3][2] = {};   // oracle, A, B
    size_t n0, n1;
    Buffers(sycl::queue& queue, int fam) : q(queue) {
        const FamInfo& f = kFam[fam];
        s.w0 = dalloc<uint8_t>(q, f.rows0 * f.rb());
        if (f.rows1) s.w1 = dalloc<uint8_t>(q, f.rows1 * f.rb());
        s.x = dalloc<float>(q, size_t(MAXM) * f.x_pitch);
        n0 = size_t(MAXM + 1) * f.y0, n1 = size_t(MAXM + 1) * f.y1;
        for (auto& o : y) { o[0] = dalloc<float>(q, n0); if (n1) o[1] = dalloc<float>(q, n1); }
    }
    ~Buffers() {
        q.wait();
        for (void* p : {static_cast<void*>(s.w0), static_cast<void*>(s.w1), static_cast<void*>(s.x)}) if (p) sycl::free(p, q);
        for (auto& o : y) for (float* p : o) if (p) sycl::free(p, q);
    }
    void fill(int i, uint32_t v) {
        const float fv = sycl::bit_cast<float>(v);
        q.fill(y[i][0], fv, n0);
        if (n1) q.fill(y[i][1], fv, n1);
    }
};
struct Diff30 {
    const float *a, *b;
    uint32_t fill;
    size_t live;
    template <class R>
    void operator()(sycl::id<1> i, R& bad) const {
        const uint32_t bv = sycl::bit_cast<uint32_t>(b[i]);
        bad += uint32_t(i[0] < live ? sycl::bit_cast<uint32_t>(a[i]) != bv : bv != fill);
    }
};
// Values [0, M * pitch) equal the reference bit for bit, everything behind them still holds the fill.
uint32_t diff(sycl::queue& q, const float* a, const float* b, size_t live, size_t total, uint32_t fill) {
    uint32_t* n = sycl::malloc_shared<uint32_t>(1, q);
    require(n != nullptr, "malloc_shared failed");
    *n = 0;
    q.parallel_for(sycl::range<1>(total), sycl::reduction(n, sycl::plus<uint32_t>()),
                   Diff30{a, b, fill, live}).wait_and_throw();
    const uint32_t r = *n;
    sycl::free(n, q);
    return r;
}
void show_first(sycl::queue& q, const float* a, const float* b, size_t n, int pitch) {
    std::vector<uint32_t> ha(n), hb(n);
    q.memcpy(ha.data(), a, n * 4); q.memcpy(hb.data(), b, n * 4); q.wait_and_throw();
    int shown = 0;
    for (size_t i = 0; i < n && shown < 4; ++i)
        if (ha[i] != hb[i]) { std::printf("  tok=%zu col=%zu ref=%08x got=%08x\n", i / pitch, i % pitch, ha[i], hb[i]); ++shown; }
}

size_t cells = 0, failed = 0, values = 0;
void compare(Buffers& b, int fam, int idx, int M, int pattern, uint32_t fill, const char* what) {
    const FamInfo& f = kFam[fam];
    uint32_t bad = diff(b.q, b.y[0][0], b.y[idx][0], size_t(M) * f.y0, b.n0, fill), bad1 = 0;
    if (f.y1) bad1 = diff(b.q, b.y[0][1], b.y[idx][1], size_t(M) * f.y1, b.n1, fill);
    ++cells;
    values += size_t(M) * (f.y0 + f.y1);
    if (bad || bad1) {
        ++failed;
        std::printf("FAIL %s %s M=%d pattern=%d diff_words=%u+%u\n", f.name, what, M, pattern, bad, bad1);
        if (bad) show_first(b.q, b.y[0][0], b.y[idx][0], size_t(M) * f.y0, f.y0);
        if (bad1) show_first(b.q, b.y[0][1], b.y[idx][1], size_t(M) * f.y1, f.y1);
    }
}
void gate(sycl::queue& q, int only) {
    constexpr std::array Ms{17, 32, 64, 65, 128, 255, 256, 384, 511, 512};
    for (int fam = 0; fam < NFAM; ++fam) {
        if (only >= 0 && fam != only) continue;
        const FamInfo& f = kFam[fam];
        const size_t before = failed, c0 = cells;
        size_t m1 = 0;
        Buffers b(q, fam);
        for (int pattern = 0; pattern < 5; ++pattern) {
            gen_slot(q, fam, b.s, uint32_t(0x30a0 + fam * 16 + pattern), pattern);
            launch_oracle(q, fam, b.s, b.y[0][0], b.y[0][1], MAXM);
            if (fam != WQ_A) {   // the oracle is the shipped M = 1 kernel
                constexpr int T = 48;
                b.fill(1, 0xffffffffu);
                for (int t = 0; t < T; ++t) require(launch_m1(q, fam, b.s, b.y[1][0], b.y[1][1], t), "M=1 launcher declined");
                compare(b, fam, 1, T, pattern, 0xffffffffu, "shipped_m1");
                m1 += T;
            }
            for (int M : Ms) {
                const uint32_t fa = 0xffffffffu, fb = 0x7f7f0000u + uint32_t(M);
                b.fill(1, fa);
                require(launch_base(q, fam, b.s, b.y[1][0], b.y[1][1], M), "baseline declined");
                compare(b, fam, 1, M, pattern, fa, "baseline");
                b.fill(2, fb);
                require(launch_fast(q, fam, b.s, b.y[2][0], b.y[2][1], M), "new kernel declined");
                compare(b, fam, 2, M, pattern, fb, "fast");
            }
        }
        std::printf("GATE %-12s cells=%zu failed=%zu m1_launches=%zu\n", f.name, cells - c0, failed - before, m1);
        std::fflush(stdout);
    }
    std::printf("GATE_TOTAL cells=%zu failed=%zu values=%zu diff_bits=%s\n", cells, failed, values, failed ? "NONZERO" : "0");
    require(failed == 0, "0-ULP gate failed");
}
void guards(sycl::queue& q) {
    Buffers b(q, SHEXP);
    b.fill(2, 0xffffffffu);
    sycl::queue ooo(q.get_context(), q.get_device());
    auto *w = b.s.w0, *u = b.s.w1;
    auto *x = b.s.x, *y = b.y[2][0];
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    int n = 0;
    const auto no = [&](bool launched, const char* what) { require(!launched, std::string("guard accepted: ") + what); ++n; };
    const auto shx = [&](sycl::queue& qq, const void* g, const void* up, const float* in, float* out, float lim, int M, int FF, int K) {
        return pf::try_q8_dual_shexp(qq, g, up, in, out, lim, M, FF, K) || pf::try_q5k_dual_shexp(qq, g, up, in, out, lim, M, FF, K);
    };
    pf::ModeScope on(pf::Mode::on);
    for (int M : {-1, 0, 1, 8, 513}) {
        no(shx(q, w, u, x, y, LIMIT, M, 2304, 5120), "M");
        no(pf::try_q8_multirow(q, w, x, y, M, 5120, 2304), "multi M");
        no(pf::try_q5k_multirow(q, w, x, y, M, 5120, 2304), "q5 M");
        no(pf::try_q8_strided_woa(q, w, x, y, M), "woa M");
        no(pf::try_q8_dual_qkv(q, w, u, x, y, y + 1280 * 64, M), "qkv M");
    }
    for (float lim : {0.0f, -1.0f, nan, inf}) no(shx(q, w, u, x, y, lim, 64, 2304, 5120), "limit");
    no(shx(ooo, w, u, x, y, LIMIT, 64, 2304, 5120), "out of order");
    no(shx(q, nullptr, u, x, y, LIMIT, 64, 2304, 5120), "null gate");
    no(shx(q, w, nullptr, x, y, LIMIT, 64, 2304, 5120), "null up");
    no(shx(q, w, u, nullptr, y, LIMIT, 64, 2304, 5120), "null x");
    no(shx(q, w, u, x, nullptr, LIMIT, 64, 2304, 5120), "null y");
    no(shx(q, w, w, x, y, LIMIT, 64, 2304, 5120), "gate == up");
    no(shx(q, w + 32, u, x, y, LIMIT, 64, 2304, 5120), "gate alignment");
    no(shx(q, w, u + 2, x, y, LIMIT, 64, 2304, 5120), "up alignment");
    no(shx(q, w, u, x + 4, y, LIMIT, 64, 2304, 5120), "x alignment");
    no(shx(q, w, u, x, y + 1, LIMIT, 64, 2304, 5120), "y alignment");
    no(shx(q, w, u, x, x + 5120 * 32, LIMIT, 64, 2304, 5120), "y in x");
    no(shx(q, w, u, x, reinterpret_cast<float*>(w + 4096), LIMIT, 64, 2304, 5120), "y in w");
    no(shx(q, w, u, x, y, LIMIT, 64, 2048, 5120), "FF");
    no(shx(q, w, u, x, y, LIMIT, 64, 2304, 4096), "K");
    no(pf::try_q8_multirow(q, w, x, y, 64, 512, 5120), "wkv alone");
    no(pf::try_q8_multirow(q, w, x, y, 64, 5120, 5120), "shape");
    no(pf::try_q8_multirow(q, w + 32, x, y, 64, 5120, 2304), "w alignment");
    no(pf::try_q8_multirow(q, w, x, x + 64, 64, 5120, 2304), "multi overlap");
    no(pf::try_q5k_multirow(q, w, x, y, 64, 5120, 8192), "q5 wo_b");
    no(pf::try_q5k_multirow(q, w + 16, x, y, 64, 5120, 2304), "q5 w alignment");
    no(pf::try_q8_dual_qkv(q, w, w, x, y, y + 1280 * 64, 64), "wq == wkv");
    no(pf::try_q8_dual_qkv(q, w, u, x, y, y + 64, 64), "qa overlaps kv");
    no(pf::try_q8_dual_qkv(q, w, u, x, y, nullptr, 64), "null kv");
    Buffers bwo(q, WO_A);
    no(pf::try_q8_strided_woa(ooo, bwo.s.w0, bwo.s.x, bwo.y[2][0], 64), "woa out of order");
    {
        pf::ModeScope off(pf::Mode::off);
        no(shx(q, w, u, x, y, LIMIT, 64, 2304, 5120), "off");
        no(pf::try_q8_multirow(q, w, x, y, 64, 5120, 2304), "off multi");
    }
    ooo.wait_and_throw();
    q.wait_and_throw();
    require(diff(q, y, y, 0, b.n0, 0xffffffffu) == 0, "a rejected call wrote");
    std::printf("GUARDS rejected=%d canary_intact=1\n", n);
}

struct Scrub30 {
    const uint32_t* p;
    template <class R>
    void operator()(sycl::id<1> i, R& s) const { s += p[i[0] * 16]; }
};
void abba(sycl::queue& q, int only, int reps) {
    constexpr size_t kScrub = size_t(96) << 20;
    uint32_t* scrub = dalloc<uint32_t>(q, kScrub / 4);
    uint32_t* sink = sycl::malloc_device<uint32_t>(1, q);
    require(sink != nullptr, "malloc_device failed");
    q.fill(sink, 0u, 1).wait();
    q.fill(scrub, 1u, kScrub / 4).wait();
    const auto timed = [&](auto&& fn) {
        q.parallel_for(sycl::range<1>(kScrub / 64), sycl::reduction(sink, sycl::plus<uint32_t>()), Scrub30{scrub}).wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        require(fn(), "launch declined");
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2; };
    for (int fam = 0; fam < NFAM; ++fam) {
        if (only >= 0 && fam != only) continue;
        const FamInfo& f = kFam[fam];
        Buffers b(q, fam);
        gen_slot(q, fam, b.s, uint32_t(0x5a00 + fam), 0);
        for (int M : {17, 32, 64, 128, 256, 512}) {
            const auto A = [&] { return launch_base(q, fam, b.s, b.y[1][0], b.y[1][1], M); };
            const auto B = [&] { return launch_fast(q, fam, b.s, b.y[2][0], b.y[2][1], M); };
            for (int i = 0; i < 3; ++i) { timed(A); timed(B); }   // clocks up, kernels loaded
            std::vector<double> ta, tb;
            for (int r = 0; r < reps; ++r) { ta.push_back(timed(A)); tb.push_back(timed(B)); tb.push_back(timed(B)); ta.push_back(timed(A)); }
            uint32_t bad = diff(q, b.y[1][0], b.y[2][0], size_t(M) * f.y0, size_t(M) * f.y0, 0);
            if (f.y1) bad += diff(q, b.y[1][1], b.y[2][1], size_t(M) * f.y1, size_t(M) * f.y1, 0);
            const double a = median(ta), c = median(tb);
            const double rows = f.rows0 + f.rows1, flop = 2.0 * rows * f.K * M;
            std::printf("ABBA %-12s M=%-3d A_us=%9.1f B_us=%9.1f speedup=%.3fx  A=%5.2f B=%5.2f TFLOP/s diff=%u\n", f.name, M, a, c, a / c,
                        flop / a * 1e-6, flop / c * 1e-6, bad);
            std::fflush(stdout);
            require(bad == 0, "ABBA outputs differ");
        }
    }
    sycl::free(scrub, q);
    sycl::free(sink, q);
}
} // namespace w30a

int main(int argc, char** argv) {
    using namespace w30a;
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        int only = -1;
        if (argc > 2) {
            char* end = nullptr;
            const long v = std::strtol(argv[2], &end, 10);
            if (!end || *end != '\0' || v < 0 || v >= NFAM) {
                std::printf("FAIL: invalid family id '%s' (expected 0..%d)\n", argv[2], NFAM - 1);
                return 2;
            }
            only = int(v);
        }
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const auto dev = q.get_device();
        std::printf("DEVICE %s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                    dev.has(sycl::aspect::ext_intel_pci_address) ? dev.get_info<sycl::ext::intel::info::device::pci_address>().c_str() : "?");
        if (mode == "gate") {
            pf::ModeScope on(pf::Mode::on);
            gate(q, only);
            if (only < 0) guards(q);
        } else if (mode == "abba") {
            pf::ModeScope on(pf::Mode::on);
            int reps = 8;
            if (const char* r = std::getenv("W30A_REPS"); r && *r) {
                char* end = nullptr;
                const long v = std::strtol(r, &end, 10);
                if (!end || *end != '\0' || v < 1) {
                    std::printf("FAIL: invalid W30A_REPS='%s'\n", r);
                    return 2;
                }
                reps = int(v);
            }
            abba(q, only, reps);
        } else {
            std::printf("usage: gate|abba [family]\n");
            return 2;
        }
        std::printf("W30A_%s_PASS\n", mode.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
#endif
