// Wave-2AT Track B: a sweep of the strips and of the GEMM of muse_glimmer_iq_strip_q8p.hpp (chain_all, as Balanced and Speed have it).
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Every arm runs the shipped QuantKernel256 and UnpackKernel, then one of the GEMMs:
//   header   StripQ8pTeamKernel: base (Wave-2AS), narrow (its GEMM on strips of up to 2048 rows, 4 x 1664 for `down`), v2 strips (its GEMM on those
//            of pick_split(.., gemm_v2 = true)) and gemm_v2, which also has the scales loaded ahead: what the graph runs
//   Gemm     a copy of it with the switches of the sweep (struct Opt), on the narrow strips. All arms must give the bits of `base`: the order of every
//          FP32 sum is the same. The FP64 references are in test_muse_2ar_iq_strip_v3_gpu.cpp
// B70_2AT_SWEEP=0 leaves the arms of the header only, and gemm_v2 goes through try_launch() there, whose kernels would be too many beside the sweep
// (22 kernels with it, 19 without).
// Bytes of 0x7e lie before and behind y and behind every scratch buffer. cold: 128 MiB of noise read and 128 MiB written before every launch. warm: x is
// written after that.
// TOPS are 2 M N K over the device time of the GEMM launches; the peak of int8 XMX is 366.84 TOPS, DRAM reads 596.9 GB/s.
// Exit code: 0 only if something was checked and nothing failed.
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"

// The launches of these two headers are not templates and would bring a hundred kernels. They submit through prof_emit(): inside sizeof the
// submission is checked but not instantiated, and no kernel comes of it. So their launch functions do NOTHING in this file. The kernels
// themselves are the shipped ones, and baseline() submits those that it needs.
template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
#include "../src/models/muse_glimmer_iq_strip_q8p.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("test_muse_2at_strip_gemm_gpu: skipped (B70_XE_LPG/host-only)\n");
    return 0;
}
#else
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace st = b70::muse::iqstrip;
namespace id = b70::iquant_detail;
#ifndef B70_2AT_SWEEP
#define B70_2AT_SWEEP 1
#endif

namespace {
constexpr uint32_t kTypes[] = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_Q3_K};
struct Shape { int N, K; const char* what; };
constexpr Shape kShapes[] = {{19968, 6656, "gate_up"}, {6656, 19968, "down"}, {4096, 6656, "qkv_gate"}, {6656, 4096, "wo"}};
constexpr int kMaxM = 512;
constexpr size_t kMiB = size_t(1) << 20, kHeadBytes = 8 * kMiB, kFfBytes = size_t(512) * 19968 * 4;   // attn and gate, and up, of the graph

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(uint32_t t) { return b70::ggml_type_name(t); }
std::string label(uint32_t t, Shape s, int M) {
    return std::string(name(t)) + " " + s.what + " " + std::to_string(s.N) + "x" + std::to_string(s.K) + " M=" + std::to_string(M);
}
uint64_t mix(uint64_t v) {   // splitmix64: nothing for the memory compression to find
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
float gauss(uint64_t s) {
    const double u = (double(mix(s) >> 11) + 1) * 0x1p-53, v = double(mix(s ^ 0xabcdef) >> 11) * 0x1p-53;
    return float(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
}
template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}

template <class T>
struct Dev {
    sycl::queue& q;
    T* p;
    size_t n;
    Dev(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Dev(sycl::queue& q_, const std::vector<T>& v) : Dev(q_, v.size()) { q.memcpy(p, v.data(), n * sizeof(T)).wait_and_throw(); }
    Dev(const Dev&) = delete;
    ~Dev() {
        try { q.wait(); } catch (...) {}
        try { sycl::free(p, q); } catch (...) {}
    }
    std::vector<T> host(size_t from, size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p + from, count * sizeof(T)).wait_and_throw();
        return v;
    }
};
struct Luts {
    sycl::queue& q;
    iq::MuseIquantLuts l;
    explicit Luts(sycl::queue& q_) : q(q_) {
        if (!iq::init_luts(q, l)) throw std::runtime_error("no grids");
    }
    ~Luts() { iq::free_luts(q, l); }
};

size_t block_bytes(uint32_t t) { return iq::xt16::block_bytes_per_256(t); }
// d of a GGUF block. IQ1_M: the top 4 bits of four halfwords, the low ones first. Q2_0: four blocks of 64, `part` tells which. Q2_K: d, and dmin for part 1.
void set_d(uint32_t t, uint8_t* b, uint16_t d, int part = 0) {
    if (t == b70::GGML_IQ1_M) {
        for (int h = 0; h < 4; ++h) {
            uint16_t v;
            std::memcpy(&v, b + 48 + 2 * h, 2);
            v = uint16_t((v & 0x0fffu) | ((d >> (4 * h)) & 15u) << 12);
            std::memcpy(b + 48 + 2 * h, &v, 2);
        }
        return;
    }
    std::memcpy(b + (t == b70::GGML_Q2_0 ? 18 * part : t == b70::GGML_Q2_K ? 80 + 2 * part : t == b70::GGML_Q3_K ? 108 : 0), &d, 2);
}
int parts(uint32_t t) { return t == b70::GGML_Q2_0 ? 4 : t == b70::GGML_Q2_K ? 2 : 1; }
// Makes such a block of any.
void small_scales(uint32_t t, uint8_t* b) {
    const auto cut = [&](int at, int shift) {   // 3 bits: 7 becomes 6, so 2 * 6 + 1 = 13 and 9 * 13 = 117
        uint16_t v;
        std::memcpy(&v, b + at, 2);
        if (((v >> shift) & 7) == 7) v = uint16_t(v & ~(1u << shift));
        std::memcpy(b + at, &v, 2);
    };
    if (t == b70::GGML_IQ1_S) {
        for (int ib = 0; ib < 8; ++ib) cut(34 + 2 * ib, 12);
    } else if (t == b70::GGML_IQ1_M) {
        for (int i = 0; i < 16; ++i) cut(48 + i / 4 * 2, i % 4 * 3);
    } else if (t == b70::GGML_IQ3_S) {   // 2 * 3 + 1 = 7 at most, 15 * 7 = 105
        for (int i = 106; i < 110; ++i) b[i] &= 0x33;
    } else if (t == b70::GGML_IQ4_XS) {   // 31 - 32 = -1
        b[2] = b[3] = 0x55;
        std::memset(b + 4, 0xff, 4);
    } else {   // 2 * (0 + 0.5) = 1 in all of them, so 62 or 43 at most
        for (int ib = 0; ib < 8; ++ib) {
            if (t == b70::GGML_IQ3_XXS) b[69 + 4 * ib] &= 0x0f;
            if (t == b70::GGML_IQ2_XXS) b[9 + 8 * ib] &= 0x0f;
            if (t == b70::GGML_IQ2_S) b[74 + ib] = 0;
            if (t == b70::GGML_IQ2_XS) b[66 + ib] = 0;
        }
    }
}
// Random GGUF blocks with d of either sign, 2^-14 .. 2^-7.
std::vector<uint8_t> random_weights(uint32_t t, Shape s, bool small = false) {
    const size_t bb = block_bytes(t), bytes = st::weight_bytes(t, s.N, s.K);
    std::vector<uint8_t> raw(bytes);
    uint8_t* const p = raw.data();
    parallel(bytes / bb, [=](size_t i) {
        uint8_t* b = p + i * bb;
        for (size_t j = 0; j < bb; j += 8) {
            const uint64_t v = mix(1234567 + t * 1000003ull + i * 256 + j);
            std::memcpy(b + j, &v, std::min<size_t>(8, bb - j));
        }
        const uint32_t r = uint32_t(mix(i * 977 + t));
        for (int part = 0; part < parts(t); ++part) {
            const uint32_t v = uint32_t(mix(r + uint32_t(part)));
            set_d(t, b, uint16_t((v & 0x83ffu) | ((1 + (v >> 16) % 8) << 10)), part);
        }
        if (small) small_scales(t, b);
    });
    return raw;
}
// Integers, with 127 or -127 in every 32 K: their scale is 1 and nothing is rounded. Or gaussian with a few outliers.
std::vector<float> make_x(int M, int K, bool integers) {
    std::vector<float> x(size_t(M) * K);
    float* const p = x.data();
    parallel(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint64_t s = 99 + m * 1000003 + k, r = mix(s);
            float v = integers ? float(int(r % 255) - 127) : gauss(s) * (mix(s ^ 0x55) % 1000 == 0 ? 10.0f : 1.0f);
            if (integers && k % 32 == int(mix(m * 7919 + k / 32) % 32)) v = r & 1 ? 127.0f : -127.0f;
            p[m * size_t(K) + k] = v;
        }
    });
    return x;
}

struct Case {
    uint32_t t;
    Shape s;
    std::vector<uint8_t> raw;
    Dev<uint8_t> w;
    Case(sycl::queue& q, uint32_t t_, Shape s_, bool small = false) : Case(q, t_, s_, random_weights(t_, s_, small)) {}
    Case(sycl::queue& q, uint32_t t_, Shape s_, std::vector<uint8_t> raw_) : t(t_), s(s_), raw(std::move(raw_)), w(q, permuted(t_, s_, raw)) {}
    static std::vector<uint8_t> permuted(uint32_t t, Shape s, const std::vector<uint8_t>& raw) {
        auto v = raw;
        const bool ok = st::is_k23(t) ? k23::permute_matrix_cpu(t, v.data(), s.N, s.K) : iq::permute_matrix_cpu(t, v.data(), s.N, s.K);
        if (!ok) throw std::runtime_error("permute");
        return v;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
#if B70_2AT_SWEEP
namespace dev {
using namespace st::dev;
enum class XHint { none, l1, no_l1 };
struct Opt {
    int XB = 2;            // blocks of 32 K of x per step of the inner loop
    int NB = 3, KC = 256;  // SLM buffers, K per buffer
    bool unroll = false;   // the loop over the 256 K
    bool ahead = false;    // the x of the next step is loaded before the DPAS of this one, and both blocks of w before the DPAS of the first
    bool hoist = false;    // s and the units are loaded before the DPAS
    XHint hint = XHint::none;
};
template <Opt O>
struct Gemm : Props {
    static constexpr int MT = 2, NT = 2, WM = 16, WN = 2, WG = WM * WN, NB = O.NB, KC = O.KC, XB = O.XB;
    static constexpr int ROWS = 8 * MT * WM, COLS = 16 * NT * WN, CT = NT * WN, KB = KC / 32, UNITS = CT * (KC / 64), PER = 256 / KC;
    static constexpr uint32_t UOFF = CT * KB * 512, BUF = UOFF + CT * 64, SLM = NB * BUF;
    static_assert(SLM <= uint32_t(WG) * 2048 && KB % XB == 0 && WG % UNITS == 0);
    StripArgs a;
    int panel;

    using X = es::simd<uint32_t, 64 * MT * XB>;
    ESIMD_INLINE X load_x(int block, int m0) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.M) - 1u, pitch = unsigned(a.ldx) - 1u;
        const auto* p = reinterpret_cast<const uint32_t*>(a.x);
        X x;
        constexpr int NBL = XB == 1 ? 1 : 2, PART = 64 * MT * NBL;   // 64 bytes per row and message at most
        #pragma unroll
        for (int i = 0; i < XB / NBL; ++i) {
            const int at = (block + i * NBL) * 8;
            if constexpr (O.hint == XHint::none)
                x.template select<PART, 1>(i * PART) = esx::lsc_load_2d<uint32_t, 8, 8 * MT, NBL, false, false>(p, width, height, pitch, at, m0);
            else
                x.template select<PART, 1>(i * PART) =
                    esx::lsc_load_2d<uint32_t, 8, 8 * MT, NBL, false, false, O.hint == XHint::l1 ? esx::cache_hint::cached : esx::cache_hint::uncached,
                                     esx::cache_hint::cached>(p, width, height, pitch, at, m0);
        }
        return x;
    }
    ESIMD_INLINE static es::simd<int8_t, 512> load_w(uint32_t at) SYCL_ESIMD_FUNCTION {
        es::simd<int8_t, 512> w;
        w.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(at, kAl64);
        w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(at + 256u, kAl64);
        return w;
    }
    ESIMD_INLINE void stage(int n0, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % CT, j = u / CT * 2;
            const bool there = n0 + c * 16 < a.n;
            const uint32_t* const codes = reinterpret_cast<const uint32_t*>(a.w + st::code_at(a.K, n0 / 16 + (there ? c : 0), step * KB + j));
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t o = uint32_t((j + i) * CT + c);
                es::simd<uint32_t, 64> v0 = 0u, v1 = 0u;
                if (there) {
                    v0 = es::block_load<uint32_t, 64>(codes + i * 128, kFromL2);
                    v1 = es::block_load<uint32_t, 64>(codes + i * 128 + 64, kFromL2);
                }
                es::slm_block_store<uint32_t, 64>(buf + o * 512u, v0, kAl64);
                es::slm_block_store<uint32_t, 64>(buf + o * 512u + 256u, v1, kAl64);
            }
            if (j != 0) continue;
            es::slm_block_store<float, 16>(buf + UOFF + c * 64u, F16(es::block_load<float, 16>(a.units + size_t(step / PER) * a.npad + n0 + c * 16, kAl64)), kAl64);
        }
    }
    ESIMD_INLINE void dot(Dots (&t)[NT][MT], uint32_t buf, int j, int ln, X& x) const SYCL_ESIMD_FUNCTION {
        auto xb = x.template bit_cast_view<int8_t>();
        const auto mul = [&](auto& tc, const es::simd<int8_t, 512>& w, int h) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                tc[i] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(tc[i], w, es::simd<int8_t, 256>(xb.template select<256, 1>((h * MT + i) * 256)));
        };
        #pragma unroll
        for (int h = 0; h < XB; ++h) {
            const uint32_t o = uint32_t((j + h) * CT + ln * NT);
            if constexpr (O.ahead) {
                const es::simd<int8_t, 512> w0 = load_w(buf + o * 512u), w1 = load_w(buf + (o + 1) * 512u);
                mul(t[0], w0, h), mul(t[1], w1, h);
            } else {
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const es::simd<int8_t, 512> w = load_w(buf + (o + uint32_t(c)) * 512u);
                    mul(t[c], w, h);
                }
            }
        }
    }
    ESIMD_INLINE void sum(Acc (&acc)[NT][MT], Dots (&t)[NT][MT], uint32_t buf, int b, int ln, int m0) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 8 * MT> s;
        F16 d[NT];
        const auto scales = [&]() SYCL_ESIMD_FUNCTION {
            s = es::block_load<float, 8 * MT>(a.s + size_t(b / PER) * a.mpad + m0, kAl64);
            #pragma unroll
            for (int c = 0; c < NT; ++c) d[c] = es::slm_block_load<float, 16>(buf + UOFF + uint32_t(ln * NT + c) * 64u, kAl64);
        };
        const bool first = PER == 1 || b % PER == 0, last = PER == 1 || b % PER == PER - 1;
        if (first) {
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) t[c][i] = kBias;
            }
        }
        if constexpr (O.hoist) scales();
        const auto step = [&](int j, X& x) SYCL_ESIMD_FUNCTION {
            if constexpr (O.ahead) {
                X next;
                if (j + XB < KB) next = load_x(b * KB + j + XB, m0);
                dot(t, buf, j, ln, x);
                if (j + XB < KB) x = next;
            } else {
                x = load_x(b * KB + j, m0);
                dot(t, buf, j, ln, x);
            }
        };
        X x;
        if constexpr (O.ahead) x = load_x(b * KB, m0);
        if constexpr (O.unroll) {
            #pragma unroll
            for (int j = 0; j < KB; j += XB) step(j, x);
        } else {
            #pragma unroll 1
            for (int j = 0; j < KB; j += XB) step(j, x);
        }
        if (!last) return;
        if constexpr (!O.hoist) scales();
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            const F16 off = d[c] * -kBiasF;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const F16 p = esx::fma<float, 16>(F16(t[c][i].template bit_cast_view<float>().template select<16, 1>(r * 16)), d[c], off);
                    acc[c][i].template select<16, 1>(r * 16) = esx::fma<float, 16>(p, F16(float(s[i * 8 + r])), F16(acc[c][i].template select<16, 1>(r * 16)));
                }
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int id = int(it.get_local_id(0)), ln = id % WN, M = a.M, gx_tot = (a.n + COLS - 1) / COLS, gy_tot = (M + ROWS - 1) / ROWS;
        // panel_swizzle() for any panel
        const int group = int(it.get_group(0)), full = panel * gy_tot, p = group / full, r = group - p * full, w = std::min(gx_tot - p * panel, panel);
        const int gx = p * panel + r % w, gy = r / w;
        const int n0 = gx * COLS, m0 = gy * ROWS + id / WN * (8 * MT), n1 = n0 + ln * (16 * NT);
        const bool live = m0 < M && n1 < a.n;
        const unsigned height = unsigned(M) - 1u, yw = unsigned(a.n) * 4u - 1u, yp = unsigned(a.ldy) * 4u - 1u;
        Acc acc[NT][MT];
        Dots t[NT][MT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[c][i] = 0.0f;
        }
        if (live && a.more) {
            #pragma unroll
            for (int c = 0; c < NT; ++c) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[c][i] = esx::lsc_load_2d<float, 16, 8, 1, false, false>(a.y, yw, height, yp, n1 + c * 16, m0 + i * 8);
            }
        }
        const int steps = a.K / KC;
        stage(n0, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < steps; ++b) {
            if (NB > 2 && b + 1 < steps) stage(n0, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            // Two buffers: step b + 1 goes where step b - 1 was, which all have read once they have signalled behind their DPAS of it.
            if constexpr (NB > 2) {
                es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
                esx::split_barrier<esx::split_barrier_action::signal>();
                if (live) sum(acc, t, uint32_t(b % NB) * BUF, b, ln, m0);
                esx::split_barrier<esx::split_barrier_action::wait>();
            } else {
                if (b + 1 < steps) stage(n0, id, b + 1, uint32_t((b + 1) % NB) * BUF);
                if (live) sum(acc, t, uint32_t(b % NB) * BUF, b, ln, m0);
                es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
                es::barrier();
            }
        }
        if (!live) return;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            if (n1 + c * 16 >= a.n) continue;
            #pragma unroll
            for (int i = 0; i < MT; ++i) {   // M is a multiple of 8 here
                esx::lsc_store_2d<float, 16, 8>(a.y, yw, height, yp, n1 + c * 16, m0 + i * 8, acc[c][i]);
            }
        }
    }
};
}   // namespace dev
#endif

enum class Split { base, narrow, v2 };
using Submit = sycl::event (*)(sycl::queue&, const st::dev::StripArgs&, int);
struct Arm { const char* what; Split split; int panel; Submit submit; };
template <class K>
size_t items(const st::dev::StripArgs& a) { return size_t((a.n + K::COLS - 1) / K::COLS) * size_t((a.M + K::ROWS - 1) / K::ROWS) * K::WG; }
sycl::event prod(sycl::queue& q, const st::dev::StripArgs& a, int) { return st::submit_team<st::dev::StripQ8pTeamKernel<st::dev::Wide, false, st::Math::chain>>(q, a); }
sycl::event prod_v2(sycl::queue& q, const st::dev::StripArgs& a, int) { return st::submit_team<st::dev::StripQ8pTeamKernel<st::dev::Wide, false, st::Math::chain, true>>(q, a); }
#if B70_2AT_SWEEP
template <dev::Opt O>
sycl::event swept(sycl::queue& q, const st::dev::StripArgs& a, int panel) {
    return q.parallel_for(sycl::nd_range<1>(items<dev::Gemm<O>>(a), dev::Gemm<O>::WG), dev::Gemm<O>{{}, a, panel});
}
#endif
const Arm kArms[] = {
    {"base", Split::base, 4, prod},
    {"narrow", Split::narrow, 4, prod},
    {"v2 strips", Split::v2, 4, prod},
    {"gemm_v2", Split::v2, 4, prod_v2},
#if B70_2AT_SWEEP
    {"port", Split::narrow, 4, swept<dev::Opt{}>},
    {"panel2", Split::narrow, 2, swept<dev::Opt{}>},
    {"panel8", Split::narrow, 8, swept<dev::Opt{}>},
    {"XB1", Split::narrow, 4, swept<dev::Opt{.XB = 1}>},
    {"XB4", Split::narrow, 4, swept<dev::Opt{.XB = 4}>},
    {"unroll", Split::narrow, 4, swept<dev::Opt{.unroll = true}>},
    {"ahead", Split::narrow, 4, swept<dev::Opt{.ahead = true}>},
    {"XB1 ahead", Split::narrow, 4, swept<dev::Opt{.XB = 1, .ahead = true}>},
    {"XB1 ahead unr", Split::narrow, 4, swept<dev::Opt{.XB = 1, .unroll = true, .ahead = true}>},
    {"hoist", Split::narrow, 4, swept<dev::Opt{.hoist = true}>},
    {"unroll hoist", Split::narrow, 4, swept<dev::Opt{.unroll = true, .hoist = true}>},
    {"v2 unroll", Split::v2, 4, swept<dev::Opt{.unroll = true, .hoist = true}>},
    {"NB2", Split::narrow, 4, swept<dev::Opt{.NB = 2}>},
    {"KC128", Split::narrow, 4, swept<dev::Opt{.KC = 128}>},
    {"KC128 NB2", Split::narrow, 4, swept<dev::Opt{.NB = 2, .KC = 128}>},
    {"x L1", Split::narrow, 4, swept<dev::Opt{.hint = dev::XHint::l1}>},
    {"x no L1", Split::narrow, 4, swept<dev::Opt{.hint = dev::XHint::no_l1}>},
#endif
};
constexpr size_t kNumArms = std::size(kArms), kThroughLaunch = 3;   // gemm_v2

constexpr int kMark = 0x7e;
constexpr size_t kGuard = 4096;
struct Rooms {
    Dev<uint8_t> attn, gate, up;
    explicit Rooms(sycl::queue& q) : attn(q, kHeadBytes + kGuard), gate(q, kHeadBytes + kGuard), up(q, kFfBytes + kGuard) {
        for (auto* d : {&attn, &gate, &up}) q.memset(d->p, kMark, d->n);
        q.wait_and_throw();
    }
    bool clean() const {
        bool ok = true;
        for (const auto* d : {&attn, &gate, &up})
            for (const uint8_t v : d->host(d->n - kGuard, kGuard)) ok &= v == kMark;
        return ok;
    }
};
st::Split split_of(uint32_t t, int M, Shape s, Split which) {
    const size_t room = s.K == 6656 ? kHeadBytes : kFfBytes - st::act_bytes(M, s.K, false, false);
    const st::Split v2 = st::pick_split(t, M, s.N, s.K, room, false, st::kL2Set, false, true, true);
    const st::Split base = st::pick_split(t, M, s.N, s.K, room, false, st::kL2Set, false, true, false);
    if (which == Split::v2) return v2;
    // What the estimate of gemm_v2 takes if no strip may have more than 2048 rows
    if (which == Split::narrow && s.K == 19968) return {1664, M <= 256 ? 6656 : 4096};
    return base;
}
// try_launch() with strips and a GEMM of the arm. `events`: the queue has profiling.
void launch(sycl::queue& q, const iq::MuseIquantLuts& l, const Rooms& rooms, const Case& c, const float* x, float* y, int M, const Arm& arm,
            std::vector<std::pair<st::Stage, sycl::event>>* events) {
    const Shape s = c.s;
    const bool apart = s.K == 6656;
    int8_t* const act = reinterpret_cast<int8_t*>(apart ? (s.N <= 4096 ? rooms.up.p : rooms.gate.p) : rooms.up.p);
    int8_t* const strip = apart ? reinterpret_cast<int8_t*>(rooms.attn.p) : act + st::act_bytes(M, s.K, false, false);
    const st::Split sp = split_of(c.t, M, s, arm.split);
    const int mpad = st::pad32(M), band = s.K / 256;
    float* const xs = reinterpret_cast<float*>(act + st::act_layout(M, s.K, false, false).scales);
    const auto note = [&](st::Stage at, sycl::event e) { if (events) events->emplace_back(at, e); };
    using Q = st::dev::QuantKernel256;
    note(st::Stage::quant, q.parallel_for(sycl::nd_range<2>({size_t(mpad / Q::ROWS), size_t(s.K / 256)}, {size_t(Q::WG), 1}), Q{{}, x, act, xs, nullptr, M, s.K, mpad}));
    for (int n0 = 0; n0 < s.N; n0 += sp.n) {
        const int n = std::min(sp.n, s.N - n0), npad = st::pad64(n);
        for (int k0 = 0; k0 < s.K; k0 += sp.k) {
            const int k = std::min(sp.k, s.K - k0);
            const st::StripLayout to = st::strip_layout(c.t, n, k, false, true);
            float* const units = reinterpret_cast<float*>(strip + to.units);
            const auto unpack = [&]<uint32_t T>() {
                using K = st::dev::UnpackKernel<T>;
                const size_t tiles = size_t(n / 16) * size_t(k / 256), wg = size_t(K::WG);
                const uint32_t* const grid = T == b70::GGML_Q3_K ? nullptr : l.grid(T);
                note(st::Stage::unpack, q.parallel_for(sycl::nd_range<1>((tiles + wg - 1) / wg * wg, wg),
                                                       K{{}, reinterpret_cast<const uint32_t*>(c.w.p) + (size_t(n0 / 16) * band + k0 / 256) * K::TILE, grid, strip,
                                                         nullptr, units, nullptr, nullptr, n, k, npad, band, false}));
            };
            switch (c.t) {
                case b70::GGML_IQ3_S: unpack.template operator()<b70::GGML_IQ3_S>(); break;
                case b70::GGML_IQ3_XXS: unpack.template operator()<b70::GGML_IQ3_XXS>(); break;
                case b70::GGML_IQ2_S: unpack.template operator()<b70::GGML_IQ2_S>(); break;
                default: unpack.template operator()<b70::GGML_Q3_K>(); break;
            }
            const st::dev::StripArgs a{strip, nullptr, act + k0, xs + size_t(k0 / 256) * mpad, y + n0, M, n, k, s.K, s.N, npad, mpad, k0 > 0, units,
                                       nullptr, nullptr, nullptr, st::side_pitch(s.K), k0 / 256 * 8};
            note(st::Stage::gemm, arm.submit(q, a, arm.panel));
        }
    }
}
struct CopyKernel {
    const uint32_t* from;
    uint32_t* to;
    void operator()(sycl::nd_item<1> it) const { to[it.get_global_id(0)] = from[it.get_global_id(0)]; }
};
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
}
} // namespace

int main(int argc, char** argv) {
    int reps = 5;
    std::vector<size_t> arms;   // by number, after the repetitions. base is always there
    auto parse_int_strict = [](const char* s, int lo, int hi, int& out) -> bool {
        if (!s || !*s) return false;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!end || *end != '\0' || v < lo || v > hi) return false;
        out = int(v);
        return true;
    };
    if (argc > 1 && !parse_int_strict(argv[1], 1, 100000, reps)) {
        std::fprintf(stderr, "invalid reps: %s\n", argv[1]);
        return 2;
    }
    for (int i = 2; i < argc; ++i) {
        int a = 0;
        if (!parse_int_strict(argv[i], 1, int(kNumArms) - 1, a)) {
            std::fprintf(stderr, "invalid arm id: %s (expected 1..%zu)\n", argv[i], kNumArms - 1);
            return 2;
        }
        if (std::find(arms.begin(), arms.end(), size_t(a)) != arms.end()) {
            std::fprintf(stderr, "duplicate arm id: %d\n", a);
            return 2;
        }
        arms.push_back(size_t(a));
    }
    if (arms.empty()) for (size_t a = 1; a < kNumArms; ++a) arms.push_back(a);
    arms.insert(arms.begin(), 0);
    try {
        sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        const Luts luts(q);
        const Rooms rooms(q);
        constexpr size_t kFlush = 128 * kMiB / 4;
        std::vector<uint32_t> noise(kFlush);
        uint32_t* const np = noise.data();
        parallel(kFlush / 4096, [=](size_t i) { for (size_t j = 0; j < 4096; ++j) np[i * 4096 + j] = uint32_t(mix(i * 4096 + j)); });
        const Dev<uint32_t> junk(q, noise), sink(q, kFlush);
        // [M = 512, 256][cold, warm][arm]: the sums of the GEMMs and of whole projections, and the worst cell against base
        double gemm[2][2][kNumArms] = {}, span[2][2][kNumArms] = {}, ops[2] = {}, worst[2][2][kNumArms];
        for (auto& m : worst) for (auto& w : m) for (double& v : w) v = 0;
        for (const Shape s : kShapes) {
            const auto hx = make_x(kMaxM, s.K, false);
            const Dev<float> x(q, hx), x0(q, hx);
            const Dev<float> y(q, size_t(kMaxM) * s.N + 2 * kGuard);
            for (const uint32_t t : kTypes) {
                const Case c(q, t, s);
                for (const int mi : {0, 1}) {
                    const int M = mi ? 256 : 512;
                    const size_t values = size_t(M) * s.N;
                    std::vector<float> want;
                    for (const size_t a : arms) {
                        q.memset(y.p, kMark, y.n * 4);
                        if (a == kThroughLaunch) {   // without the sweep the whole path: try_launch(), as the graph has it
                            st::Request r{.type = t, .w = c.w.p, .x = x.p, .y = y.p + kGuard, .M = M, .N = s.N, .K = s.K, .strip = {rooms.up.p, kFfBytes}, .act = {},
                                          .chain_all = true, .gemm_v2 = true};
                            if (s.K == 6656) r.strip = {rooms.attn.p, kHeadBytes}, r.act = s.N <= 4096 ? st::Room{rooms.up.p, kFfBytes} : st::Room{rooms.gate.p, kHeadBytes};
                            r.use_p32 = false;
                            const st::Split sp = split_of(t, M, s, Split::v2);
                            const st::Plan plan = st::plan(r);
                            check(plan.chunk == sp.n && plan.part == sp.k, label(t, s, M) + " plan() has other strips");
#if B70_2AT_SWEEP
                            launch(q, luts.l, rooms, c, x.p, y.p + kGuard, M, kArms[a], nullptr);
#else
                            check(st::try_launch(q, luts.l, r), label(t, s, M) + " was refused");
#endif
                        } else launch(q, luts.l, rooms, c, x.p, y.p + kGuard, M, kArms[a], nullptr);
                        q.wait_and_throw();
                        const auto got = y.host(0, values + 2 * kGuard);
                        const std::string who = label(t, s, M) + " " + kArms[a].what;
                        bool guards = true;
                        const uint32_t fill = 0x7e7e7e7eu;
                        for (size_t i = 0; i < kGuard; ++i)
                            guards &= sycl::bit_cast<uint32_t>(got[i]) == fill && sycl::bit_cast<uint32_t>(got[kGuard + values + i]) == fill;
                        check(guards, who + " wrote outside y");
                        if (a == 0) {
                            want = got;
                            check(std::none_of(got.begin() + kGuard, got.begin() + kGuard + values, [&](float v) { return !std::isfinite(v) || sycl::bit_cast<uint32_t>(v) == fill; }),
                                  who + " left values out");
                        } else check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, who + ": not the bits of base");
                    }
                    check(rooms.clean(), label(t, s, M) + " wrote behind a scratch buffer");
                    const double work = 2.0 * M * s.N * s.K * 1e-6;
                    ops[mi] += work;
                    const st::Split sb = split_of(t, M, s, Split::base), sn = split_of(t, M, s, Split::narrow), sv = split_of(t, M, s, Split::v2);
                    std::printf("%-34s strips %dx%d, narrow %dx%d, gemm_v2 %dx%d\n", label(t, s, M).c_str(), sb.n, sb.k, sn.n, sn.k, sv.n, sv.k);
                    for (const int warm : {0, 1}) {
                        std::vector<std::vector<double>> g(kNumArms), u(kNumArms), w(kNumArms);
                        for (int r = 0; r <= reps; ++r)
                            for (size_t i = 0; i < arms.size(); ++i) {   // forth and back
                                const size_t a = arms[r % 2 ? arms.size() - 1 - i : i];
                                q.parallel_for(sycl::nd_range<1>(kFlush, 64), CopyKernel{junk.p, sink.p});
                                if (warm)
                                    q.parallel_for(sycl::nd_range<1>(size_t(M) * s.K, 64), CopyKernel{reinterpret_cast<const uint32_t*>(x0.p), reinterpret_cast<uint32_t*>(x.p)});
                                std::vector<std::pair<st::Stage, sycl::event>> events;
                                launch(q, luts.l, rooms, c, x.p, y.p + kGuard, M, kArms[a], &events);
                                q.wait_and_throw();
                                if (!r) continue;
                                double us[3] = {}, first = INFINITY, last = 0;
                                for (const auto& [at, e] : events) {
                                    const double from = double(e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
                                    const double to = double(e.get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-3;
                                    us[int(at)] += to - from, first = std::min(first, from), last = std::max(last, to);
                                }
                                g[a].push_back(us[2]), u[a].push_back(us[1]), w[a].push_back(last - first);
                            }
                        for (const size_t a : arms) {
                            const double gm = median(g[a]), sp = median(w[a]), rel = 100 * (median(w[0]) / sp - 1);
                            gemm[mi][warm][a] += gm, span[mi][warm][a] += sp, worst[mi][warm][a] = std::min(worst[mi][warm][a], rel);
                            std::printf("  %s %-14s gemm_us %7.1f %6.1f TOPS (%4.1f%% of peak) %+6.1f%%  unpack_us %6.1f  all_us %7.1f %+6.1f%%\n", warm ? "warm" : "cold",
                                        kArms[a].what, gm, work / gm, 100 * work / gm / 366.84, 100 * (median(g[0]) / gm - 1), median(u[a]), sp, rel);
                        }
                    }
                    std::fflush(stdout);
                }
            }
        }
        for (const int mi : {0, 1})
            for (const int warm : {0, 1})
                for (const size_t a : arms)
                    std::printf("TOTAL M=%d %s %-14s gemm_us %8.1f %6.1f TOPS %+6.1f%%  all_us %8.1f %+6.1f%%  worst cell %+6.1f%%\n", mi ? 256 : 512, warm ? "warm" : "cold", kArms[a].what,
                                gemm[mi][warm][a], ops[mi] / gemm[mi][warm][a], 100 * (gemm[mi][warm][0] / gemm[mi][warm][a] - 1), span[mi][warm][a],
                                100 * (span[mi][warm][0] / span[mi][warm][a] - 1), worst[mi][warm][a]);
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    const bool pass = failures == 0 && checks > 0;
    std::printf("checks=%d failures=%d %s\n", checks, failures, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
#endif
