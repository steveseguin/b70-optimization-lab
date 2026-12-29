// Wave-2AU Track A: thread tiles of the GEMM of muse_glimmer_iq_strip_q8p.hpp (chain_all with gemm_v2, as Balanced and Speed have it).
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Every arm runs the shipped QuantKernel256 and UnpackKernel on the strips of pick_split(.., gemm_v2 = true), then one GEMM:
//   wide16x32   the shipped StripQ8pTeamKernel<Wide, false, chain, AHEAD>, for Q2_K the shipped mins kernel. The baseline
//   others      TileGemm below, with rows x columns of y per thread and WM x WN threads per work-group. `port` is Wide again, for the noise of the copy
// The order of every FP32 sum is that of the baseline, so all arms must give its bits. FP64 references: test_muse_2ar_iq_strip_v3_gpu.cpp.
// -DB70_2AU_MINS=0 leaves out Q2_K and its two kernels, -DB70_2AU_WIDER=0 the groups of 512 (384) rows of x.
// RESULT: no tile beats 16x32, so nothing of this went into the header. 8x64 loses 13 to 15% of the GEMM, 16x48 and 24x32 more, all with the same bits and
// without spills. 8x64 halves the loads of x per DPAS, but doubles those of the codes from SLM, since each load of 512 bytes then serves 8 rows and not 16:
// 576 bytes per DPAS in all, not 384. 16x48 needs 341, but its groups have 512 rows and 48 columns, and 43 of them are too few for 32 cores.
// Bytes of 0x7e lie before and behind y and behind every scratch buffer. cold: 128 MiB of noise read and 128 MiB written before every launch. warm: x is
// written after that.
// TOPS are 2 M N K over the device time of the GEMM launches; the peak of int8 XMX is 366.84 TOPS, DRAM reads 596.9 GB/s.
// Usage: test_muse_2au_strip_tile_gpu [reps [arm ...]]. Exit code: 0 only if something was checked and nothing failed, 2 for a bad command line.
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
    std::printf("test_muse_2au_strip_tile_gpu: skipped (B70_XE_LPG/host-only)\n");
    return 0;
}
#else
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace st = b70::muse::iqstrip;
namespace id = b70::iquant_detail;
#ifndef B70_2AU_MINS
#define B70_2AU_MINS 1
#endif
#ifndef B70_2AU_WIDER
#define B70_2AU_WIDER 1
#endif

namespace {
constexpr uint32_t kTypes[] = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_Q3_K,
#if B70_2AU_MINS
                               b70::GGML_Q2_K
#endif
};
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
namespace dev {
using namespace st::dev;
// StripQ8pTeamKernel (chain with the scales ahead, and mins) for any tile: 8 MT rows x 16 NT columns of y per thread, WM threads along M times WN along
// N in a work-group, 32 XB K of x per load.
template <int MT, int NT, int WM, int WN, int XB, bool UNROLL = false, bool MINS = false>
struct TileGemm : Props {
    static constexpr int WG = WM * WN, NB = 3, ROWS = 8 * MT * WM, COLS = 16 * NT * WN, CT = NT * WN, KC = 256, KB = KC / 32, UNITS = CT * (KC / 64);
    static constexpr uint32_t UOFF = CT * KB * 512, LOFF = UOFF + CT * 64, COFF = LOFF + (MINS ? CT * 64 : 0), BUF = COFF + (MINS ? CT * 512 : 0), SLM = NB * BUF;
    static_assert(WG <= 64 && SLM <= uint32_t(WG) * 2048 && KB % XB == 0 && UNITS <= WG && (XB == 1 || XB == 2));
    StripArgs a;
    int panel;

    ESIMD_INLINE void stage(int n0, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        const int u = (t + step * UNITS) % WG;
        if (u >= UNITS) return;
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
        if (j != 0) return;
        const size_t at = size_t(step) * a.npad + n0 + c * 16;
        F16 unit = 0.0f;
        if (there) unit = es::block_load<float, 16>(a.units + at, kAl64);   // 48 columns do not divide npad
        es::slm_block_store<float, 16>(buf + UOFF + c * 64u, unit, kAl64);
        if constexpr (MINS) {
            F16 low = 0.0f;
            if (there) low = es::block_load<float, 16>(a.neg_mins + at, kAl64);
            es::slm_block_store<float, 16>(buf + LOFF + c * 64u, low, kAl64);
            const unsigned side = unsigned(st::side_pitch(a.K)) - 1u;
            es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(a.mins), side, unsigned(a.n) - 1u, side, step * 8, n0 + c * 16);
            es::slm_block_store<uint32_t, 64>(buf + COFF + c * 512u, es::simd<uint32_t, 64>(v.template select<64, 1>(0)), kAl64);
            es::slm_block_store<uint32_t, 64>(buf + COFF + c * 512u + 256u, es::simd<uint32_t, 64>(v.template select<64, 1>(64)), kAl64);
        }
    }
    ESIMD_INLINE void sum(Acc (&acc)[NT][MT], uint32_t buf, int b, int ln, int m0) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) - 1u, height = unsigned(a.M) - 1u, pitch = unsigned(a.ldx) - 1u;
        Dots t[NT][MT];
        es::simd<float, 8 * MT> s;
        F16 d[NT];
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            #pragma unroll
            for (int i = 0; i < MT; ++i) t[c][i] = kBias;
        }
        const auto scales = [&]() SYCL_ESIMD_FUNCTION {
            const float* const from = a.s + size_t(b) * a.mpad + m0;
            if constexpr (MT == 3) {   // 24 floats are no block, and only 32-byte aligned
                #pragma unroll
                for (int i = 0; i < MT; ++i) s.template select<8, 1>(i * 8) = es::block_load<float, 8>(from + i * 8, es::properties{es::alignment<32>});
            } else if constexpr (MT == 1) s = es::block_load<float, 8>(from, es::properties{es::alignment<32>});
            else s = es::block_load<float, 8 * MT>(from, kAl64);
            #pragma unroll
            for (int c = 0; c < NT; ++c) d[c] = es::slm_block_load<float, 16>(buf + UOFF + uint32_t(ln * NT + c) * 64u, kAl64);
        };
        if constexpr (!MINS) scales();   // as the shipped kernels: mins loads them behind the DPAS
        const auto step = [&](int j) SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 64 * MT * XB> x = esx::lsc_load_2d<uint32_t, 8, 8 * MT, XB, false, false>(
                reinterpret_cast<const uint32_t*>(a.x), width, height, pitch, (b * KB + j) * 8, m0);
            auto xb = x.template bit_cast_view<int8_t>();
            #pragma unroll
            for (int h = 0; h < XB; ++h) {
                #pragma unroll
                for (int c = 0; c < NT; ++c) {
                    const uint32_t o = uint32_t((j + h) * CT + ln * NT + c);
                    es::simd<int8_t, 512> w;
                    w.template select<256, 1>(0) = es::slm_block_load<int8_t, 256>(buf + o * 512u, kAl64);
                    w.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + o * 512u + 256u, kAl64);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                        t[c][i] = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(t[c][i], w, es::simd<int8_t, 256>(xb.template select<256, 1>((h * MT + i) * 256)));
                }
            }
        };
        if constexpr (UNROLL) {
            #pragma unroll
            for (int j = 0; j < KB; j += XB) step(j);
        } else {
            #pragma unroll 1
            for (int j = 0; j < KB; j += XB) step(j);
        }
        es::simd<uint32_t, 64 * MT> side;
        if constexpr (MINS) {
            scales();
            side = esx::lsc_load_2d<uint32_t, 8, 8 * MT, 1, false, false>(
                reinterpret_cast<const uint32_t*>(a.sums), unsigned(a.sums_pitch) - 1u, height, unsigned(a.sums_pitch) - 1u, a.sums_at + b * 8, m0);
        }
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            [[maybe_unused]] const F16 off = d[c] * -kBiasF;
            F16 low;
            es::simd<uint8_t, 512> lw;
            if constexpr (MINS) {
                const uint32_t col = uint32_t(ln * NT + c);
                low = es::slm_block_load<float, 16>(buf + LOFF + col * 64u, kAl64);
                lw.template select<256, 1>(0) = es::slm_block_load<uint8_t, 256>(buf + COFF + col * 512u, kAl64);
                lw.template select<256, 1>(256) = es::slm_block_load<uint8_t, 256>(buf + COFF + col * 512u + 256u, kAl64);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                Dots ms;
                if constexpr (MINS)
                    ms = xmx::dpas<8, 8, int32_t, uint8_t, int8_t>(lw, es::simd<int8_t, 256>(side.template bit_cast_view<int8_t>().template select<256, 1>(i * 256)));
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const F16 dot = F16(t[c][i].template bit_cast_view<float>().template select<16, 1>(r * 16));
                    F16 p;
                    if constexpr (MINS) {
                        const F16 dot_f = dot - kBiasF, ms_f = F16(es::simd<int32_t, 16>(ms.template select<16, 1>(r * 16)));
                        const F16 prod2 = ms_f * low, err2 = esx::fma<float, 16>(ms_f, low, -prod2);
                        p = esx::fma<float, 16>(dot_f, d[c], prod2) + err2;
                    } else p = esx::fma<float, 16>(dot, d[c], off);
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
        const int n0 = (p * panel + r % w) * COLS, m0 = r / w * ROWS + id / WN * (8 * MT), n1 = n0 + ln * (16 * NT);
        const bool live = m0 < M && n1 < a.n;
        const unsigned height = unsigned(M) - 1u, yw = unsigned(a.n) * 4u - 1u, yp = unsigned(a.ldy) * 4u - 1u;
        Acc acc[NT][MT];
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
            if (b + 1 < steps) stage(n0, id, b + 1, uint32_t((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            if (live) sum(acc, uint32_t(b % NB) * BUF, b, ln, m0);
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int c = 0; c < NT; ++c) {
            if (n1 + c * 16 >= a.n) continue;
            #pragma unroll
            for (int i = 0; i < MT; ++i)   // M is a multiple of 8 here, but not always of 8 MT
                if (m0 + i * 8 < M) esx::lsc_store_2d<float, 16, 8>(a.y, yw, height, yp, n1 + c * 16, m0 + i * 8, acc[c][i]);
        }
    }
};
}   // namespace dev

using Submit = sycl::event (*)(sycl::queue&, const st::dev::StripArgs&);
// mins: the same tile for Q2_K, if there is one. big: strips of 3072 to 4096 rows, for groups of 512 rows of x, which leave a third of the card idle else
struct Arm { const char* what; Submit chain, mins; bool big; };
template <class K>
sycl::event shipped(sycl::queue& q, const st::dev::StripArgs& a) { return st::submit_team<K>(q, a); }
template <class K>
sycl::event swept(sycl::queue& q, const st::dev::StripArgs& a) {
    const size_t groups = size_t((a.n + K::COLS - 1) / K::COLS) * size_t((a.M + K::ROWS - 1) / K::ROWS);
    return q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{{}, a, std::max(1, st::kPanel * st::kTeamCols / K::COLS)});
}
#if B70_2AU_MINS
#define MINS_OF(...) __VA_ARGS__
#else
#define MINS_OF(...) nullptr
#endif
const Arm kArms[] = {
    {"wide16x32", shipped<st::dev::StripQ8pTeamKernel<st::dev::Wide, false, st::Math::chain, true>>,
     MINS_OF(shipped<st::dev::StripQ8pTeamKernel<st::dev::Wide, false, st::Math::mins>>), false},
    {"port", swept<dev::TileGemm<2, 2, 16, 2, 2>>, nullptr, false},
    {"w8x64", swept<dev::TileGemm<1, 4, 32, 1, 2>>, MINS_OF(swept<dev::TileGemm<1, 4, 32, 1, 2, false, true>>), false},
    {"w8x64 XB1", swept<dev::TileGemm<1, 4, 32, 1, 1>>, nullptr, false},
    {"w8x64 unroll", swept<dev::TileGemm<1, 4, 32, 1, 2, true>>, nullptr, false},
    {"w8x64_wg64", swept<dev::TileGemm<1, 4, 32, 2, 2>>, nullptr, false},
#if B70_2AU_WIDER
    {"w8x64 r512", swept<dev::TileGemm<1, 4, 64, 1, 2>>, nullptr, false},   // 64 threads for 512 rows: half the loads of codes from L2
    {"w16x48", swept<dev::TileGemm<2, 3, 32, 1, 1>>, nullptr, false},
    {"w16x48 big", swept<dev::TileGemm<2, 3, 32, 1, 1>>, nullptr, true},
    {"w24x32", swept<dev::TileGemm<3, 2, 16, 2, 1>>, nullptr, false},
#endif
};
constexpr size_t kNumArms = std::size(kArms);
bool runs(uint32_t t, const Arm& arm) { return t != b70::GGML_Q2_K || arm.mins; }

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
size_t act_bytes(uint32_t t, int M, int K) { return st::act_bytes(M, K, false, t == b70::GGML_Q2_K); }
st::Split split_of(uint32_t t, int M, Shape s, bool big) {
    if (big) return s.N == 19968 ? st::Split{3072, 2304} : s.N == 4096 ? st::Split{4096, 1792} : st::Split{3328, 2048};
    const size_t room = s.K == 6656 ? kHeadBytes : kFfBytes - act_bytes(t, M, s.K);
    return st::pick_split(t, M, s.N, s.K, room, false, st::kL2Set, t == b70::GGML_Q2_K, true, true);
}
// try_launch() with the GEMM of the arm. `events`: the queue has profiling.
void launch(sycl::queue& q, const iq::MuseIquantLuts& l, const Rooms& rooms, const Case& c, const float* x, float* y, int M, const Arm& arm,
            std::vector<std::pair<st::Stage, sycl::event>>* events) {
    const Shape s = c.s;
    const bool apart = s.K == 6656, mins = c.t == b70::GGML_Q2_K;
    int8_t* const act = reinterpret_cast<int8_t*>(apart ? (s.N <= 4096 ? rooms.up.p : rooms.gate.p) : rooms.up.p);
    int8_t* const strip = apart ? reinterpret_cast<int8_t*>(rooms.attn.p) : act + act_bytes(c.t, M, s.K);
    const st::Split sp = split_of(c.t, M, s, arm.big);
    if (st::strip_bytes(c.t, sp.n, sp.k, false, true) > (apart ? kHeadBytes : kFfBytes - act_bytes(c.t, M, s.K))) throw std::runtime_error("strip does not fit");
    const int mpad = st::pad32(M), band = s.K / 256;
    const st::ActLayout at = st::act_layout(M, s.K, false, mins);
    float* const xs = reinterpret_cast<float*>(act + at.scales);
    int8_t* const sums = mins ? act + at.sums : nullptr;
    const auto note = [&](st::Stage stage, sycl::event e) { if (events) events->emplace_back(stage, e); };
    using Q = st::dev::QuantKernel256;
    note(st::Stage::quant, q.parallel_for(sycl::nd_range<2>({size_t(mpad / Q::ROWS), size_t(s.K / 256)}, {size_t(Q::WG), 1}), Q{{}, x, act, xs, sums, M, s.K, mpad}));
    for (int n0 = 0; n0 < s.N; n0 += sp.n) {
        const int n = std::min(sp.n, s.N - n0), npad = st::pad64(n);
        for (int k0 = 0; k0 < s.K; k0 += sp.k) {
            const int k = std::min(sp.k, s.K - k0);
            const st::StripLayout to = st::strip_layout(c.t, n, k, false, true);
            const auto plane = [&](size_t offset) { return reinterpret_cast<float*>(strip + offset); };
            uint8_t* const low = reinterpret_cast<uint8_t*>(strip + to.mins);
            const auto unpack = [&]<uint32_t T>() {
                using K = st::dev::UnpackKernel<T>;
                const size_t tiles = size_t(n / 16) * size_t(k / 256), wg = size_t(K::WG);
                const uint32_t* const grid = st::is_k23(T) ? nullptr : l.grid(T);
                note(st::Stage::unpack, q.parallel_for(sycl::nd_range<1>((tiles + wg - 1) / wg * wg, wg),
                                                       K{{}, reinterpret_cast<const uint32_t*>(c.w.p) + (size_t(n0 / 16) * band + k0 / 256) * K::TILE, grid, strip,
                                                         plane(to.factors), plane(to.units), plane(to.neg_mins), low, n, k, npad, band, false}));
            };
            switch (c.t) {
                case b70::GGML_IQ3_S: unpack.template operator()<b70::GGML_IQ3_S>(); break;
                case b70::GGML_IQ3_XXS: unpack.template operator()<b70::GGML_IQ3_XXS>(); break;
                case b70::GGML_IQ2_S: unpack.template operator()<b70::GGML_IQ2_S>(); break;
#if B70_2AU_MINS
                case b70::GGML_Q2_K: unpack.template operator()<b70::GGML_Q2_K>(); break;
#endif
                default: unpack.template operator()<b70::GGML_Q3_K>(); break;
            }
            const st::dev::StripArgs a{strip, nullptr, act + k0, xs + size_t(k0 / 256) * mpad, y + n0, M, n, k, s.K, s.N, npad, mpad, k0 > 0, plane(to.units),
                                       plane(to.neg_mins), low, sums, st::side_pitch(s.K), k0 / 256 * 8};
            note(st::Stage::gemm, (mins ? arm.mins : arm.chain)(q, a));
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
        // [chain, mins][M = 512, 256][cold, warm][arm]: the sums of the GEMMs and of whole projections, and the worst GEMM against the baseline
        double gemm[2][2][2][kNumArms] = {}, span[2][2][2][kNumArms] = {}, ops[2][2] = {}, worst[2][2][2][kNumArms];
        std::fill_n(&worst[0][0][0][0], sizeof(worst) / sizeof(double), INFINITY);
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
                        if (!runs(t, kArms[a])) continue;
                        q.memset(y.p, kMark, y.n * 4);
                        launch(q, luts.l, rooms, c, x.p, y.p + kGuard, M, kArms[a], nullptr);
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
                        } else check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, who + ": not the bits of wide16x32");
                    }
                    check(rooms.clean(), label(t, s, M) + " wrote behind a scratch buffer");
                    const double work = 2.0 * M * s.N * s.K * 1e-6;
                    const int kind = t == b70::GGML_Q2_K;
                    ops[kind][mi] += work;
                    const st::Split sp = split_of(t, M, s, false);
                    std::printf("%-34s strips %dx%d\n", label(t, s, M).c_str(), sp.n, sp.k);
                    for (const int warm : {0, 1}) {
                        std::vector<std::vector<double>> g(kNumArms), u(kNumArms), w(kNumArms);
                        for (int r = 0; r <= reps; ++r)
                            for (size_t i = 0; i < arms.size(); ++i) {   // forth and back
                                const size_t a = arms[r % 2 ? arms.size() - 1 - i : i];
                                if (!runs(t, kArms[a])) continue;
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
                            if (!runs(t, kArms[a])) continue;
                            const double gm = median(g[a]), sp = median(w[a]), rel = 100 * (median(g[0]) / gm - 1);
                            gemm[kind][mi][warm][a] += gm, span[kind][mi][warm][a] += sp, worst[kind][mi][warm][a] = std::min(worst[kind][mi][warm][a], rel);
                            std::printf("  %s %-14s gemm_us %7.1f %6.1f TOPS (%4.1f%% of peak) %+6.1f%%  unpack_us %6.1f  all_us %7.1f %+6.1f%%\n", warm ? "warm" : "cold",
                                        kArms[a].what, gm, work / gm, 100 * work / gm / 366.84, rel, median(u[a]), sp, 100 * (median(w[0]) / sp - 1));
                        }
                    }
                    std::fflush(stdout);
                }
            }
        }
        for (const int kind : {0, 1})
            for (const int mi : {0, 1})
                for (const int warm : {0, 1})
                    for (const size_t a : arms) {
                        const double g = gemm[kind][mi][warm][a], u = span[kind][mi][warm][a];
                        if (g > 0)
                            std::printf("TOTAL %s M=%d %s %-14s gemm_us %8.1f %6.1f TOPS %+6.1f%%  all_us %8.1f %+6.1f%%  worst GEMM %+6.1f%%\n", kind ? "mins " : "chain", mi ? 256 : 512,
                                        warm ? "warm" : "cold", kArms[a].what, g, ops[kind][mi] / g, 100 * (gemm[kind][mi][warm][0] / g - 1), u,
                                        100 * (span[kind][mi][warm][0] / u - 1), worst[kind][mi][warm][a]);
                    }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    const bool pass = failures == 0 && checks > 0;
    std::printf("checks=%d failures=%d %s\n", checks, failures, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
#endif
