// Wave-21R Track A: Balanced Q6_K V6 prefill gate (xe2_dsv41_q6k_prefill_v6.hpp, deepseek41_q6k_qkv_v6.hpp).
// CPU: WN / C2 rules, cfg tables, I/O validation, the FP16 scale precondition, and a host mirror of the
// repacked-tile word / byte indexing the kernel uses (every folded weight equals the GGUF Q6_K dequant).
// GPU (--gpu, physical Card 4 only: ZE_AFFINITY_MASK=4, PCI 0000:a3:00.0):
//   every DeepSeek-V4.1 Q6_K projection shape (wo_a G = 8, wo_b, wq_b, engram_kv, output, wq_a, wkv):
//     cosine vs an FP32 reference (raw GGUF Q6_K dequant x FP32 X, double accumulation) >= 0.99999 at
//     M = 512 / 256 and the 257 tail; WN x C1 / C2 bit identity; grouped YH == RTE(clamp(Y)); 0 NaN/Inf;
//     no write past row M - 1; determinism.
//   dual QKV: identity with launch_dsv41_q6k_v6 on each weight alone and across every WN x C1 / C2.
//   wq_b + RoPE: memcmp == 0 vs launch_dsv41_q6k_v6_c2(wq_b) + rope_last64_inplace_f32(fast).
//   Negative I/O (try_launch false / explicit launch throws, outputs untouched).
//   Cold rotational A B B A (40 launches per block, rotating over up to 40 weight copies) vs the shipped
//     Balanced Q6_K route (M8 / MT DPAS on FP32 X, the grouped wo_a kernel); every V6 side pays its FP16 pack.
// The full deepseek41_prefill_fast.hpp does not AOT-build in a standalone TU, so the gate uses the light
// header and carries verbatim copies of dsv41_fast::PackF32ToFp16Kernel, the kquant constants and
// EsimdDsv41KQuantGroupedWoAKernel (the Python gate fails closed if any text differs).
#define B70_DSV41_Q5K_PREFILL_LIGHT 1
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_prefill_fast.hpp"
#endif
#include "gguf.hpp"
#include "deepseek41_q6k_qkv_v6.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace b70;
namespace v6 = b70::dsv41_q6k_v6;
namespace qk = b70::dsv41_q6k_qkv_v6;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

struct Shape {
    const char* name;
    int N, K, G;  // N per group
    int colstep;  // reference column sampling
};
// Unsloth DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS Q6_K projections.
const Shape kShapes[] = {
    {"wo_a", 1024, 4096, 8, 1},   {"wo_b", 5120, 8192, 1, 1},       {"wq_b", 32768, 1280, 1, 1},
    {"engram_kv", 25600, 6144, 1, 4}, {"output", 129280, 5120, 1, 16}, {"wq_a", 1280, 5120, 1, 1},
    {"wkv", 512, 5120, 1, 1},
};

float half_bits_to_float(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp(float(m), -24);
    if (e == 31) return m ? std::numeric_limits<float>::quiet_NaN() : (s ? -INFINITY : INFINITY);
    uint32_t b = s | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// Host mirror of dense_kquant_iq4xs_dpas::repack (tile_raw_hw_for_xmx<GGML_Q6_K>) for one 16-row band.
std::vector<uint8_t> repack_band(const uint8_t* raw, int nb) {
    constexpr size_t block_hw = 105, tile_hw = 16 * block_hw;
    std::vector<uint8_t> out(size_t(nb) * tile_hw * 2);
    const auto* src = reinterpret_cast<const uint16_t*>(raw);  // band rows are contiguous rows of nb blocks
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
    for (size_t p = 0; p < size_t(nb) * tile_hw; ++p) {
        const size_t b = p / tile_hw, t = p % tile_hw;
        size_t row = (t / 2) % 16, field = (t / 32) * 2 + (t & 1);
        if (t >= tile_hw - 16) row = t - (tile_hw - 16), field = block_hw - 1;
        dst[p] = src[(row * size_t(nb) + b) * block_hw + field];
    }
    return out;
}

// The kernel's folded weight for (column c, K k) of one repacked tile, with the kernel's word / byte arithmetic.
float folded(const uint8_t* tile, int c, int k) {
    auto word = [&](uint32_t w) {
        uint32_t v;
        std::memcpy(&v, tile + size_t(w) * 4, 4);
        return v;
    };
    const int H = k / 128, kh = k % 128, qd = kh / 32, l = kh % 32, P = qd >> 1, sel = qd & 1, h = l / 16;
    const int w = (l % 16) / 4, i = l % 4;
    const uint32_t ql = word(v6::kQlWord + H * 256 + sel * 128 + h * 64 + w * 16 + c);
    const uint32_t qh = word(v6::kQhWord + H * 128 + h * 64 + w * 16 + c);
    const uint32_t scw = word(v6::kScWord + (2 * H + P) * 16 + c);
    uint16_t dbits;
    std::memcpy(&dbits, tile + v6::kDHalf * 2 + c * 2, 2);
    const uint32_t q = ((ql >> (4 * P)) >> (8 * i) & 15u) | (((qh >> (4 * P + 2 * sel)) >> (8 * i) & 3u) << 4);
    const int8_t sc = int8_t(uint8_t(scw >> (8 * (2 * sel + h))));
    const float s = float(sc) * half_bits_to_float(dbits);
    return float(int(q)) * s + s * -32.0f;
}

std::vector<uint8_t> random_q6k(int rows, int K, std::mt19937_64& rng) {
    constexpr size_t block = 210;
    std::vector<uint8_t> w(size_t(rows) * size_t(K / 256) * block);
    for (size_t i = 0; i + 8 <= w.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(w.data() + i, &v, 8);
    }
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = uint16_t((4u << 10) | (rng() & 1023u));  // ~5e-4 .. 1e-3, positive
        std::memcpy(w.data() + i + 208, &d, 2);
    }
    return w;
}

bool scales_ok(const std::vector<uint8_t>& w) {
    for (size_t i = 0; i < w.size(); i += 210) {
        uint16_t d;
        std::memcpy(&d, w.data() + i + 208, 2);
        for (int j = 0; j < 16; ++j)
            if (!v6::q6k_v6_scale_ok(half_bits_to_float(d), int8_t(w[i + 192 + j]))) return false;
    }
    return true;
}

void cpu_tests() {
    check(v6::kTileBytes == 3360 && v6::kTileWords == 840, "Q6_K tile size");
    check(v6::c1_wn(5120, 256, 1) == 4 && v6::c1_wn(5120, 512, 1) == 8 && v6::c1_wn(32768, 256, 1) == 8 &&
          v6::c1_wn(1280, 256, 1) == 1 && v6::c1_wn(1280, 512, 1) == 2 && v6::c1_wn(512, 512, 1) == 1 &&
          v6::c1_wn(1024, 256, 8) == 8 && v6::c1_wn(129280, 256, 1) == 8, "c1_wn defaults");
    check(v6::wn_ok(129280, 8) && v6::wn_ok(1280, 8) && !v6::wn_ok(1312, 8) && !v6::wn_ok(1280, 16) && !v6::wn_ok(512, 3) &&
          !v6::wn_ok(16, 1), "wn_ok");
    check(v6::c2_rows_per_launch(5120, 512, 1) == 256 && v6::c2_rows_per_launch(5120, 256, 1) == 0 &&
          v6::c2_rows_per_launch(1024, 256, 8) == 0 && v6::c2_rows_per_launch(1024, 512, 8) == 0 &&
          v6::c2_rows_per_launch(32768, 512, 1) == 0, "C2 window");
    for (const Shape& s : kShapes)
        for (int m : {256, 512}) {
            const int c = v6::q6k_v6_cfg(s.N, s.K, s.G, m);
            std::printf("CFG name=%s M=%d cfg=%d\n", s.name, m, c);
            check(c == 0 || (v6::wn_ok(s.N, v6::cfg_wn(c)) && (c % 10 == 1 || (c % 10 == 2 &&
                  v6::c2_rows_per_launch(s.N, m, s.G) != 0))), "V6 cfg encoding");
        }
    for (int m : {256, 512}) {
        const int cd = qk::cfg_dual_qkv(m), cw = qk::cfg_wqb_rope(m);
        std::printf("CFG name=dual M=%d cfg=%d\n", m, cd);
        std::printf("CFG name=wqb_rope M=%d cfg=%d\n", m, cw);
        check(cd == 0 || (qk::dual_wn_ok(qk::cfg_wn(cd)) && cd % 10 == 1), "dual cfg encoding");
        check(cw == 0 || cw == 81, "wq_b cfg encoding (WN 8, C1)");
    }
    for (int m : {0, 1, 64, 128, 255, 257, 384, 511, 513, 1024}) {
        bool off = qk::cfg_dual_qkv(m) == 0 && qk::cfg_wqb_rope(m) == 0;
        for (const Shape& s : kShapes) off &= v6::q6k_v6_cfg(s.N, s.K, s.G, m) == 0;
        check(off, "cfg exact M buckets");
    }
    check(v6::q6k_v6_cfg(5120, 8192, 2, 512) == 0 && v6::q6k_v6_cfg(1024, 4096, 1, 512) == 0, "cfg unknown shape");

    check(v6::q6k_v6_scale_ok(0x1p-6f, 127) && v6::q6k_v6_scale_ok(0.0f, -128) &&
          v6::q6k_v6_scale_ok(65504.0f / 32.0f / 128.0f, -128), "scale precondition accepts");
    check(v6::q6k_v6_scale_ok(16.0f, 127) && !v6::q6k_v6_scale_ok(17.0f, 127) && !v6::q6k_v6_scale_ok(-17.0f, -128) && !v6::q6k_v6_scale_ok(INFINITY, 1) && !v6::q6k_v6_scale_ok(NAN, 1),
          "scale precondition rejects");

    // Kernel indexing mirror: every folded weight equals the GGUF dequant value (exact in FP32).
    std::mt19937_64 rng(0x21e6);
    const int K = 512, nb = K / 256;
    const auto raw = random_q6k(16, K, rng);
    check(scales_ok(raw), "synthetic scales satisfy the precondition");
    const auto packed = repack_band(raw.data(), nb);
    std::vector<float> ref(K);
    size_t exact = 0;
    for (int c = 0; c < 16; ++c) {
        dequant_row(GGML_Q6_K, raw.data() + size_t(c) * nb * 210, ref.data(), K);
        for (int k = 0; k < K; ++k) exact += folded(packed.data() + size_t(k / 256) * 3360, c, k % 256) == ref[k];
    }
    check(exact == size_t(16) * K, "kernel tile indexing == GGUF Q6_K dequant");
    std::printf("CPU_FOLD_MIRROR %zu/%d exact\n", exact, 16 * K);

    auto P = [](uintptr_t a) { return reinterpret_cast<void*>(a); };
    const uintptr_t w = 0x10000000, x = 0x30000000, y = 0x50000000, yh = 0x70000000;
    auto io = [&](uintptr_t W, uintptr_t X, uintptr_t Y, uintptr_t YH, int M, int N, int Kk, int G) {
        return v6::valid_v6_io(P(W), P(X), P(Y), P(YH), M, N, Kk, G, G * Kk, G * N);
    };
    check(io(w, x, y, 0, 512, 5120, 8192, 1) && io(w, x, y, 0, 1, 512, 5120, 1) && io(w, x, 0, yh, 512, 1024, 4096, 8) &&
          io(w, x, y, yh, 257, 1024, 4096, 8), "V6 I/O valid");
    check(!io(0, x, y, 0, 512, 5120, 8192, 1) && !io(w, 0, y, 0, 512, 5120, 8192, 1) &&
          !io(w, x, 0, 0, 512, 5120, 8192, 1) && !io(w, x, y, yh, 512, 5120, 8192, 1) &&
          !io(w, x, y, 0, 512, 1024, 4096, 8), "V6 I/O: Y / YH contract");
    check(!io(w + 32, x, y, 0, 512, 5120, 8192, 1) && !io(w, x + 2, y, 0, 512, 5120, 8192, 1) &&
          !io(w, x, y + 16, 0, 512, 5120, 8192, 1) && !io(w, x, 0, yh + 8, 512, 1024, 4096, 8), "V6 alignment");
    check(!io(w, x, y, 0, 0, 5120, 8192, 1) && !io(w, x, y, 0, 512, 5120 + 16, 8192, 1) &&
          !io(w, x, y, 0, 512, 5120, 8192 + 64, 1) && !io(w, x, y, 0, 512, 5120, 8192, 2), "V6 shape reject");
    check(!io(w, x, x, 0, 512, 5120, 8192, 1) && !io(w, x, w + 64, 0, 512, 5120, 8192, 1) &&
          !io(w, x, y, y + 64, 512, 1024, 4096, 8), "V6 overlap reject");
    check(!io(UINTPTR_MAX - 63, x, y, 0, 512, 5120, 8192, 1), "V6 pointer overflow reject");
    const uintptr_t wa = 0x10000000, wk = 0x20000000, ya = 0x40000000, yk = 0x50000000, cs = 0x60000000;
    check(qk::valid_dual_qkv_io(P(wa), P(wk), P(x), P(ya), P(yk), 512) &&
          qk::valid_dual_qkv_io(P(wa), P(wa), P(x), P(ya), P(yk), 257), "dual I/O valid");
    check(!qk::valid_dual_qkv_io(P(wa), P(wk), P(x), P(ya), P(ya + 64), 512) &&
          !qk::valid_dual_qkv_io(P(wa + 32), P(wk), P(x), P(ya), P(yk), 512) &&
          !qk::valid_dual_qkv_io(P(wa), P(wk), P(x), P(wa + 64), P(yk), 512), "dual I/O reject");
    check(qk::dual_w_bytes(1280) == size_t(80) * 20 * 3360 && qk::wqb_w_bytes() == size_t(2048) * 5 * 3360,
          "Q6_K weight sizes");
    check(qk::valid_wqb_rope_io(P(w), P(x), P(y), P(cs), 512) &&
          !qk::valid_wqb_rope_io(P(w), P(x), P(y), P(y + 64), 512) &&
          !qk::valid_wqb_rope_io(P(w), P(x), P(y), P(cs + 4), 512) &&
          !qk::valid_wqb_rope_io(P(w), P(x), P(y), P(cs), 0), "wq_b I/O");
    bool wqb_rule = true;
    for (int m = 1; m <= 4096; ++m) wqb_rule &= qk::wqb_wn(m) == 8 && qk::wqb_c2_rows_per_launch(m) == 0;
    check(wqb_rule, "wq_b: WN 8, C2 never splits");
#ifdef B70_SHARED_HOST_ONLY
    struct NoQueue {} nq;
    auto F = [](uintptr_t a) { return reinterpret_cast<float*>(a); };
    check(!v6::try_launch_dsv41_q6k_v6_c2(nq, P(w), P(x), F(y), nullptr, 512, 5120, 8192, 1, 8192, 5120),
          "host-only V6 stub returns false");
    check(!qk::try_launch_dsv41_q6k_dual_qkv_prefill_v6(nq, P(wa), P(wk), P(x), F(ya), F(yk), 512, 1280, 512, 5120),
          "host-only dual stub returns false");
    check(!qk::try_launch_dsv41_q6k_wqb_rope_prefill_v6(nq, P(w), P(x), F(y), F(cs), 0, 512, 1, 32768, 1280),
          "host-only wq_b stub returns false");
#endif
    std::printf("CPU checks=%d failures=0\n", checks);
}

#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
using namespace b70;
namespace dp = b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;
constexpr int kMM = 512;
constexpr int kSlots = 40;  // launches per timed block; weight copies rotate (cold weights every launch)
constexpr int kRounds = 7;
constexpr double kV6Gate = 1.08, kDualGate = 1.10, kWqbGate = 1.08, kMinCos = 0.99999;
constexpr size_t kSlotBudget = size_t(1600) << 20;
const char* kCardPci = "0000:a3:00.0";

// Verbatim copy of deepseek41_prefill_fast.hpp dsv41_fast::PackF32ToFp16Kernel and its launch grid.
// BEGIN PackF32ToFp16Kernel
struct PackF32ToFp16Kernel {
    const float* src;
    sycl::half* dst;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        // Eight coalesced float4 loads per item. vec::load/store accept
        // scalar alignment, including a short final vector.
        const size_t first = it.get_group(0) * 128 * 32 + it.get_local_id(0) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t i = first + j * 128 * 4;
            if (i + 4 <= count) {
                sycl::float4 x;
                x.load(0, src + i);
                sycl::clamp(x, -65504.0f, 65504.0f).convert<sycl::half, sycl::rounding_mode::rte>().store(0, dst + i);
            } else {
                for (size_t k = i; k < count; ++k) {
                    const sycl::vec<float, 1> sv(sycl::clamp(src[k], -65504.0f, 65504.0f));
                    dst[k] = sv.convert<sycl::half, sycl::rounding_mode::rte>()[0];
                }
            }
        }
    }
};
// END PackF32ToFp16Kernel

void pack_f32_to_fp16(sycl::queue& q, const float* src, sycl::half* dst, size_t n) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128), PackF32ToFp16Kernel{src, dst, n}));
}

// Verbatim copies of the dsv41_fast::kquant constants and the shipped grouped wo_a kernel.
namespace kquant {
// BEGIN kquant
inline constexpr int groups = dsv41_attn::kOGroups;
inline constexpr int x_pitch = dsv41_attn::kHeads * dsv41_attn::kHeadDim;
inline constexpr int group_k = x_pitch / groups, group_n = dsv41_attn::kOLora;
inline constexpr int y_pitch = groups * group_n;

// Byte offsets in a packed 16-column tile. Each 4-byte field in a GGUF
// block becomes 64 bytes. A 32-value subgroup consumes two 16-value halves.
struct Subgroup {
    int s; // 0..7 in K order
    constexpr int q5_low(int j) const { return 768 + (s / 2) * 512 + j * 256; }
    constexpr int q5_high(int j) const { return 256 + j * 256; }
    constexpr int q6_low(int j) const { return (s / 4) * 1024 + (s % 2) * 512 + j * 256; }
    constexpr int q6_high(int j) const { return 2048 + (s / 4) * 512 + j * 256; }
    constexpr int q6_scales() const { return 3072 + (s / 2) * 64; }
};
// END kquant
}  // namespace kquant
// BEGIN EsimdDsv41KQuantGroupedWoAKernel
template<uint32_t WType>
struct EsimdDsv41KQuantGroupedWoAKernel {
    static_assert(WType == GGML_Q5_K || WType == GGML_Q6_K);
    using Layout = dense_kquant_iq4xs_dpas::DenseLayout<WType, 8, 2, 1, 4, 4>;
    static_assert(Layout::BYTES == (WType == GGML_Q5_K ? 38912u : 43264u));
    static constexpr int tiles = kquant::group_n / (16 * Layout::TILES);
    const uint8_t* W;
    const float* X;
    float* Y;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        constexpr int N = kquant::group_n, K = kquant::group_k, nb = K / 256;
        constexpr size_t group_bytes = (N / 16) * nb * dp::xmx_tile_bytes(WType);
        constexpr unsigned width = K * sizeof(float) - 1u, pitch = kquant::x_pitch * sizeof(float) - 1u;
        static_assert(group_bytes == (WType == GGML_Q5_K ? 2883584u : 3440640u));
        static_assert(pitch < (1u << 24));
        es::slm_init<Layout::BYTES>();
        const int gn = int(it.get_group(0)), g = gn / tiles;
        const Layout l{int(it.get_local_id(0)), int(it.get_local_id(1)), gn % tiles, int(it.get_group(1))};
        const int rows = std::max(0, std::min(8, M - l.row()));
        // Empty panels still stage weights and participate in every barrier.
        // Keep their pointers in range and give the epilogue zero store tasks.
        const size_t row = rows ? size_t(l.row()) : 0;
        const float* xp = X + row * kquant::x_pitch + g * K;
        float* yp = Y + row * kquant::y_pitch + g * N;
        es::simd<float, 128> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        dp::dense_blocks(l, W + size_t(g) * group_bytes, N, nb, [&](int b) SYCL_ESIMD_FUNCTION {
            if (!rows) return;
            const unsigned height = static_cast<unsigned>(rows - 1);
            #pragma nounroll
            for (int s = 0; s < 8; ++s) {
                const kquant::Subgroup sg{s};
                const int k = b * 256 + s * 32;
                const auto x0 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xp, width, height, pitch, k, 0);
                const auto x1 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xp, width, height, pitch, k + 16, 0);
                const es::simd<hf, 128> a0 = es::min(es::max(x0, -65504.0f), 65504.0f);
                const es::simd<hf, 128> a1 = es::min(es::max(x1, -65504.0f), 65504.0f);
                es::simd<float, 8> sx;
                if constexpr (WType == GGML_Q5_K) {
                    // Same FP32 tree as load_x_pair_hf_sum, before half rounding.
                    es::simd<float, 128> v = x0 + x1;
                    es::simd<float, 64> v8 = v.select<64, 2>(0) + v.select<64, 2>(1);
                    es::simd<float, 32> v4 = v8.select<32, 2>(0) + v8.select<32, 2>(1);
                    es::simd<float, 16> v2 = v4.select<16, 2>(0) + v4.select<16, 2>(1);
                    sx = v2.select<8, 2>(0) + v2.select<8, 2>(1);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t slot = l.slot(nt);
                    es::simd<float, 128> sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int lo = WType == GGML_Q5_K ? sg.q5_low(j) : sg.q6_low(j);
                        const int hi = WType == GGML_Q5_K ? sg.q5_high(j) : sg.q6_high(j);
                        auto ql = dp::load_local<uint32_t, 64>(slot + lo);
                        auto qh = dp::load_local<uint32_t, 64>(slot + hi);
                        es::simd<hf, 256> bw;
                        if constexpr (WType == GGML_Q5_K) {
                            dp::unpack_k45_vnni_16<true>(
                                ql.select<16, 1>(0), ql.select<16, 1>(16), ql.select<16, 1>(32), ql.select<16, 1>(48),
                                qh.select<16, 1>(0), qh.select<16, 1>(16), qh.select<16, 1>(32), qh.select<16, 1>(48),
                                (s & 1) * 4, s, bw);
                            sum = es::xmx::dpas<8, 8, float>(sum, bw, j ? a1 : a0);
                        } else {
                            dp::unpack_q6k_vnni_16(
                                ql.select<16, 1>(0), ql.select<16, 1>(16), ql.select<16, 1>(32), ql.select<16, 1>(48),
                                qh.select<16, 1>(0), qh.select<16, 1>(16), qh.select<16, 1>(32), qh.select<16, 1>(48),
                                ((s >> 1) & 1) * 4, (s & 3) * 2, bw);
                            auto dot = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, j ? a1 : a0);
                            auto sc = dp::load_local<uint32_t, 16>(slot + sg.q6_scales());
                            es::simd<int8_t, 64> scales = sc.bit_cast_view<int8_t>();
                            auto du = dp::load_local<uint16_t, 16>(slot + 3328u);
                            const es::simd<float, 16> d = es::simd<float, 16>(du.bit_cast_view<hf>());
                            dp::scale_acc_rc<8>(acc[nt], dot,
                                es::simd<float, 16>(scales.select<16, 4>(2 * (s & 1) + j)) * d);
                        }
                    }
                    if constexpr (WType == GGML_Q5_K) {
                        es::simd<float, 16> d0, dm0, d1, dm1;
                        dp::decode_k45_scales_16(dp::load_local<uint32_t, 64>(slot), s / 2, d0, dm0, d1, dm1);
                        dp::scale_bias_acc_rc<8>(acc[nt], sum, (s & 1) ? d1 : d0, (s & 1) ? dm1 : dm0, sx);
                    }
                }
            }
        });
        dp::epilogue_reduce_store<8, 2, 4, 0>(l.lane, l.tid, l.tile0() * 16, kquant::y_pitch,
                                              rows, acc, yp, nullptr, false);
    }
};
// END EsimdDsv41KQuantGroupedWoAKernel

void shipped_grouped_wo_a(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int M) {
    using Kernel = EsimdDsv41KQuantGroupedWoAKernel<GGML_Q6_K>;
    const sycl::nd_range<2> grid({kquant::groups * Kernel::tiles * 4, ((size_t(M) + 31) / 32) * 4}, {4, 4});
    prof_emit(q.parallel_for(grid, Kernel{W, X, Y, M}));
}

// The graph's Balanced dense route for a packed Q6_K projection (project_dense with fast_kquant_prefill):
// dsv41_fast::kquant::mt_wins(Q6_K) = N >= 4096 && K < 2048 && M >= 64 -> launch_dsv41_kquant_prefill_mt
// (one MT_M = 4 panel launch when M % 32 == 0), else launch_dense_dpas_m8. Returns the route name.
const char* shipped_dense(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int M, int N, int K) {
    if (N >= 4096 && K < 2048 && M >= 64 && M % 32 == 0) {
        prof_emit(dp::launch_dense_dpas_slice<8, 2, 1, 4, 4, false>(q, GGML_Q6_K, W, X, Y, N, K, M, nullptr, false));
        return "MT";
    }
    check(dp::launch_dense_dpas_m8(q, GGML_Q6_K, W, X, Y, N, K, M, nullptr, false, nullptr, N,
                                   ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit), "M8 DPAS route");
    return "M8";
}

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        q.wait_and_throw();
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
    void poison() { q.memset(p, 0xff, n * sizeof(T)).wait_and_throw(); }
};

template<class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

enum Pattern { Random, PosBias, Wide, Outlier, Cancel, kPatterns };
constexpr const char* kPatternName[] = {"random", "posbias", "wide", "outlier", "cancel"};

Floats inputs(Pattern p, size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    Floats x(n);
    for (size_t i = 0; i < n; ++i) {
        switch (p) {
            case Random: x[i] = 2.0f * u(rng); break;
            case PosBias: x[i] = 0.5f + 0.5f * u(rng); break;
            case Wide: x[i] = std::copysign(std::exp2(8.0f * u(rng)), u(rng)); break;
            case Outlier: x[i] = (rng() & 127u) ? 0.5f * u(rng) : std::copysign(550.0f + 450.0f * u(rng), u(rng)); break;
            case Cancel: x[i] = (i & 1) ? -x[i - 1] * (1.0f + 0x1p-8f * u(rng)) : 1.0f + 0.5f * u(rng); break;
            default: break;
        }
    }
    return x;
}

const std::vector<int> kRows{0, 1, 2, 3, 4, 5, 6, 7, 31, 32, 100, 127, 128, 200, 255, 256, 300, 383, 384, 450, 505, 511};

// Sampled weight rows (output columns), dequantized once: cols[ci] and wf[ci * K ...].
struct RefW {
    std::vector<int> cols;
    Floats wf;
};
RefW ref_weights(const Bytes& raw, int rows, int K, int step) {
    RefW r;
    for (int c = 0; c < rows; c += step) r.cols.push_back(c);
    r.wf.resize(r.cols.size() * size_t(K));
    const size_t rb = size_t(K / 256) * 210u;
    for (size_t ci = 0; ci < r.cols.size(); ++ci)
        dequant_row(GGML_Q6_K, raw.data() + size_t(r.cols[ci]) * rb, r.wf.data() + ci * K, K);
    return r;
}

// out[ri * cols + ci] = sum_k W[col, k] * X[row, g * K + k], g = col / Ng.
std::vector<double> reference(const RefW& w, int K, int Ng, int x_pitch, const Floats& x) {
    const size_t nc = w.cols.size();
    std::vector<double> out(kRows.size() * nc, 0.0);
    const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t)
        pool.emplace_back([&, t] {
            for (size_t ci = t; ci < nc; ci += nt) {
                const float* a = w.wf.data() + ci * K;
                const size_t xo = size_t(w.cols[ci] / Ng) * K;
                for (size_t ri = 0; ri < kRows.size(); ++ri) {
                    const float* xr = x.data() + size_t(kRows[ri]) * x_pitch + xo;
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += double(a[k]) * double(xr[k]);
                    out[ri * nc + ci] = s;
                }
            }
        });
    for (auto& th : pool) th.join();
    return out;
}

double cosine(const Floats& y, int pitch, const RefW& w, const std::vector<double>& ref, int M) {
    double dot = 0, na = 0, nb = 0;
    const size_t nc = w.cols.size();
    for (size_t ri = 0; ri < kRows.size(); ++ri) {
        if (kRows[ri] >= M) continue;
        for (size_t ci = 0; ci < nc; ++ci) {
            const double a = y[size_t(kRows[ri]) * pitch + w.cols[ci]], b = ref[ri * nc + ci];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
    }
    const double r = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
    return std::isfinite(r) ? r : 0.0;
}

template<class T>
bool finite_rows(const std::vector<T>& y, size_t n, int M) {
    for (size_t i = 0; i < size_t(M) * n; ++i)
        if (!std::isfinite(float(y[i]))) return false;
    return true;
}
template<class T>
bool tail_clean(const std::vector<T>& y, size_t n, int M) {
    const auto* t = reinterpret_cast<const uint8_t*>(y.data() + size_t(M) * n);
    for (size_t i = 0; i < size_t(kMM - M) * n * sizeof(T); ++i)
        if (t[i] != 0xffu) return false;
    return true;
}

double min_cos = 1.0, min_cos_base = 1.0;
int id_ok = 0, id_total = 0, wqb_ok = 0, wqb_total = 0, tail_ok = 0, tail_total = 0, det_ok = 0, det_total = 0;
int neg_ok = 0, neg_total = 0, fin_ok = 0, fin_total = 0, nt_ok = 0, nt_total = 0;

void count(bool ok, int& good, int& total, const char* what) {
    ++total;
    good += ok;
    check(ok, what);
}

double block_us(sycl::queue& q, const std::function<void(int)>& launch) {
    q.wait_and_throw();
    const auto t0 = Clock::now();
    for (int i = 0; i < kSlots; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kSlots;
}

double screen(sycl::queue& q, const std::function<void(int)>& f) {
    block_us(q, f);
    std::array<double, 5> t{};
    for (auto& v : t) v = block_us(q, f);
    std::sort(t.begin(), t.end());
    return t[2];
}

// Cold rotational A B B A: median over kRounds of (A1 + A2) / 2 and (B1 + B2) / 2. Returns A / B.
double abba(sycl::queue& q, const char* label, int M, const std::function<void(int)>& a,
            const std::function<void(int)>& b) {
    block_us(q, a);
    block_us(q, b);
    std::array<double, kRounds> ta{}, tb{};
    for (int r = 0; r < kRounds; ++r) {
        const double a1 = block_us(q, a), b1 = block_us(q, b);
        const double b2 = block_us(q, b), a2 = block_us(q, a);
        ta[size_t(r)] = (a1 + a2) / 2;
        tb[size_t(r)] = (b1 + b2) / 2;
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    const double au = ta[kRounds / 2], bu = tb[kRounds / 2];
    std::printf("ABBA M=%3d %-40s base_us=%9.3f new_us=%9.3f speedup=%7.4fx spread_base=%.3f spread_new=%.3f\n", M,
                label, au, bu, au / bu, ta[kRounds - 1] / ta[0], tb[kRounds - 1] / tb[0]);
    return au / bu;
}

template<class Fn>
void expect_throw(Fn&& fn, const char* what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) std::printf("NEGATIVE_LAUNCHED %s\n", what);
    count(threw, neg_ok, neg_total, what);
}

// V6 launch for a shape at an explicit config (WN * 10 + C).
void v6_launch(sycl::queue& q, const Shape& s, const uint8_t* W, const hf* xh, float* y, hf* yh, int M, int cfg) {
    const bool g = s.G == 8;
    if (v6::cfg_c2(cfg))
        v6::launch_dsv41_q6k_v6_c2(q, W, xh, y, g ? yh : nullptr, M, s.N, s.K, s.G, s.G * s.K, s.G * s.N,
                                   v6::cfg_wn(cfg));
    else
        v6::launch_dsv41_q6k_v6(q, W, xh, y, g ? yh : nullptr, M, s.N, s.K, s.G, s.G * s.K, s.G * s.N,
                                v6::cfg_wn(cfg));
}

std::vector<int> configs(const Shape& s, int M) {
    std::vector<int> c;
    for (int wn : {1, 2, 4, 8}) {
        if (!v6::wn_ok(s.N, wn)) continue;
        c.push_back(wn * 10 + 1);
        if (v6::c2_rows_per_launch(s.N, M, s.G)) c.push_back(wn * 10 + 2);
    }
    return c;
}

void shape_tests(sycl::queue& q, const Shape& s, std::mt19937_64& wrng, std::mt19937& rng) {
    const int rows = s.N * s.G, xp = s.G * s.K, yp = s.G * s.N;
    const bool g = s.G == 8;
    const Bytes raw = random_q6k(rows, s.K, wrng);
    check(scales_ok(raw), "synthetic Q6_K scales satisfy the FP16 precondition");
    const RefW rw = ref_weights(raw, rows, s.K, s.colstep);
    Buffer<uint8_t> w(q, raw);
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q6_K, w.p, rows, s.K), "repack");
    const size_t xn = size_t(kMM) * xp, yn = size_t(kMM) * yp;
    Buffer<float> xf(q, xn), yb(q, yn), yv(q, yn), yd(q, yn);
    Buffer<hf> xh(q, xn), yh(q, yn), yh2(q, yn);
    const bool big = size_t(rows) * s.K > (size_t(64) << 20);
    const std::vector<Pattern> pats = big ? std::vector<Pattern>{Random, Outlier}
                                          : std::vector<Pattern>{Random, PosBias, Wide, Outlier, Cancel};
    const int c1 = v6::c1_wn(s.N, kMM, s.G) * 10 + 1;
    for (Pattern p : pats) {
        const Floats x = inputs(p, xn, rng);
        q.memcpy(xf.p, x.data(), xn * 4).wait_and_throw();
        pack_f32_to_fp16(q, xf.p, xh.p, xn);
        const std::vector<double> ref = reference(rw, s.K, s.N, xp, x);
        for (int M : {512, 256, 257}) {
            yb.poison();
            const char* route = "grouped";
            if (g) shipped_grouped_wo_a(q, w.p, xf.p, yb.p, M);
            else route = shipped_dense(q, w.p, xf.p, yb.p, M, s.N, s.K);
            yv.poison();
            yh.poison();
            v6_launch(q, s, w.p, xh.p, yv.p, yh.p, M, c1);
            const Floats y = yv.read(), base = yb.read();
            const double c = cosine(y, yp, rw, ref, M), cb = cosine(base, yp, rw, ref, M);
            min_cos = std::min(min_cos, c);
            if (M != 257) min_cos_base = std::min(min_cos_base, cb);
            std::printf("ACC name=%-9s M=%3d pattern=%-7s cos=%.9f base_cos=%.9f base_route=%s\n", s.name, M,
                        kPatternName[p], c, cb, route);
            check(c >= kMinCos, "V6 Q6_K cosine vs FP32 reference");
            count(finite_rows(y, yp, M), fin_ok, fin_total, "V6 NaN/Inf");
            if (M < kMM) count(tail_clean(y, yp, M), tail_ok, tail_total, "V6 wrote past row M - 1");
            if (g) {  // YH == RTE(clamp(Y)) bit for bit; tail untouched
                const std::vector<hf> h = yh.read();
                bool ok = true;
                for (size_t i = 0; i < size_t(M) * yp && ok; ++i) {
                    const _Float16 e = _Float16(std::min(std::max(y[i], -65504.0f), 65504.0f));
                    ok = std::memcmp(&e, &h[i], 2) == 0;
                }
                count(ok, id_ok, id_total, "grouped YH == RTE(clamp(Y))");
                if (M < kMM) count(tail_clean(h, yp, M), tail_ok, tail_total, "V6 YH wrote past row M - 1");
            }
            if (p != pats[0]) continue;
            for (int cfg : configs(s, M)) {
                yd.poison();
                yh2.poison();
                v6_launch(q, s, w.p, xh.p, yd.p, yh2.p, M, cfg);
                const bool ok = same(yd.read(), y) && (!g || same(yh2.read(), yh.read()));
                if (!ok) std::printf("IDENTITY_FAIL name=%s M=%d cfg=%d\n", s.name, M, cfg);
                count(ok, id_ok, id_total, "V6 WN / C1 / C2 bit identity");
            }
            if (g) {  // YH-only launch writes the same YH
                yh2.poison();
                v6::launch_dsv41_q6k_v6(q, w.p, xh.p, nullptr, yh2.p, M, s.N, s.K, s.G, xp, yp);
                count(same(yh2.read(), yh.read()), id_ok, id_total, "grouped YH-only == YH with Y");
            }
            yd.poison();
            v6_launch(q, s, w.p, xh.p, yd.p, yh2.p, M, c1);
            count(same(yd.read(), y), det_ok, det_total, "V6 run-to-run determinism");
        }
    }

    // Cold rotational A B B A vs the shipped route; the V6 side pays its FP16 pack.
    q.memcpy(xf.p, inputs(Random, xn, rng).data(), xn * 4).wait_and_throw();
    const size_t wb = raw.size();
    const int nslots = int(std::max<size_t>(2, std::min<size_t>(kSlots, kSlotBudget / wb)));
    Buffer<uint8_t> sw(q, wb * size_t(nslots));
    for (int i = 0; i < nslots; ++i) q.memcpy(sw.p + size_t(i) * wb, w.p, wb);
    q.wait_and_throw();
    auto W = [&](int i) { return sw.p + size_t(i % nslots) * wb; };
    for (int M : {512, 256}) {
        const char* route = "grouped";
        auto base = [&](int i) {
            if (g) shipped_grouped_wo_a(q, W(i), xf.p, yb.p, M);
            else route = shipped_dense(q, W(i), xf.p, yb.p, M, s.N, s.K);
        };
        auto with = [&](int cfg) {
            return [&, cfg](int i) {
                pack_f32_to_fp16(q, xf.p, xh.p, size_t(M) * xp);
                v6_launch(q, s, W(i), xh.p, yv.p, yh.p, M, cfg);
            };
        };
        const double s0 = screen(q, base);
        int best = c1;
        double best_us = 1e30;
        for (int cfg : configs(s, M)) {
            const double t = screen(q, with(cfg));
            std::printf("SCREEN name=%-9s M=%3d cfg=%d us=%10.3f vs_base=%7.4fx\n", s.name, M, cfg, t, s0 / t);
            if (t < best_us) best_us = t, best = cfg;
        }
        const int cfg = v6::q6k_v6_cfg(s.N, s.K, s.G, M);
        const int use = cfg ? cfg : best;
        std::printf("SCREEN_PICK name=%s M=%d pick=%d cfg=%d base(%s)_us=%.3f slots=%d\n", s.name, M, best, cfg, route,
                    s0, nslots);
        char label[96];
        std::snprintf(label, sizeof(label), "%s pack+V6 cfg=%d%s vs %s", s.name, use, cfg ? " (table)" : "", route);
        double sp;
        if (cfg) {
            sp = abba(q, label, M, base, [&](int i) {
                pack_f32_to_fp16(q, xf.p, xh.p, size_t(M) * xp);
                check(v6::try_launch_dsv41_q6k_v6_c2(q, W(i), xh.p, yv.p, g ? yh.p : nullptr, M, s.N, s.K, s.G, xp, yp),
                      "V6 try_launch");
            });
        } else {
            sp = abba(q, label, M, base, with(use));
        }
        std::printf("SPEEDUP name=%s M=%d speedup=%.4f cfg=%d pick=%d base=%s gate=%.2f %s\n", s.name, M, sp, cfg, use,
                    route, kV6Gate, sp >= kV6Gate ? "HIT" : "MISS");
    }
}

void qkv_tests(sycl::queue& q, std::mt19937_64& wrng, std::mt19937& rng) {
    constexpr int kE = qk::kEmbd, kNa = qk::kNqa, kNk = qk::kNkv, kQb = qk::kQDim, kL = qk::kQLora;
    const Bytes raw_a = random_q6k(kNa, kE, wrng), raw_k = random_q6k(kNk, kE, wrng), raw_b = random_q6k(kQb, kL, wrng);
    check(scales_ok(raw_a) && scales_ok(raw_k) && scales_ok(raw_b), "QKV scales precondition");
    const RefW rwa = ref_weights(raw_a, kNa, kE, 1), rwk = ref_weights(raw_k, kNk, kE, 1);
    Buffer<uint8_t> wa(q, raw_a), wk(q, raw_k), wb(q, raw_b);
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q6_K, wa.p, kNa, kE) &&
          dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q6_K, wk.p, kNk, kE) &&
          dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q6_K, wb.p, kQb, kL), "QKV repack");
    const size_t xn = size_t(kMM) * kE, an = size_t(kMM) * kNa, kn = size_t(kMM) * kNk, ln = size_t(kMM) * kL;
    const size_t yn = size_t(kMM) * kQb;
    Buffer<float> xf(q, xn), xlf(q, ln), qa_b(q, an), kv_b(q, kn), qa_n(q, an), kv_n(q, kn), qa_d(q, an), kv_d(q, kn);
    Buffer<float> yb(q, yn), yf(q, yn), cs(q, qk::rope_cs_floats(kMM));
    Buffer<hf> xh(q, xn), xl(q, ln);

    // ---- Negative I/O ----
    {
        qa_n.poison();
        kv_n.poison();
        yf.poison();
        cs.poison();
        const auto a0 = qa_n.read(), k0 = kv_n.read(), y0 = yf.read(), c0 = cs.read();
        const int imax = std::numeric_limits<int32_t>::max();
        auto dno = [&](const void* A, const void* B, const hf* X, float* QA, float* KV, int M, int na, int nk, int k,
                       const char* what) {
            const bool r = qk::try_launch_dsv41_q6k_dual_qkv_prefill_v6(q, A, B, X, QA, KV, M, na, nk, k);
            if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
            count(!r, neg_ok, neg_total, what);
        };
        auto wno = [&](const void* Wp, const hf* X, float* Y, float* C, int pos0, int M, int ratio, int n, int k,
                       const char* what) {
            const bool r = qk::try_launch_dsv41_q6k_wqb_rope_prefill_v6(q, Wp, X, Y, C, pos0, M, ratio, n, k);
            if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
            count(!r, neg_ok, neg_total, what);
        };
        auto vno = [&](const void* Wp, const hf* X, float* Y, hf* YH, int M, int N, int K, int G, const char* what) {
            const bool r = v6::try_launch_dsv41_q6k_v6_c2(q, Wp, X, Y, YH, M, N, K, G, G * K, G * N);
            if (r) std::printf("NEGATIVE_LAUNCHED %s\n", what);
            count(!r, neg_ok, neg_total, what);
        };
        for (int M : {256, 512}) {
            dno(nullptr, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, kNk, kE, "dual null W_qa");
            dno(wa.p, wk.p, nullptr, qa_n.p, kv_n.p, M, kNa, kNk, kE, "dual null X");
            dno(wa.p, wk.p, xh.p, qa_n.p, nullptr, M, kNa, kNk, kE, "dual null kv");
            dno(wa.p + 32, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, kNk, kE, "dual misaligned W_qa");
            dno(wa.p, wk.p, xh.p, qa_n.p + 4, kv_n.p, M, kNa, kNk, kE, "dual misaligned qa");
            dno(wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, 1536, kNk, kE, "dual N_qa != 1280");
            dno(wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, 576, kE, "dual N_kv != 512");
            dno(wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, kNk, 4096, "dual K != 5120");
            dno(wa.p, wk.p, xh.p, qa_n.p, qa_n.p + 64, M, kNa, kNk, kE, "dual kv overlaps qa");
            wno(nullptr, xl.p, yf.p, cs.p, 0, M, 1, kQb, kL, "wq_b null W");
            wno(wb.p, xl.p, yf.p, nullptr, 0, M, 1, kQb, kL, "wq_b null rope_cs");
            wno(wb.p, xl.p, yf.p + 4, cs.p, 0, M, 1, kQb, kL, "wq_b misaligned Y");
            wno(wb.p, xl.p, yf.p, cs.p, 0, M, 3, kQb, kL, "wq_b ratio 3");
            wno(wb.p, xl.p, yf.p, cs.p, -1, M, 1, kQb, kL, "wq_b pos0 < 0");
            wno(wb.p, xl.p, yf.p, cs.p, imax - M + 1, M, 1, kQb, kL, "wq_b pos0 overflow");
            wno(wb.p, xl.p, yf.p, cs.p, 0, M, 1, 16384, kL, "wq_b N != 32768");
            wno(wb.p, xl.p, yf.p, yf.p + size_t(M) * kQb - 64, 0, M, 1, kQb, kL, "wq_b rope_cs overlaps Y");
            vno(nullptr, xl.p, yf.p, nullptr, M, kQb, kL, 1, "V6 null W");
            vno(wb.p, xl.p, nullptr, nullptr, M, kQb, kL, 1, "V6 null Y");
            vno(wb.p + 32, xl.p, yf.p, nullptr, M, kQb, kL, 1, "V6 misaligned W");
            vno(wb.p, xl.p, yf.p, reinterpret_cast<hf*>(qa_n.p), M, kQb, kL, 1, "V6 dense with YH");
            vno(wb.p, xl.p, reinterpret_cast<float*>(wb.p), nullptr, M, kQb, kL, 1, "V6 Y overlaps W");
            vno(wb.p, xl.p, yf.p, nullptr, M, kQb + 16, kL, 1, "V6 N % 32");
            vno(wb.p, xl.p, yf.p, nullptr, M, 1024, 4096, 8, "V6 grouped without YH");
        }
        for (int M : {0, -1, 1, 128, 255, 257, 511, 513}) {
            dno(wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, kNk, kE, "dual M outside the buckets");
            wno(wb.p, xl.p, yf.p, cs.p, 0, M, 1, kQb, kL, "wq_b M outside the buckets");
            vno(wb.p, xl.p, yf.p, nullptr, M, kQb, kL, 1, "V6 M outside the buckets");
        }
        sycl::queue ooo{q.get_context(), q.get_device()};
        for (int M : {256, 512}) {
            count(!qk::try_launch_dsv41_q6k_dual_qkv_prefill_v6(ooo, wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, kNa, kNk, kE),
                  neg_ok, neg_total, "dual out-of-order queue");
            count(!qk::try_launch_dsv41_q6k_wqb_rope_prefill_v6(ooo, wb.p, xl.p, yf.p, cs.p, 0, M, 1, kQb, kL), neg_ok,
                  neg_total, "wq_b out-of-order queue");
            count(!v6::try_launch_dsv41_q6k_v6_c2(ooo, wb.p, xl.p, yf.p, nullptr, M, kQb, kL, 1, kL, kQb), neg_ok,
                  neg_total, "V6 out-of-order queue");
        }
        expect_throw([&] { qk::launch_dsv41_q6k_dual_qkv_v6(q, wa.p, wk.p, xh.p, qa_n.p, kv_n.p, 512, 8, false); },
                     "dual WN 8");
        expect_throw([&] { qk::launch_dsv41_q6k_dual_qkv_v6(q, wa.p, wk.p, xh.p, qa_n.p, qa_n.p, 512, 2, false); },
                     "dual explicit kv == qa");
        expect_throw([&] { qk::launch_dsv41_q6k_wqb_rope_v6(q, wb.p, xl.p, yf.p, yf.p, 512); }, "wq_b explicit cs == Y");
        expect_throw([&] { qk::launch_dsv41_q6k_wqb_rope_v6(ooo, wb.p, xl.p, yf.p, cs.p, 512); }, "wq_b explicit ooo");
        expect_throw([&] { v6::launch_dsv41_q6k_v6(q, wb.p, xl.p, yf.p, nullptr, 512, kQb, kL, 1, kL, kQb, 3); },
                     "V6 explicit WN 3");
        expect_throw([&] { v6::launch_dsv41_q6k_v6(q, wa.p, xh.p, qa_n.p, nullptr, 512, kNa, kE, 1, kE, kNa, 16); },
                     "V6 explicit WN 16");
        expect_throw([&] { v6::launch_dsv41_q6k_v6_c2(ooo, wb.p, xl.p, yf.p, nullptr, 512, kQb, kL, 1, kL, kQb); },
                     "V6 explicit ooo");
        q.wait_and_throw();
        check(same(qa_n.read(), a0) && same(kv_n.read(), k0) && same(yf.read(), y0) && same(cs.read(), c0),
              "rejected launches wrote nothing");
        std::printf("NEGATIVE_IO %d/%d rejected, outputs untouched\n", neg_ok, neg_total);
    }

    // ---- Dual QKV accuracy and identity ----
    for (int p = 0; p < kPatterns; ++p) {
        const Floats x = inputs(Pattern(p), xn, rng);
        q.memcpy(xf.p, x.data(), xn * 4).wait_and_throw();
        pack_f32_to_fp16(q, xf.p, xh.p, xn);
        const std::vector<double> ra = reference(rwa, kE, kNa, kE, x), rk = reference(rwk, kE, kNk, kE, x);
        for (int M : {512, 256, 257}) {
            qa_n.poison();
            kv_n.poison();
            qk::launch_dsv41_q6k_dual_qkv_v6(q, wa.p, wk.p, xh.p, qa_n.p, kv_n.p, M, 2, false);
            const Floats ya = qa_n.read(), yk = kv_n.read();
            const double ca = cosine(ya, kNa, rwa, ra, M), ck = cosine(yk, kNk, rwk, rk, M);
            min_cos = std::min(min_cos, std::min(ca, ck));
            std::printf("ACC name=dual      M=%3d pattern=%-7s cos_qa=%.9f cos_kv=%.9f\n", M, kPatternName[p], ca, ck);
            check(ca >= kMinCos && ck >= kMinCos, "dual QKV cosine vs FP32 reference");
            count(finite_rows(ya, kNa, M) && finite_rows(yk, kNk, M), fin_ok, fin_total, "dual NaN/Inf");
            if (M < kMM)
                count(tail_clean(ya, kNa, M) && tail_clean(yk, kNk, M), tail_ok, tail_total, "dual wrote past row M - 1");
            if (p != Random && p != Wide) continue;
            qa_d.poison();
            kv_d.poison();
            v6::launch_dsv41_q6k_v6(q, wa.p, xh.p, qa_d.p, nullptr, M, kNa, kE, 1, kE, kNa);
            v6::launch_dsv41_q6k_v6(q, wk.p, xh.p, kv_d.p, nullptr, M, kNk, kE, 1, kE, kNk);
            count(same(qa_d.read(), ya) && same(kv_d.read(), yk), id_ok, id_total, "dual == V6 on each weight alone");
            for (int wn : {1, 2, 4})
                for (bool c2 : {false, true}) {
                    qa_d.poison();
                    kv_d.poison();
                    qk::launch_dsv41_q6k_dual_qkv_v6(q, wa.p, wk.p, xh.p, qa_d.p, kv_d.p, M, wn, c2);
                    const bool ok = same(qa_d.read(), ya) && same(kv_d.read(), yk);
                    if (!ok) std::printf("IDENTITY_FAIL dual M=%d WN=%d C%d\n", M, wn, c2 ? 2 : 1);
                    count(ok, id_ok, id_total, "dual WN / C1 / C2 bit identity");
                }
            qa_d.poison();
            kv_d.poison();
            qk::launch_dsv41_q6k_dual_qkv_v6(q, wa.p, wk.p, xh.p, qa_d.p, kv_d.p, M, 4, false);
            count(same(qa_d.read(), ya) && same(kv_d.read(), yk), det_ok, det_total, "dual determinism");
        }
    }

    // ---- wq_b + RoPE: memcmp == 0 vs V6 + rope_last64_inplace_f32 ----
    const int imax = std::numeric_limits<int32_t>::max();
    long wqb_bad_total = 0;
    auto wqb_baseline = [&](const uint8_t* w, const hf* x, float* y, int pos0, int M, int ratio) {
        v6::launch_dsv41_q6k_v6_c2(q, w, x, y, nullptr, M, kQb, kL, 1, kL, kQb);
        dsv41_attn::rope_last64_inplace_f32(q, y, pos0, nullptr, M, qk::kHeads, qk::kHeadDim, ratio, true, true);
    };
    auto wqb_launch = [&](const uint8_t* w, const hf* x, float* y, int pos0, int M, int ratio) {
        if (qk::cfg_wqb_rope(M)) {
            check(qk::try_launch_dsv41_q6k_wqb_rope_prefill_v6(q, w, x, y, cs.p, pos0, M, ratio, kQb, kL),
                  "wq_b RoPE try_launch");
        } else {
            qk::shared::launch_dsv41_rope_cs_table(q, cs.p, pos0, M, ratio);
            qk::launch_dsv41_q6k_wqb_rope_v6(q, w, x, y, cs.p, M);
        }
    };
    for (Pattern p : {Random, Wide}) {
        const Floats x = inputs(p, ln, rng);
        q.memcpy(xlf.p, x.data(), ln * 4).wait_and_throw();
        pack_f32_to_fp16(q, xlf.p, xl.p, ln);
        for (int M : {256, 512, 257})
            for (int ratio : {0, 1, 2})
                for (int pos0 : {0, 127, 4096, 32000, imax - M}) {
                    if (M == 257 && pos0 != 127 && pos0 != imax - M) continue;
                    yb.poison();
                    yf.poison();
                    wqb_baseline(wb.p, xl.p, yb.p, pos0, M, ratio);
                    wqb_launch(wb.p, xl.p, yf.p, pos0, M, ratio);
                    const Floats b = yb.read(), f = yf.read();
                    const bool ok = same(b, f);
                    if (!ok) {
                        long bad = 0;
                        for (size_t i = 0; i < b.size(); ++i) bad += std::memcmp(&b[i], &f[i], 4) != 0;
                        wqb_bad_total += bad;
                        std::printf("WQB_0ULP_FAIL M=%d ratio=%d pos0=%d mismatches=%ld\n", M, ratio, pos0, bad);
                    }
                    count(ok, wqb_ok, wqb_total, "wq_b RoPE memcmp == 0 vs V6 + rope_last64_inplace_f32");
                    count(finite_rows(f, kQb, M), fin_ok, fin_total, "wq_b NaN/Inf");
                    if (M < kMM) count(tail_clean(f, kQb, M), tail_ok, tail_total, "wq_b wrote past row M - 1");
                    if (pos0 != 4096 || M == 257) continue;
                    yb.poison();
                    v6::launch_dsv41_q6k_v6_c2(q, wb.p, xl.p, yb.p, nullptr, M, kQb, kL, 1, kL, kQb);
                    const Floats plain = yb.read();
                    size_t rot = 0, rot_diff = 0, other_diff = 0;
                    for (size_t r = 0; r < size_t(M); ++r)
                        for (size_t c = 0; c < size_t(kQb); ++c) {
                            const size_t i = r * kQb + c;
                            const bool differ = std::memcmp(&plain[i], &f[i], 4) != 0;
                            if (c % qk::kHeadDim >= size_t(qk::kHeadDim - qk::kRopeDim)) ++rot, rot_diff += differ;
                            else other_diff += differ;
                        }
                    const double frac = double(rot_diff) / double(rot);
                    count(frac > 0.9 && other_diff == 0, nt_ok, nt_total, "wq_b RoPE non-trivial and confined");
                }
    }
    {
        yb.poison();
        wqb_launch(wb.p, xl.p, yb.p, 4096, 512, 1);
        const Floats ref = yb.read();
        yf.poison();
        wqb_launch(wb.p, xl.p, yf.p, 4096, 512, 1);
        count(same(yf.read(), ref), det_ok, det_total, "wq_b RoPE determinism");
    }
    std::printf("WQB_ROPE_0ULP %d/%d memcmp==0 mismatched_floats=%ld\n", wqb_ok, wqb_total, wqb_bad_total);

    // ---- Cold rotational benchmarks ----
    q.memcpy(xf.p, inputs(Random, xn, rng).data(), xn * 4).wait_and_throw();
    q.memcpy(xlf.p, inputs(Random, ln, rng).data(), ln * 4).wait_and_throw();
    pack_f32_to_fp16(q, xlf.p, xl.p, ln);
    const size_t ab = raw_a.size(), kb = raw_k.size(), bb = raw_b.size();
    Buffer<uint8_t> sa(q, ab * kSlots), sk(q, kb * kSlots), sb(q, bb * kSlots);
    for (int i = 0; i < kSlots; ++i) {
        q.memcpy(sa.p + size_t(i) * ab, wa.p, ab);
        q.memcpy(sk.p + size_t(i) * kb, wk.p, kb);
        q.memcpy(sb.p + size_t(i) * bb, wb.p, bb);
    }
    q.wait_and_throw();
    auto A = [&](int i) { return sa.p + size_t(i) * ab; };
    auto Kv = [&](int i) { return sk.p + size_t(i) * kb; };
    auto B = [&](int i) { return sb.p + size_t(i) * bb; };
    constexpr int kPos = 4096, kRatio = 1;
    for (int M : {512, 256}) {
        const int cfg = qk::cfg_dual_qkv(M);
        const char *ra = "", *rk = "";
        auto base = [&](int i) {
            ra = shipped_dense(q, A(i), xf.p, qa_b.p, M, kNa, kE);
            rk = shipped_dense(q, Kv(i), xf.p, kv_b.p, M, kNk, kE);
        };
        const double s0 = screen(q, base);
        int best = 2;
        double best_us = 1e30;
        for (int wn : {1, 2, 4}) {
            const double t = screen(q, [&](int i) {
                pack_f32_to_fp16(q, xf.p, xh.p, size_t(M) * kE);
                qk::launch_dsv41_q6k_dual_qkv_v6(q, A(i), Kv(i), xh.p, qa_n.p, kv_n.p, M, wn, false);
            });
            std::printf("SCREEN name=dual      M=%3d cfg=%d us=%10.3f vs_base=%7.4fx\n", M, wn * 10 + 1, t, s0 / t);
            if (t < best_us) best_us = t, best = wn;
        }
        const int wn = cfg ? qk::cfg_wn(cfg) : best;
        std::printf("SCREEN_PICK name=dual M=%d pick=%d cfg=%d base(%s+%s)_us=%.3f slots=%d\n", M, best * 10 + 1, cfg,
                    ra, rk, s0, kSlots);
        char label[96];
        std::snprintf(label, sizeof(label), "dual pack+V6 WN=%d%s vs %s+%s", wn, cfg ? " (table)" : "", ra, rk);
        const double sp = abba(q, label, M, base, [&](int i) {
            pack_f32_to_fp16(q, xf.p, xh.p, size_t(M) * kE);
            if (cfg)
                check(qk::try_launch_dsv41_q6k_dual_qkv_prefill_v6(q, A(i), Kv(i), xh.p, qa_n.p, kv_n.p, M, kNa, kNk, kE),
                      "dual try_launch");
            else
                qk::launch_dsv41_q6k_dual_qkv_v6(q, A(i), Kv(i), xh.p, qa_n.p, kv_n.p, M, wn, false);
        });
        std::printf("SPEEDUP name=dual M=%d speedup=%.4f cfg=%d pick=%d base=%s+%s gate=%.2f %s\n", M, sp, cfg,
                    wn * 10 + 1, ra, rk, kDualGate, sp >= kDualGate ? "HIT" : "MISS");

        const int cw = qk::cfg_wqb_rope(M);
        auto wbase = [&](int i) { wqb_baseline(B(i), xl.p, yb.p, kPos, M, kRatio); };
        auto wnew = [&](int i) { wqb_launch(B(i), xl.p, yf.p, kPos, M, kRatio); };
        std::snprintf(label, sizeof(label), "wq_b table+fused%s vs V6+RoPE", cw ? " (table)" : "");
        const double spw = abba(q, label, M, wbase, wnew);
        const char* rs = "";
        const double sps = abba(q, "wq_b table+fused vs shipped+RoPE", M, [&](int i) {
            rs = shipped_dense(q, B(i), xlf.p, yb.p, M, kQb, kL);
            dsv41_attn::rope_last64_inplace_f32(q, yb.p, kPos, nullptr, M, qk::kHeads, qk::kHeadDim, kRatio, true, true);
        }, [&](int i) {
            pack_f32_to_fp16(q, xlf.p, xl.p, size_t(M) * kL);
            wqb_launch(B(i), xl.p, yf.p, kPos, M, kRatio);
        });
        std::printf("SPEEDUP name=wqb_rope M=%d speedup=%.4f cfg=%d pick=81 base=V6+RoPE vs_shipped_%s=%.4f gate=%.2f %s\n",
                    M, spw, cw, rs, sps, kWqbGate, spw >= kWqbGate ? "HIT" : "MISS");
    }
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const std::string pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("device=%s pci=%s ZE_AFFINITY_MASK=%s free=%zu\n", dev.get_info<sycl::info::device::name>().c_str(),
                pci.c_str(), mask ? mask : "(unset)", size_t(dev.get_info<sycl::ext::intel::info::device::free_memory>()));
    check(mask && std::string(mask) == "4" && pci == kCardPci, "physical Card 4 (ZE_AFFINITY_MASK=4) required");
    check(dev.get_info<sycl::ext::intel::info::device::free_memory>() >= (8ull << 30), "low free VRAM on Card 4");
    std::printf("Card 4 PCI %s W21R_A=1\n", kCardPci);
    std::mt19937_64 wrng(0x21f6);
    std::mt19937 rng(0x21f7);
    qkv_tests(q, wrng, rng);
    for (const Shape& s : kShapes) shape_tests(q, s, wrng, rng);
    std::printf("MIN_COS=%.9f BASE_MIN_COS=%.9f (gate >= %.5f)\n", min_cos, min_cos_base, kMinCos);
    std::printf("COUNTS IDENTITY %d/%d WQB_0ULP %d/%d TAIL %d/%d DETERMINISM %d/%d NEGATIVE %d/%d FINITE %d/%d "
                "NONTRIVIAL %d/%d\n", id_ok, id_total, wqb_ok, wqb_total, tail_ok, tail_total, det_ok, det_total, neg_ok,
                neg_total, fin_ok, fin_total, nt_ok, nt_total);
    std::printf("GPU checks=%d failures=0\n", checks);
}
#endif
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#if defined(TEST_GPU_MODE) && !defined(B70_XE_LPG)
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-21R Track A FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
