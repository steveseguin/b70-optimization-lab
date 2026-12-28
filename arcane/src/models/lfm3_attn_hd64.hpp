// Include guards, not #pragma once: the host-only check compiles this file by itself with -Werror.
#ifndef B70_LFM3_ATTN_HD64_HPP
#define B70_LFM3_ATTN_HD64_HPP
// models/lfm3_attn_hd64.hpp — Wave-LFM2: global GQA attention of LFM2 / LFM2.5 (head_dim 64, GQA 4 k, FP16 or Q8_0 K/V).
//
// The shared FlashAttention and split-K kernels start at head_dim 128, so head_dim 64 always ran
// launch_gqa_attn_kernel<Q8_KV, 16, false> of xe2_ops.hpp. Three routes replace it:
//
//   Exact         Lfm3GqaExactHd64Kernel         the same bits, for Lossless, verify rows and every shape in between
//   Fa2Xmx        Lfm3EsimdFa2Hd64Kernel         M >= 32: FP16 DPAS with an FP32 online softmax, not lossless
//   DecodeSplit   Lfm3GqaDecodeHd64SplitKernel   M <= 8: FP32, the keys of a row in up to 128 splits, not lossless (the
//                 Lfm3GqaDecodeHd64ReduceKernel  sums run in another order). The bits of a row do not depend on M.
//
// Two kernels per K/V format and route, eight in all. Every one is grf_size<128>; only Exact uses SLM or a barrier.
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace b70::lfm3::attn_hd64 {

// ---------------------------------------------------------------------------------------------------------------------
// Policy (no SYCL)
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kHd = 64;
inline constexpr int kMaxSplits = 128;
inline constexpr int kMaxLsc2dHeight = 16777215;   // the largest "height minus 1" of a 2D block message
inline constexpr size_t kScratchFloatsPerHeadSplit = static_cast<size_t>(kHd + 2);   // partial output, max and sum of a split
inline constexpr int kFa2MinRows = 32;
inline constexpr int kDecodeMaxRows = 8;
inline constexpr int kMinSplitKeys = 128;   // shorter rows are never split

struct Hd64EnvConfig {
    bool enabled = true;
    bool fa2_enabled = true;
    bool global_fa_xmx = true;
    bool global_splitk = true;
    int split_override = 0;   // 0: automatic
};

inline Hd64EnvConfig parse_hd64_env() {
    const auto on = [](const char* name) {
        const char* s = std::getenv(name);
        return s == nullptr || (s[0] != '0' && s[0] != 'f' && s[0] != 'F');
    };
    Hd64EnvConfig c;
    c.enabled = on("B70_LFM3_ATTN_HD64");
    c.fa2_enabled = on("B70_LFM3_ATTN_HD64_FA2");
    c.global_fa_xmx = on("B70_FA_XMX");
    c.global_splitk = on("B70_GQA_SPLITK");
    if (const char* s = std::getenv("B70_LFM3_ATTN_HD64_SPLITS")) {
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(s, &end, 10);
        if (end != s && *end == '\0' && errno == 0 && v >= 1 && v <= kMaxSplits) c.split_override = static_cast<int>(v);
    }
    return c;
}

enum class Hd64Route { Fallback, Exact, Fa2Xmx, DecodeSplit };

// Empirically tuned on Arc Pro B70 (Wave-LFM2 sweep, H=32, KVH=8, HD=64):
//   seq_len < 512: ExactHd64 (32 WGs, 1 launch, 12.0 us @ 64) beats DecodeSplit[16] (14.0 us) & DecodeSplit[1] (39.3 us).
//   512..1535: splits=32 (23.1-24.0 us @ 512).
//   >= 1536: splits=64 (38.4-40.3 us @ 2K, 87.6-95.7 us @ 8K, 268.6-274.6 us @ 32K; beats 128 everywhere).
constexpr int auto_hd64_splits(int seq_len) noexcept {
    return seq_len < 512 ? 1 : seq_len < 1536 ? 32 : 64;
}

// The splits of a row depend on its own length only, never on M or on the longest row of the launch (n_splits).
constexpr int hd64_row_splits(int row_len, int n_splits, int override_splits) noexcept {
    return std::min(n_splits, override_splits > 0 ? row_len : auto_hd64_splits(row_len));
}

// Splits of a row of seq_len keys when M rows share scratch_floats. One split needs no scratch, so the result is >= 1.
inline int choose_hd64_splits(int seq_len, int n_heads, int n_kv_heads, int M, size_t scratch_floats, int override_splits,
                              bool global_splitk = true) {
    if (seq_len < kMinSplitKeys || !global_splitk || n_heads <= 0 || n_kv_heads <= 0 || M <= 0) return 1;
    const int want = override_splits >= 1 && override_splits <= kMaxSplits ? override_splits : auto_hd64_splits(seq_len);
    // Repeated floor division is the division by the product, which could overflow.
    const size_t fit = scratch_floats / kScratchFloatsPerHeadSplit / static_cast<size_t>(M) / static_cast<size_t>(n_heads);
    return std::max(1, static_cast<int>(std::min(static_cast<size_t>(want), fit)));
}

inline Hd64Route select_hd64_route(bool q8_kv, const float* Q, const void* k_ptr, const void* v_ptr, const void* k_sc,
                                   const void* v_sc, const float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
                                   int swa_window, bool allow_fast, const Hd64EnvConfig& env) {
    const auto aligned = [](const void* p, uintptr_t bytes) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
    };
    if (!env.enabled || head_dim != kHd || swa_window != 0) return Hd64Route::Fallback;
    if (M < 1 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M) return Hd64Route::Fallback;
    if (n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0 || (n_heads / n_kv_heads) % 4 != 0 ||
        n_heads > std::numeric_limits<int>::max() / kHd)
        return Hd64Route::Fallback;
    if (!aligned(Q, 16) || !aligned(out, 16) || !aligned(k_ptr, 8) || !aligned(v_ptr, 8)) return Hd64Route::Fallback;
    if (q8_kv && (!aligned(k_sc, 2) || !aligned(v_sc, 2))) return Hd64Route::Fallback;

    if (!allow_fast) return Hd64Route::Exact;   // Lossless and verify rows, whatever the environment says
    if (M <= kDecodeMaxRows) return Hd64Route::DecodeSplit;
    if (M >= kFa2MinRows && env.fa2_enabled && env.global_fa_xmx) {
        // 2D block loads: base on 64 bytes, a pitch of whole cache lines up to 2^24 bytes, up to 2^24 rows. The scales are
        // gathered with 32-bit byte offsets.
        const int64_t kv_dim = static_cast<int64_t>(n_kv_heads) * kHd;
        const int64_t pitch = q8_kv ? kv_dim : kv_dim * 2;
        const int64_t max_k = static_cast<int64_t>(pos0) + M - 1;
        const bool scales_ok = !q8_kv || (max_k + 1) * (kv_dim / 32) * 2 <= int64_t(std::numeric_limits<uint32_t>::max());
        if (max_k <= kMaxLsc2dHeight && aligned(k_ptr, 64) && aligned(v_ptr, 64) && pitch >= 64 && pitch % 64 == 0 &&
            pitch <= (int64_t(1) << 24) && scales_ok)
            return Hd64Route::Fa2Xmx;
    }
    return Hd64Route::Exact;
}

}   // namespace b70::lfm3::attn_hd64

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "device.hpp"   // prof_emit

#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#include <sycl/sycl.hpp>

namespace b70::lfm3::attn_hd64 {

struct SimtProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
struct EsimdProps {   // no sub_group_size: an ESIMD kernel is one lane per thread
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

struct Hd64Args {
    const float* Q;             // [M, n_heads, 64]
    const sycl::half *k_f16, *v_f16;   // [keys, n_kv_heads, 64]
    const int8_t* k_q8;         // the same shape, with a scale per 32 values in k_sc
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;                 // [M, n_heads, 64]
    int M, pos0, n_heads, n_kv_heads;
    float scale;
};

// ---------------------------------------------------------------------------------------------------------------------
// Exact: launch_gqa_attn_kernel<Q8_KV, 16, false> for head_dim 64 and no window, bit for bit
// ---------------------------------------------------------------------------------------------------------------------
// One group per (row, head), 16 sub-groups with every 16th key each. Lane l takes dimensions l + 16 j and adds them up in the
// order of j: the layout of a sub-group block load, so a key costs one message where the original issues four gathers.
template <bool Q8_KV>
struct Lfm3GqaExactHd64Kernel : SimtProps {
    static constexpr int SG = 16, NSG = 16;
    Hd64Args a;
    sycl::local_accessor<float, 1> smax, ssum, sout;   // [16], [16], [16 * 64]

    Lfm3GqaExactHd64Kernel(const Hd64Args& args, sycl::handler& h) : a(args), smax(NSG, h), ssum(NSG, h), sout(NSG * kHd, h) {}

    template <class T>
    static sycl::vec<T, 4> load4(const sycl::sub_group& sg, const T* p) {
        namespace sx = sycl::ext::oneapi::experimental;
        constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group, sx::alignment<8>};
        sycl::vec<T, 4> v;
        sx::group_load(sg,
                       sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p)
                           .get_decorated(),
                       v, striped);
        return v;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t head = it.get_group(0);   // m * n_heads + qh
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = static_cast<int>(head / static_cast<size_t>(a.n_heads));
        const int qh = static_cast<int>(head % static_cast<size_t>(a.n_heads));
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const size_t kv_dim = static_cast<size_t>(a.n_kv_heads) * kHd;
        const uint32_t seq_len = static_cast<uint32_t>(a.pos0 + m + 1);   // unsigned: t passes it by up to 15

        const float* const qptr = a.Q + head * kHd;
        const float q0 = qptr[lane], q1 = qptr[lane + 16], q2 = qptr[lane + 32], q3 = qptr[lane + 48];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float max_s = -1e38f;
        float sum_e = 0.0f;

        for (uint32_t t = static_cast<uint32_t>(sg_id); t < seq_len; t += NSG) {
            const size_t kv_off = t * kv_dim + static_cast<size_t>(kvh) * kHd;
            float dot = 0.0f;
            float v0, v1, v2, v3;
            if constexpr (!Q8_KV) {
                const auto k = load4(sg, a.k_f16 + kv_off);
                const auto v = load4(sg, a.v_f16 + kv_off);
                dot += q0 * static_cast<float>(k[0]);
                dot += q1 * static_cast<float>(k[1]);
                dot += q2 * static_cast<float>(k[2]);
                dot += q3 * static_cast<float>(k[3]);
                v0 = static_cast<float>(v[0]);
                v1 = static_cast<float>(v[1]);
                v2 = static_cast<float>(v[2]);
                v3 = static_cast<float>(v[3]);
            } else {
                const size_t sc = kv_off / 32;   // scale of dimensions 0 .. 31, then that of 32 .. 63
                const auto k = load4(sg, a.k_q8 + kv_off);
                const auto v = load4(sg, a.v_q8 + kv_off);
                const float ks0 = static_cast<float>(a.k_sc[sc]), ks1 = static_cast<float>(a.k_sc[sc + 1]);
                const float vs0 = static_cast<float>(a.v_sc[sc]), vs1 = static_cast<float>(a.v_sc[sc + 1]);
                dot += q0 * (ks0 * static_cast<float>(k[0]));
                dot += q1 * (ks0 * static_cast<float>(k[1]));
                dot += q2 * (ks1 * static_cast<float>(k[2]));
                dot += q3 * (ks1 * static_cast<float>(k[3]));
                v0 = vs0 * static_cast<float>(v[0]);
                v1 = vs0 * static_cast<float>(v[1]);
                v2 = vs1 * static_cast<float>(v[2]);
                v3 = vs1 * static_cast<float>(v[3]);
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * a.scale;

            const float new_max = (score > max_s) ? score : max_s;
            const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            a0 = a0 * alpha + beta * v0;
            a1 = a1 * alpha + beta * v1;
            a2 = a2 * alpha + beta * v2;
            a3 = a3 * alpha + beta * v3;
        }

        if (lane == 0) {
            smax[sg_id] = max_s;
            ssum[sg_id] = sum_e;
        }
        const int so = sg_id * kHd + lane;
        sout[so] = a0;
        sout[so + 16] = a1;
        sout[so + 32] = a2;
        sout[so + 48] = a3;
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id != 0) return;

        // Read smax/ssum directly from SLM (never sycl::select_from_group / group_broadcast / shift_group_left:
        // on icpx 2026.3 / ocloc 26.44, any SPIR-V subgroup shuffle/broadcast builtin suppresses IGC RetryManager
        // and private-memory promotion for other kernels sharing the same SPIR-V device image).
        float g_max = -1e38f;
        #pragma unroll
        for (int s = 0; s < NSG; ++s) {
            const float ms = smax[s], ss = ssum[s];
            if (ss > 0.0f && ms > g_max) g_max = ms;
        }
        float g_sum = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < NSG; ++s) {
            const float ss = ssum[s];
            const float w = (ss > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
            g_sum += ss * w;
            r0 += sout[s * kHd + lane] * w;
            r1 += sout[s * kHd + lane + 16] * w;
            r2 += sout[s * kHd + lane + 32] * w;
            r3 += sout[s * kHd + lane + 48] * w;
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        float* const optr = a.out + head * kHd;
        optr[lane] = r0 * inv_sum;
        optr[lane + 16] = r1 * inv_sum;
        optr[lane + 32] = r2 * inv_sum;
        optr[lane + 48] = r3 * inv_sum;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// FlashAttention-2 for prompt chunks: FP16 DPAS, FP32 scores, softmax and sums
// ---------------------------------------------------------------------------------------------------------------------
// A thread takes 8 rows of one Q head, a group the 4 heads that read the same keys, through L1. Q8_0 K/V too are expanded
// by every thread for itself: staging them in SLM costs four barriers per tile, and lost to this in Muse Wave-2AD.
// Registers (of 128): Q 16, output 32, K or V of a tile 32, scores 8.
template <bool Q8_KV, int BK_V = (Q8_KV ? 16 : 32)>
struct Lfm3EsimdFa2Hd64Kernel : EsimdProps {
#ifdef B70_LFM3_ATTN_HD64_BENCH_SWEEP
    static_assert(BK_V == 16 || BK_V == 32);
#else
    static_assert(BK_V == (Q8_KV ? 16 : 32), "non-default BK_V is for the sweep of the GPU test");
#endif
    static constexpr int BQ = 8, H_WG = 4;
    static constexpr int DT = kHd / 16, KT = BK_V / 16;   // tiles of 16 dimensions, of 16 keys
    Hd64Args a;

    explicit Lfm3EsimdFa2Hd64Kernel(const Hd64Args& args) : a(args) {}

    // ESIMD flushes denormals by default: a Q8_0 block below 0.0078 has a denormal FP16 scale and would read as zero.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr auto kOword = es::properties{es::alignment<16>};

        // Reverse causal order: the longest query blocks launch first.
        const int q_blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (q_blocks - 1 - static_cast<int>(it.get_group(0))) * BQ;
        const int live = std::min(BQ, a.M - m0);
        const int qh = static_cast<int>(it.get_group(1)) * H_WG + static_cast<int>(it.get_local_id(0));
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const int max_k = a.pos0 + m0 + live - 1;   // of this block; rows behind it are outside the surface and read as zero
        const int kv_dim = a.n_kv_heads * kHd;

        // Plain block loads: Q and out need not lie on a cache line, and a short last block is no special case.
        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) q[dt] = hf(0.0f);
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            if (r < live) {
                es::simd<float, kHd> row =
                    es::block_load<float, kHd>(a.Q + (static_cast<size_t>(m0 + r) * a.n_heads + qh) * kHd, kOword);
                row = es::min<float>(es::max<float>(row, -65504.0f), 65504.0f);
                es::simd<hf, kHd> h = es::convert<hf>(row);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    q[dt].template select<16, 1>(r * 16) = h.template select<16, 1>(dt * 16);
            }
        }

        // The two scales of 16 keys: those of dimensions 0 .. 31, then those of 32 .. 63.
        const auto load_scales = [&](const hf* sc, int key) SYCL_ESIMD_FUNCTION -> es::simd<hf, 32> {
            es::simd<hf, 32> d = hf(0.0f);
            if constexpr (Q8_KV) {
                const es::simd<uint32_t, 16> rows(static_cast<uint32_t>(key), 1u);
                const es::simd<uint32_t, 16> offsets = rows * static_cast<uint32_t>(kv_dim / 32 * sizeof(hf));
                const es::simd_mask<16> valid = rows <= static_cast<uint32_t>(max_k);
                const es::simd<hf, 16> zero = hf(0.0f);
                const hf* const base = sc + kvh * (kHd / 32);
                d.template select<16, 1>(0) = es::gather<hf, 16>(base, offsets, valid, zero);
                d.template select<16, 1>(16) = es::gather<hf, 16>(base + 1, offsets, valid, zero);
            } else {
                (void)sc; (void)key;
            }
            return d;
        };
        // Q8_0 codes times their scale. FP32 holds the product exactly; a scale above 65504 / 127 would overflow FP16 to inf,
        // and 0 * inf in the DPAS is NaN, so it is clamped like Q.
        const auto dequant = [&](es::simd<int8_t, 16> c, es::simd<float, 16> d) SYCL_ESIMD_FUNCTION -> es::simd<hf, 16> {
            es::simd<float, 16> x = es::simd<float, 16>(c) * d;
            x = es::min<float>(es::max<float>(x, -65504.0f), 65504.0f);
            return es::convert<hf>(x);
        };
        // A tile of keys as the second DPAS operand: [d / 2][key][2].
        const auto load_k = [&](int key, int dt, es::simd<hf, 16> d) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            if constexpr (Q8_KV) {
                const unsigned pitch = static_cast<unsigned>(kv_dim) - 1u;
                es::simd<uint32_t, 64> w = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(a.k_q8 + kvh * kHd), unsigned(kHd - 1), static_cast<unsigned>(max_k),
                    pitch, dt * 4, key);
                const es::simd<float, 16> df = d;
                es::simd<hf, 256> b;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const es::simd<uint32_t, 16> u = w.template select<16, 1>(g * 16);
                    const es::simd<int8_t, 16> c0 = (u & 0xFFu);
                    const es::simd<int8_t, 16> c1 = ((u >> 8) & 0xFFu);
                    const es::simd<int8_t, 16> c2 = ((u >> 16) & 0xFFu);
                    const es::simd<int8_t, 16> c3 = (u >> 24);
                    b.template select<16, 2>(g * 64) = dequant(c0, df);
                    b.template select<16, 2>(g * 64 + 1) = dequant(c1, df);
                    b.template select<16, 2>(g * 64 + 32) = dequant(c2, df);
                    b.template select<16, 2>(g * 64 + 33) = dequant(c3, df);
                }
                return b;
            } else {
                (void)d;
                const unsigned pitch = static_cast<unsigned>(kv_dim) * 2u - 1u;
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(a.k_f16 + kvh * kHd), unsigned(kHd * 2 - 1), static_cast<unsigned>(max_k),
                    pitch, dt * 8, key);
                return w.template bit_cast_view<hf>().read();
            }
        };
        // A tile of values as the second DPAS operand: [key / 2][d][2].
        const auto load_v = [&](int key, int dt, es::simd<hf, 16> d) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            if constexpr (Q8_KV) {
                const unsigned pitch = static_cast<unsigned>(kv_dim) - 1u;
                es::simd<int8_t, 256> raw = esx::lsc_load_2d<int8_t, 16, 16, 1, false, false>(
                    a.v_q8 + kvh * kHd, unsigned(kHd - 1), static_cast<unsigned>(max_k), pitch, dt * 16, key);
                es::simd<hf, 256> b;
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const float d0 = static_cast<float>(static_cast<hf>(d[2 * p]));
                    const float d1 = static_cast<float>(static_cast<hf>(d[2 * p + 1]));
                    b.template select<16, 2>(p * 32) = dequant(raw.template select<16, 1>(p * 32), d0);
                    b.template select<16, 2>(p * 32 + 1) = dequant(raw.template select<16, 1>(p * 32 + 16), d1);
                }
                return b;
            } else {
                (void)d;
                const unsigned pitch = static_cast<unsigned>(kv_dim) * 2u - 1u;
                return esx::lsc_load_2d<hf, 16, 16, 1, false, true>(a.v_f16 + kvh * kHd, unsigned(kHd * 2 - 1),
                                                                    static_cast<unsigned>(max_k), pitch, dt * 16, key);
            }
        };

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> ms = -1.0e38f;
        es::simd<float, BQ> se = 0.0f;
        const es::simd<int32_t, 16> columns(0, 1);

        for (int k0 = 0; k0 <= max_k; k0 += BK_V) {
            es::simd<hf, 256> b[DT];
            es::simd<float, BQ * 16> sc[KT];
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                es::simd<hf, 32> d = load_scales(a.k_sc, k0 + kt * 16);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)   // all four first: their latencies overlap
                    b[dt] = load_k(k0 + kt * 16, dt, d.template select<16, 1>((dt >> 1) * 16));
                sc[kt] = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) sc[kt] = xmx::dpas<8, BQ, float>(sc[kt], b[dt], q[dt]);
            }
            if constexpr (KT == 1) {   // under way during the softmax
                es::simd<hf, 32> d = load_scales(a.v_sc, k0);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) b[dt] = load_v(k0, dt, d.template select<16, 1>((dt >> 1) * 16));
            }

            es::simd<hf, BQ * 16> p[KT];
            es::simd<float, BQ> alpha = 1.0f;
            bool rescale = false;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const int q_pos = r < live ? a.pos0 + m0 + r : -1;   // -1: a row behind M sees no key
                float tile_max = -1.0e38f;
                es::simd<float, 16> x[KT];
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    x[kt] = sc[kt].template select<16, 1>(r * 16).read() * a.scale;
                    const es::simd<int32_t, 16> keys = columns + (k0 + kt * 16);
                    x[kt].merge(-1.0e38f, keys > q_pos);
                    tile_max = std::max(tile_max, es::hmax<float>(x[kt]));
                }
                if (tile_max > -1.0e30f) {
                    const float old_max = ms[r];
                    const float old_sum = se[r];
                    const float new_max = std::max(old_max, tile_max);
                    float f = 0.0f;
                    if (old_sum > 0.0f) f = (old_max == new_max) ? 1.0f : es::exp(old_max - new_max);
                    rescale = rescale || (f != 1.0f);
                    float sum = old_sum * f;
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) {
                        es::simd<float, 16> e = es::exp(es::simd<float, 16>(x[kt] - new_max));
                        const es::simd<int32_t, 16> keys = columns + (k0 + kt * 16);
                        e.merge(0.0f, keys > q_pos);
                        sum += es::reduce<float>(e, std::plus<>{});
                        p[kt].template select<16, 1>(r * 16) = es::convert<hf>(e);
                    }
                    se[r] = sum;
                    ms[r] = new_max;
                    alpha[r] = f;
                } else {
                    #pragma unroll
                    for (int kt = 0; kt < KT; ++kt) p[kt].template select<16, 1>(r * 16) = hf(0.0f);
                }
            }
            if (rescale) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                if constexpr (KT > 1) {
                    es::simd<hf, 32> d = load_scales(a.v_sc, k0 + kt * 16);
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) b[dt] = load_v(k0 + kt * 16, dt, d.template select<16, 1>((dt >> 1) * 16));
                }
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], b[dt], p[kt]);
            }
        }

        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            if (r < live) {
                const float sum = se[r];
                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                es::simd<float, kHd> row;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    row.template select<16, 1>(dt * 16) = acc[dt].template select<16, 1>(r * 16) * inv;
                es::block_store<float, kHd>(a.out + (static_cast<size_t>(m0 + r) * a.n_heads + qh) * kHd, row, kOword);
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Decode: FP32, one group per (row, 4 heads of a K/V head, split)
// ---------------------------------------------------------------------------------------------------------------------
// Four neighbours of a scalar array via explicit global_space multi_ptr (avoids strict-aliasing UB from vec<T,4>*
// casts AND avoids private-to-generic stack-array casts that poison IGC private-memory promotion across the image).
template <class T>
inline sycl::vec<T, 4> load_vec4(const T* p) {
    sycl::vec<T, 4> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                  static_cast<const T*>(__builtin_assume_aligned(p, 4 * sizeof(T)))));
    return v;
}
inline void store_vec4(float* p, const sycl::vec<float, 4>& v) {
    v.store(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                   static_cast<float*>(__builtin_assume_aligned(p, 4 * sizeof(float)))));
}

template <bool Q8_KV>
struct Lfm3GqaDecodeHd64SplitKernel : SimtProps {
    static constexpr int SG = 16, NSG = 4;
    Hd64Args a;
    float* part_o;    // [M, n_heads, n_splits, 64], unused with one split
    float* part_ms;   // [M, n_heads, n_splits, 2]: max and sum
    int n_splits, override_splits;

    Lfm3GqaDecodeHd64SplitKernel(const Hd64Args& args, float* po, float* pms, int splits, int ov)
        : a(args), part_o(po), part_ms(pms), n_splits(splits), override_splits(ov) {}

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;

        const auto sg = it.get_sub_group();
        const size_t group = it.get_group(0);   // M * n_heads * n_splits / 4 need not fit an int
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t row_heads = group / static_cast<size_t>(n_splits);
        const size_t row_groups = static_cast<size_t>(a.n_heads / NSG);
        const int sp = static_cast<int>(group % static_cast<size_t>(n_splits));
        const int m = static_cast<int>(row_heads / row_groups);
        const int qh = static_cast<int>(row_heads % row_groups) * NSG + static_cast<int>(sg.get_group_linear_id());
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const size_t head = static_cast<size_t>(m) * static_cast<size_t>(a.n_heads) + static_cast<size_t>(qh);
        const size_t part = head * static_cast<size_t>(n_splits) + static_cast<size_t>(sp);
        const int d = lane * 4;

        const int row_len = a.pos0 + m + 1;
        const int row_splits = hd64_row_splits(row_len, n_splits, override_splits);
        const int64_t block = (static_cast<int64_t>(row_len) + row_splits - 1) / row_splits;
        const int k0 = static_cast<int>(std::min<int64_t>(row_len, sp * block));
        const int k1 = sp < row_splits ? static_cast<int>(std::min<int64_t>(row_len, k0 + block)) : k0;
        if (k0 >= k1) {   // only with n_splits > 1
            store_vec4(part_o + part * kHd + d, f4(0.0f));
            if (lane == 0) {
                part_ms[part * 2] = -1e38f;
                part_ms[part * 2 + 1] = 0.0f;
            }
            return;
        }

        const f4 q = load_vec4(a.Q + head * kHd + d);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float max_s = -1e38f;
        float sum_e = 0.0f;
        const size_t kv_dim = static_cast<size_t>(a.n_kv_heads) * kHd;

        for (int t = k0; t < k1; ++t) {
            const size_t kv_off = static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * kHd;
            float dot, v0, v1, v2, v3;
            // V is loaded ahead of the reduction and exp, which hide its latency.
            if constexpr (!Q8_KV) {
                const auto k = load_vec4(a.k_f16 + kv_off + d);
                const auto v = load_vec4(a.v_f16 + kv_off + d);
                dot = (q[0] * static_cast<float>(k[0]) + q[1] * static_cast<float>(k[1])) +
                      (q[2] * static_cast<float>(k[2]) + q[3] * static_cast<float>(k[3]));
                v0 = static_cast<float>(v[0]);
                v1 = static_cast<float>(v[1]);
                v2 = static_cast<float>(v[2]);
                v3 = static_cast<float>(v[3]);
            } else {
                const size_t sc = kv_off / 32 + static_cast<size_t>(d >> 5);
                const auto k = load_vec4(a.k_q8 + kv_off + d);
                const auto v = load_vec4(a.v_q8 + kv_off + d);
                const float ks = static_cast<float>(a.k_sc[sc]);
                const float vs = static_cast<float>(a.v_sc[sc]);
                dot = (q[0] * (ks * static_cast<float>(k[0])) + q[1] * (ks * static_cast<float>(k[1]))) +
                      (q[2] * (ks * static_cast<float>(k[2])) + q[3] * (ks * static_cast<float>(k[3])));
                v0 = vs * static_cast<float>(v[0]);
                v1 = vs * static_cast<float>(v[1]);
                v2 = vs * static_cast<float>(v[2]);
                v3 = vs * static_cast<float>(v[3]);
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * a.scale;
            if (score > max_s) {   // the same in every lane; one exp per key either way
                const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                sum_e = sum_e * alpha + 1.0f;
                max_s = score;
                a0 = a0 * alpha + v0;
                a1 = a1 * alpha + v1;
                a2 = a2 * alpha + v2;
                a3 = a3 * alpha + v3;
            } else {
                const float beta = sycl::exp(score - max_s);
                sum_e += beta;
                a0 += beta * v0;
                a1 += beta * v1;
                a2 += beta * v2;
                a3 += beta * v3;
            }
        }

        if (n_splits == 1) {
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            store_vec4(a.out + head * kHd + d, f4(a0 * inv, a1 * inv, a2 * inv, a3 * inv));
        } else {
            store_vec4(part_o + part * kHd + d, f4(a0, a1, a2, a3));
            if (lane == 0) {
                part_ms[part * 2] = max_s;
                part_ms[part * 2 + 1] = sum_e;
            }
        }
    }
};

// One sub-group per (row, head). Lane l holds the weights of splits l + 16 c. A split without keys leaves no trace, and the
// first one with a weight is copied, not added to 0: a row has the same bits in any n_splits, and as in the direct store.
template <bool MAX16>
struct Lfm3GqaDecodeHd64ReduceKernel : SimtProps {
    const float *part_o, *part_ms;
    float* out;
    int n_splits;

    Lfm3GqaDecodeHd64ReduceKernel(const float* po, const float* pms, float* o, int splits)
        : part_o(po), part_ms(pms), out(o), n_splits(splits) {}

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;
        const auto sg = it.get_sub_group();
        const size_t head = it.get_group(0);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int d = lane * 4;
        const float* const ms = part_ms + head * static_cast<size_t>(n_splits) * 2;
        const float* const po = part_o + head * static_cast<size_t>(n_splits) * kHd;

        float my_max = -1e38f, my_se = 0.0f;   // of the current 16 splits
        const auto load = [&](int first) {
            const int s = first + lane;
            my_max = -1e38f;
            my_se = 0.0f;
            if (s < n_splits) {
                my_max = ms[s * 2];
                my_se = ms[s * 2 + 1];
            }
        };

        float g_max = -1e38f;
        if constexpr (MAX16) {
            load(0);
            if (my_se > 0.0f) g_max = my_max;
        } else {
            for (int c = 0; c < n_splits; c += 16) {
                load(c);
                if (my_se > 0.0f && my_max > g_max) g_max = my_max;
            }
        }
        g_max = sycl::reduce_over_group(sg, g_max, sycl::maximum<float>());

        f4 acc(0.0f);
        float g_sum = 0.0f;
        bool any = false;
        for (int s = 0; s < n_splits; ++s) {
            const float se = ms[s * 2 + 1];
            if (!(se > 0.0f)) continue;   // uniform across all 16 lanes; skips empty splits & NaN
            const float w = sycl::exp(ms[s * 2] - g_max);
            if (w == 0.0f) continue;      // uniform across all 16 lanes; se * 0 == 0
            g_sum += se * w;
            const f4 p = load_vec4(po + static_cast<size_t>(s) * kHd + d) * w;
            acc = any ? f4(acc + p) : p;
            any = true;
        }
        const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        store_vec4(out + head * kHd + d, acc * inv);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launches. Those of a single route check nothing: select_hd64_route has the conditions.
// ---------------------------------------------------------------------------------------------------------------------
template <bool Q8_KV>
inline void launch_exact_hd64(sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16, const int8_t* k_q8,
                              const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc, float* out, int M, int pos0,
                              int n_heads, int n_kv_heads, float scale) {
    using Kernel = Lfm3GqaExactHd64Kernel<Q8_KV>;
    constexpr size_t WG = Kernel::NSG * Kernel::SG;
    const Hd64Args a{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, scale};
    prof_emit(q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * static_cast<size_t>(n_heads) * WG, WG), Kernel(a, h));
    }));
}

template <bool Q8_KV, int BK_V = (Q8_KV ? 16 : 32)>
inline void launch_fa2_hd64(sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16, const int8_t* k_q8,
                            const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc, float* out, int M, int pos0,
                            int n_heads, int n_kv_heads, float scale) {
    using Kernel = Lfm3EsimdFa2Hd64Kernel<Q8_KV, BK_V>;
    const Hd64Args a{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, scale};
    const size_t q_blocks = (static_cast<size_t>(M) + Kernel::BQ - 1) / Kernel::BQ;
    prof_emit(q.parallel_for(sycl::nd_range<2>({q_blocks * Kernel::H_WG, static_cast<size_t>(n_heads / Kernel::H_WG)},
                                               {static_cast<size_t>(Kernel::H_WG), 1}),
                             Kernel(a)));
}

// max_splits is what a single row may use. Rows that do not fit the scratch together run one part after the other, so the
// scratch never makes the splits of a row depend on M. With override_splits a row has min(max_splits, its keys) splits,
// otherwise min(max_splits, automatic).
template <bool Q8_KV>
inline void launch_decode_hd64_split(sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
                                     const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
                                     float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale, float* scratch,
                                     size_t scratch_floats, int max_splits, int override_splits = 0) {
    using Kernel = Lfm3GqaDecodeHd64SplitKernel<Q8_KV>;
    constexpr size_t WG = Kernel::NSG * Kernel::SG;
    const size_t heads = static_cast<size_t>(n_heads);
    const size_t row_fit = scratch && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0
                               ? scratch_floats / kScratchFloatsPerHeadSplit / heads : 0;
    const int splits = std::max(1, static_cast<int>(std::min(row_fit, static_cast<size_t>(std::clamp(max_splits, 1, kMaxSplits)))));
    const int step = splits == 1 ? M : static_cast<int>(std::min(static_cast<size_t>(M), row_fit / static_cast<size_t>(splits)));

    for (int m = 0; m < M; m += step) {
        const int rows = std::min(step, M - m);
        const size_t at = static_cast<size_t>(m) * heads * kHd;
        const size_t row_heads = static_cast<size_t>(rows) * heads, parts = row_heads * static_cast<size_t>(splits);
        const Hd64Args a{Q + at, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out + at, rows, pos0 + m, n_heads, n_kv_heads, scale};
        float* const part_o = splits > 1 ? scratch : nullptr;
        float* const part_ms = splits > 1 ? scratch + parts * kHd : nullptr;
        prof_emit(q.parallel_for(sycl::nd_range<1>(parts / Kernel::NSG * WG, WG),
                                 Kernel(a, part_o, part_ms, splits, override_splits)));
        if (splits == 1) continue;
        const sycl::nd_range<1> range(row_heads * 16, 16);
        if (splits <= 16)
            prof_emit(q.parallel_for(range, Lfm3GqaDecodeHd64ReduceKernel<true>(part_o, part_ms, a.out, splits)));
        else
            prof_emit(q.parallel_for(range, Lfm3GqaDecodeHd64ReduceKernel<false>(part_o, part_ms, a.out, splits)));
    }
}

// false: nothing was submitted, take launch_gqa_attn_impl. scratch is free again once the launch is done.
template <bool Q8_KV>
inline bool try_launch_attn_hd64(sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
                                 const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc, float* out,
                                 int M, int pos0, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                 bool allow_fast, const Hd64EnvConfig& env, float* scratch, size_t scratch_floats) {
    if (!q.is_in_order()) return false;
    const void *k = k_f16, *v = v_f16;
    if constexpr (Q8_KV) k = k_q8, v = v_q8;
    switch (select_hd64_route(Q8_KV, Q, k, v, k_sc, v_sc, out, M, pos0, n_heads, n_kv_heads, head_dim, swa_window, allow_fast, env)) {
        case Hd64Route::Fallback:
            return false;
        case Hd64Route::Exact:
            launch_exact_hd64<Q8_KV>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, scale);
            return true;
        case Hd64Route::Fa2Xmx:
            launch_fa2_hd64<Q8_KV>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, scale);
            return true;
        case Hd64Route::DecodeSplit:
            break;
    }
    // Rows below exact_cutoff (512 in auto mode, kMinSplitKeys with an override, or all rows when global_splitk=0) take
    // ExactHd64 (32 WGs, 1 launch) instead of the 8-WG DecodeSplit[1] kernel. Splitting at the boundary preserves M-invariance.
    if (!env.global_splitk) {
        launch_exact_hd64<Q8_KV>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, n_heads, n_kv_heads, scale);
        return true;
    }
    const int exact_cutoff = env.split_override > 0 ? kMinSplitKeys : 512;
    const int short_rows = std::clamp(exact_cutoff - 1 - pos0, 0, M);
    // Without usable scratch every row takes the exact kernel, whatever M is.
    const size_t usable = (scratch && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0) ? scratch_floats : 0;
    const auto rows = [&](int first, int n, bool force_exact) {
        if (n <= 0) return;
        const size_t at = static_cast<size_t>(first) * static_cast<size_t>(n_heads) * kHd;
        if (force_exact) {
            launch_exact_hd64<Q8_KV>(q, Q + at, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out + at, n, pos0 + first, n_heads,
                                     n_kv_heads, scale);
            return;
        }
        // Of the longest row, and for M = 1: what a row alone would get.
        const int splits = choose_hd64_splits(pos0 + first + n, n_heads, n_kv_heads, 1, usable, env.split_override, env.global_splitk);
        if (splits == 1) {
            launch_exact_hd64<Q8_KV>(q, Q + at, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out + at, n, pos0 + first, n_heads,
                                     n_kv_heads, scale);
            return;
        }
        launch_decode_hd64_split<Q8_KV>(q, Q + at, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out + at, n, pos0 + first, n_heads,
                                        n_kv_heads, scale, scratch, scratch_floats, splits, env.split_override);
    };
    rows(0, short_rows, true);
    rows(short_rows, M - short_rows, false);
    return true;
}

}   // namespace b70::lfm3::attn_hd64
#endif   // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

#endif   // B70_LFM3_ATTN_HD64_HPP
