#pragma once
// Wave-2L: lossless, three-buffer exact prefill teams for Muse Glimmer on Xe2.
//
// Weights are unfolded by the staging threads into BF16 VNNI pieces in SLM. Consumer threads only load those pieces,
// the two BF16 activation planes, and FP32 scales; in particular, no consumer pack()/integer-to-BF16 ALU remains.
// Q5_K keeps d and -dmin per 32-K block, Q6_K keeps d*scale per 16-K piece, and Q8_0_P keeps d per 32-K block.
// With two staged column tiles and KC=128, Q5_K/Q6_K use BUF=9216 bytes and NB=3 uses 27.0 KiB of SLM.
//
// Production variant 0 (card 0, cold DRAM): a narrow MT=2/NT=1/WM=4/WN=1 team (64 rows) for width <= 512; Shape B PAIR for
// wider inputs whose matrices all have N%32==0, with KC=64 (Q5_K, Q6_K, and Q8_0_P above 256 rows) or KC=128 (Q8_0_P up to 256
// rows); and a wide single-column MT=2 team for wide N%16 inputs. A row has the same bits with each.
//
// Wave-2R (B70_MUSE_EXACT_TEAM_V2): Q5_K and Q6_K take Shape B in bands of 256 rows, WM=8 for a band of at most 128 rows (launch_bands).
//
// Wave-2AD (B70_MUSE_EXACT_TEAM_V3): the consumers of Shape B load a weight piece once for all their row tiles and an x tile once for
// both columns, and interleave the DPAS chains of the columns (two_way) or of rows and columns (four_way). Staging, SLM and barriers are
// those of V2, and so is the order of the DPAS and FMA of every accumulator, that is every bit.
//   Q5_K    V2 since Wave-2AF (P4096 prose 1.2% faster than with V3); B70_MUSE_EXACT_TEAM_Q5_V3=1 gives it two_way MT2 KC64, in bands
//   Q6_K    two_way  MT4 KC64 for K <= 4096 and a band of more than 128 rows (q6_v3_mt4), else MT2 KC64, with x cached in L1 and L2 for
//                    K > 8192 only (q6_v3_xhint)
//   Q8_0_P  four_way MT2 KC128 up to 256 rows, KC64 above, in one launch
//
// Wave-2AE, card 0, bands of 256 rows, speed of these consumers over V2 (hot planes, cold planes):
//   Q6_K gate_up  K=6656   no hint 1.0220x, 1.0287x     cached 0.9728x, 0.9871x
//   Q6_K down     K=19968  cached 1.0298x cold (1.7066 ms, no hint 1.7667 ms)
//   Q5_K          no hint: 1.0107x hot, and cold 1.0488x on gate_up (K=6656), 1.0265x on down (K=19968)
//
// MUSE_2L_SWEEP variants (Shape A = MT4/NT1/WM8/WN2, Shape B PAIR = MT2/NT2/WM16/WN1):
//   1: A KC64 L2-cached       2: A KC128 L2-cached       3: A KC256 L2-cached
//   4: B KC64 L2-cached       5: B KC128 L2-cached       6: B KC256 L2-cached
//   7: A KC64 Q5 kPastL2      8: A KC128 Q5 kPastL2      9: A KC256 Q5 kPastL2
//  10: B KC64 Q5 kPastL2     11: B KC128 Q5 kPastL2     12: B KC256 Q5 kPastL2
// Shape A has WN=2 and Shape B has WN=1. Variants 7..12 are Q5_K-only; they return false for Q6_K and Q8_0_P.
// Every instantiated kernel requests grf_size<128>, sub_group_size<1>, at most 64 KiB SLM, and no thread-block flag.

#include <sycl/sycl.hpp>
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "loaders/gguf.hpp"

namespace b70::muse::exact_team {

struct ExactTeamArgs {
    const void *w0 = nullptr, *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
    float *y0 = nullptr, *y1 = nullptr, *y2 = nullptr, *y3 = nullptr;
    int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    int K = 0, M = 0;
    const sycl::ext::oneapi::bfloat16* P = nullptr; // [2][Mpad][K]
    const float* sx = nullptr;                      // [K/32][Mpad], Q5_K only
    int Mpad = 0;
};

inline bool aligned_ptr(const void* p, uintptr_t alignment) noexcept {
    return p && (reinterpret_cast<uintptr_t>(p) & (alignment - 1u)) == 0;
}

inline bool matrix_ok(const void* w, const float* y, int n, uintptr_t wa) noexcept {
    return n >= 16 && n % 16 == 0 && aligned_ptr(w, wa) && aligned_ptr(y, 64);
}

inline int team_width(const ExactTeamArgs& a) noexcept {
    return a.n0 + a.n1 + a.n2 + a.n3;
}

inline bool team_common_ok(const ExactTeamArgs& a, uintptr_t wa, int min_k) noexcept {
    if (!aligned_ptr(a.P, 64) || a.M < 8 || a.Mpad < a.M || a.Mpad % 16 != 0 ||
        a.K < min_k || a.K % 256 != 0 || a.n0 <= 0) return false;
    const bool p1 = a.n1 != 0, p2 = a.n2 != 0, p3 = a.n3 != 0;
    if ((!p1 && (p2 || p3)) || (!p2 && p3)) return false; // active matrices are a compact prefix
    if (!matrix_ok(a.w0, a.y0, a.n0, wa)) return false;
    if (p1 && !matrix_ok(a.w1, a.y1, a.n1, wa)) return false;
    if (p2 && !matrix_ok(a.w2, a.y2, a.n2, wa)) return false;
    if (p3 && !matrix_ok(a.w3, a.y3, a.n3, wa)) return false;
    const int64_t width = int64_t(a.n0) + a.n1 + a.n2 + a.n3;
    return width <= std::numeric_limits<int>::max();
}

inline bool all_n32(const ExactTeamArgs& a) noexcept {
    return a.n0 % 32 == 0 && (!a.n1 || a.n1 % 32 == 0) && (!a.n2 || a.n2 % 32 == 0) && (!a.n3 || a.n3 % 32 == 0);
}

inline bool kq_team_ok(int type, const ExactTeamArgs& a) noexcept {
    if (type != GGML_Q5_K && type != GGML_Q6_K) return false;
    if (!team_common_ok(a, type == GGML_Q5_K ? 64u : 32u, 256)) return false;
    return type != GGML_Q5_K || aligned_ptr(a.sx, 16);
}

// The shapes that launch_gemm (xe2_gemv.hpp, dispatch_xmx_small_n and dispatch_xmx_wide) gives to launch_gemm_xmx_dpas_ksplit for
// Q8_0_P and raw Q5_K. That adds up partial sums of K, so neither a team nor a reused P of another launch has its bits.
// M >= 33: N <= 512 on K = 2048 i >= 4096. M = 8 .. 32: N <= 512 on K = 1024 i >= 2048, and 512 < N < 4096 (shards) where four
// threads can split K.
inline constexpr bool gemm_ksplit_shape(uint32_t type, int N, int K, int M) noexcept {
    if (N <= 512) return M >= 33 ? K >= 4096 && K % 2048 == 0 : K >= 2048 && K % 1024 == 0;
    return M <= 32 && N < 4096 && K >= 2048 && K % (type == GGML_Q5_K ? 1024 : 256) == 0;
}

inline bool q8p_team_ok(const ExactTeamArgs& a) noexcept {
    if (!team_common_ok(a, 64, 1024)) return false;
    for (const int n : {a.n0, a.n1, a.n2, a.n3}) {
        if (!n) continue;
        if ((n <= 256 && a.K <= 2048) || gemm_ksplit_shape(GGML_Q8_0_P, n, a.K, a.M)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// x as two BF16 planes P [2][Mpad][K], and its row sums sx [K / 32][Mpad] for Q5_K, in a scratch that every launch shares. The tag
// says whose they are, so that the next launch on the same x can skip the split. It knows only the address of x: the owner clears it
// before x is written and before anyone else uses the scratch (MuseGraph::kq_qkv_gate, ExactPScope).
// ---------------------------------------------------------------------------------------------------------------------
struct ExactPTag {
    const sycl::ext::oneapi::bfloat16* P = nullptr;
    const float* sx = nullptr;
    const float* x = nullptr;
    int M = 0, Mpad = 0, K = 0;
    bool has_sx = false;
    void clear() noexcept { *this = {}; }
    // The key without the addresses. While it holds, the scratch is large enough and cannot move for P.
    bool same_x(const float* src, int rows, int pad, int k) const noexcept {
        return x && x == src && M == rows && Mpad == pad && K == k;
    }
    bool holds(const sycl::ext::oneapi::bfloat16* p, const float* sums, const float* src, int rows, int pad, int k,
               bool need_sx) const noexcept {
        return p && P == p && same_x(src, rows, pad, k) && (!need_sx || (has_sx && sums && sx == sums));
    }
    void set(const sycl::ext::oneapi::bfloat16* p, const float* sums, const float* src, int rows, int pad, int k) noexcept {
        P = p, sx = sums, x = src, M = rows, Mpad = pad, K = k, has_sx = sums != nullptr;
    }
};
struct ExactPScope {   // the tag is empty before and after, also when a launch throws
    ExactPTag& tag;
    explicit ExactPScope(ExactPTag& t) noexcept : tag(t) { tag.clear(); }
    ~ExactPScope() { tag.clear(); }
    ExactPScope(const ExactPScope&) = delete;
    ExactPScope& operator=(const ExactPScope&) = delete;
};
// team: long prompt chunks on the kernels of this file. tag: null, or that of the scratch. need_sx: a later launch on this x under
// the tag is Q5_K, so the first split leaves the row sums too, and the scratch does not grow in between.
struct ExactOptions {
    bool team = false;
    ExactPTag* tag = nullptr;
    bool need_sx = false;
};
// Where the events of a launch go: `last` keeps the last one, `each` gets every one in the order of submission. Shape B on more than 256
// rows is one launch per band, so a profile has to take `each`; `last` alone would miss all bands but one.
struct EventOut {
    using Each = void (*)(const sycl::event&);
    sycl::event* last = nullptr;
    Each each = nullptr;
    EventOut() = default;
    EventOut(std::nullptr_t) noexcept {}
    EventOut(sycl::event* to) noexcept : last(to) {}
    EventOut(Each f) noexcept : each(f) {}
    void operator()(const sycl::event& e) const {
        if (last) *last = e;
        if (each) each(e);
    }
};
inline constexpr int pad_rows(int M, int MT) noexcept {
    return static_cast<int>((int64_t(M) + MT * 8 - 1) / (MT * 8) * (MT * 8));
}

// The consumer loop of ExactTeamKernel, and the cache hints of its loads of x (none: the default of the driver).
enum class Consumer : int { legacy, two_way, four_way };
enum class XHint : int { none, cached };

// B70_MUSE_EXACT_TEAM_V3: 1 (default) Wave-2AD consumer-loop V3, 0 Wave-2R V2. Exact same bits.
// B70_MUSE_EXACT_TEAM_V2=0 comes first for Q5_K and Q6_K; Q8_0_P has no V2 switch and follows this one alone.
inline bool team_v3() {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_EXACT_TEAM_V3");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
// B70_MUSE_EXACT_TEAM_Q5_V3: 0 (default since Wave-2AF) Wave-2R V2 for Q5_K only, literal 1 enables V3 for Q5_K too. Exact same bits. 1 matters only
// where the two switches above allow V3.
inline bool team_q5_v3() {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_EXACT_TEAM_Q5_V3");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}
// The hint of V3 for the MT = 2 tiles of Q6_K: a long K (down) gains from x in L1 and L2, a short one (gate_up) loses to V2 with it.
inline constexpr XHint q6_v3_xhint(int K) noexcept { return K > 8192 ? XHint::cached : XHint::none; }
// Whether V3 gives a band of Q6_K to tiles of 32 rows. They need Mpad%32 == 0: a band starts at a multiple of 256 rows, so the last
// tile then ends within Mpad. On a longer K they lose to V2.
inline constexpr bool q6_v3_mt4(int K, int Mpad, int band_rows) noexcept {
    return K <= 4096 && Mpad % 32 == 0 && band_rows > 128;
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;
using Acc = es::simd<float, 128>;

struct Plane {
    const uint32_t* w;
    float* y;
    int N, n;
};

ESIMD_INLINE Plane team_plane(const ExactTeamArgs& a, int col) SYCL_ESIMD_FUNCTION {
    const int e1 = a.n0, e2 = e1 + a.n1, e3 = e2 + a.n2;
    if (col < e1) return {reinterpret_cast<const uint32_t*>(a.w0), a.y0, a.n0, col};
    if (col < e2) return {reinterpret_cast<const uint32_t*>(a.w1), a.y1, a.n1, col - e1};
    if (col < e3) return {reinterpret_cast<const uint32_t*>(a.w2), a.y2, a.n2, col - e2};
    return {reinterpret_cast<const uint32_t*>(a.w3), a.y3, a.n3, col - e3};
}

template <int WORDS>
ESIMD_INLINE const uint32_t* team_tile_at(const uint32_t* w, int K, int n, int b) SYCL_ESIMD_FUNCTION {
    return w + (size_t(n / 16) * (K / 256) + b) * WORDS;
}

template <int N, bool PastL2 = false>
ESIMD_INLINE es::simd<uint32_t, N> load_w64(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    constexpr auto props = es::properties{
        es::cache_hint_L1<es::cache_hint::streaming>,
        es::cache_hint_L2<PastL2 ? es::cache_hint::uncached : es::cache_hint::cached>};
    if constexpr (N <= 64) {
        return es::block_load<uint32_t, N>(p, props);
    } else {
        static_assert(N == 128);
        es::simd<uint32_t, 128> v;
        v.template select<64, 1>(0) = es::block_load<uint32_t, 64>(p, props);
        v.template select<64, 1>(64) = es::block_load<uint32_t, 64>(p + 64, props);
        return v;
    }
}

template <int N>
ESIMD_INLINE es::simd<uint32_t, N> load_w32(const uint32_t* p) SYCL_ESIMD_FUNCTION {
    // Odd Q6_K tiles are only 32-byte aligned. Never strengthen these loads to 64-byte alignment.
    constexpr auto props = es::properties{es::alignment<32>, es::cache_hint_L1<es::cache_hint::streaming>,
                                          es::cache_hint_L2<es::cache_hint::cached>};
    if constexpr (N <= 64) {
        return es::block_load<uint32_t, N>(p, props);
    } else {
        static_assert(N == 128);
        es::simd<uint32_t, 128> v;
        v.template select<64, 1>(0) = es::block_load<uint32_t, 64>(p, props);
        v.template select<64, 1>(64) = es::block_load<uint32_t, 64>(p + 64, props);
        return v;
    }
}

ESIMD_INLINE void decode_k45(es::simd<uint32_t, 64> hdr, int grp,
                             es::simd<float, 16>& d1, es::simd<float, 16>& dm1,
                             es::simd<float, 16>& d2, es::simd<float, 16>& dm2) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
    es::simd<uint32_t, 16> s0 = hdr.template select<16, 1>(16);
    es::simd<uint32_t, 16> s1 = hdr.template select<16, 1>(32);
    es::simd<uint32_t, 16> s2 = hdr.template select<16, 1>(48);
    es::simd<uint16_t, 16> d_u = h0 & 0xFFFFu;
    es::simd<uint16_t, 16> dm_u = h0 >> 16u;
    const es::simd<float, 16> d = es::simd<float, 16>(d_u.template bit_cast_view<hf>());
    const es::simd<float, 16> dmin = es::simd<float, 16>(dm_u.template bit_cast_view<hf>());
    es::simd<uint32_t, 16> sc0, mn0, sc1, mn1;
    if (grp < 2) {
        const uint32_t sh = uint32_t(grp * 16);
        sc0 = (s0 >> sh) & 63u;         mn0 = (s1 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8u)) & 63u;  mn1 = (s1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = uint32_t((grp - 2) * 16);
        const es::simd<uint32_t, 16> b0 = (s2 >> sh) & 0xFFu;
        const es::simd<uint32_t, 16> b1 = (s2 >> (sh + 8u)) & 0xFFu;
        sc0 = (b0 & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
        mn0 = (b0 >> 4u) | (((s1 >> sh) & 0xC0u) >> 2u);
        sc1 = (b1 & 0x0Fu) | (((s0 >> (sh + 8u)) & 0xC0u) >> 2u);
        mn1 = (b1 >> 4u) | (((s1 >> (sh + 8u)) & 0xC0u) >> 2u);
    }
    d1 = d * es::simd<float, 16>(sc0); dm1 = dmin * es::simd<float, 16>(mn0);
    d2 = d * es::simd<float, 16>(sc1); dm2 = dmin * es::simd<float, 16>(mn1);
}

template <class T>
ESIMD_INLINE es::simd<bf16, 256> pack_bf16(es::simd<uint32_t, 64> u) SYCL_ESIMD_FUNCTION {
    es::simd<uint16_t, 256> out;
    auto b = u.template bit_cast_view<T>();
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            es::simd<float, 16> f = es::simd<T, 16>(b.template select<16, 4>(g * 64 + j));
            out.template select<16, 2>((g * 2 + j / 2) * 32 + j % 2) =
                f.template bit_cast_view<uint16_t>().template select<16, 2>(1);
        }
    }
    return out.template bit_cast_view<bf16>();
}

ESIMD_INLINE es::simd<bf16, 256> q8_bf16_vnni(es::simd<uint32_t, 64> w4) SYCL_ESIMD_FUNCTION {
    es::simd<bf16, 256> out;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
        out.template select<16, 2>(w * 64 + 0) = es::simd<bf16, 16>(es::simd<float, 16>(es::simd<int8_t, 16>(u & 0xFFu)));
        out.template select<16, 2>(w * 64 + 1) = es::simd<bf16, 16>(es::simd<float, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)));
        out.template select<16, 2>(w * 64 + 32) = es::simd<bf16, 16>(es::simd<float, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)));
        out.template select<16, 2>(w * 64 + 33) = es::simd<bf16, 16>(es::simd<float, 16>(es::simd<int8_t, 16>(u >> 24)));
    }
    return out;
}

ESIMD_INLINE void store_rows(float* y, int N, int M, int m, int n, Acc v) SYCL_ESIMD_FUNCTION {
    if (m + 8 <= M) {
        const unsigned width = unsigned(N) * 4u - 1u;
        esx::lsc_store_2d<float, 16, 8>(y, width, unsigned(M) - 1u, width, n, m, v);
        return;
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (m + r < M)
            es::block_store<float, 16>(y + size_t(m + r) * N + n, es::simd<float, 16>(v.template select<16, 1>(r * 16)),
                                       es::properties{es::alignment<64>});
    }
}

template <uint32_t WT, int MT, int NT, int WM, int WN, int KC, bool PastL2 = false,
          Consumer CONS = Consumer::legacy, XHint XH = XHint::none>
struct ExactTeamKernel {
    static_assert(WT == GGML_Q5_K || WT == GGML_Q6_K || WT == GGML_Q8_0_P);
    static_assert((MT == 2 || MT == 4) && (NT == 1 || NT == 2) && (WN == 1 || WN == 2));
    static_assert(KC == 64 || KC == 128 || KC == 256);
    static_assert(!PastL2 || WT == GGML_Q5_K);
    static_assert(CONS == Consumer::legacy || (MT == 2 || (WT == GGML_Q6_K && MT == 4 && CONS == Consumer::two_way)));
    static_assert(CONS == Consumer::legacy || (NT == 2 && WN == 1 && !PastL2));
    static_assert(CONS == Consumer::legacy || (CONS == Consumer::four_way) == (WT == GGML_Q8_0_P));   // the measured pairs
    static_assert(CONS != Consumer::legacy || XH == XHint::none);
    static constexpr int NB = 3, KB = KC / 32, NC = WN * NT, WG = WM * WN;
    static constexpr int ROWS = WM * MT * 8, COLS = NC * 16, UNITS = NC * (KC / 64);
    static constexpr uint32_t DOFF = uint32_t(NC * KB * 1024);
    static constexpr uint32_t D1OFF = DOFF + uint32_t(NC * KB * 64);
    static constexpr uint32_t BUF = DOFF + uint32_t(NC * KB * (WT == GGML_Q8_0_P ? 64 : 128));
    static constexpr uint32_t SLM = NB * BUF;
    static_assert(NC <= 2 && WG <= 64 && SLM <= 64 * 1024);
    static constexpr int KQ_WORDS = WT == GGML_Q5_K ? 704 : 840;

    ExactTeamArgs a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    ESIMD_INLINE void stage_q5(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % NC, g = u / NC, n = p.n + c * 16;
            const int block = step * KB + g * 2;
            const uint32_t* const tile = team_tile_at<704>(p.w, a.K, n, block / 8);
            const int grp = block % 8 / 2;
            const es::simd<uint32_t, 64> hdr = load_w64<64, PastL2>(tile);
            const es::simd<uint32_t, 128> qh = load_w64<128, PastL2>(tile + 64);
            const es::simd<uint32_t, 128> ql = load_w64<128, PastL2>(tile + 192 + grp * 128);
            es::simd<float, 16> d1, m1, d2, m2;
            decode_k45(hdr, grp, d1, m1, d2, m2);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int o = (g * 2 + sub) * NC + c;
                es::simd<uint32_t, 128> q =
                    ((ql >> uint32_t(sub * 4)) & 0x0F0F0F0Fu) | (((qh >> uint32_t(grp * 2 + sub)) & 0x01010101u) << 4u);
                es::slm_block_store<bf16, 256>(buf + uint32_t(o) * 1024u,
                                               pack_bf16<uint8_t>(q.template select<64, 1>(0)), al);
                es::slm_block_store<bf16, 256>(buf + uint32_t(o) * 1024u + 512u,
                                               pack_bf16<uint8_t>(q.template select<64, 1>(64)), al);
                es::slm_block_store<float, 16>(buf + DOFF + uint32_t(o) * 64u, sub ? d2 : d1, al);
                es::slm_block_store<float, 16>(buf + D1OFF + uint32_t(o) * 64u, sub ? -m2 : -m1, al);
            }
        }
    }

    ESIMD_INLINE void stage_q6(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % NC, piece = step * (KC / 16) + (u / NC) * 4;
            const int b = piece / 16, h = piece % 16 / 4, half = h >> 1, is = h & 1;
            const uint32_t* const tile = team_tile_at<840>(p.w, a.K, p.n + c * 16, b);
            es::simd<uint32_t, 8> dv = load_w32<8>(tile + 832);
            const es::simd<float, 16> d = es::simd<float, 16>(dv.template bit_cast_view<hf>());
            const es::simd<uint32_t, 64> qh = load_w32<64>(tile + 512 + half * 128 + is * 64);
            es::simd<uint32_t, 32> sc = load_w32<32>(tile + 768 + half * 32);
            auto sb = sc.template bit_cast_view<int8_t>();
            #pragma unroll
            for (int l = 0; l < 2; ++l) {
                const es::simd<uint32_t, 64> ql = load_w32<64>(tile + half * 256 + l * 128 + is * 64);
                #pragma unroll
                for (int nib = 0; nib < 2; ++nib) {
                    const int part = l + nib * 2;
                    const int o = ((u / NC) * 2 + l) * NC + c;
                    const es::simd<float, 16> ds =
                        d * es::simd<float, 16>(es::simd<int8_t, 16>(sb.template select<16, 4>(nib * 64 + l * 2 + is)));
                    const es::simd<uint32_t, 64> q =
                        ((ql >> uint32_t(nib * 4)) & 0x0F0F0F0Fu) | (((qh >> uint32_t(part * 2)) & 0x03030303u) << 4u);
                    const es::simd<uint32_t, 64> signed_q = ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                    es::slm_block_store<bf16, 256>(buf + uint32_t(o) * 1024u + uint32_t(nib) * 512u,
                                                   pack_bf16<int8_t>(signed_q), al);
                    es::slm_block_store<float, 16>(buf + DOFF + uint32_t(o * 2 + nib) * 64u, ds, al);
                }
            }
        }
    }

    ESIMD_INLINE void stage_q8(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        constexpr auto al = es::properties{es::alignment<64>};
        const uint32_t* const scales = p.w + size_t(p.N) * (a.K / 4);
        const unsigned ww = unsigned(a.K) - 1u, dw = unsigned(a.K / 16) - 1u, nh = unsigned(p.N) - 1u;
        #pragma unroll 1
        for (int u = (t + step * UNITS) % WG; u < UNITS; u += WG) {
            const int c = u % NC, j = (u / NC) * 2, n = p.n + c * 16;
            const int block = step * KB + j;
            es::simd<uint32_t, 16> dv =
                esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(scales, dw, nh, dw, block / 2, n);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                es::simd<uint32_t, 128> w =
                    esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(p.w, ww, nh, ww, (block + i) * 8, n);
                const int o = (j + i) * NC + c;
                es::slm_block_store<bf16, 256>(buf + uint32_t(o) * 1024u,
                                               q8_bf16_vnni(w.template select<64, 1>(0)), al);
                es::slm_block_store<bf16, 256>(buf + uint32_t(o) * 1024u + 512u,
                                               q8_bf16_vnni(w.template select<64, 1>(64)), al);
                const es::simd<float, 16> d = es::simd<float, 16>(
                    dv.template bit_cast_view<hf>().template select<16, 2>(i));
                es::slm_block_store<float, 16>(buf + DOFF + uint32_t(o) * 64u, d, al);
            }
        }
    }

    ESIMD_INLINE void stage(const Plane& p, int t, int step, uint32_t buf) const SYCL_ESIMD_FUNCTION {
        if constexpr (WT == GGML_Q5_K) stage_q5(p, t, step, buf);
        else if constexpr (WT == GGML_Q6_K) stage_q6(p, t, step, buf);
        else stage_q8(p, t, step, buf);
    }

    ESIMD_INLINE Acc dpas_part(const es::simd<bf16, 256>& w, int m, int k, int part, Acc c) const SYCL_ESIMD_FUNCTION {
        const unsigned width = unsigned(a.K) * 2u - 1u, height = unsigned(a.Mpad) - 1u;
        const auto* const p = reinterpret_cast<const uint32_t*>(a.P + size_t(part) * a.Mpad * a.K);
        es::simd<uint32_t, 64> x =
            esx::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(p, width, height, width, k / 2, m);
        return xmx::dpas<8, 8, float, float, bf16, bf16>(c, w, es::simd<bf16, 128>(x.template bit_cast_view<bf16>()));
    }

    // V3: rows m .. m+7 of one plane. The payload is block-major: dwords [64 h, 64 h + 64) are K k+16h .. k+16h+15, the bits of the load
    // in dpas_part at k + 16 h. With NBL = 2, k%32 == 0 and K%256 == 0 keep k + 32 within the row, one whole cache line of it.
    template <int NBL>
    ESIMD_INLINE es::simd<uint32_t, 64 * NBL> load_x(int m, int k, int part) const SYCL_ESIMD_FUNCTION {
        constexpr es::cache_hint L = XH == XHint::cached ? es::cache_hint::cached : es::cache_hint::none;
        const unsigned width = unsigned(a.K) * 2u - 1u, height = unsigned(a.Mpad) - 1u;
        const auto* const p = reinterpret_cast<const uint32_t*>(a.P + size_t(part) * a.Mpad * a.K);
        return esx::lsc_load_2d<uint32_t, 8, 8, NBL, false, false, L, L>(p, width, height, width, k / 2, m);
    }
    ESIMD_INLINE static Acc mac(Acc c, es::simd<bf16, 256> w, es::simd<uint32_t, 64> x) SYCL_ESIMD_FUNCTION {
        return xmx::dpas<8, 8, float, float, bf16, bf16>(c, w, es::simd<bf16, 128>(x.template bit_cast_view<bf16>()));
    }
    ESIMD_INLINE static es::simd<bf16, 256> slm_w(uint32_t buf, int on, int h) SYCL_ESIMD_FUNCTION {
        return es::slm_block_load<bf16, 256>(buf + uint32_t(on) * 1024u + uint32_t(h) * 512u, es::properties{es::alignment<64>});
    }
    ESIMD_INLINE static es::simd<float, 16> slm_d(uint32_t at) SYCL_ESIMD_FUNCTION {
        return es::slm_block_load<float, 16>(at, es::properties{es::alignment<64>});
    }

    ESIMD_INLINE int q6_k(int step, int j, int h) const SYCL_ESIMD_FUNCTION {
        const int piece = step * (KC / 16) + j * 2 + h;
        const int b = piece / 16, idx = piece % 16, ph = idx / 4;
        const int l = (idx & 3) / 2, nib = idx & 1, half = ph >> 1, is = ph & 1;
        return b * 256 + half * 128 + (l + nib * 2) * 32 + is * 16;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int id = int(it.get_local_id(1)), lm = id / WN, ln = id % WN;
        const int m0 = int(it.get_group(1)) * ROWS + lm * (MT * 8);
        const Plane p = team_plane(a, int(it.get_group(0)) * COLS);
        const int n0 = p.n + ln * NT * 16;
        const bool live = m0 < a.M;
        Acc tot[MT * NT];
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) tot[i] = 0.0f;

        const int steps = a.K / KC;
        stage(p, id, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            if (step + 1 < steps) stage(p, id, step + 1, uint32_t((step + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = uint32_t(step % NB) * BUF;
            if constexpr (CONS != Consumer::legacy) {
                // V3. NC == NT, so tile j * NC + nt of the buffer is column nt. Every accumulator sees (k, hi) (k, lo), and on Q5_K and
                // Q8_0_P then (k+16, hi) (k+16, lo), and after them the FMAs of the loop below.
                if (live) {
                    #pragma unroll 1
                    for (int j = 0; j < KB; ++j) {
                        const int k = (step * KB + j) * 32;
                        if constexpr (WT == GGML_Q6_K) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int kh = q6_k(step, j, h);
                                es::simd<bf16, 256> w[NT];
                                es::simd<float, 16> ds[NT];
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) {
                                    w[nt] = slm_w(buf, j * NC + nt, h);
                                    ds[nt] = slm_d(buf + DOFF + uint32_t((j * NC + nt) * 2 + h) * 64u);
                                }
                                #pragma unroll
                                for (int i = 0; i < MT; ++i) {
                                    es::simd<uint32_t, 64> x[2];
                                    #pragma unroll
                                    for (int part = 0; part < 2; ++part) x[part] = load_x<1>(m0 + i * 8, kh, part);
                                    Acc c[NT];
                                    #pragma unroll
                                    for (int nt = 0; nt < NT; ++nt) c[nt] = 0.0f;
                                    #pragma unroll
                                    for (int part = 0; part < 2; ++part)
                                        #pragma unroll
                                        for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w[nt], x[part]);
                                    #pragma unroll
                                    for (int nt = 0; nt < NT; ++nt)
                                        #pragma unroll
                                        for (int r = 0; r < 8; ++r)
                                            tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                                ds[nt], c[nt].template select<16, 1>(r * 16),
                                                tot[i * NT + nt].template select<16, 1>(r * 16));
                                }
                            }
                        } else if constexpr (CONS == Consumer::two_way) {
                            const es::simd<float, MT * 8> s = es::block_load<float, MT * 8>(
                                a.sx + size_t(step * KB + j) * a.Mpad + m0, es::properties{es::alignment<16>});
                            es::simd<bf16, 256> w0[NT], w1[NT];
                            es::simd<float, 16> d[NT], dm[NT];
                            #pragma unroll
                            for (int nt = 0; nt < NT; ++nt) {
                                w0[nt] = slm_w(buf, j * NC + nt, 0);
                                w1[nt] = slm_w(buf, j * NC + nt, 1);
                                d[nt] = slm_d(buf + DOFF + uint32_t(j * NC + nt) * 64u);
                                dm[nt] = slm_d(buf + D1OFF + uint32_t(j * NC + nt) * 64u);
                            }
                            #pragma unroll
                            for (int i = 0; i < MT; ++i) {
                                Acc c[NT];
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) c[nt] = 0.0f;
                                es::simd<uint32_t, 128> hi = load_x<2>(m0 + i * 8, k, 0);   // not const: select() has to give a view
                                es::simd<uint32_t, 128> lo = load_x<2>(m0 + i * 8, k, 1);
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w0[nt], hi.template select<64, 1>(0));
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w0[nt], lo.template select<64, 1>(0));
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w1[nt], hi.template select<64, 1>(64));
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) c[nt] = mac(c[nt], w1[nt], lo.template select<64, 1>(64));
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt)
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const es::simd<float, 16> v = esx::fma<float, 16>(
                                            dm[nt], es::simd<float, 16>(float(s[i * 8 + r])),
                                            tot[i * NT + nt].template select<16, 1>(r * 16));
                                        tot[i * NT + nt].template select<16, 1>(r * 16) =
                                            esx::fma<float, 16>(d[nt], c[nt].template select<16, 1>(r * 16), v);
                                    }
                            }
                        } else {   // four_way
                            es::simd<uint32_t, 128> x[MT * 2];   // [part * MT + i]
                            #pragma unroll
                            for (int u = 0; u < MT * 2; ++u) x[u] = load_x<2>(m0 + (u % MT) * 8, k, u / MT);
                            Acc c[MT * NT];
                            #pragma unroll
                            for (int i = 0; i < MT * NT; ++i) c[i] = 0.0f;
                            es::simd<float, 16> d[NT];
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                es::simd<bf16, 256> w[NT];
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt) w[nt] = slm_w(buf, j * NC + nt, h);
                                if (h == 1) {
                                    #pragma unroll
                                    for (int nt = 0; nt < NT; ++nt) d[nt] = slm_d(buf + DOFF + uint32_t(j * NC + nt) * 64u);
                                }
                                #pragma unroll
                                for (int part = 0; part < 2; ++part)
                                    #pragma unroll
                                    for (int i = 0; i < MT; ++i)
                                        #pragma unroll
                                        for (int nt = 0; nt < NT; ++nt)
                                            c[i * NT + nt] = mac(c[i * NT + nt], w[nt],
                                                                 x[part * MT + i].template select<64, 1>(h * 64));
                            }
                            #pragma unroll
                            for (int i = 0; i < MT; ++i)
                                #pragma unroll
                                for (int nt = 0; nt < NT; ++nt)
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                        tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            d[nt], c[i * NT + nt].template select<16, 1>(r * 16),
                                            tot[i * NT + nt].template select<16, 1>(r * 16));
                        }
                    }
                }
            } else if (live) {
                #pragma unroll 1
                for (int j = 0; j < KB; ++j) {
                    es::simd<float, MT * 8> s;
                    if constexpr (WT == GGML_Q5_K) {
                        const int blk = step * KB + j;
                        s = es::block_load<float, MT * 8>(a.sx + size_t(blk) * a.Mpad + m0,
                                                         es::properties{es::alignment<16>});
                    }
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int on = j * NC + ln * NT + nt;
                        if constexpr (WT == GGML_Q6_K) {
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int k = q6_k(step, j, h);
                                const es::simd<bf16, 256> w =
                                    es::slm_block_load<bf16, 256>(buf + uint32_t(on) * 1024u + uint32_t(h) * 512u, al);
                                const es::simd<float, 16> ds = es::slm_block_load<float, 16>(
                                    buf + DOFF + uint32_t(on * 2 + h) * 64u, al);
                                #pragma unroll
                                for (int i = 0; i < MT; ++i) {
                                    const int m = m0 + i * 8;
                                    Acc c = 0.0f;
                                    c = dpas_part(w, m, k, 0, c);
                                    c = dpas_part(w, m, k, 1, c);
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            ds, c.template select<16, 1>(r * 16), tot[i * NT + nt].template select<16, 1>(r * 16));
                                    }
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < MT; ++i) {
                                const int m = m0 + i * 8, k = (step * KB + j) * 32;
                                Acc c = 0.0f;
                                es::simd<bf16, 256> w = es::slm_block_load<bf16, 256>(buf + uint32_t(on) * 1024u, al);
                                c = dpas_part(w, m, k, 0, c);
                                c = dpas_part(w, m, k, 1, c);
                                w = es::slm_block_load<bf16, 256>(buf + uint32_t(on) * 1024u + 512u, al);
                                c = dpas_part(w, m, k + 16, 0, c);
                                c = dpas_part(w, m, k + 16, 1, c);
                                const es::simd<float, 16> d =
                                    es::slm_block_load<float, 16>(buf + DOFF + uint32_t(on) * 64u, al);
                                es::simd<float, 16> dm;
                                if constexpr (WT == GGML_Q5_K)
                                    dm = es::slm_block_load<float, 16>(buf + D1OFF + uint32_t(on) * 64u, al);
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    if constexpr (WT == GGML_Q5_K) {
                                        const es::simd<float, 16> v = esx::fma<float, 16>(
                                            dm, es::simd<float, 16>(float(s[i * 8 + r])),
                                            tot[i * NT + nt].template select<16, 1>(r * 16));
                                        tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            d, c.template select<16, 1>(r * 16), v);
                                    } else {
                                        tot[i * NT + nt].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                            d, c.template select<16, 1>(r * 16), tot[i * NT + nt].template select<16, 1>(r * 16));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (!live) return;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                store_rows(p.y, p.N, a.M, m0 + i * 8, n0 + nt * 16, tot[i * NT + nt]);
        }
    }
};

template <uint32_t WT, int MT, int NT, int WM, int WN, int KC, bool PastL2 = false,
          Consumer CONS = Consumer::legacy, XHint XH = XHint::none>
inline void submit_team(sycl::queue& q, const ExactTeamArgs& a, const EventOut& ev) {
    using Kr = ExactTeamKernel<WT, MT, NT, WM, WN, KC, PastL2, CONS, XH>;
    const int groups_m = (a.M + Kr::ROWS - 1) / Kr::ROWS;   // of a band, Mpad is only the stride
    ev(q.parallel_for(sycl::nd_range<2>({size_t(team_width(a) / Kr::COLS), size_t(groups_m) * Kr::WG}, {1, size_t(Kr::WG)}), Kr{a}));
}

template <int MT, int NT, int WM, int WN, int KC, bool PastL2 = false>
inline bool launch_kq_shape(sycl::queue& q, int type, const ExactTeamArgs& a, const EventOut& ev) {
    constexpr int NC = WN * NT;
    if (a.Mpad % (MT * 8) != 0 || (NC == 2 && !all_n32(a))) return false;
    if (PastL2 && type != GGML_Q5_K) return false;
    if (type == GGML_Q5_K) submit_team<GGML_Q5_K, MT, NT, WM, WN, KC, PastL2>(q, a, ev);
    else submit_team<GGML_Q6_K, MT, NT, WM, WN, KC, false>(q, a, ev);
    return true;
}

template <int MT, int NT, int WM, int WN, int KC, Consumer CONS = Consumer::legacy>
inline bool launch_q8_shape(sycl::queue& q, const ExactTeamArgs& a, const EventOut& ev) {
    constexpr int NC = WN * NT;
    if (a.Mpad % (MT * 8) != 0 || (NC == 2 && !all_n32(a))) return false;
    submit_team<GGML_Q8_0_P, MT, NT, WM, WN, KC, false, CONS>(q, a, ev);
    return true;
}

template <int KC, bool PastL2 = false>
inline bool launch_shape_a(sycl::queue& q, int type, const ExactTeamArgs& a, const EventOut& ev) {
    return launch_kq_shape<4, 1, 8, 2, KC, PastL2>(q, type, a, ev);
}
template <int KC, bool PastL2 = false>
inline bool launch_shape_b(sycl::queue& q, int type, const ExactTeamArgs& a, const EventOut& ev) {
    return launch_kq_shape<2, 2, 16, 1, KC, PastL2>(q, type, a, ev);
}

// Shape B in bands of 256 rows, one launch each, so that the planes of a band stay in L2 while its columns pass; a band of at most 128
// rows takes teams of 8, because half of a team of 16 would have no rows. The planes and sx keep the stride of the whole Mpad.
// ev gets the event of every band. Q8_0_P gains nothing from it and keeps its shapes.
// B70_MUSE_EXACT_TEAM_V2: 1 (default) these bands, 0 the one launch of Wave-2L. The bits are the same.
inline bool team_v2() {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_EXACT_TEAM_V2");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}
// v3: the same bands on the consumers of Wave-2AD, for Q5_K only with B70_MUSE_EXACT_TEAM_Q5_V3=1.
template <uint32_t WT, int KC>
inline bool launch_bands(sycl::queue& q, const ExactTeamArgs& a, const EventOut& ev, bool v3 = false) {
    static_assert(WT == GGML_Q5_K || WT == GGML_Q6_K);
    constexpr Consumer TWO = Consumer::two_way;
    if (a.Mpad % 16 != 0 || !all_n32(a)) return false;
    if constexpr (WT == GGML_Q5_K) v3 = v3 && team_q5_v3();
    for (int m0 = 0; m0 < a.M; m0 += 256) {
        ExactTeamArgs b = a;
        b.M = std::min(256, a.M - m0);
        b.P = a.P + size_t(m0) * a.K;
        if (a.sx) b.sx = a.sx + m0;
        if (a.y0) b.y0 = a.y0 + size_t(m0) * a.n0;
        if (a.y1) b.y1 = a.y1 + size_t(m0) * a.n1;
        if (a.y2) b.y2 = a.y2 + size_t(m0) * a.n2;
        if (a.y3) b.y3 = a.y3 + size_t(m0) * a.n3;
        if (v3) {
            if constexpr (WT == GGML_Q6_K) {
                if (q6_v3_mt4(b.K, b.Mpad, b.M)) {
                    submit_team<WT, 4, 2, 8, 1, KC, false, TWO>(q, b, ev);
                    continue;
                }
                if (q6_v3_xhint(b.K) == XHint::cached) {
                    if (b.M <= 128) submit_team<WT, 2, 2, 8, 1, KC, false, TWO, XHint::cached>(q, b, ev);
                    else submit_team<WT, 2, 2, 16, 1, KC, false, TWO, XHint::cached>(q, b, ev);
                    continue;
                }
            }
            if (b.M <= 128) submit_team<WT, 2, 2, 8, 1, KC, false, TWO>(q, b, ev);
            else submit_team<WT, 2, 2, 16, 1, KC, false, TWO>(q, b, ev);
        } else if (b.M <= 128) submit_team<WT, 2, 2, 8, 1, KC>(q, b, ev);
        else submit_team<WT, 2, 2, 16, 1, KC>(q, b, ev);
    }
    return true;
}

#endif // !B70_XE_LPG && !B70_SHARED_HOST_ONLY

// ev: an event to assign, or a function that gets the event of every launch, for the caller's profile. False: nothing was submitted.
// use_v3 is for the tests, and matters to variant 0 of Shape B only.
[[nodiscard]] inline bool try_launch_kq(sycl::queue& q, int type, const ExactTeamArgs& a, int variant = 0,
                                        const EventOut& ev = {}, bool use_v3 = team_v3()) {
    if (!q.is_in_order() || !kq_team_ok(type, a)) return false;
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    const int width = team_width(a);
    if (variant == 0) {
        if (width <= 512) return launch_kq_shape<2, 1, 4, 1, 128>(q, type, a, ev);
        if (all_n32(a)) {
            if (!team_v2()) return launch_shape_b<64>(q, type, a, ev);
            return type == GGML_Q5_K ? launch_bands<GGML_Q5_K, 64>(q, a, ev, use_v3) : launch_bands<GGML_Q6_K, 64>(q, a, ev, use_v3);
        }
        return launch_kq_shape<2, 1, 16, 1, 128>(q, type, a, ev);
    }
#ifdef MUSE_2L_SWEEP
    switch (variant) {
        case 1: return launch_shape_a<64>(q, type, a, ev);
        case 2: return launch_shape_a<128>(q, type, a, ev);
        case 3: return launch_shape_a<256>(q, type, a, ev);
        case 4: return launch_shape_b<64>(q, type, a, ev);
        case 5: return launch_shape_b<128>(q, type, a, ev);
        case 6: return launch_shape_b<256>(q, type, a, ev);
        case 7: return launch_shape_a<64, true>(q, type, a, ev);
        case 8: return launch_shape_a<128, true>(q, type, a, ev);
        case 9: return launch_shape_a<256, true>(q, type, a, ev);
        case 10: return launch_shape_b<64, true>(q, type, a, ev);
        case 11: return launch_shape_b<128, true>(q, type, a, ev);
        case 12: return launch_shape_b<256, true>(q, type, a, ev);
        default: return false;
    }
#else
    return false;
#endif
#else
    (void)variant, (void)ev, (void)use_v3;
    return false;
#endif
}

[[nodiscard]] inline bool try_launch_q8p(sycl::queue& q, const ExactTeamArgs& a, int variant = 0,
                                        const EventOut& ev = {}, bool use_v3 = team_v3()) {
    if (!q.is_in_order() || !q8p_team_ok(a)) return false;
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
    const int width = team_width(a);
    if (variant == 0) {
        if (width <= 512) return launch_q8_shape<2, 1, 4, 1, 128>(q, a, ev);
        if (all_n32(a)) {
            constexpr Consumer FOUR = Consumer::four_way;
            if (use_v3)
                return a.M <= 256 ? launch_q8_shape<2, 2, 16, 1, 128, FOUR>(q, a, ev) : launch_q8_shape<2, 2, 16, 1, 64, FOUR>(q, a, ev);
            return a.M <= 256 ? launch_q8_shape<2, 2, 16, 1, 128>(q, a, ev) : launch_q8_shape<2, 2, 16, 1, 64>(q, a, ev);
        }
        return launch_q8_shape<2, 1, 16, 1, 128>(q, a, ev);
    }
#ifdef MUSE_2L_SWEEP
    switch (variant) {
        case 1: return launch_q8_shape<4, 1, 8, 2, 64>(q, a, ev);
        case 2: return launch_q8_shape<4, 1, 8, 2, 128>(q, a, ev);
        case 3: return launch_q8_shape<4, 1, 8, 2, 256>(q, a, ev);
        case 4: return launch_q8_shape<2, 2, 16, 1, 64>(q, a, ev);
        case 5: return launch_q8_shape<2, 2, 16, 1, 128>(q, a, ev);
        case 6: return launch_q8_shape<2, 2, 16, 1, 256>(q, a, ev);
        default: return false;
    }
#else
    return false;
#endif
#else
    (void)variant, (void)ev, (void)use_v3;
    return false;
#endif
}

} // namespace b70::muse::exact_team
