#pragma once
// Issue #242 (Wave-22Q): bound Gemma-4 sliding-attention K/V by the window, not by the full context.
//
// Mirrored ring, opt-in B70_GEMMA4_SWA_KV_RING=1. An SWA K/V owner keeps 2*cap rows instead of slot_ctx rows,
// cap = next_pow2(W + 256). Logical position p lives in BOTH physical rows p mod cap and p mod cap + cap.
//
// No shifted (before-the-allocation) base pointer is ever formed: the base stays the allocation base, and the
// unchanged writers/readers are called with a translated position pos0r = pos0 - shift, where
//   lo    = max(0, pos0 + 1 - W)        first key any query of this call can see
//   shift = (lo / cap) * cap            a whole multiple of cap (cap is a multiple of 128)
// so the call's whole span [lo, pos0 + M) maps to the contiguous physical rows [lo - shift, pos0 + M - shift),
// which lie in [0, 2*cap) whenever W + M <= cap + 1 (checked, loud). RoPE still runs at the true pos0.
//
// Why the shared kernels stay 0-ULP: every position-dependent decision in launch_gqa_attn_impl's SWA routes
// (generic kernel, split-K incl. the straddles-128 and pos0+M<128 rules, XMX-ext min_k/max_k tiles) depends on
// the window length (end - start), on causality (k <= q, shift-invariant) or on positions mod 128 (preserved by
// a shift that is a multiple of cap). When lo > 0 every query's start q + 1 - W >= lo, so the max(0, .) clamp
// never fires after the shift either. FA-XMX-native and flash-decode-256 run only for swa_window == 0.
//
// Writes go through the unchanged launch_kv_write_{f16,q8} at pos0r; one mirror launch then copies the
// written rows to their twins (r < cap ? r + cap : r - cap) for K, V and, for Q8_0, k_sc / v_sc.
//
// Wave-23E (#242 gate): B70_GEMMA4_SWA_RING_POISON_OLD=nan|finite (test only, default off, no launch when off)
// overwrites, after the write + mirror and before attention on every SWA writer layer, each physical row
// r in [0, 2*cap) whose residue r mod cap is NOT a residue of a live position p in [lo, pos0 + M) (K, V and, for
// Q8_0, k_sc / v_sc). NaN = FP16 0x7e00 / int8 127 + scale 0x7e00; finite = FP16 123.0 / int8 99 + scale 16.0.
// A parity gate under either mode proves no reader touches a row outside the live mirrored window. Poisoned rows
// of positions below lo are gone, so a rewind whose window starts below the previous call's lo is refused loudly.
#if !defined(B70_GEMMA4_RING_HOST_ONLY) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace b70::gemma4_ring {

inline constexpr int kMaxRingWindow = 1 << 26;

inline constexpr int next_pow2(int v) noexcept {
    int p = 1;
    while (p < v && p < (1 << 30)) p <<= 1;
    return p;
}
inline constexpr int ring_cap(int window) noexcept {
    return (window > 0 && window <= kMaxRingWindow) ? next_pow2(window + 256) : 0;
}
inline constexpr int ring_rows(int window) noexcept { return 2 * ring_cap(window); }
// Largest chunk M for which the call span W + M - 1 fits one cap (and the writes stay below 2*cap).
inline constexpr int ring_max_m(int window) noexcept {
    const int cap = ring_cap(window);
    return (window > 0 && cap >= window) ? (cap - window + 1) : 0;
}
inline constexpr int ring_shift(int pos0, int window, int cap) noexcept {
    if (cap <= 0 || window < 1 || pos0 < 0) return 0;
    const int64_t lo64 = static_cast<int64_t>(pos0) + 1 - window;
    const int lo = lo64 > 0 ? static_cast<int>(lo64) : 0;
    return (lo / cap) * cap;
}
// Physical rows touched by a call: [lo - shift, pos0 + M - shift) must sit in [0, 2*cap).
inline constexpr bool ring_span_ok(int pos0, int M, int window, int cap) noexcept {
    if (pos0 < 0 || M < 1 || window < 1 || window > kMaxRingWindow || cap < window) return false;
    const int64_t end = static_cast<int64_t>(pos0) + M;
    if (end > INT32_MAX) return false;
    const int64_t lo64 = static_cast<int64_t>(pos0) + 1 - window;
    const int lo = lo64 > 0 ? static_cast<int>(lo64) : 0;
    const int sh = (lo / cap) * cap;
    return lo - sh >= 0 && lo - sh < cap && end - sh <= 2LL * cap && end - lo <= cap;
}

// Live window of a call: logical positions [lo, pos0 + M), residues lo..end-1 mod cap (end - lo <= cap).
inline constexpr int live_lo(int pos0, int window) noexcept {
    const int64_t lo64 = static_cast<int64_t>(pos0) + 1 - window;
    return lo64 > 0 ? static_cast<int>(lo64) : 0;
}
// Stale residues are the contiguous (mod cap) run [first, first + stale): first = end mod cap, stale = cap - L.
struct StaleSpan { int first = 0, stale = 0; };
inline constexpr StaleSpan stale_span(int pos0, int M, int window, int cap) noexcept {
    StaleSpan s;
    if (!ring_span_ok(pos0, M, window, cap)) return s;
    const int lo = live_lo(pos0, window), end = pos0 + M;
    s.first = end % cap;
    s.stale = cap - (end - lo);
    return s;
}
// i-th stale physical row, i in [0, 2 * stale): rows of the first copy, then their twins (+cap). Shared by the
// SYCL poison kernel and the host gate so the gate checks the kernel's own row mapping.
inline constexpr int stale_row(int i, int first, int stale, int cap) noexcept {
    const int twin = i >= stale ? 1 : 0;
    int res = first + (i - twin * stale);
    if (res >= cap) res -= cap;
    return res + twin * cap;
}
// Definition-level predicate (the #242 spec): r mod cap is not the residue of any live position.
inline constexpr bool row_is_stale(int r, int pos0, int M, int window, int cap) noexcept {
    const int lo = live_lo(pos0, window), end = pos0 + M;
    const int d = ((r % cap) - (lo % cap) + cap) % cap;
    return d >= end - lo;
}

enum class PoisonOld : uint8_t { Off = 0, Nan = 1, Finite = 2 };
inline PoisonOld parse_poison_old(const char* raw) noexcept {
    if (!raw || !*raw) return PoisonOld::Off;
    auto eq = [raw](const char* w) noexcept {
        size_t i = 0;
        for (; w[i] && raw[i]; ++i) {
            const char c = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
            if (c != w[i]) return false;
        }
        return w[i] == '\0' && raw[i] == '\0';
    };
    if (eq("nan")) return PoisonOld::Nan;
    if (eq("finite")) return PoisonOld::Finite;
    return PoisonOld::Off;
}
// 16-bit fill patterns: K/V half, K/V int8 pair, scale half.
struct PoisonBits { uint16_t kv16, kv8x2, scale; };
inline constexpr PoisonBits poison_bits(PoisonOld m) noexcept {
    return m == PoisonOld::Nan ? PoisonBits{0x7e00u, 0x7f7fu, 0x7e00u}      // qNaN / 127 / qNaN
                               : PoisonBits{0x57b0u, 0x6363u, 0x4c00u};     // 123.0 / 99 / 16.0
}

inline bool env_enabled() noexcept {
    const char* e = std::getenv("B70_GEMMA4_SWA_KV_RING");
    if (!e || !*e) return false;
    return std::strcmp(e, "0") != 0 && std::strcmp(e, "false") != 0 &&
           std::strcmp(e, "FALSE") != 0 && std::strcmp(e, "off") != 0 &&
           std::strcmp(e, "OFF") != 0;
}

struct Config {
    bool active = false;
    int window = 0, cap = 0;
    int hw = 0;   // highest written logical position + 1 (rewind guard)
    PoisonOld poison = PoisonOld::Off;   // Wave-23E test-only stale-row poison (B70_GEMMA4_SWA_RING_POISON_OLD)
    int last_lo = 0;                     // lo of the previous call (poison rewind guard)
    int rows() const noexcept { return 2 * cap; }
};

// Decide once at load. Returns an inactive config (with a printed reason) unless every precondition holds.
inline Config decide(int swa_window, int wide_slots, int tp, int max_ctx, bool kv_dim_aligned32 = true) {
    Config c;
    if (!env_enabled()) return c;
    const char* why = nullptr;
    if (swa_window <= 0) why = "model has no sliding window";
    else if (swa_window > kMaxRingWindow) why = "sliding window exceeds ring bound";
    else if (!kv_dim_aligned32) why = "SWA kv_dim is not a multiple of 32";
    else if (wide_slots != 1) why = "wide slots > 1 index K/V by slot_ctx (launch_kv_write_wide_*)";
    else if (tp != 1) why = "TP > 1 not supported";
    else if (max_ctx <= ring_rows(swa_window)) why = "max_ctx <= 2*cap (no saving)";
    if (why) {
        std::fprintf(stderr, "[Gemma4] B70_GEMMA4_SWA_KV_RING=1 refused: %s; SWA K/V stays linear\n", why);
        return c;
    }
    c.active = true;
    c.window = swa_window;
    c.cap = ring_cap(swa_window);
    std::fprintf(stderr, "[Gemma4] Issue #242 SWA K/V ring on: W=%d cap=%d rows=%d (was %d), max chunk M=%d\n",
                 c.window, c.cap, c.rows(), max_ctx, ring_max_m(swa_window));
    const char* poison = std::getenv("B70_GEMMA4_SWA_RING_POISON_OLD");
    c.poison = parse_poison_old(poison);
    if (c.poison != PoisonOld::Off)
        std::fprintf(stderr, "[Gemma4] B70_GEMMA4_SWA_RING_POISON_OLD=%s: stale ring rows poisoned before each SWA "
                             "attention (TEST ONLY)\n", c.poison == PoisonOld::Nan ? "nan" : "finite");
    else if (poison && *poison) {
        std::string low(poison);
        for (char& ch : low) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (low != "0" && low != "off" && low != "false")
            std::fprintf(stderr, "[Gemma4] unknown B70_GEMMA4_SWA_RING_POISON_OLD=%s; poison off\n", poison);
    }
    return c;
}

// Rewind guard + span check, called before each SWA ring write/read with the true pos0.
inline int translate(Config& c, int pos0, int M) {
    if (!ring_span_ok(pos0, M, c.window, c.cap))
        throw std::runtime_error("Gemma4 SWA ring: chunk M=" + std::to_string(M) + " at pos0=" + std::to_string(pos0) +
                                 " does not fit cap=" + std::to_string(c.cap) + " (max M " +
                                 std::to_string(ring_max_m(c.window)) + ")");
    if (pos0 == 0) c.hw = c.last_lo = 0;
    // Keys [lo, pos0) must not have been overwritten by any position >= key + cap.
    const int64_t lo64 = static_cast<int64_t>(pos0) + 1 - c.window;
    const int lo = lo64 > 0 ? static_cast<int>(lo64) : 0;
    if (pos0 > 0 && static_cast<int64_t>(c.hw) > static_cast<int64_t>(lo) + c.cap)
        throw std::runtime_error("Gemma4 SWA ring: rewind to pos " + std::to_string(pos0) + " below high-water " +
                                 std::to_string(c.hw) + " lost window rows (B70_GEMMA4_SWA_KV_RING=1)");
    // Under POISON_OLD the rows of positions below the previous lo were poisoned: a window reaching below it is lost.
    if (c.poison != PoisonOld::Off && pos0 > 0 && lo < c.last_lo)
        throw std::runtime_error("Gemma4 SWA ring: rewind to pos " + std::to_string(pos0) + " reads poisoned rows below " +
                                 std::to_string(c.last_lo) + " (B70_GEMMA4_SWA_RING_POISON_OLD is test only)");
    c.last_lo = lo;
    if (pos0 + M > c.hw) c.hw = pos0 + M;
    return pos0 - ring_shift(pos0, c.window, c.cap);
}

#if !defined(B70_GEMMA4_RING_HOST_ONLY) && !defined(B70_SHARED_HOST_ONLY)
struct Gemma4SwaMirrorKernel {
    // Up to four planes, copied as 16-bit units. units[i] = 16-bit units per row of plane i (0 = absent).
    uint16_t* p0; uint16_t* p1; uint16_t* p2; uint16_t* p3;
    int u0, u1, u2, u3;
    int row0, M, cap;
    void operator()(sycl::nd_item<1> it) const {
        const size_t total = static_cast<size_t>(u0) + u1 + u2 + u3;
        const size_t gid = it.get_global_id(0);
        const int m = static_cast<int>(gid / total);
        if (m >= M) return;
        int u = static_cast<int>(gid - static_cast<size_t>(m) * total);
        const int r = row0 + m;
        const int t = r < cap ? r + cap : r - cap;
        uint16_t* p;
        int w;
        if (u < u0) { p = p0; w = u0; }
        else if ((u -= u0) < u1) { p = p1; w = u1; }
        else if ((u -= u1) < u2) { p = p2; w = u2; }
        else { u -= u2; p = p3; w = u3; }
        p[static_cast<size_t>(t) * w + u] = p[static_cast<size_t>(r) * w + u];
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }
};

// Copy rows [row0, row0 + M) (physical, within [0, 2*cap)) to their twins. kv_dim = n_kv_heads * head_dim.
inline sycl::event launch_mirror(sycl::queue& q, bool q8, void* k, void* v, void* k_sc, void* v_sc,
                                 int row0, int M, int cap, int kv_dim) {
    if (!q.is_in_order())
        throw std::invalid_argument("Gemma4 SWA ring mirror requires an in-order SYCL queue");
    if (M <= 0) return {};
    if (!k || !v || (q8 && (!k_sc || !v_sc)) || cap <= 0 || kv_dim <= 0 || row0 < 0 ||
        static_cast<int64_t>(row0) + M > 2LL * cap || M > cap || kv_dim % 32 != 0)
        throw std::runtime_error("Gemma4 SWA ring mirror: bad span or buffer");
    Gemma4SwaMirrorKernel kr{static_cast<uint16_t*>(k), static_cast<uint16_t*>(v),
                             static_cast<uint16_t*>(q8 ? k_sc : nullptr), static_cast<uint16_t*>(q8 ? v_sc : nullptr),
                             q8 ? kv_dim / 2 : kv_dim, q8 ? kv_dim / 2 : kv_dim, q8 ? kv_dim / 32 : 0,
                             q8 ? kv_dim / 32 : 0, row0, M, cap};
    const size_t per_row = static_cast<size_t>(kr.u0) + kr.u1 + kr.u2 + kr.u3;
    const size_t total = static_cast<size_t>(M) * per_row;
    const size_t wg = 128;
    const size_t g = (total + wg - 1) / wg * wg;
    return q.parallel_for(sycl::nd_range<1>(g, wg), kr);
}

// Wave-23E: poison the stale rows of a call (see the header). Rows are walked from the stale span directly, so no
// work item tests a live row; values are 16-bit patterns per plane.
struct Gemma4SwaPoisonKernel {
    uint16_t* p0; uint16_t* p1; uint16_t* p2; uint16_t* p3;
    int u0, u1, u2, u3;
    uint16_t kv, sc;
    int first, stale, cap;
    void operator()(sycl::nd_item<1> it) const {
        const size_t total = static_cast<size_t>(u0) + u1 + u2 + u3;
        const size_t gid = it.get_global_id(0);
        const int i = static_cast<int>(gid / total);
        if (i >= 2 * stale) return;
        int u = static_cast<int>(gid - static_cast<size_t>(i) * total);
        const int r = stale_row(i, first, stale, cap);
        uint16_t* p;
        int w;
        uint16_t val = kv;
        if (u < u0) { p = p0; w = u0; }
        else if ((u -= u0) < u1) { p = p1; w = u1; }
        else if ((u -= u1) < u2) { p = p2; w = u2; val = sc; }
        else { u -= u2; p = p3; w = u3; val = sc; }
        p[static_cast<size_t>(r) * w + u] = val;
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }
};

// pos0 is the TRUE logical position of the call (the live set is defined by logical residues mod cap).
inline sycl::event launch_poison(sycl::queue& q, PoisonOld mode, bool q8, void* k, void* v, void* k_sc, void* v_sc,
                                 int pos0, int M, int window, int cap, int kv_dim) {
    if (mode == PoisonOld::Off) return {};
    if (!q.is_in_order())
        throw std::invalid_argument("Gemma4 SWA ring poison requires an in-order SYCL queue");
    if (!k || !v || (q8 && (!k_sc || !v_sc)) || kv_dim <= 0 || kv_dim % 32 != 0 ||
        !ring_span_ok(pos0, M, window, cap))
        throw std::runtime_error("Gemma4 SWA ring poison: bad span or buffer");
    const StaleSpan s = stale_span(pos0, M, window, cap);
    if (s.stale <= 0) return {};
    const PoisonBits b = poison_bits(mode);
    Gemma4SwaPoisonKernel kr{static_cast<uint16_t*>(k), static_cast<uint16_t*>(v),
                             static_cast<uint16_t*>(q8 ? k_sc : nullptr), static_cast<uint16_t*>(q8 ? v_sc : nullptr),
                             q8 ? kv_dim / 2 : kv_dim, q8 ? kv_dim / 2 : kv_dim, q8 ? kv_dim / 32 : 0,
                             q8 ? kv_dim / 32 : 0, q8 ? b.kv8x2 : b.kv16, b.scale, s.first, s.stale, cap};
    const size_t per_row = static_cast<size_t>(kr.u0) + kr.u1 + kr.u2 + kr.u3;
    const size_t total = static_cast<size_t>(2 * s.stale) * per_row;
    const size_t wg = 128;
    const size_t g = (total + wg - 1) / wg * wg;
    return q.parallel_for(sycl::nd_range<1>(g, wg), kr);
}

#endif  // device kernels

}  // namespace b70::gemma4_ring
