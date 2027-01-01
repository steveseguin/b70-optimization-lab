#pragma once
// Issue #242: bound sliding-window (SWA) attention K/V by the window, not by the full context. Two rings live here:
//
//   b70::gemma4_ring::native  Gemma 4 (gemma4_graph.hpp), DEFAULT ON (B70_GEMMA4_SWA_KV_RING=0 restores linear K/V).
//                             W + 256 rows per slot, position p lives in the ONE row p mod cap. 1..64 slots.
//   b70::gemma4_ring          Muse Glimmer only (muse_glimmer_graph.hpp, Wave-22Q): the older mirrored ring, 2 * cap rows,
//                             cap = next_pow2(W + 256), position p in BOTH rows p mod cap and p mod cap + cap. Muse sizes its
//                             K/V from ring_cap() / ring_rows() and writes up to 2 * cap rows: do not change these in place.
//
// This header reads no environment variable: the graphs parse theirs and pass the values in.
//
// Mirrored ring. No shifted (before-the-allocation) base pointer is ever formed: the unchanged writers / readers are called
// with pos0r = pos0 - shift, where
//   lo    = max(0, pos0 + 1 - W)        first key any query of this call can see
//   shift = (lo / cap) * cap            a whole multiple of cap
// so the call's span [lo, pos0 + M) maps to the contiguous physical rows [lo - shift, pos0 + M - shift) of [0, 2*cap)
// whenever W + M <= cap + 1 (checked, loud). RoPE still runs at the true pos0.
//
// Why launch_gqa_attn_impl stays 0-ULP when its positions are rebased (both rings): every position-dependent decision of its
// SWA routes (generic kernel, split-K incl. the straddles-128 and pos0+M<128 rules, XMX-ext min_k/max_k tiles) depends on the
// window length (end - start) and on causality (k <= q) only. When lo > 0 every query's start q + 1 - W >= lo, so the
// max(0, .) clamp never fires after the shift either. FA-XMX-native and flash-decode-256 run only for swa_window == 0.
//
// B70_GEMMA4_SWA_RING_POISON_OLD=nan|finite (Wave-23E, test only, no launch when off) overwrites, after the write and before
// attention on every SWA writer layer, each physical row whose residue is NOT that of a live position p in [lo, pos0 + M).
// NaN = FP16 0x7e00 / int8 127 + scale 0x7e00; finite = FP16 123.0 / int8 99 + scale 16.0. A parity gate under either mode
// proves no reader touches a row outside the live window. Poisoned rows of positions below lo are gone, so a rewind whose
// window starts below the previous call's lo is refused loudly.
#if !defined(B70_GEMMA4_RING_HOST_ONLY) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

struct Config {
    bool active = false;
    int window = 0, cap = 0;
    int hw = 0;   // highest written logical position + 1 (rewind guard)
    PoisonOld poison = PoisonOld::Off;   // Wave-23E test-only stale-row poison (B70_GEMMA4_SWA_RING_POISON_OLD)
    int last_lo = 0;                     // lo of the previous call (poison rewind guard)
    int rows() const noexcept { return 2 * cap; }
};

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

// ====================================================================================== Gemma 4: native circular ring
namespace native {

inline constexpr int kMaxSlots = 64;    // Gemma4Graph::MAX_WIDE_BATCH
inline constexpr int kMaxChunk = 256;   // Gemma4Graph::MAX_PREFILL_CHUNK

// Rows per slot. A call of M <= max_chunk rows at pos0 needs [pos0 + 1 - W, pos0 + M): W + M - 1 rows.
inline constexpr int ring_cap(int window, int max_chunk = kMaxChunk) noexcept {
    return (window > 0 && window <= kMaxRingWindow && max_chunk > 0 && max_chunk <= kMaxRingWindow) ? window + max_chunk : 0;
}
inline constexpr int ring_rows(int window, int max_chunk = kMaxChunk) noexcept { return ring_cap(window, max_chunk); }
inline constexpr int ring_max_m(int window, int cap) noexcept { return (window > 0 && cap >= window) ? cap - window + 1 : 0; }
inline constexpr uint32_t ring_row(uint32_t pos, uint32_t cap) noexcept { return cap ? pos % cap : 0u; }

// What the attention of a call at (pos0, M) reads: the logical rows [lo, lo + len), physically from row `row` on.
struct ReadSpan {
    int lo = 0, len = 0, row = 0;
    bool ok = false;      // the span fits the ring
    bool wraps = false;   // it runs over the end of the ring: not contiguous
    int direct_pos0 = 0;  // !wraps: pos0 rebased by a multiple of cap, for a reader that indexes the ring rows linearly
};
inline constexpr ReadSpan read_span(int pos0, int M, int window, int cap) noexcept {
    ReadSpan s;
    if (pos0 < 0 || M < 1 || window < 1 || window > kMaxRingWindow || cap < window || pos0 > INT32_MAX - M) return s;
    s.lo = live_lo(pos0, window);
    s.len = pos0 + M - s.lo;
    s.row = static_cast<int>(ring_row(static_cast<uint32_t>(s.lo), static_cast<uint32_t>(cap)));
    s.ok = s.len <= cap;
    s.wraps = static_cast<int64_t>(s.row) + s.len > cap;
    s.direct_pos0 = pos0 - (s.lo - s.row);
    return s;
}
// Stale rows are the circular run [first, first + stale): one copy of each.
inline constexpr StaleSpan stale_span(int pos0, int M, int window, int cap) noexcept {
    StaleSpan s;
    const ReadSpan live = read_span(pos0, M, window, cap);
    if (!live.ok) return s;
    s.first = static_cast<int>(ring_row(static_cast<uint32_t>(pos0 + M), static_cast<uint32_t>(cap)));
    s.stale = cap - live.len;
    return s;
}
inline constexpr int stale_row(int i, int first, int cap) noexcept { return first + i >= cap ? first + i - cap : first + i; }

// B70_GEMMA4_SWA_KV_RING: on unless 0 / false / off.
inline bool parse_ring_on(const char* raw) noexcept {
    if (!raw || !*raw) return true;
    for (const char* off : {"0", "false", "off"}) {
        size_t i = 0;
        for (; off[i] && raw[i]; ++i) {
            const char c = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
            if (c != off[i]) break;
        }
        if (!off[i] && !raw[i]) return false;
    }
    return true;
}
// B70_GEMMA4_SWA_RING_POISON_OLD, with a warning for a word that is neither a mode nor "off".
inline PoisonOld parse_poison_old_warn(const char* raw) {
    const PoisonOld mode = parse_poison_old(raw);
    if (mode == PoisonOld::Off && raw && *raw && parse_ring_on(raw))
        std::fprintf(stderr, "[Gemma4] unknown B70_GEMMA4_SWA_RING_POISON_OLD=%s; poison off\n", raw);
    return mode;
}
// Head sizes launch_gqa_attn_ring is built for.
inline constexpr bool head_dim_supported(int head_dim) noexcept { return head_dim == 256 || head_dim == 512; }

struct Config {
    bool active = false;
    int window = 0, cap = 0, slots = 1;
    PoisonOld poison = PoisonOld::Off;
    size_t lin_bytes = 0;                      // the one linearize scratch shared by all SWA layers (telemetry)
    std::array<int, kMaxSlots> hw{};           // per slot: highest logical position written since it restarted at 0, + 1
    std::array<int, kMaxSlots> last_lo{};      // per slot: lo of the previous call (poison guard)

    int rows() const noexcept { return cap; }  // per slot
    void reset() noexcept { hw.fill(0); last_lo.fill(0); }
    // The slot restarts at pos. Only a restart at 0 clears the marks: rows in [pos, hw) have already overwritten the rows one
    // cap below them, so lowering hw at pos > 0 would let a later, deeper rewind pass check() and read them.
    void rewind_slot(int slot, int pos) noexcept {
        if (pos != 0 || slot < 0 || slot >= kMaxSlots) return;
        hw[static_cast<size_t>(slot)] = last_lo[static_cast<size_t>(slot)] = 0;
    }
    // Throws unless a call of M rows at pos0 of the slot fits the ring and still finds its whole window there.
    void check(int slot, int pos0, int M) const {
        if (slot < 0 || slot >= slots || slot >= kMaxSlots)
            throw std::out_of_range("Gemma4 SWA ring: slot " + std::to_string(slot) + " outside [0, " + std::to_string(slots) + ")");
        const ReadSpan s = read_span(pos0, M, window, cap);
        if (!s.ok)
            throw std::runtime_error("Gemma4 SWA ring: chunk M=" + std::to_string(M) + " at pos0=" + std::to_string(pos0) +
                                     " does not fit cap=" + std::to_string(cap) + " (max M " +
                                     std::to_string(ring_max_m(window, cap)) + ")");
        if (pos0 == 0) return;   // a restart reads nothing older than itself
        // Row lo is gone once position lo + cap has been written.
        const int high = hw[static_cast<size_t>(slot)], low = last_lo[static_cast<size_t>(slot)];
        if (static_cast<int64_t>(high) > static_cast<int64_t>(s.lo) + cap)
            throw std::runtime_error("Gemma4 SWA ring: slot " + std::to_string(slot) + " rewind to pos " + std::to_string(pos0) +
                                     " below high-water " + std::to_string(high) +
                                     " lost window rows (restart the slot at 0, or set B70_GEMMA4_SWA_KV_RING=0)");
        if (poison != PoisonOld::Off && s.lo < low)
            throw std::runtime_error("Gemma4 SWA ring: slot " + std::to_string(slot) + " rewind to pos " + std::to_string(pos0) +
                                     " reads poisoned rows below " + std::to_string(low) +
                                     " (B70_GEMMA4_SWA_RING_POISON_OLD is test only)");
    }
};

// check(), then mark the call's rows as written. Returns the physical row of pos0 within the slot. Repeating it for the same
// call changes nothing (M <= ring_max_m keeps hw <= lo + cap), so once per pass or once per layer are both fine.
inline int translate(Config& c, int slot, int pos0, int M) {
    c.check(slot, pos0, M);
    c.rewind_slot(slot, pos0);
    int& high = c.hw[static_cast<size_t>(slot)];
    if (pos0 + M > high) high = pos0 + M;
    c.last_lo[static_cast<size_t>(slot)] = live_lo(pos0, c.window);
    return static_cast<int>(ring_row(static_cast<uint32_t>(pos0), static_cast<uint32_t>(c.cap)));
}

// Once at load. Inactive, with the reason printed, unless every precondition holds.
inline Config decide(bool enabled, PoisonOld poison, int swa_window, int wide_slots, int tp, int max_ctx,
                     bool kv_dim_aligned32 = true, bool head_dim_ok = true, bool in_order = true) {
    Config c;
    if (!enabled) return c;
    const char* why = nullptr;
    if (swa_window <= 0) why = "model has no sliding-window layer with its own K/V";
    else if (swa_window > kMaxRingWindow) why = "sliding window exceeds ring bound";
    else if (!kv_dim_aligned32) why = "SWA kv_dim is not a multiple of 32";
    else if (!head_dim_ok) why = "SWA head_dim is neither 256 nor 512";
    else if (!in_order) why = "the queue is not in-order";
    else if (wide_slots < 1 || wide_slots > kMaxSlots) why = "slots outside 1..64";
    else if (tp != 1) why = "TP > 1 not supported";
    else if (max_ctx <= ring_rows(swa_window)) why = "slot context <= ring rows (no saving)";
    if (why) {
        std::fprintf(stderr, "[Gemma4] SWA K/V ring not used: %s; SWA K/V stays linear\n", why);
        return c;
    }
    c.active = true;
    c.window = swa_window;
    c.cap = ring_cap(swa_window);
    c.slots = wide_slots;
    c.poison = poison;
    std::fprintf(stderr, "[Gemma4] #242 circular SWA K/V ring on: W=%d rows=%d per slot (was %d), slots=%d, max chunk M=%d. "
                         "The host prefix cache, MTP drafting, image prefill and the slot fork need linear SWA K/V: set "
                         "B70_GEMMA4_SWA_KV_RING=0 for them\n",
                 c.window, c.rows(), max_ctx, c.slots, ring_max_m(c.window, c.cap));
    if (c.poison != PoisonOld::Off)
        std::fprintf(stderr, "[Gemma4] B70_GEMMA4_SWA_RING_POISON_OLD=%s: stale ring rows poisoned before each SWA "
                             "attention (TEST ONLY)\n", c.poison == PoisonOld::Nan ? "nan" : "finite");
    return c;
}

#if !defined(B70_GEMMA4_RING_HOST_ONLY) && !defined(B70_SHARED_HOST_ONLY)
inline auto kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
}

// Physical row of row m of a write. WIDE: row d_pos[m] mod cap of slot d_slot[m]; else row0 + m, wrapped (M <= cap).
template <bool WIDE>
struct RingWriteRow {
    const int32_t *d_slot, *d_pos;
    int row0, cap;
    size_t operator()(int m) const {
        if constexpr (WIDE) {
            return static_cast<size_t>(d_slot[m]) * static_cast<size_t>(cap) +
                   ring_row(static_cast<uint32_t>(d_pos[m]), static_cast<uint32_t>(cap));
        } else {
            const int r = row0 + m;
            return static_cast<size_t>(r >= cap ? r - cap : r);
        }
    }
};

// launch_kv_write_f16 / launch_kv_write_wide_f16 with circular rows.
template <bool WIDE>
struct Gemma4RingKvWriteF16Kernel {
    const float *K, *V;
    sycl::half *k_cache, *v_cache;
    RingWriteRow<WIDE> row_of;
    int M, kv_dim;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_global_id(0);
        if (g >= static_cast<size_t>(M) * static_cast<size_t>(kv_dim)) return;
        const uint32_t g32 = static_cast<uint32_t>(g), dim = static_cast<uint32_t>(kv_dim);   // check_write: <= 2^29 values
        const int m = static_cast<int>(g32 / dim), c = static_cast<int>(g32 % dim);
        const size_t dst = row_of(m) * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }
};

// launch_kv_write_q8 / launch_kv_write_wide_q8 with circular rows: the same quant32, bit for bit.
template <bool WIDE>
struct Gemma4RingKvWriteQ8Kernel {
    const float *K, *V;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    RingWriteRow<WIDE> row_of;
    int M, kv_dim;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    static void quant32(const float* src, int8_t* dst, sycl::half* sc_out) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        *sc_out = static_cast<sycl::half>(d);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int qv = static_cast<int>(sycl::round(src[i] * inv));
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            dst[i] = static_cast<int8_t>(qv);
        }
    }
    void operator()(sycl::nd_item<1> it) const {
        const int n_blks = kv_dim / 32;
        const size_t gb = it.get_global_id(0);
        if (gb >= static_cast<size_t>(M) * static_cast<size_t>(n_blks)) return;
        const uint32_t g32 = static_cast<uint32_t>(gb), blks = static_cast<uint32_t>(n_blks);   // check_write: <= 2^24 blocks
        const int m = static_cast<int>(g32 / blks), b = static_cast<int>(g32 % blks);
        const size_t row = row_of(m);
        const size_t src0 = static_cast<size_t>(m) * kv_dim + b * 32;
        const size_t dst0 = row * kv_dim + b * 32;
        const size_t sc_i = row * n_blks + b;
        quant32(K + src0, k_q8 + dst0, k_sc + sc_i);
        quant32(V + src0, v_q8 + dst0, v_sc + sc_i);
    }
};

// Generic online-softmax GQA attention on circular rows: launch_gqa_attn_kernel<Q8_KV, NSG, WIDE> with the same key stripes,
// operand order and reductions, so its bits are the same. Two differences, neither in the arithmetic: the row of a key advances
// by NSG with one conditional wrap (no division in the loop), and the values per lane (NPL = head_dim / 16) are a constant, which
// keeps q_reg and acc in registers at grf_size<128>.
template <bool Q8_KV, int NSG, bool WIDE, int NPL>
struct Gemma4RingGqaAttnKernel {
    static constexpr int SG = 16, HD = NPL * SG;
    const float* Q;
    const sycl::half *k_f16, *v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int pos0;
    const int32_t *d_slot, *d_pos;
    int cap, n_heads, n_kv_heads;
    float scale;
    int swa_window;
    sycl::local_accessor<float, 1> smax, ssum, sout;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    void operator()(sycl::nd_item<1> it) const {
        const int kv_dim = n_kv_heads * HD, kv_blks = kv_dim / 32, hd_blks = HD / 32;
        const auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = wg_id / n_heads, qh = wg_id % n_heads;
        const int kvh = qh / (n_heads / n_kv_heads);
        const int seq_len = WIDE ? (d_pos[m] + 1) : (pos0 + m + 1);
        const size_t base = WIDE ? static_cast<size_t>(d_slot[m]) * static_cast<size_t>(cap) : size_t{0};
        const int t_start = seq_len > swa_window ? seq_len - swa_window : 0;

        const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * HD;
        float q_reg[NPL], acc[NPL];
        #pragma unroll
        for (int j = 0; j < NPL; ++j) { q_reg[j] = qptr[lane + j * SG]; acc[j] = 0.0f; }
        float max_s = -1e38f;
        float sum_e = 0.0f;

        int r = static_cast<int>(ring_row(static_cast<uint32_t>(t_start) + static_cast<uint32_t>(sg_id), static_cast<uint32_t>(cap)));
        const int win_len = seq_len - t_start;   // <= swa_window: off cannot overflow near INT_MAX, an absolute position could
        for (int off = sg_id; off < win_len; off += NSG) {
            const size_t tg = base + static_cast<size_t>(r);
            r += NSG;
            if (r >= cap) r -= cap;
            const size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * HD;
            const size_t sc_off = tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
            float dot = 0.0f;
            if constexpr (!Q8_KV) {
                const sycl::half* kp = k_f16 + kv_off;
                #pragma unroll
                for (int j = 0; j < NPL; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
            } else {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + sc_off;
                #pragma unroll
                for (int j = 0; j < NPL; ++j)   // element lane + 16 j is in block j / 2
                    dot += q_reg[j] * (static_cast<float>(ksp[j >> 1]) * static_cast<float>(kp[lane + j * SG]));
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = (score > max_s) ? score : max_s;
            const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            if constexpr (!Q8_KV) {
                const sycl::half* vp = v_f16 + kv_off;
                #pragma unroll
                for (int j = 0; j < NPL; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
            } else {
                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + sc_off;
                #pragma unroll
                for (int j = 0; j < NPL; ++j)
                    acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[j >> 1]) * static_cast<float>(vp[lane + j * SG]));
            }
        }

        if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
        #pragma unroll
        for (int j = 0; j < NPL; ++j) sout[sg_id * HD + lane + j * SG] = acc[j];
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id != 0) return;

        float g_max = -1e38f;
        for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
        // The weight of a stripe is computed where it is used, twice, instead of kept in an array.
        auto weight = [&](int s) { return (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f; };
        float g_sum = 0.0f;
        for (int s = 0; s < NSG; ++s) g_sum += ssum[s] * weight(s);
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < NPL; ++j) acc[j] = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            const float w = weight(s);
            #pragma unroll
            for (int j = 0; j < NPL; ++j) acc[j] += sout[s * HD + lane + j * SG] * w;
        }
        float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * HD;
        #pragma unroll
        for (int j = 0; j < NPL; ++j) optr[lane + j * SG] = acc[j] * inv_sum;
    }
};

// The live rows of a call, unwrapped into rows [0, len) of a linear scratch. A wrap is a wrap of the flat byte offset, so no work
// item divides. Work item i moves 16 bytes of K and of V and, for Q8_0, one scale of each (there are fewer scales than chunks).
struct Gemma4RingLinearizeKernel {
    static constexpr size_t kChunk = 16;
    const uint8_t *k_src, *v_src;          // K/V planes as bytes, kChunk-aligned (checked at launch)
    uint8_t *k_dst, *v_dst;
    const sycl::half *ksc_src, *vsc_src;   // null for FP16
    sycl::half *ksc_dst, *vsc_dst;
    size_t kv_first, kv_cap, kv_n;         // in chunks
    size_t sc_first, sc_cap, sc_n;         // in scales
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    static void copy_chunk(uint8_t* dst, const uint8_t* src) {
        // Word by word, all loads first: two 16-byte memcpy become one memmove, which may take a private buffer.
        constexpr size_t W = sizeof(uint32_t);
        src = static_cast<const uint8_t*>(__builtin_assume_aligned(src, kChunk));
        dst = static_cast<uint8_t*>(__builtin_assume_aligned(dst, kChunk));
        uint32_t w0, w1, w2, w3;
        std::memcpy(&w0, src, W);
        std::memcpy(&w1, src + W, W);
        std::memcpy(&w2, src + 2 * W, W);
        std::memcpy(&w3, src + 3 * W, W);
        std::memcpy(dst, &w0, W);
        std::memcpy(dst + W, &w1, W);
        std::memcpy(dst + 2 * W, &w2, W);
        std::memcpy(dst + 3 * W, &w3, W);
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < kv_n) {
            size_t s = kv_first + i;
            if (s >= kv_cap) s -= kv_cap;
            copy_chunk(k_dst + i * kChunk, k_src + s * kChunk);
            copy_chunk(v_dst + i * kChunk, v_src + s * kChunk);
        }
        if (i < sc_n) {
            size_t s = sc_first + i;
            if (s >= sc_cap) s -= sc_cap;
            ksc_dst[i] = ksc_src[s];
            vsc_dst[i] = vsc_src[s];
        }
    }
};

// Test only: one 16-bit pattern over the stale rows of one slot, one copy of each row.
struct Gemma4RingPoisonKernel {
    uint8_t *p0, *p1, *p2, *p3;    // K, V, and for Q8_0 k_sc, v_sc: as bytes, 2-byte aligned (checked at launch)
    int u_kv, u_sc;                // 16-bit units per row
    uint16_t kv, sc;
    int first, stale, cap;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kernel_properties(); }
    static void put(uint8_t* plane, size_t unit, uint16_t bits) {
        std::memcpy(__builtin_assume_aligned(plane + unit * sizeof(bits), sizeof(bits)), &bits, sizeof(bits));
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t n_kv = static_cast<size_t>(u_kv), n_sc = static_cast<size_t>(u_sc);
        const size_t gid = it.get_global_id(0), per_row = n_kv + n_sc;
        if (gid >= static_cast<size_t>(stale) * per_row) return;
        const size_t u = gid % per_row;
        const size_t row = static_cast<size_t>(stale_row(static_cast<int>(gid / per_row), first, cap));
        if (u < n_kv) {
            put(p0, row * n_kv + u, kv);
            put(p1, row * n_kv + u, kv);
        } else {
            put(p2, row * n_sc + (u - n_kv), sc);
            put(p3, row * n_sc + (u - n_kv), sc);
        }
    }
};

inline void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("Gemma4 SWA ring: ") + what);
}
inline constexpr size_t round_up(size_t n, size_t wg) noexcept { return (n + wg - 1) / wg * wg; }
inline bool aligned_to(const void* p, size_t align) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & (align - 1)) == 0; }
inline void check_write(const sycl::queue& q, const void* K, const void* V, int M, int max_rows, int cap, int n_kv_heads,
                        int head_dim) {
    require(q.is_in_order(), "an in-order queue is required");
    require(K && V, "null K/V input");
    require(cap > 0 && M > 0 && M <= max_rows && M <= kMaxChunk, "bad row count");
    require(n_kv_heads > 0 && head_dim > 0 && head_dim <= 512 && n_kv_heads <= 4096 && (n_kv_heads * head_dim) % 32 == 0,
            "kv_dim is not a multiple of 32");
}

// Rows pos0 .. pos0 + M - 1 of one slot. k_cache / v_cache (and the scales) point at the slot's row 0.
inline sycl::event launch_kv_write_ring_f16(sycl::queue& q, const float* K, const float* V, sycl::half* k_cache,
                                            sycl::half* v_cache, int M, int pos0, int cap, int n_kv_heads, int head_dim) {
    check_write(q, K, V, M, cap, cap, n_kv_heads, head_dim);
    require(k_cache && v_cache && pos0 >= 0, "bad FP16 cache or position");
    const int kv_dim = n_kv_heads * head_dim;
    const int row0 = static_cast<int>(ring_row(static_cast<uint32_t>(pos0), static_cast<uint32_t>(cap)));
    return q.parallel_for(sycl::nd_range<1>(round_up(static_cast<size_t>(M) * kv_dim, 256), 256),
        Gemma4RingKvWriteF16Kernel<false>{K, V, k_cache, v_cache, {nullptr, nullptr, row0, cap}, M, kv_dim});
}
inline sycl::event launch_kv_write_ring_q8(sycl::queue& q, const float* K, const float* V, int8_t* k_q8, sycl::half* k_sc,
                                           int8_t* v_q8, sycl::half* v_sc, int M, int pos0, int cap, int n_kv_heads,
                                           int head_dim) {
    check_write(q, K, V, M, cap, cap, n_kv_heads, head_dim);
    require(k_q8 && k_sc && v_q8 && v_sc && pos0 >= 0, "bad Q8_0 cache or position");
    const int kv_dim = n_kv_heads * head_dim;
    const int row0 = static_cast<int>(ring_row(static_cast<uint32_t>(pos0), static_cast<uint32_t>(cap)));
    return q.parallel_for(sycl::nd_range<1>(round_up(static_cast<size_t>(M) * (kv_dim / 32), 128), 128),
        Gemma4RingKvWriteQ8Kernel<false>{K, V, k_q8, k_sc, v_q8, v_sc, {nullptr, nullptr, row0, cap}, M, kv_dim});
}
// Row d_pos[b] of slot d_slot[b], b < B <= kMaxChunk. The values live on the device: the caller has checked them (Config::check).
// A slot may own several rows of a batch if their positions are consecutive: at most kMaxChunk < cap of them, so no two work
// items write the same ring row, and none overwrites a row that the window of the slot's first row still needs.
inline sycl::event launch_kv_write_wide_ring_f16(sycl::queue& q, const float* K, const float* V, sycl::half* k_cache,
                                                 sycl::half* v_cache, int B, const int32_t* d_slot, const int32_t* d_pos,
                                                 int cap, int n_kv_heads, int head_dim) {
    check_write(q, K, V, B, kMaxChunk, cap, n_kv_heads, head_dim);
    require(k_cache && v_cache && d_slot && d_pos, "null FP16 cache or slot table");
    const int kv_dim = n_kv_heads * head_dim;
    return q.parallel_for(sycl::nd_range<1>(round_up(static_cast<size_t>(B) * kv_dim, 256), 256),
        Gemma4RingKvWriteF16Kernel<true>{K, V, k_cache, v_cache, {d_slot, d_pos, 0, cap}, B, kv_dim});
}
inline sycl::event launch_kv_write_wide_ring_q8(sycl::queue& q, const float* K, const float* V, int8_t* k_q8, sycl::half* k_sc,
                                                int8_t* v_q8, sycl::half* v_sc, int B, const int32_t* d_slot,
                                                const int32_t* d_pos, int cap, int n_kv_heads, int head_dim) {
    check_write(q, K, V, B, kMaxChunk, cap, n_kv_heads, head_dim);
    require(k_q8 && k_sc && v_q8 && v_sc && d_slot && d_pos, "null Q8_0 cache or slot table");
    const int kv_dim = n_kv_heads * head_dim;
    return q.parallel_for(sycl::nd_range<1>(round_up(static_cast<size_t>(B) * (kv_dim / 32), 128), 128),
        Gemma4RingKvWriteQ8Kernel<true>{K, V, k_q8, k_sc, v_q8, v_sc, {d_slot, d_pos, 0, cap}, B, kv_dim});
}

// Attention straight on the ring rows, in the bits of launch_gqa_attn_kernel<Q8_KV, NSG, WIDE> on linear rows. That is what
// launch_gqa_attn_wide_impl always runs; launch_gqa_attn_impl runs it only where split-K does not apply (see
// Gemma4Graph::ring_serial_is_generic). WIDE: M is the batch (rows, <= kMaxChunk), pos0 is unused and the cache pointers are those of slot 0.
template <bool Q8_KV, int NSG, bool WIDE>
inline sycl::event launch_gqa_attn_ring(
    sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16, const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc, float* out, int M, int pos0, const int32_t* d_slot, const int32_t* d_pos, int cap,
    int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window
) {
    static_assert(NSG == 8 || NSG == 16);
    constexpr int NPL = NSG == 8 ? 32 : 16;   // head_dim 512 / 256
    require(q.is_in_order(), "an in-order queue is required");
    require(Q && out, "null Q/out");
    if constexpr (Q8_KV) require(k_q8 && k_sc && v_q8 && v_sc, "null Q8_0 cache");
    else                 require(k_f16 && v_f16, "null FP16 cache");
    require(head_dim == NPL * 16, "head_dim does not match the kernel");
    require(n_heads > 0 && n_kv_heads > 0 && n_heads % n_kv_heads == 0, "bad head counts");
    require(swa_window > 0 && cap >= swa_window && cap >= NSG, "the window does not fit the ring");
    if constexpr (WIDE) require(M > 0 && M <= kMaxChunk && d_slot && d_pos, "bad wide batch");
    else                require(read_span(pos0, M, swa_window, cap).ok, "the span does not fit the ring");
    constexpr size_t wg = static_cast<size_t>(NSG) * 16;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h), ssum(NSG, h), sout(static_cast<size_t>(NSG) * head_dim, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * n_heads * wg, wg),
            Gemma4RingGqaAttnKernel<Q8_KV, NSG, WIDE, NPL>{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, pos0, d_slot, d_pos,
                                                          cap, n_heads, n_kv_heads, scale, swa_window, smax, ssum, sout});
    });
}
// NSG as launch_gqa_attn_impl / launch_gqa_attn_wide_impl pick it.
template <bool Q8_KV, bool WIDE>
inline sycl::event launch_gqa_attn_ring_auto(
    sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16, const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc, float* out, int M, int pos0, const int32_t* d_slot, const int32_t* d_pos, int cap,
    int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window
) {
    if (head_dim > 256)
        return launch_gqa_attn_ring<Q8_KV, 8, WIDE>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, d_slot, d_pos, cap,
                                                    n_heads, n_kv_heads, head_dim, scale, swa_window);
    return launch_gqa_attn_ring<Q8_KV, 16, WIDE>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out, M, pos0, d_slot, d_pos, cap,
                                                 n_heads, n_kv_heads, head_dim, scale, swa_window);
}

// Logical rows [lo, lo + len) of one slot into rows [0, len) of a scratch of >= len rows. Readers then run at pos0 - lo.
inline sycl::event launch_linearize_ring_f16(sycl::queue& q, const sycl::half* k_ring, const sycl::half* v_ring,
                                             sycl::half* k_lin, sycl::half* v_lin, int lo, int len, int cap, int kv_dim) {
    constexpr size_t kChunk = Gemma4RingLinearizeKernel::kChunk;
    require(q.is_in_order(), "an in-order queue is required");
    require(k_ring && v_ring && k_lin && v_lin && k_ring != k_lin, "bad FP16 linearize buffer");
    require(lo >= 0 && len > 0 && len <= cap && kv_dim > 0 && kv_dim % 32 == 0, "bad linearize span");
    require(aligned_to(k_ring, kChunk) && aligned_to(v_ring, kChunk) && aligned_to(k_lin, kChunk) && aligned_to(v_lin, kChunk),
            "linearize K/V is not 16-byte aligned");
    const size_t per_row = static_cast<size_t>(kv_dim) * sizeof(sycl::half) / kChunk;
    const size_t n = static_cast<size_t>(len) * per_row;
    const size_t row = ring_row(static_cast<uint32_t>(lo), static_cast<uint32_t>(cap));
    return q.parallel_for(sycl::nd_range<1>(round_up(n, 128), 128),
        Gemma4RingLinearizeKernel{reinterpret_cast<const uint8_t*>(k_ring), reinterpret_cast<const uint8_t*>(v_ring),
                                  reinterpret_cast<uint8_t*>(k_lin), reinterpret_cast<uint8_t*>(v_lin),
                                  nullptr, nullptr, nullptr, nullptr, row * per_row, static_cast<size_t>(cap) * per_row, n,
                                  0, 0, 0});
}
inline sycl::event launch_linearize_ring_q8(sycl::queue& q, const int8_t* k_ring, const sycl::half* k_sc_ring,
                                            const int8_t* v_ring, const sycl::half* v_sc_ring, int8_t* k_lin,
                                            sycl::half* k_sc_lin, int8_t* v_lin, sycl::half* v_sc_lin, int lo, int len, int cap,
                                            int kv_dim) {
    constexpr size_t kChunk = Gemma4RingLinearizeKernel::kChunk;
    require(q.is_in_order(), "an in-order queue is required");
    require(k_ring && k_sc_ring && v_ring && v_sc_ring && k_lin && k_sc_lin && v_lin && v_sc_lin && k_ring != k_lin,
            "bad Q8_0 linearize buffer");
    require(lo >= 0 && len > 0 && len <= cap && kv_dim > 0 && kv_dim % 32 == 0, "bad linearize span");
    require(aligned_to(k_ring, kChunk) && aligned_to(v_ring, kChunk) && aligned_to(k_lin, kChunk) && aligned_to(v_lin, kChunk),
            "linearize K/V is not 16-byte aligned");
    const size_t per_row = static_cast<size_t>(kv_dim) / kChunk, sc_row = static_cast<size_t>(kv_dim) / 32;
    const size_t n = static_cast<size_t>(len) * per_row;
    const size_t row = ring_row(static_cast<uint32_t>(lo), static_cast<uint32_t>(cap));
    return q.parallel_for(sycl::nd_range<1>(round_up(n, 128), 128),
        Gemma4RingLinearizeKernel{reinterpret_cast<const uint8_t*>(k_ring), reinterpret_cast<const uint8_t*>(v_ring),
                                  reinterpret_cast<uint8_t*>(k_lin), reinterpret_cast<uint8_t*>(v_lin),
                                  k_sc_ring, v_sc_ring, k_sc_lin, v_sc_lin, row * per_row, static_cast<size_t>(cap) * per_row, n,
                                  row * sc_row, static_cast<size_t>(cap) * sc_row, static_cast<size_t>(len) * sc_row});
}

// pos0 is the TRUE logical position of the call; the pointers are those of the slot's row 0.
inline sycl::event launch_poison(sycl::queue& q, PoisonOld mode, bool q8, void* k, void* v, void* k_sc, void* v_sc, int pos0,
                                 int M, int window, int cap, int kv_dim) {
    if (mode == PoisonOld::Off) return {};
    require(q.is_in_order(), "an in-order queue is required");
    require(k && v && (!q8 || (k_sc && v_sc)) && kv_dim > 0 && kv_dim % 32 == 0 && read_span(pos0, M, window, cap).ok,
            "bad poison span or buffer");
    require(aligned_to(k, 2) && aligned_to(v, 2) && (!q8 || (aligned_to(k_sc, 2) && aligned_to(v_sc, 2))),
            "poison plane is not 2-byte aligned");
    const StaleSpan s = native::stale_span(pos0, M, window, cap);
    if (s.stale <= 0) return {};
    const PoisonBits b = poison_bits(mode);
    const Gemma4RingPoisonKernel kr{static_cast<uint8_t*>(k), static_cast<uint8_t*>(v), static_cast<uint8_t*>(k_sc),
                                    static_cast<uint8_t*>(v_sc), q8 ? kv_dim / 2 : kv_dim, q8 ? kv_dim / 32 : 0,
                                    q8 ? b.kv8x2 : b.kv16, b.scale, s.first, s.stale, cap};
    const size_t total = static_cast<size_t>(s.stale) * (static_cast<size_t>(kr.u_kv) + kr.u_sc);
    return q.parallel_for(sycl::nd_range<1>(round_up(total, 128), 128), kr);
}
#endif  // device kernels

}  // namespace native

}  // namespace b70::gemma4_ring
