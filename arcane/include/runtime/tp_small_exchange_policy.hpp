#pragma once
// arcane/include/runtime/tp_small_exchange_policy.hpp
// Issue #589: Minimize system-scope release fences in small TP2/TP4 exchanges.
//
// Strictly default-OFF policy header + exact fence-accounting model + chunked
// publisher geometry contract (256x4 vs 128x8 vs 64x16) for small decode-sized
// TP exchanges (Muse H=6656, Qwen3.8 H=5120, Qwen4 H=2048, M=1..16) vs bulk
// prefill. Host-safe (no SYCL dependency) and usable directly inside dual-mode
// CPU/SYCL-GPU verification tests.

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace b70::tp_small_exchange {

inline constexpr int kMinTpWorld = 2;
inline constexpr int kMaxTpWorld = 4;
inline constexpr uint16_t kBf16CanonicalQNaN = 0x7FC0u;
inline constexpr uint32_t kCanaryFront = 0xDEADBEEFu;
inline constexpr uint32_t kCanaryBack = 0xCAFEBABEu;
inline constexpr size_t kDefaultSingleWgMaxElems = 16384u;
inline constexpr size_t kDefaultMultiWgMaxElems = 65536u;
inline constexpr size_t kDefaultMaxGroupsCap = 16u;
inline constexpr size_t kRowGatherMaxGroupsCap = 32u;

enum class PublisherGeom : uint8_t {
    Wg256x4 = 0,   // 256 work-items x 4 elems/item  (1024 elems/chunk; baseline TpP2pPackBf16GpuBarrier)
    Wg128x8 = 1,   // 128 work-items x 8 elems/item  (1024 elems/chunk; 2x float4 ILP, half threads/WG)
    Wg64x16 = 2    //  64 work-items x 16 elems/item (1024 elems/chunk; 4x float4 ILP, quarter threads/WG)
};

enum class FenceMode : uint8_t {
    BaselinePerWgSystem = 0,    // Current Arcane behavior: system group_barrier per WG + mailbox release fences
    SinglePublisherSystem = 1   // Minimized: 1 WG (wg barrier + 1 system release) or device-staged final-WG single system release
};

enum class WireType : uint8_t {
    Fp32 = 0,
    Bf16 = 1
};

enum class ExchangeKind : uint8_t {
    P2pAllReduceSeparate = 0,   // tp_allreduce.hpp (TpP2pGpuBarrier / TpP2pPackBf16GpuBarrier, cap=16, max=65536)
    P2pAllReduceInline = 1,     // tp_p2p_hc_fused.hpp (TpP2pInlineBarrier / TpP2pPackBf16InlineBarrier, cap=16)
    P2pRowGatherUncapped = 2,   // tp_row_gather.hpp (TpP2pPackBf16GpuBarrier, cap=32, uncapped)
    HostStagedAllReduce = 3     // B70_TP_P2P=0 pageable host-staged AVX-512 path (0 GPU system fences)
};

struct PolicyConfig {
    bool enabled = false;                             // Strictly default-OFF until TurinD8 ABBA proves win
    PublisherGeom geom = PublisherGeom::Wg64x16;      // Candidate publisher geometry when enabled
    size_t single_wg_max_elems = kDefaultSingleWgMaxElems;  // Single-WG loop cutoff (0 device atomics, 1 sys fence)
    size_t multi_wg_max_elems = kDefaultMultiWgMaxElems;    // Multi-WG device-staged single-sys-fence cutoff
    size_t max_groups_cap = kDefaultMaxGroupsCap;           // Cap on WGs in multi-WG path
    bool fail_closed_nonfinite = false;               // Optional strict NaN/Inf rejection guard
};

struct GeometrySpec {
    PublisherGeom geom = PublisherGeom::Wg256x4;
    size_t wg_size = 256u;
    size_t elems_per_item = 4u;
    size_t chunk_elems = 1024u;
    const char* name = "256x4";
};

inline constexpr GeometrySpec geometry_spec(PublisherGeom g) noexcept {
    switch (g) {
        case PublisherGeom::Wg128x8:
            return {PublisherGeom::Wg128x8, 128u, 8u, 1024u, "128x8"};
        case PublisherGeom::Wg64x16:
            return {PublisherGeom::Wg64x16, 64u, 16u, 1024u, "64x16"};
        case PublisherGeom::Wg256x4:
        default:
            return {PublisherGeom::Wg256x4, 256u, 4u, 1024u, "256x4"};
    }
}

inline constexpr const char* fence_mode_name(FenceMode m) noexcept {
    return m == FenceMode::SinglePublisherSystem ? "minfence" : "baseline";
}

// Strictly default-OFF env parser for B70_TP_SMALL_EXCHANGE_MIN_FENCE.
// Returns true ONLY on explicit "1", "on", "true", "yes" (case-insensitive).
// Returns false (fail-closed default-OFF) on nullptr, empty, "0", "off", "false", "no", "auto", or unknown tokens.
inline bool parse_min_fence_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

// Parses publisher geometry ("256x4", "128x8", "64x16"). Returns false on invalid input without mutating out.
inline bool parse_publisher_geom_env(const char* raw, PublisherGeom& out) noexcept {
    if (!raw || !*raw) return false;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "256x4") { out = PublisherGeom::Wg256x4; return true; }
    if (s == "128x8") { out = PublisherGeom::Wg128x8; return true; }
    if (s == "64x16") { out = PublisherGeom::Wg64x16; return true; }
    return false;
}

inline PolicyConfig resolve_policy(const char* min_fence_env,
                                   const char* geom_env = nullptr,
                                   bool fail_closed_nonfinite = false) noexcept {
    PolicyConfig cfg{};
    cfg.enabled = parse_min_fence_env(min_fence_env);
    PublisherGeom parsed = cfg.geom;
    if (parse_publisher_geom_env(geom_env, parsed)) cfg.geom = parsed;
    cfg.fail_closed_nonfinite = fail_closed_nonfinite;
    return cfg;
}

struct FenceAccounting {
    bool valid = false;
    int tp_world = 0;
    size_t count = 0;
    ExchangeKind kind = ExchangeKind::P2pAllReduceSeparate;
    WireType wire = WireType::Bf16;
    PublisherGeom geom = PublisherGeom::Wg256x4;
    FenceMode fence_mode = FenceMode::BaselinePerWgSystem;

    size_t wg_size = 0;
    size_t elems_per_item = 0;
    size_t work_groups = 0;
    size_t total_work_items = 0;

    // Exact system-scope fences emitted per rank per collective:
    size_t wg_system_barriers = 0;          // group_barrier(..., memory_scope::system) across WGs
    size_t mailbox_release_fences = 0;      // atomic_fence(release, system) inside mailbox/rendezvous
    size_t total_system_release_fences = 0; // wg_system_barriers + mailbox_release_fences
    size_t total_system_acquire_fences = 0; // atomic_fence(acquire, system) inside mailbox/rendezvous
    size_t device_arrival_atomics = 0;      // cross-WG device-scope fetch_add RMWs
    bool single_wg_fast_path = false;
    bool minfence_applied = false;          // true iff SinglePublisherSystem actually applied (count <= multi_wg_max_elems)
    bool bulk_fallback = false;             // true if count > P2P GPU mailbox cap (falls back to host barrier)
};

// Exact accounting of work-items, work-groups, and source-level system-scope release/acquire
// fence/barrier sites emitted per rank per collective in Arcane's TP2/TP4 paths vs SinglePublisherSystem.
inline constexpr FenceAccounting account_exchange(int tp_world,
                                                  size_t count,
                                                  ExchangeKind kind,
                                                  WireType wire,
                                                  PublisherGeom geom,
                                                  FenceMode fence_mode,
                                                  const PolicyConfig& cfg = PolicyConfig{}) noexcept {
    FenceAccounting a{};
    if (tp_world < kMinTpWorld || tp_world > kMaxTpWorld || count == 0u) return a;
    const GeometrySpec gs = geometry_spec(geom);
    a.valid = true;
    a.tp_world = tp_world;
    a.count = count;
    a.kind = kind;
    a.wire = wire;
    a.geom = geom;
    a.fence_mode = fence_mode;
    a.wg_size = gs.wg_size;
    a.elems_per_item = gs.elems_per_item;

    if (kind == ExchangeKind::HostStagedAllReduce) {
        // Pageable host-staged AVX-512 path (B70_TP_P2P=0): zero GPU system-scope fences.
        a.bulk_fallback = true;
        return a;
    }

    const size_t max_gpu_elems =
        (kind == ExchangeKind::P2pRowGatherUncapped)
            ? std::numeric_limits<size_t>::max()
            : ((kind == ExchangeKind::P2pAllReduceInline)
                   ? (wire == WireType::Bf16 ? 32768u : 16384u)
                   : kDefaultMultiWgMaxElems);

    if (count > max_gpu_elems) {
        // Falls back to host-barrier rendezvous (0 GPU mailbox system fences).
        a.bulk_fallback = true;
        return a;
    }

    const size_t raw_groups = (count + gs.chunk_elems - 1u) / gs.chunk_elems;
    const size_t baseline_cap =
        (kind == ExchangeKind::P2pRowGatherUncapped) ? kRowGatherMaxGroupsCap : kDefaultMaxGroupsCap;

    // Enforce cfg.multi_wg_max_elems strictly in SinglePublisherSystem: payloads above
    // multi_wg_max_elems (e.g. Muse M=16 = 106,496 when multi_wg_max_elems=65,536) fall back
    // to the baseline multi-WG path rather than silently bypassing the medium cutoff!
    const bool use_minfence =
        (fence_mode == FenceMode::SinglePublisherSystem) && (count <= cfg.multi_wg_max_elems);

    if (!use_minfence) {
        if (wire == WireType::Fp32) {
            if (kind == ExchangeKind::P2pAllReduceInline) {
                // TpP2pWithBarrier: every reduce WG executes arrive(), first WG releases once, all WGs acquire.
                const size_t n4 = count / 4u;
                const size_t items = n4 + (count & 3u);
                const size_t red_groups = (items + gs.wg_size - 1u) / gs.wg_size;
                a.work_groups = std::max<size_t>(1u, red_groups);
                a.total_work_items = a.work_groups * gs.wg_size;
                a.wg_system_barriers = 0u;
                a.mailbox_release_fences = 1u;
                a.total_system_release_fences = 1u;
                a.total_system_acquire_fences = a.work_groups;
                a.device_arrival_atomics = a.work_groups; // own_claim.exchange per WG
            } else {
                // Separate TpP2pGpuBarrier single_task: 2 release fences (pre+post stores) + 1 acquire fence.
                a.work_groups = 1u;
                a.total_work_items = 1u;
                a.wg_system_barriers = 0u;
                a.mailbox_release_fences = 2u;
                a.total_system_release_fences = 2u;
                a.total_system_acquire_fences = 1u;
                a.device_arrival_atomics = 0u;
            }
        } else {
            // BF16 pack+barrier (TpP2pPackBf16GpuBarrier or TpP2pPackBf16InlineBarrier):
            // Every WG executes group_barrier(group, memory_scope::system) at tp_allreduce.hpp:1386
            // and tp_p2p_hc_fused.hpp:536, plus mailbox() emits 2 (or 1 inline) system release fences.
            const size_t groups = std::clamp(raw_groups, size_t{1u}, baseline_cap);
            const size_t mb_rel = (kind == ExchangeKind::P2pAllReduceInline) ? 1u : 2u;
            a.work_groups = groups;
            a.total_work_items = groups * gs.wg_size;
            a.wg_system_barriers = groups;
            a.mailbox_release_fences = mb_rel;
            a.total_system_release_fences = groups + mb_rel;
            a.total_system_acquire_fences = 1u;
            a.device_arrival_atomics = (groups > 1u) ? groups : 0u;
        }
        return a;
    }

    // FenceMode::SinglePublisherSystem (strictly count <= cfg.multi_wg_max_elems):
    //   - Small payload (count <= single_wg_max_elems): 1 work-group grid-stride loop using the selected
    //     geometry (256x4 / 128x8 / 64x16), 1 work_group barrier, 0 device arrival atomics,
    //     and 1 system-scope release fence + 1 system-scope acquire fence.
    //   - Medium payload (single_wg_max_elems < count <= multi_wg_max_elems): G work-groups using
    //     device-scope barriers + device arrival counter, with ONLY the final arriving group issuing
    //     1 system-scope release fence + 1 system-scope acquire fence.
    a.minfence_applied = true;
    if (count <= cfg.single_wg_max_elems) {
        a.single_wg_fast_path = true;
        a.work_groups = 1u;
        a.total_work_items = gs.wg_size;
        a.wg_system_barriers = 0u;
        a.mailbox_release_fences = 1u;
        a.total_system_release_fences = 1u;
        a.total_system_acquire_fences = 1u;
        a.device_arrival_atomics = 0u;
    } else {
        const size_t cap =
            (kind == ExchangeKind::P2pRowGatherUncapped)
                ? std::max<size_t>(1u, std::max(cfg.max_groups_cap, baseline_cap))
                : std::max<size_t>(1u, std::min(cfg.max_groups_cap, baseline_cap));
        const size_t groups = std::clamp(raw_groups, size_t{1u}, cap);
        a.single_wg_fast_path = (groups == 1u);
        a.work_groups = groups;
        a.total_work_items = groups * gs.wg_size;
        a.wg_system_barriers = 0u; // device-scope only; final leader publishes with 1 system release fence
        a.mailbox_release_fences = 1u;
        a.total_system_release_fences = 1u;
        a.total_system_acquire_fences = 1u;
        a.device_arrival_atomics = (groups > 1u) ? groups : 0u;
    }
    return a;
}

struct ChunkPublisherPlan {
    bool valid = false;
    int tp_world = 0;
    size_t count = 0;
    ExchangeKind kind = ExchangeKind::P2pAllReduceSeparate;
    PublisherGeom geom = PublisherGeom::Wg256x4;
    FenceMode fence_mode = FenceMode::BaselinePerWgSystem;
    size_t wg_size = 0;
    size_t elems_per_item = 0;
    size_t groups = 0;
    size_t global_items = 0;
    bool minfence_applied = false;
    bool single_wg_barrier_only = false;
    bool uses_device_arrival_counter = false;
    size_t system_release_fences = 0;
};

inline constexpr ChunkPublisherPlan plan_chunk_publisher(int tp_world,
                                                         size_t count,
                                                         PublisherGeom geom,
                                                         FenceMode fence_mode,
                                                         const PolicyConfig& cfg = PolicyConfig{},
                                                         ExchangeKind kind = ExchangeKind::P2pAllReduceSeparate) noexcept {
    ChunkPublisherPlan p{};
    if (tp_world < kMinTpWorld || tp_world > kMaxTpWorld || count == 0u) return p;
    const FenceAccounting a = account_exchange(tp_world, count, kind, WireType::Bf16, geom, fence_mode, cfg);
    if (!a.valid) return p;
    const GeometrySpec gs = geometry_spec(geom);
    p.valid = true;
    p.tp_world = tp_world;
    p.count = count;
    p.kind = kind;
    p.geom = geom;
    p.fence_mode = fence_mode;
    p.wg_size = gs.wg_size;
    p.elems_per_item = gs.elems_per_item;
    if (a.bulk_fallback) {
        // Above GPU mailbox cap on separate/inline paths: keep deterministic baseline WG plan for comparator tests.
        const size_t raw_groups = (count + gs.chunk_elems - 1u) / gs.chunk_elems;
        const size_t cap = (kind == ExchangeKind::P2pRowGatherUncapped)
                               ? kRowGatherMaxGroupsCap
                               : std::max<size_t>(1u, cfg.max_groups_cap);
        p.groups = std::clamp(raw_groups, size_t{1u}, cap);
        p.minfence_applied = false;
        p.single_wg_barrier_only = false;
        p.uses_device_arrival_counter = (p.groups > 1u);
        p.system_release_fences = p.groups + 2u;
    } else {
        p.groups = a.work_groups;
        p.minfence_applied = a.minfence_applied;
        p.single_wg_barrier_only = a.minfence_applied && a.single_wg_fast_path;
        p.uses_device_arrival_counter = (a.device_arrival_atomics > 0u);
        p.system_release_fences = a.total_system_release_fences;
    }
    p.global_items = p.groups * p.wg_size;
    return p;
}

// ---- Exact IEEE-754 BF16 RNE & Pairwise Reduction Helpers (bit-identical to tp_allreduce.hpp) ----

inline constexpr uint16_t f32_bits_to_bf16_rne(uint32_t u) noexcept {
    return ((u & 0x7FFFFFFFu) > 0x7F800000u)
        ? kBf16CanonicalQNaN
        : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    return f32_bits_to_bf16_rne(std::bit_cast<uint32_t>(x));
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline bool is_nonfinite_f32(float x) noexcept {
    return (std::bit_cast<uint32_t>(x) & 0x7F800000u) == 0x7F800000u;
}

inline bool is_nonfinite_bf16(uint16_t b) noexcept {
    return (b & 0x7F80u) == 0x7F80u;
}

struct NonFiniteCheck {
    bool ok = true;
    int bad_rank = -1;
    size_t bad_index = 0;
};

inline NonFiniteCheck validate_finite_partials_f32(const float* const* partials, int tp_world, size_t count) noexcept {
    if (!partials || tp_world < kMinTpWorld || tp_world > kMaxTpWorld) return {false, -1, 0u};
    for (int r = 0; r < tp_world; ++r) {
        if (!partials[r]) return {false, r, 0u};
        for (size_t i = 0; i < count; ++i) {
            if (is_nonfinite_f32(partials[r][i])) return {false, r, i};
        }
    }
    return {true, -1, 0u};
}

// Exact pairwise tree matching tp_allreduce.hpp (0-ULP identical across CPU/GPU/geometries):
//   TP=2: p0 + p1
//   TP=3: (p0 + p1) + p2
//   TP=4: (p0 + p1) + (p2 + p3)
inline float pairwise_sum_f32(const float* const* partials, int tp_world, size_t i) noexcept {
    if (tp_world == 2) return partials[0][i] + partials[1][i];
    if (tp_world == 3) return (partials[0][i] + partials[1][i]) + partials[2][i];
    return (partials[0][i] + partials[1][i]) + (partials[2][i] + partials[3][i]);
}

inline uint16_t pairwise_sum_bf16(const uint16_t* const* partials, int tp_world, size_t i) noexcept {
    float s = 0.0f;
    if (tp_world == 2) {
        s = bf16_to_f32(partials[0][i]) + bf16_to_f32(partials[1][i]);
    } else if (tp_world == 3) {
        s = (bf16_to_f32(partials[0][i]) + bf16_to_f32(partials[1][i])) + bf16_to_f32(partials[2][i]);
    } else {
        s = (bf16_to_f32(partials[0][i]) + bf16_to_f32(partials[1][i])) +
            (bf16_to_f32(partials[2][i]) + bf16_to_f32(partials[3][i]));
    }
    return f32_to_bf16_rne(s);
}

// Chunk-publisher simulation matching the exact work-group / work-item index decomposition
// of 256x4, 128x8, and 64x16 (including ragged tails not divisible by 4, 8, 16, or 1024).
inline bool pack_bf16_chunked_cpu(const float* src,
                                  uint16_t* dst,
                                  size_t count,
                                  const ChunkPublisherPlan& plan,
                                  bool fail_closed_nonfinite = false,
                                  size_t* out_bad_idx = nullptr) noexcept {
    if (!plan.valid || !src || !dst || count != plan.count) return false;
    if (fail_closed_nonfinite) {
        for (size_t i = 0; i < count; ++i) {
            if (is_nonfinite_f32(src[i])) {
                if (out_bad_idx) *out_bad_idx = i;
                return false;
            }
        }
    }
    const size_t stride_items = plan.global_items;
    const size_t epi = plan.elems_per_item;
    for (size_t g = 0; g < plan.groups; ++g) {
        for (size_t lid = 0; lid < plan.wg_size; ++lid) {
            const size_t gid = g * plan.wg_size + lid;
            for (size_t base = gid * epi; base < count; base += stride_items * epi) {
                const size_t end = std::min(count, base + epi);
                for (size_t idx = base; idx < end; ++idx) {
                    dst[idx] = f32_to_bf16_rne(src[idx]);
                }
            }
        }
    }
    return true;
}

inline bool reduce_f32_chunked_cpu(const float* const* partials,
                                   float* dst,
                                   int tp_world,
                                   size_t count,
                                   const ChunkPublisherPlan& plan,
                                   bool fail_closed_nonfinite = false,
                                   NonFiniteCheck* out_nf = nullptr) noexcept {
    if (!plan.valid || !partials || !dst || tp_world != plan.tp_world || count != plan.count) return false;
    if (fail_closed_nonfinite) {
        const NonFiniteCheck nf = validate_finite_partials_f32(partials, tp_world, count);
        if (out_nf) *out_nf = nf;
        if (!nf.ok) return false;
    }
    const size_t stride_items = plan.global_items;
    const size_t epi = plan.elems_per_item;
    for (size_t g = 0; g < plan.groups; ++g) {
        for (size_t lid = 0; lid < plan.wg_size; ++lid) {
            const size_t gid = g * plan.wg_size + lid;
            for (size_t base = gid * epi; base < count; base += stride_items * epi) {
                const size_t end = std::min(count, base + epi);
                for (size_t idx = base; idx < end; ++idx) {
                    dst[idx] = pairwise_sum_f32(partials, tp_world, idx);
                }
            }
        }
    }
    return true;
}

inline bool reduce_bf16_chunked_cpu(const uint16_t* const* packed_partials,
                                    uint16_t* dst_bf16,
                                    float* dst_f32,
                                    int tp_world,
                                    size_t count,
                                    const ChunkPublisherPlan& plan,
                                    bool fail_closed_nonfinite = false,
                                    NonFiniteCheck* out_nf = nullptr) noexcept {
    if (!plan.valid || !packed_partials || (!dst_bf16 && !dst_f32) ||
        tp_world != plan.tp_world || count != plan.count) {
        return false;
    }
    if (fail_closed_nonfinite) {
        for (int r = 0; r < tp_world; ++r) {
            if (!packed_partials[r]) {
                if (out_nf) *out_nf = {false, r, 0u};
                return false;
            }
            for (size_t i = 0; i < count; ++i) {
                if (is_nonfinite_bf16(packed_partials[r][i])) {
                    if (out_nf) *out_nf = {false, r, i};
                    return false;
                }
            }
        }
    }
    const size_t stride_items = plan.global_items;
    const size_t epi = plan.elems_per_item;
    for (size_t g = 0; g < plan.groups; ++g) {
        for (size_t lid = 0; lid < plan.wg_size; ++lid) {
            const size_t gid = g * plan.wg_size + lid;
            for (size_t base = gid * epi; base < count; base += stride_items * epi) {
                const size_t end = std::min(count, base + epi);
                for (size_t idx = base; idx < end; ++idx) {
                    float s = 0.0f;
                    if (tp_world == 2) {
                        s = bf16_to_f32(packed_partials[0][idx]) + bf16_to_f32(packed_partials[1][idx]);
                    } else if (tp_world == 3) {
                        s = (bf16_to_f32(packed_partials[0][idx]) + bf16_to_f32(packed_partials[1][idx])) +
                            bf16_to_f32(packed_partials[2][idx]);
                    } else {
                        s = (bf16_to_f32(packed_partials[0][idx]) + bf16_to_f32(packed_partials[1][idx])) +
                            (bf16_to_f32(packed_partials[2][idx]) + bf16_to_f32(packed_partials[3][idx]));
                    }
                    if (dst_f32) dst_f32[idx] = s;
                    if (dst_bf16) dst_bf16[idx] = f32_to_bf16_rne(s);
                }
            }
        }
    }
    return true;
}

} // namespace b70::tp_small_exchange
