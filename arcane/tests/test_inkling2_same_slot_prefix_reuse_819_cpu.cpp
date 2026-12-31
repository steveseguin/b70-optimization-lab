// Standalone C++20 CPU oracle for Issue #819 (+ #819 c1):
// Inkling-2-Mini same-slot FP16 prefix reuse under the 1 GiB (INK_SNAP_MAX_MB=1024) snapshot cap
// by retaining the 16 live full-attention VMM KV planes on card via a pre-reset ownership handoff.
//
// Zero SYCL dependency, zero edits to arcane/src/ or arcane/include/.
// Compiles cleanly under:
//   - Win11 MSVC:   cl /std:c++20 /EHsc /W4 /WX arcane\tests\test_inkling2_same_slot_prefix_reuse_819_cpu.cpp
//   - WSL/Linux g++: g++ -std=c++20 -O2 -Wall -Wextra -Werror arcane/tests/test_inkling2_same_slot_prefix_reuse_819_cpu.cpp
//   - WSL/Linux g++ ASan+UBSan:
//       g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -no-pie -fsanitize=address,undefined -fno-sanitize-recover=all
//           arcane/tests/test_inkling2_same_slot_prefix_reuse_819_cpu.cpp
//   - WSL/Linux clang++: clang++ -std=c++20 -O2 -Wall -Wextra -Werror arcane/tests/test_inkling2_same_slot_prefix_reuse_819_cpu.cpp

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks_passed = 0;

void fail_check(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", file, line, expr);
    std::abort();
}

#define CHECK(cond)                                            \
    do {                                                       \
        if (!(cond)) fail_check(#cond, __FILE__, __LINE__);    \
        ++g_checks_passed;                                     \
    } while (0)

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

// Exact Inkling-2-Mini geometry constants from inkling2_graph.hpp (#191, #379, #819).
constexpr int kApplications = 48;         // 40 SWA visits + 8 full-attention visits (il % 6 == 5)
constexpr int kFullVisits = 8;            // 8 full-attention visits
constexpr int kFullPlanes = 16;           // 8 K planes (2*idx) + 8 V planes (2*idx + 1)
constexpr int kSwaVisits = 40;
constexpr int kSwaSnapshotTail = 1040;    // #191 compacted SWA tail rows
constexpr uint64_t kKvChannels = 1024ULL; // kv_width per visit on TP1
constexpr uint64_t kFp16Bytes = 2ULL;
constexpr uint64_t kFullKvBytesPerPos =
    static_cast<uint64_t>(kFullVisits) * kKvChannels * 2ULL * kFp16Bytes; // 32 KiB / pos
constexpr uint64_t kDefaultInkSnapCapBytes = 1024ULL * kMiB;

// Approximate non-KV mutable checkpoint payload matching the 9 logged #819 rows
// (162.5 MiB SWA 1,040-row tail + ~76.38 MiB conv/taps/logits + 4 B/pos token list => 239.0 / 239.1 / 239.34 MiB).
constexpr uint64_t kBaseConvTapsLogitsBytes = 80090000ULL; // ~76.38 MiB

uint64_t full_kv_bytes(uint64_t positions) noexcept {
    return positions * kFullKvBytesPerPos;
}

uint64_t mutable_only_bytes(uint64_t positions) noexcept {
    const uint64_t swa_rows = positions < static_cast<uint64_t>(kSwaSnapshotTail)
                                  ? positions
                                  : static_cast<uint64_t>(kSwaSnapshotTail);
    const uint64_t swa_bytes =
        static_cast<uint64_t>(kSwaVisits) * swa_rows * kKvChannels * 2ULL * kFp16Bytes;
    const uint64_t token_bytes = positions * sizeof(int32_t);
    return swa_bytes + kBaseConvTapsLogitsBytes + token_bytes;
}

uint64_t portable_full_snapshot_bytes(uint64_t positions) noexcept {
    return full_kv_bytes(positions) + mutable_only_bytes(positions);
}

// Deterministic FNV-1a 64-bit digest for plane integrity & token hashing.
uint64_t fnv1a_bytes(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Exact SG16-aligned pitch series from inkling2_graph.hpp:1549-1554 (#379).
size_t compute_vmm_pitch(size_t end_pos, size_t capacity, size_t min_rows_per_page) noexcept {
    size_t pitch = (capacity + 15U) / 16U * 16U;
    const size_t min_pitch = std::max(end_pos, min_rows_per_page);
    while (pitch / 32U * 16U >= min_pitch) {
        pitch = pitch / 32U * 16U;
    }
    return pitch;
}

// Scaled 16-plane VMM pool faithfully mirroring xe2_vmm_kv.hpp + inkling2_graph.hpp:1540-1674.
// Uses compact channels (kSimChannels=16, SG16-aligned) so all 16 planes (8 K + 8 V) run fast in CPU tests
// while preserving exact K[pos][ch] and V[ch][pitch] layouts, high-to-low V band relocation,
// page-handle recycling, zero-on-map (#379), and release_vmm_kv() semantics.
constexpr size_t kSimChannels = 16;
constexpr size_t kSimPageRows = 16; // 1 page holds 16 rows of 16 uint16_t = 512 bytes

struct SimVmmPool {
    size_t capacity = 256;
    uint64_t alloc_generation = 1; // monotonic across every release_vmm_kv()
    int committed_pos = 0;
    size_t current_pitch = 0;
    uint64_t physical_pages_created = 0;
    uint64_t physical_pages_free = 0;

    // 8 K planes: k_planes[v][pos * kSimChannels + ch]
    // 8 V planes: v_planes[v][ch * current_pitch + pos]
    std::array<std::vector<uint16_t>, kFullVisits> k_planes{};
    std::array<std::vector<uint16_t>, kFullVisits> v_planes{};
    std::array<size_t, kFullVisits> strides{};
    // Track virtual base tag to explicitly test stale-VA address reuse (#819 item 2).
    std::array<uintptr_t, kFullPlanes> va_tags{};

    explicit SimVmmPool(size_t cap = 256) : capacity(cap) {
        for (int i = 0; i < kFullPlanes; ++i) {
            va_tags[static_cast<size_t>(i)] = static_cast<uintptr_t>(0x100000ULL + static_cast<uint64_t>(i) * 0x10000ULL);
        }
    }

    // Mirrors inkling2_graph.hpp:1540 grow_vmm_kv_planes().
    // If inject_fault == true, simulates mid-growth exception and restores prior state (#379 rollback).
    void ensure_committed(int end_pos, bool inject_fault = false) {
        if (end_pos <= committed_pos) return;
        if (end_pos < 1 || static_cast<size_t>(end_pos) > capacity) {
            throw std::out_of_range("Inkling VMM KV exceeds context");
        }
        const size_t new_pitch = compute_vmm_pitch(static_cast<size_t>(end_pos), capacity, kSimPageRows);
        const size_t old_pitch = current_pitch;
        const size_t old_committed = static_cast<size_t>(committed_pos);
        const auto saved_k = k_planes;
        const auto saved_v = v_planes;
        const auto saved_strides = strides;
        const uint64_t saved_created = physical_pages_created;
        const uint64_t saved_free = physical_pages_free;

        try {
            const size_t k_rows = ((static_cast<size_t>(end_pos) + kSimPageRows - 1U) / kSimPageRows) * kSimPageRows;
            for (int v = 0; v < kFullVisits; ++v) {
                const size_t vi = static_cast<size_t>(v);
                // Phase 1: map and zero newly exposed K and V pages (#379).
                const size_t old_k_elems = k_planes[vi].size();
                const size_t new_k_elems = std::max(old_k_elems, k_rows * kSimChannels);
                if (new_k_elems > old_k_elems) {
                    const uint64_t add_pages = (new_k_elems - old_k_elems) / (kSimPageRows * kSimChannels);
                    const uint64_t reuse = std::min(add_pages, physical_pages_free);
                    physical_pages_free -= reuse;
                    physical_pages_created += (add_pages - reuse);
                    k_planes[vi].resize(new_k_elems, 0U);
                }
                if (new_pitch > old_pitch) {
                    const size_t old_v_elems = v_planes[vi].size();
                    const size_t new_v_elems = new_pitch * kSimChannels;
                    if (new_v_elems > old_v_elems) {
                        const uint64_t add_pages = (new_v_elems - old_v_elems) / (kSimPageRows * kSimChannels);
                        const uint64_t reuse = std::min(add_pages, physical_pages_free);
                        physical_pages_free -= reuse;
                        physical_pages_created += (add_pages - reuse);
                        v_planes[vi].resize(new_v_elems, 0U);
                    }
                }
            }
            if (inject_fault) {
                throw std::runtime_error("injected VMM growth fault");
            }
            // Phase 2: high-to-low disjoint band relocation of V[ch][old_pitch] -> V[ch][new_pitch].
            if (new_pitch > old_pitch && old_pitch > 0) {
                for (int v = 0; v < kFullVisits; ++v) {
                    auto& vp = v_planes[static_cast<size_t>(v)];
                    for (size_t hi = kSimChannels; hi > 1U;) {
                        const size_t lo = (hi + 1U) / 2U;
                        for (size_t ch = hi; ch-- > lo;) {
                            // Copy row [0, old_pitch) from ch*old_pitch to ch*new_pitch (disjoint since lo*new_pitch >= hi*old_pitch).
                            for (size_t col = 0; col < old_pitch; ++col) {
                                vp[ch * new_pitch + col] = vp[ch * old_pitch + col];
                            }
                            for (size_t col = old_pitch; col < new_pitch; ++col) {
                                vp[ch * new_pitch + col] = 0U;
                            }
                        }
                        hi = lo;
                    }
                    // Channel 0 tail zeroing
                    for (size_t col = old_pitch; col < new_pitch; ++col) {
                        vp[col] = 0U;
                    }
                }
            }
        } catch (...) {
            // Rollback pool state to before growth attempt (#379).
            k_planes = saved_k;
            v_planes = saved_v;
            strides = saved_strides;
            physical_pages_created = saved_created;
            physical_pages_free = saved_free;
            committed_pos = static_cast<int>(old_committed);
            current_pitch = old_pitch;
            throw;
        }

        // Publish pitch and covered position after wait (exact inkling2_graph.hpp:1572 min(pitch, capacity, k_rows)).
        current_pitch = new_pitch;
        size_t covered = std::min(new_pitch, capacity);
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            strides[vi] = new_pitch;
            covered = std::min(covered, k_planes[vi].size() / kSimChannels);
        }
        committed_pos = static_cast<int>(covered);
    }

    // Mirrors inkling2_graph.hpp:1669 release_vmm_kv(): zeroes committed_pos, zeroes all 8 strides,
    // returns all 16 slots' pages to free pool, and bumps alloc_generation (even though va_tags stay identical!).
    void release_vmm_kv() noexcept {
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            physical_pages_free += k_planes[vi].size() / (kSimPageRows * kSimChannels);
            physical_pages_free += v_planes[vi].size() / (kSimPageRows * kSimChannels);
            k_planes[vi].clear();
            v_planes[vi].clear();
            strides[vi] = 0;
        }
        committed_pos = 0;
        current_pitch = 0;
        ++alloc_generation;
    }

    // Clear logical tail rows [from_pos, end_pos) on live planes without releasing [0, from_pos).
    void clear_tail_rows(int from_pos, int end_pos) noexcept {
        const int hi = std::min(end_pos, committed_pos);
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            for (int pos = from_pos; pos < hi; ++pos) {
                for (size_t ch = 0; ch < kSimChannels; ++ch) {
                    k_planes[vi][static_cast<size_t>(pos) * kSimChannels + ch] = 0U;
                    v_planes[vi][ch * current_pitch + static_cast<size_t>(pos)] = 0U;
                }
            }
        }
    }

    void write_row(int pos, int32_t token, uint64_t prefix_hash) {
        CHECK(pos >= 0 && pos < committed_pos);
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            for (size_t ch = 0; ch < kSimChannels; ++ch) {
                const uint64_t kv_tag = prefix_hash ^
                                        (static_cast<uint64_t>(v + 1) * 0x9E3779B97F4A7C15ULL) ^
                                        (static_cast<uint64_t>(ch + 1) * 0xBF58476D1CE4E5B9ULL) ^
                                        static_cast<uint64_t>(token);
                const uint16_t kval = static_cast<uint16_t>((kv_tag >> 16) & 0xFFFFU);
                const uint16_t vval = static_cast<uint16_t>((kv_tag >> 32) & 0xFFFFU);
                k_planes[vi][static_cast<size_t>(pos) * kSimChannels + ch] = kval;
                v_planes[vi][ch * current_pitch + static_cast<size_t>(pos)] = vval;
            }
        }
    }

    // Compute exact digest over rows [0, n) across all 16 planes (8 K + 8 V) in canonical row order.
    std::array<uint64_t, kFullPlanes> prefix_plane_digests(size_t n) const {
        std::array<uint64_t, kFullPlanes> out{};
        if (n == 0 || static_cast<int>(n) > committed_pos || current_pitch < n) {
            return out;
        }
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            uint64_t hk = 14695981039346656037ULL;
            uint64_t hv = 14695981039346656037ULL;
            for (size_t pos = 0; pos < n; ++pos) {
                for (size_t ch = 0; ch < kSimChannels; ++ch) {
                    const uint16_t kval = k_planes[vi][pos * kSimChannels + ch];
                    const uint16_t vval = v_planes[vi][ch * current_pitch + pos];
                    hk = fnv1a_bytes(&kval, sizeof(kval), hk);
                    hv = fnv1a_bytes(&vval, sizeof(vval), hv);
                }
            }
            out[2U * vi] = hk;
            out[2U * vi + 1U] = hv;
        }
        return out;
    }

    // Verify all 16 planes have matching committed rows and non-zero stride covering n.
    bool all_16_planes_cover(size_t n) const noexcept {
        if (n == 0 || static_cast<int>(n) > committed_pos || current_pitch < n) return false;
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            if (strides[vi] != current_pitch || strides[vi] < n) return false;
            if (k_planes[vi].size() < n * kSimChannels) return false;
            if (v_planes[vi].size() < current_pitch * kSimChannels) return false;
        }
        return true;
    }
};

enum class QualityMode : int { Balanced = 1, Lossless = 2 };
enum class KvQuant : int { FP16 = 0, Q8_0 = 1 };

enum class InvalidateReason : int {
    None = 0,
    ExplicitResetR,
    ConfigMismatch,
    SessionMismatch,
    MidPrefixDivergence,
    AllocGenerationMismatch,
    VPitchRelocated,
    PlaneCountOrDigestMismatch,
    CancelledOrUnusable,
    UncheckedSpeculativeRows,
    RollbackIntoPrefix,
    SamplingOrJsonActive,
    VisionOrMultiRankUnsupported,
    CacheDisabledOrFileOverride,
    CapExceeded,
};

struct TraceCounters {
    uint64_t eligible_hits = 0;
    uint64_t miss_explicit_r = 0;
    uint64_t miss_mid_divergence = 0;
    uint64_t miss_session_or_cfg = 0;
    uint64_t miss_v_pitch_or_gen = 0;
    uint64_t miss_cancel_or_error = 0;
    uint64_t miss_sampling_or_json = 0;
    uint64_t miss_vision_or_tp = 0;
    uint64_t miss_disabled_or_file = 0;
    uint64_t miss_digest_corrupt = 0;
    uint64_t saved_host_copy_bytes = 0;
};

struct MutableCheckpoint {
    std::vector<int32_t> tokens;
    uint64_t conv_state = 0;
    uint64_t swa_tail_digest = 0;
    uint64_t taps_digest = 0;
    int32_t committed_next = -1;
    uint64_t logits_digest = 0;
    uint64_t payload_bytes = 0;
};

struct SameSlotHandle {
    bool valid = false;
    uint64_t alloc_generation = 0;
    size_t bound_v_pitch = 0;
    size_t prefix_len = 0;
    uint64_t model_id = 0;
    uint64_t adapter_id = 0;
    uint64_t arith_id = 0;
    QualityMode quality = QualityMode::Balanced;
    KvQuant kv_quant = KvQuant::FP16;
    // Hypothetical trusted same-slot identity when plain HTTP omits explicit session_id (#819 c2).
    std::string trusted_slot_binding;
    std::array<uintptr_t, kFullPlanes> va_tags{};
    std::array<uint64_t, kFullPlanes> plane_digests{};
    MutableCheckpoint mut{};
};

struct PortableFullSnapshot {
    bool valid = false;
    uint64_t model_id = 0;
    uint64_t adapter_id = 0;
    uint64_t arith_id = 0;
    QualityMode quality = QualityMode::Balanced;
    KvQuant kv_quant = KvQuant::FP16;
    std::vector<int32_t> tokens;
    std::array<std::vector<uint16_t>, kFullVisits> full_k{};
    std::array<std::vector<uint16_t>, kFullVisits> full_v{};
    MutableCheckpoint mut{};
    uint64_t total_bytes = 0;
};

struct RequestConfig {
    // Actual HTTP API `session_id` (universal_server.py:9619): any nonempty value forces `R` BEFORE `KP`.
    std::string http_session_id{};
    // Hypothetical trusted same-slot identity for plain HTTP requests without explicit `session_id` (#819 c2).
    std::string trusted_slot_binding = "slot-A";
    uint64_t model_id = 0x1111222233334444ULL;
    uint64_t adapter_id = 0;
    uint64_t arith_id = 0xABCD0001ULL;
    QualityMode quality = QualityMode::Balanced;
    KvQuant kv_quant = KvQuant::FP16;
    bool sampling_active = false;
    bool json_active = false;
    bool explicit_http_r = false;
    bool has_picture = false;
    bool explicit_cache_file_load = false;

    // Derive actual server reset behavior per universal_server.py:9619.
    bool forces_http_reset() const noexcept {
        return explicit_http_r || !http_session_id.empty();
    }
};

struct PrefillResult {
    int32_t next_tok = -1;
    size_t restored = 0;
    size_t evaluated = 0;
    bool used_same_slot = false;
    bool used_full_host_snap = false;
    bool performed_full_reset = false;
    InvalidateReason reason = InvalidateReason::None;
    uint64_t final_logits_digest = 0;
};

// Faithful CPU model of Inkling2Graph + NativeInklingEngine + CLI KP pre-reset seam (#819 + #819 c1).
struct SimInklingWorker {
    SimVmmPool vmm;
    int tp_ranks = 1;
    bool snapshots_enabled = true;
    bool same_slot_opt_in = true;
    bool allow_v_pitch_rebind_on_growth = false;
    uint64_t snap_cap_bytes = kDefaultInkSnapCapBytes;
    uint64_t held_file_bytes = 0;
    uint64_t model_id = 0x1111222233334444ULL;
    uint64_t adapter_id = 0;
    uint64_t arith_id = 0xABCD0001ULL;
    QualityMode quality = QualityMode::Balanced;
    KvQuant kv_quant = KvQuant::FP16;

    // Live mutable state
    bool usable = true;
    bool last_cancelled = false;
    int position = 0;
    int checked_rows = 0;
    int32_t committed_next = -1;
    uint64_t conv_state = 0;
    uint64_t swa_tail_digest = 0;
    uint64_t taps_digest = 0;
    uint64_t logits_digest = 0;
    std::vector<int32_t> live_tokens;

    SameSlotHandle same_slot{};
    PortableFullSnapshot full_snap{};
    uint64_t full_snap_skipped = 0;
    uint64_t same_slot_captured = 0;
    uint64_t same_slot_skipped_cap = 0;
    uint64_t capture_oom_rollbacks = 0;
    TraceCounters trace{};

    explicit SimInklingWorker(size_t cap = 256) : vmm(cap) {}

    // Combined host memory currently retained across portable full snapshot + same-slot mutable checkpoint (#815/#819 c2).
    uint64_t retained_host_bytes() const noexcept {
        uint64_t total = 0;
        if (full_snap.valid) total += full_snap.total_bytes;
        if (same_slot.valid) total += same_slot.mut.payload_bytes;
        return total;
    }

    void invalidate_same_slot(InvalidateReason why) noexcept {
        if (same_slot.valid) {
            same_slot = {};
            (void)why;
        }
    }

    // Mirrors Inkling2Graph::reset() -> release_vmm_kv() (#819 c1).
    void reset(InvalidateReason why = InvalidateReason::ExplicitResetR) noexcept {
        usable = false;
        invalidate_same_slot(why);
        vmm.release_vmm_kv();
        position = 0;
        checked_rows = 0;
        committed_next = -1;
        conv_state = 0;
        swa_tail_digest = 0;
        taps_digest = 0;
        logits_digest = 0;
        live_tokens.clear();
        last_cancelled = false;
        usable = true;
    }

    // Deterministic step kernel: advances full KV (all 16 planes) + recurrent conv/SWA/taps/logits.
    void eval_one_token(int32_t tok, bool speculative = false) {
        CHECK(usable);
        const int pos = position;
        const size_t pitch_before = vmm.current_pitch;
        vmm.ensure_committed(pos + 1);
        if (vmm.current_pitch != pitch_before && same_slot.valid) {
            if (allow_v_pitch_rebind_on_growth && vmm.all_16_planes_cover(same_slot.prefix_len)) {
                // Only valid if V relocation kept rows [0, prefix_len) bit-exact under new pitch.
                same_slot.bound_v_pitch = vmm.current_pitch;
            } else {
                invalidate_same_slot(InvalidateReason::VPitchRelocated);
            }
        }
        const uint64_t prev_mix = conv_state ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL);
        const uint64_t step_hash = fnv1a_bytes(&tok, sizeof(tok), prev_mix ^ 0x517CC1B727220A95ULL);
        vmm.write_row(pos, tok, step_hash);

        // Update recurrent mutable state (depends strictly on tokens[0..pos]).
        conv_state = step_hash;
        swa_tail_digest = fnv1a_bytes(&step_hash, sizeof(step_hash), swa_tail_digest ^ 0xD6E8FEB86659FD93ULL);
        taps_digest = fnv1a_bytes(&tok, sizeof(tok), taps_digest ^ 0xA5A3564E27F8862DULL);
        // Logits also depend on full-KV planes [0..pos] so any K/V corruption changes final logits!
        const auto p_digs = vmm.prefix_plane_digests(static_cast<size_t>(pos + 1));
        uint64_t ld = conv_state ^ swa_tail_digest ^ taps_digest;
        for (uint64_t d : p_digs) ld = fnv1a_bytes(&d, sizeof(d), ld);
        logits_digest = ld;
        committed_next = static_cast<int32_t>((ld % 30000ULL) + 10ULL);

        ++position;
        live_tokens.push_back(tok);
        if (speculative) {
            ++checked_rows;
        }
    }

    // Simulate DFlash-2 draft accept / partial rejection.
    // Rewinding into a captured prefix_len MUST immediately invalidate same_slot (#819 item 2).
    void accept_or_rollback_speculative(int accepted_from_checked) {
        CHECK(accepted_from_checked >= 0 && accepted_from_checked <= checked_rows);
        const int reject_count = checked_rows - accepted_from_checked;
        if (reject_count > 0) {
            const int new_pos = position - reject_count;
            if (same_slot.valid && static_cast<size_t>(new_pos) < same_slot.prefix_len) {
                invalidate_same_slot(InvalidateReason::RollbackIntoPrefix);
            }
            vmm.clear_tail_rows(new_pos, position);
            position = new_pos;
            live_tokens.resize(static_cast<size_t>(new_pos));
        }
        checked_rows = 0;
    }

    // Simulate decode of `n_gen` tokens after prompt completion (modifies mutable state + appends KV rows >= prefix_len).
    std::vector<int32_t> decode_tokens(int n_gen, bool simulate_cancel = false, bool simulate_vmm_fault = false) {
        std::vector<int32_t> out;
        if (simulate_vmm_fault) {
            try {
                vmm.ensure_committed(position + 1, /*inject_fault=*/true);
            } catch (const std::exception&) {
                usable = false;
                invalidate_same_slot(InvalidateReason::CancelledOrUnusable);
                return out;
            }
        }
        for (int i = 0; i < n_gen; ++i) {
            if (simulate_cancel && i == n_gen / 2) {
                last_cancelled = true;
                invalidate_same_slot(InvalidateReason::CancelledOrUnusable);
                return out;
            }
            const int32_t tok = committed_next;
            out.push_back(tok);
            eval_one_token(tok, /*speculative=*/false);
        }
        return out;
    }

    // Validate whether `same_slot` can be handed off BEFORE reset() for `toks` under `req`.
    InvalidateReason validate_pre_reset_handoff(const std::vector<int32_t>& toks,
                                                const RequestConfig& req) noexcept {
        if (!same_slot_opt_in || !snapshots_enabled || req.explicit_cache_file_load) {
            ++trace.miss_disabled_or_file;
            return InvalidateReason::CacheDisabledOrFileOverride;
        }
        if (req.forces_http_reset()) {
            ++trace.miss_explicit_r;
            return InvalidateReason::ExplicitResetR;
        }
        if (!usable || last_cancelled) {
            ++trace.miss_cancel_or_error;
            return InvalidateReason::CancelledOrUnusable;
        }
        if (checked_rows > 0) {
            ++trace.miss_cancel_or_error;
            return InvalidateReason::UncheckedSpeculativeRows;
        }
        if (req.sampling_active || req.json_active) {
            ++trace.miss_sampling_or_json;
            return InvalidateReason::SamplingOrJsonActive;
        }
        if (req.has_picture || tp_ranks != 1) {
            ++trace.miss_vision_or_tp;
            return InvalidateReason::VisionOrMultiRankUnsupported;
        }
        if (!same_slot.valid) {
            return InvalidateReason::AllocGenerationMismatch;
        }
        if (req.trusted_slot_binding != same_slot.trusted_slot_binding) {
            ++trace.miss_session_or_cfg;
            return InvalidateReason::SessionMismatch;
        }
        if (req.model_id != same_slot.model_id || req.adapter_id != same_slot.adapter_id ||
            req.arith_id != same_slot.arith_id || req.quality != same_slot.quality ||
            req.kv_quant != same_slot.kv_quant) {
            ++trace.miss_session_or_cfg;
            return InvalidateReason::ConfigMismatch;
        }
        if (vmm.alloc_generation != same_slot.alloc_generation || vmm.va_tags != same_slot.va_tags) {
            ++trace.miss_v_pitch_or_gen;
            return InvalidateReason::AllocGenerationMismatch;
        }
        if (vmm.current_pitch != same_slot.bound_v_pitch) {
            ++trace.miss_v_pitch_or_gen;
            return InvalidateReason::VPitchRelocated;
        }
        if (!vmm.all_16_planes_cover(same_slot.prefix_len)) {
            ++trace.miss_v_pitch_or_gen;
            return InvalidateReason::PlaneCountOrDigestMismatch;
        }
        // Exact prefix match check: toks must start with same_slot.mut.tokens (length == prefix_len).
        const size_t plen = same_slot.prefix_len;
        if (toks.size() < plen ||
            !std::equal(same_slot.mut.tokens.begin(), same_slot.mut.tokens.end(), toks.begin())) {
            ++trace.miss_mid_divergence;
            return InvalidateReason::MidPrefixDivergence;
        }
        // Verify all 16 live planes [0, plen) match captured integrity digests.
        const auto cur_digests = vmm.prefix_plane_digests(plen);
        if (cur_digests != same_slot.plane_digests) {
            ++trace.miss_digest_corrupt;
            return InvalidateReason::PlaneCountOrDigestMismatch;
        }
        return InvalidateReason::None;
    }

    // Pre-reset logical mutable-state restore on the SAME live 16-plane mapping (no release_vmm_kv()).
    void restore_mutable_on_live_kv(const SameSlotHandle& h) noexcept {
        const int old_pos = position;
        const int plen = static_cast<int>(h.prefix_len);
        // Clear any stale post-prefix rows [plen, old_pos) while preserving [0, plen) untouched.
        if (old_pos > plen) {
            vmm.clear_tail_rows(plen, old_pos);
        }
        position = plen;
        checked_rows = 0;
        live_tokens = h.mut.tokens;
        conv_state = h.mut.conv_state;
        swa_tail_digest = h.mut.swa_tail_digest;
        taps_digest = h.mut.taps_digest;
        logits_digest = h.mut.logits_digest;
        committed_next = h.mut.committed_next;
        usable = true;
    }

    // Portable full-snapshot capture (explicit file path or budget-admitted host snap; always retains all 16 full KV planes).
    PortableFullSnapshot capture_portable_full_snapshot(const std::vector<int32_t>& toks,
                                                        const RequestConfig& req,
                                                        uint64_t acct_pos) const {
        CHECK(usable && checked_rows == 0 && static_cast<size_t>(position) == toks.size());
        PortableFullSnapshot ps{};
        ps.valid = true;
        ps.model_id = req.model_id;
        ps.adapter_id = req.adapter_id;
        ps.arith_id = req.arith_id;
        ps.quality = req.quality;
        ps.kv_quant = req.kv_quant;
        ps.tokens = toks;
        ps.mut = {toks, conv_state, swa_tail_digest, taps_digest, committed_next, logits_digest,
                  mutable_only_bytes(acct_pos)};
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            ps.full_k[vi].assign(vmm.k_planes[vi].begin(),
                                 vmm.k_planes[vi].begin() + static_cast<std::ptrdiff_t>(toks.size() * kSimChannels));
            ps.full_v[vi].resize(toks.size() * kSimChannels);
            for (size_t ch = 0; ch < kSimChannels; ++ch) {
                for (size_t pos = 0; pos < toks.size(); ++pos) {
                    ps.full_v[vi][ch * toks.size() + pos] = vmm.v_planes[vi][ch * vmm.current_pitch + pos];
                }
            }
        }
        ps.total_bytes = portable_full_snapshot_bytes(acct_pos);
        return ps;
    }

    // Mirrors Inkling2Graph::restore_state() (inkling2_graph.hpp:3647): resets VMM, maps n rows,
    // and copies all 16 full-KV planes + mutable state back onto card.
    bool full_snap_matches(const std::vector<int32_t>& toks, const RequestConfig& req) const noexcept {
        if (!full_snap.valid || !snapshots_enabled || req.sampling_active || req.json_active ||
            req.has_picture || req.explicit_cache_file_load || tp_ranks != 1) {
            return false;
        }
        if (full_snap.model_id != req.model_id || full_snap.adapter_id != req.adapter_id ||
            full_snap.arith_id != req.arith_id || full_snap.quality != req.quality ||
            full_snap.kv_quant != req.kv_quant) {
            return false;
        }
        const size_t n = full_snap.tokens.size();
        return n > 0 && toks.size() >= n &&
               std::equal(full_snap.tokens.begin(), full_snap.tokens.end(), toks.begin());
    }

    void restore_portable_full_snapshot(const PortableFullSnapshot& ps) {
        const int n = static_cast<int>(ps.tokens.size());
        CHECK(n > 0);
        reset(InvalidateReason::ExplicitResetR);
        vmm.ensure_committed(n);
        for (int v = 0; v < kFullVisits; ++v) {
            const size_t vi = static_cast<size_t>(v);
            std::copy(ps.full_k[vi].begin(), ps.full_k[vi].end(), vmm.k_planes[vi].begin());
            for (size_t ch = 0; ch < kSimChannels; ++ch) {
                for (size_t pos = 0; pos < static_cast<size_t>(n); ++pos) {
                    vmm.v_planes[vi][ch * vmm.current_pitch + pos] =
                        ps.full_v[vi][ch * static_cast<size_t>(n) + pos];
                }
            }
        }
        position = n;
        checked_rows = 0;
        live_tokens = ps.tokens;
        conv_state = ps.mut.conv_state;
        swa_tail_digest = ps.mut.swa_tail_digest;
        taps_digest = ps.mut.taps_digest;
        logits_digest = ps.mut.logits_digest;
        committed_next = ps.mut.committed_next;
        usable = true;
    }

    // Full KP request execution (mirrors universal_server.py R/KP + b70_engine.cpp KP + inkling2_tu.cpp prefill).
    // `logical_pos_for_cap` lets us simulate 20K/32K/64K/120K byte accounting while running fast small token arrays on CPU.
    PrefillResult run_kp(const std::vector<int32_t>& toks,
                         const RequestConfig& req,
                         uint64_t logical_pos_for_cap = 0,
                         bool simulate_prefill_cancel = false,
                         bool force_post_reset_bug = false,
                         bool simulate_capture_oom = false) {
        PrefillResult res{};
        CHECK(!toks.empty());

        const bool effective_http_r = req.forces_http_reset();
        // 1. Explicit HTTP R (explicit_http_r OR nonempty http_session_id per universal_server.py:9619)
        //    executes reset() BEFORE KP.
        if (effective_http_r) {
            ++trace.miss_explicit_r;
            reset(InvalidateReason::ExplicitResetR);
            res.performed_full_reset = true;
            res.reason = InvalidateReason::ExplicitResetR;
        }

        // Buggy post-reset simulation (for #819 c1 negative control): calls reset() BEFORE checking same-slot.
        if (force_post_reset_bug && !res.performed_full_reset) {
            reset(InvalidateReason::ExplicitResetR);
            res.performed_full_reset = true;
        }

        // Sync active worker config to request (would occur at server/CLI config boundary).
        model_id = req.model_id;
        adapter_id = req.adapter_id;
        arith_id = req.arith_id;
        quality = req.quality;
        kv_quant = req.kv_quant;

        size_t done = 0;
        // 2. PRE-RESET same-slot prefix handoff seam (#819 c1): evaluated BEFORE reset()!
        if (!effective_http_r) {
            const InvalidateReason why = validate_pre_reset_handoff(toks, req);
            if (why == InvalidateReason::None) {
                const SameSlotHandle h = same_slot; // copy handle before mutating state
                restore_mutable_on_live_kv(h);
                done = h.prefix_len;
                res.used_same_slot = true;
                ++trace.eligible_hits;
                const uint64_t acct_pos = logical_pos_for_cap ? logical_pos_for_cap : static_cast<uint64_t>(done);
                trace.saved_host_copy_bytes += full_kv_bytes(acct_pos);
            } else {
                res.reason = why;
                // On miss, preserve today's full reset() + safe fallback!
                reset(why);
                res.performed_full_reset = true;
            }
        }

        // 2b. Existing portable full-host snapshot fallback (after reset(), mirroring NativeInklingEngine::prefill).
        if (done == 0 && full_snap_matches(toks, req)) {
            const PortableFullSnapshot ps = full_snap;
            restore_portable_full_snapshot(ps);
            done = ps.tokens.size();
            res.used_full_host_snap = true;
        }

        // 3. Evaluate remaining suffix [done, toks.size()).
        for (size_t i = done; i < toks.size(); ++i) {
            if (simulate_prefill_cancel && i == done + (toks.size() - done) / 2U) {
                last_cancelled = true;
                invalidate_same_slot(InvalidateReason::CancelledOrUnusable);
                res.restored = done;
                res.evaluated = i - done;
                res.next_tok = -1;
                res.reason = InvalidateReason::CancelledOrUnusable;
                return res;
            }
            eval_one_token(toks[i], /*speculative=*/false);
        }

        res.restored = done;
        res.evaluated = toks.size() - done;
        res.next_tok = committed_next;
        res.final_logits_digest = logits_digest;

        // 4. Prompt-end capture policy under INK_SNAP_MAX_MB (1024 MiB default) enforcing #815/#819 c2:
        //    - Portable full_snap and same_slot are MUTUALLY EXCLUSIVE (never double-retain both!).
        //    - Prefer portable full_snap whenever held_file_bytes + full_want <= snap_cap_bytes.
        //    - When full_snap exceeds cap, release any superseded full_snap BEFORE admitting same_slot.
        //    - Simulated capture OOM rolls back cleanly, preserving prior retained state within budget.
        const uint64_t acct_pos = logical_pos_for_cap ? logical_pos_for_cap : static_cast<uint64_t>(toks.size());
        const bool eligible_capture =
            snapshots_enabled && !req.sampling_active && !req.json_active &&
            !req.has_picture && tp_ranks == 1 && checked_rows == 0 && usable && !last_cancelled;

        if (eligible_capture && done < toks.size()) {
            const uint64_t full_want = portable_full_snapshot_bytes(acct_pos);
            if (full_want <= snap_cap_bytes && held_file_bytes <= snap_cap_bytes - full_want) {
                if (simulate_capture_oom) {
                    ++capture_oom_rollbacks;
                } else {
                    // Prefer portable full snapshot; release same_slot so combined retention never exceeds cap.
                    same_slot = {};
                    full_snap = capture_portable_full_snapshot(toks, req, acct_pos);
                }
            } else {
                ++full_snap_skipped;
                if (same_slot_opt_in) {
                    const uint64_t mut_want = mutable_only_bytes(acct_pos);
                    if (mut_want <= snap_cap_bytes && held_file_bytes <= snap_cap_bytes - mut_want) {
                        if (simulate_capture_oom) {
                            ++capture_oom_rollbacks;
                        } else {
                            // Release any superseded full_snap BEFORE admitting same_slot (#819 c2 aggregate cap).
                            full_snap = {};
                            SameSlotHandle h{};
                            h.valid = true;
                            h.alloc_generation = vmm.alloc_generation;
                            h.bound_v_pitch = vmm.current_pitch;
                            h.prefix_len = toks.size();
                            h.model_id = req.model_id;
                            h.adapter_id = req.adapter_id;
                            h.arith_id = req.arith_id;
                            h.quality = req.quality;
                            h.kv_quant = req.kv_quant;
                            h.trusted_slot_binding = req.trusted_slot_binding;
                            h.va_tags = vmm.va_tags;
                            h.plane_digests = vmm.prefix_plane_digests(toks.size());
                            h.mut = {toks, conv_state, swa_tail_digest, taps_digest, committed_next, logits_digest, mut_want};
                            same_slot = std::move(h);
                            ++same_slot_captured;
                        }
                    } else {
                        ++same_slot_skipped_cap;
                        invalidate_same_slot(InvalidateReason::CapExceeded);
                        if (full_snap.valid &&
                            (full_snap.total_bytes > snap_cap_bytes ||
                             held_file_bytes > snap_cap_bytes - full_snap.total_bytes)) {
                            full_snap = {};
                        }
                    }
                }
            }
            // Aggregate #815 / #819 c2 invariant: never both retained, and held + retained <= cap.
            CHECK(!(full_snap.valid && same_slot.valid));
            CHECK(held_file_bytes <= snap_cap_bytes);
            CHECK(retained_host_bytes() <= snap_cap_bytes - held_file_bytes);
        }
        return res;
    }
};

std::vector<int32_t> make_seq(size_t n, int32_t start = 100) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), start);
    return v;
}

// Reference cold evaluation for exact parity verification.
PrefillResult cold_reference(const std::vector<int32_t>& toks, const RequestConfig& req = {}) {
    SimInklingWorker ref(256);
    ref.same_slot_opt_in = false;
    ref.snapshots_enabled = false;
    return ref.run_kp(toks, req);
}

// ---------------------------------------------------------------------------
// Test 1: Exact #819 byte math (32 KiB/pos full KV vs ~239 MiB mutable residual)
//         and 1 GiB INK_SNAP_MAX_MB admission at 32K / 64K / 120K.
// ---------------------------------------------------------------------------
void test_geometry_and_1gib_cap_math() {
    static_assert(kApplications == kSwaVisits + kFullVisits, "48 visits = 40 SWA + 8 full");
    static_assert(kFullKvBytesPerPos == 32ULL * kKiB, "Inkling full KV must be exactly 32 KiB/pos");
    struct Row { uint64_t pos; double exp_full_mib; double exp_res_mib; };
    const std::array<Row, 3> rows = {{
        {31680ULL, 1229.0, 239.0},
        {63740ULL, 2231.0, 239.1},
        {120184ULL, 3995.1, 239.4},
    }};
    for (const auto& r : rows) {
        const uint64_t fkv = full_kv_bytes(r.pos);
        const uint64_t mut = mutable_only_bytes(r.pos);
        const uint64_t tot = portable_full_snapshot_bytes(r.pos);
        const double tot_mib = static_cast<double>(tot) / static_cast<double>(kMiB);
        const double res_mib = static_cast<double>(mut) / static_cast<double>(kMiB);
        CHECK(fkv == r.pos * 32ULL * kKiB);
        // Full portable snapshot exceeds 1024 MiB cap at all 3 depths, matching the 9 skipped rows in #819.
        CHECK(tot > kDefaultInkSnapCapBytes);
        CHECK(tot_mib > r.exp_full_mib - 2.0 && tot_mib < r.exp_full_mib + 2.0);
        // Mutable-only checkpoint stays ~239-240 MiB (well within 1024 MiB cap even at 120K!).
        CHECK(mut <= kDefaultInkSnapCapBytes);
        CHECK(res_mib > r.exp_res_mib - 1.0 && res_mib < r.exp_res_mib + 1.0);
    }

    // #815 budget accounting: if held_file_bytes leaves < 240 MiB under 1024 MiB cap, same-slot MUST be skipped!
    SimInklingWorker w(256);
    w.held_file_bytes = 850ULL * kMiB; // only 174 MiB free under 1024 MiB cap
    const auto t1 = make_seq(32);
    const auto r1 = w.run_kp(t1, {}, /*logical_pos_for_cap=*/63740ULL);
    CHECK(r1.restored == 0 && r1.evaluated == 32);
    CHECK(w.full_snap_skipped == 1);
    CHECK(w.same_slot_skipped_cap == 1);
    CHECK(!w.same_slot.valid);
    std::printf("[PASS] geometry_and_1gib_cap_math (32K/64K/120K ~239 MiB residual + #815 held cap)\n");
}

// ---------------------------------------------------------------------------
// Test 2: #819 c1 discriminator — post-reset release_vmm_kv() destroys all 16 planes
//         and invalidates stale VA aliases even if physical page count / VA looks unchanged.
// ---------------------------------------------------------------------------
void test_c1_discriminator_post_reset_release_invalidates() {
    SimInklingWorker w(256);
    const auto t1 = make_seq(32);
    const auto r1 = w.run_kp(t1, {}, /*logical_pos_for_cap=*/63740ULL);
    CHECK(r1.restored == 0 && w.same_slot.valid && w.full_snap_skipped == 1);
    const auto va_before = w.vmm.va_tags;
    const uint64_t gen_before = w.vmm.alloc_generation;
    const uint64_t phys_before = w.vmm.physical_pages_created;

    // Simulate today's reset() -> release_vmm_kv() path.
    w.reset(InvalidateReason::ExplicitResetR);
    CHECK(w.vmm.committed_pos == 0);
    for (size_t s : w.vmm.strides) CHECK(s == 0);
    CHECK(w.vmm.alloc_generation == gen_before + 1);
    CHECK(w.vmm.va_tags == va_before); // same VA base, but alloc_generation incremented!
    CHECK(w.vmm.physical_pages_created == phys_before);
    CHECK(!w.same_slot.valid);

    // Re-growing pages at the same VA zeroes newly exposed bytes (#379), so old KV content is gone.
    w.vmm.ensure_committed(32);
    for (int v = 0; v < kFullVisits; ++v) {
        for (uint16_t val : w.vmm.k_planes[static_cast<size_t>(v)]) CHECK(val == 0U);
        for (uint16_t val : w.vmm.v_planes[static_cast<size_t>(v)]) CHECK(val == 0U);
    }
    std::printf("[PASS] c1_discriminator_post_reset_release_invalidates (16 planes cleared, gen++)\n");
}

// ---------------------------------------------------------------------------
// Test 3: Rolling T1 -> decode -> T2 -> decode -> T3 under 1 GiB cap (64K/120K accounting)
//         with bit-exact parity against cold reference!
// ---------------------------------------------------------------------------
void test_pre_reset_t1_t2_t3_rolling_agent_reuse() {
    SimInklingWorker w(256);
    const RequestConfig cfg{};

    // T1: 36-token prompt (inside pitch=64 so +8 decode tokens stay in-pitch; accounting as 63,740 pos > 1 GiB cap).
    const auto t1 = make_seq(36, 100);
    const auto ref1 = cold_reference(t1, cfg);
    const auto r1 = w.run_kp(t1, cfg, /*logical_pos_for_cap=*/63740ULL);
    CHECK(r1.restored == 0 && r1.evaluated == 36 && !r1.used_same_slot);
    CHECK(r1.next_tok == ref1.next_tok && r1.final_logits_digest == ref1.final_logits_digest);
    CHECK(w.full_snap_skipped == 1 && w.same_slot_captured == 1 && w.same_slot.valid);

    // T1 decode: generate 8 tokens (live_tokens now has 44 tokens, pitch stays 64 -> no pitch bump).
    const auto gen1 = w.decode_tokens(8);
    CHECK(gen1.size() == 8 && w.position == 44);

    // T2: extends T1's prompt with 12 new user/tool tokens (diverges from T1's generated tokens!).
    auto t2 = t1;
    for (int i = 0; i < 12; ++i) t2.push_back(5000 + i);
    const auto ref2 = cold_reference(t2, cfg);
    const auto r2 = w.run_kp(t2, cfg, /*logical_pos_for_cap=*/63740ULL);
    CHECK(r2.used_same_slot && !r2.performed_full_reset);
    CHECK(r2.restored == 36 && r2.evaluated == 12);
    CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    CHECK(w.trace.eligible_hits == 1);
    CHECK(w.trace.saved_host_copy_bytes == full_kv_bytes(63740ULL));

    // T2 decode: generate 6 tokens -> position 54 (still pitch 64).
    const auto gen2 = w.decode_tokens(6);
    CHECK(gen2.size() == 6 && w.position == 54);

    // T3: extends T2's prompt with 10 more tokens -> 58 tokens (accounting as 120,184 positions).
    auto t3 = t2;
    for (int i = 0; i < 10; ++i) t3.push_back(7000 + i);
    const auto ref3 = cold_reference(t3, cfg);
    const auto r3 = w.run_kp(t3, cfg, /*logical_pos_for_cap=*/120184ULL);
    CHECK(r3.used_same_slot && !r3.performed_full_reset);
    CHECK(r3.restored == 48 && r3.evaluated == 10);
    CHECK(r3.next_tok == ref3.next_tok && r3.final_logits_digest == ref3.final_logits_digest);
    CHECK(w.trace.eligible_hits == 2);
    CHECK(w.full_snap_skipped == 3 && w.same_slot_captured == 3);
    std::printf("[PASS] pre_reset_t1_t2_t3_rolling_agent_reuse (bit-exact cold parity under 1 GiB cap)\n");
}

// ---------------------------------------------------------------------------
// Test 4: Exact match (0 eval), strict extension, and mid-prefix divergence (fail-closed reset).
// ---------------------------------------------------------------------------
void test_exact_match_extension_and_mid_prefix_divergence() {
    SimInklingWorker w(256);
    const auto t1 = make_seq(36, 200);
    const auto ref1 = cold_reference(t1);
    const auto r1 = w.run_kp(t1, {}, 31680ULL);
    CHECK(r1.restored == 0 && r1.evaluated == 36);
    (void)w.decode_tokens(4);

    // Exact match replay (e.g. retry of identical prompt): 36 restored, 0 evaluated, exact next_tok!
    const auto r_exact = w.run_kp(t1, {}, 31680ULL);
    CHECK(r_exact.used_same_slot && r_exact.restored == 36 && r_exact.evaluated == 0);
    CHECK(r_exact.next_tok == ref1.next_tok && r_exact.final_logits_digest == ref1.final_logits_digest);

    // Mid-prefix divergence (shares first 20 of 36 tokens, differs at token 20):
    // Cannot rewind recurrent SWA/conv/taps to position 20 -> MUST miss & full reset!
    auto t_div = t1;
    t_div[20] = 99999;
    const auto ref_div = cold_reference(t_div);
    const auto r_div = w.run_kp(t_div, {}, 31680ULL);
    CHECK(!r_div.used_same_slot && r_div.performed_full_reset);
    CHECK(r_div.reason == InvalidateReason::MidPrefixDivergence);
    CHECK(r_div.restored == 0 && r_div.evaluated == 36);
    CHECK(r_div.next_tok == ref_div.next_tok && r_div.final_logits_digest == ref_div.final_logits_digest);
    CHECK(w.trace.miss_mid_divergence == 1);

    // Shorter prefix (length 16 < 32): also mid-prefix -> MUST miss & full reset!
    const std::vector<int32_t> t_short(t_div.begin(), t_div.begin() + 16);
    const auto ref_short = cold_reference(t_short);
    const auto r_short = w.run_kp(t_short, {}, 31680ULL);
    CHECK(!r_short.used_same_slot && r_short.performed_full_reset);
    CHECK(r_short.reason == InvalidateReason::MidPrefixDivergence);
    CHECK(r_short.restored == 0 && r_short.evaluated == 16);
    CHECK(r_short.next_tok == ref_short.next_tok);
    std::printf("[PASS] exact_match_extension_and_mid_prefix_divergence (exact=0 eval, div=fail-closed reset)\n");
}

// ---------------------------------------------------------------------------
// Test 5: V-pitch relocation during decode/growth — strict invalidation by default,
//         bit-exact relocation when rebound, and rollback invalidation on VMM fault (#379).
// ---------------------------------------------------------------------------
void test_v_pitch_relocation_and_growth_fault_rollback() {
    // (a) Strict default: crossing pitch boundary 64 -> 128 during T1 decode invalidates handle!
    {
        SimInklingWorker w(256);
        w.allow_v_pitch_rebind_on_growth = false;
        const auto t1 = make_seq(60, 300); // pitch = 64
        (void)w.run_kp(t1, {}, 63740ULL);
        CHECK(w.vmm.current_pitch == 64 && w.same_slot.valid && w.same_slot.bound_v_pitch == 64);
        // Decode 8 tokens -> pos 68 crosses pitch 64 -> 128!
        (void)w.decode_tokens(8);
        CHECK(w.vmm.current_pitch == 128);
        CHECK(!w.same_slot.valid); // invalidated immediately on V pitch relocation!

        auto t2 = t1;
        t2.push_back(8001);
        const auto ref2 = cold_reference(t2);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }

    // (b) Explicit stale bound_v_pitch mismatch check inside validate_pre_reset_handoff:
    {
        SimInklingWorker w(256);
        const auto t1 = make_seq(32, 310);
        (void)w.run_kp(t1, {}, 63740ULL);
        w.same_slot.bound_v_pitch = 9999; // tampered/stale pitch
        auto t2 = t1;
        t2.push_back(8002);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.reason == InvalidateReason::VPitchRelocated);
    }

    // (c) Rebound after atomic high-to-low V relocation preserves bit-exact parity at [0, 60)!
    {
        SimInklingWorker w(256);
        w.allow_v_pitch_rebind_on_growth = true;
        const auto t1 = make_seq(60, 320); // pitch = 64
        (void)w.run_kp(t1, {}, 63740ULL);
        CHECK(w.vmm.current_pitch == 64);
        (void)w.decode_tokens(8); // pitch 64 -> 128 via disjoint high-to-low band copy
        CHECK(w.vmm.current_pitch == 128 && w.same_slot.valid && w.same_slot.bound_v_pitch == 128);
        auto t2 = t1;
        t2.push_back(8003);
        const auto ref2 = cold_reference(t2);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(r2.used_same_slot && r2.restored == 60 && r2.evaluated == 1);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }

    // (d) Injected VMM growth fault (#379 rollback) leaves usable=false and invalidates handle!
    {
        SimInklingWorker w(256);
        const auto t1 = make_seq(64, 330);
        (void)w.run_kp(t1, {}, 63740ULL);
        CHECK(w.same_slot.valid);
        const auto gen_out = w.decode_tokens(4, /*simulate_cancel=*/false, /*simulate_vmm_fault=*/true);
        CHECK(gen_out.empty() && !w.usable && !w.same_slot.valid);
        auto t2 = t1;
        t2.push_back(8004);
        const auto ref2 = cold_reference(t2);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset && r2.reason == InvalidateReason::CancelledOrUnusable);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }
    std::printf("[PASS] v_pitch_relocation_and_growth_fault_rollback (strict, rebound, and #379 fault)\n");
}

// ---------------------------------------------------------------------------
// Test 6: Explicit HTTP R and full security / isolation fail-closed matrix (A->B->A,
//         model/adapter/arith/quality/kv_quant, sampling/JSON, vision, TP>1, disabled, file load).
// ---------------------------------------------------------------------------
void test_security_isolation_and_explicit_http_r_matrix() {
    const auto t1 = make_seq(32, 400);
    auto t2 = t1;
    t2.push_back(9001);
    const auto ref2 = cold_reference(t2);

    // 6a. Explicit HTTP R forces reset BEFORE KP (never aliases across R).
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        RequestConfig cfg_r{};
        cfg_r.explicit_http_r = true;
        const auto r2 = w.run_kp(t2, cfg_r, 63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset && r2.reason == InvalidateReason::ExplicitResetR);
        CHECK(r2.next_tok == ref2.next_tok);
    }

    // 6b. Hypothetical trusted_slot_binding A -> B -> A (plain HTTP without session_id):
    //     B MUST miss & invalidate A, so returning A MUST also miss!
    {
        SimInklingWorker w(256);
        RequestConfig cfg_a{}; cfg_a.trusted_slot_binding = "slot-A";
        RequestConfig cfg_b{}; cfg_b.trusted_slot_binding = "slot-B";
        (void)w.run_kp(t1, cfg_a, 63740ULL);
        CHECK(w.same_slot.valid && w.same_slot.trusted_slot_binding == "slot-A");

        const auto rb = w.run_kp(t2, cfg_b, 63740ULL);
        CHECK(!rb.used_same_slot && rb.performed_full_reset && rb.reason == InvalidateReason::SessionMismatch);
        CHECK(w.same_slot.valid && w.same_slot.trusted_slot_binding == "slot-B");

        const auto ra2 = w.run_kp(t2, cfg_a, 63740ULL);
        CHECK(!ra2.used_same_slot && ra2.performed_full_reset && ra2.reason == InvalidateReason::SessionMismatch);
        CHECK(ra2.next_tok == ref2.next_tok);
    }

    // 6c. Config/mode/quant/sampling/JSON/vision/TP/disabled/file-load fail-closed table.
    struct Case {
        const char* name;
        RequestConfig req;
        int tp_ranks;
        bool snap_en;
        InvalidateReason expected;
    };
    std::vector<Case> cases;
    {
        RequestConfig c{}; c.model_id = 0xDEADBEEFULL;
        cases.push_back({"model_id", c, 1, true, InvalidateReason::ConfigMismatch});
    }
    {
        RequestConfig c{}; c.adapter_id = 42;
        cases.push_back({"adapter_id", c, 1, true, InvalidateReason::ConfigMismatch});
    }
    {
        RequestConfig c{}; c.arith_id = 0x9999ULL;
        cases.push_back({"arith_id", c, 1, true, InvalidateReason::ConfigMismatch});
    }
    {
        RequestConfig c{}; c.quality = QualityMode::Lossless;
        cases.push_back({"quality_lossless", c, 1, true, InvalidateReason::ConfigMismatch});
    }
    {
        RequestConfig c{}; c.kv_quant = KvQuant::Q8_0;
        cases.push_back({"kv_q8_0", c, 1, true, InvalidateReason::ConfigMismatch});
    }
    {
        RequestConfig c{}; c.sampling_active = true;
        cases.push_back({"sampling", c, 1, true, InvalidateReason::SamplingOrJsonActive});
    }
    {
        RequestConfig c{}; c.json_active = true;
        cases.push_back({"json_schema", c, 1, true, InvalidateReason::SamplingOrJsonActive});
    }
    {
        RequestConfig c{}; c.has_picture = true;
        cases.push_back({"vision_picture", c, 1, true, InvalidateReason::VisionOrMultiRankUnsupported});
    }
    {
        RequestConfig c{};
        cases.push_back({"tp2_multirank", c, 2, true, InvalidateReason::VisionOrMultiRankUnsupported});
    }
    {
        RequestConfig c{};
        cases.push_back({"snapshots_disabled", c, 1, false, InvalidateReason::CacheDisabledOrFileOverride});
    }
    {
        RequestConfig c{}; c.explicit_cache_file_load = true;
        cases.push_back({"explicit_file_load", c, 1, true, InvalidateReason::CacheDisabledOrFileOverride});
    }

    for (const auto& cs : cases) {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        CHECK(w.same_slot.valid);
        w.tp_ranks = cs.tp_ranks;
        w.snapshots_enabled = cs.snap_en;
        const auto r = w.run_kp(t2, cs.req, 63740ULL);
        CHECK(!r.used_same_slot && r.performed_full_reset);
        CHECK(r.reason == cs.expected);
        CHECK(r.restored == 0 && r.evaluated == t2.size());
        CHECK(r.next_tok == ref2.next_tok);
    }
    std::printf("[PASS] security_isolation_and_explicit_http_r_matrix (R, A->B->A, and 11 fail-closed modes)\n");
}

// ---------------------------------------------------------------------------
// Test 7: Speculative DFlash-2 unchecked rows, partial rejection, rollback into prefix,
//         and prefill/decode cancellation cleanup.
// ---------------------------------------------------------------------------
void test_speculative_unchecked_rows_and_cancellation() {
    const auto t1 = make_seq(36, 500);
    auto t2 = t1;
    t2.push_back(9100);
    const auto ref2 = cold_reference(t2);

    // 7a. Unchecked speculative rows (checked_rows > 0) MUST NOT be borrowed!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        w.eval_one_token(123, /*speculative=*/true);
        w.eval_one_token(124, /*speculative=*/true);
        CHECK(w.checked_rows == 2 && w.position == 38);
        const auto r_un = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r_un.used_same_slot && r_un.reason == InvalidateReason::UncheckedSpeculativeRows);
        CHECK(r_un.next_tok == ref2.next_tok);
    }

    // 7b. Partial rejection above prefix_len (36 + 4 draft -> accept 2, reject 2 -> pos 38 >= 36):
    //     committed prefix [0, 36) remains untouched and reusable!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        for (int i = 0; i < 4; ++i) w.eval_one_token(200 + i, /*speculative=*/true);
        w.accept_or_rollback_speculative(2);
        CHECK(w.checked_rows == 0 && w.position == 38 && w.same_slot.valid);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(r2.used_same_slot && r2.restored == 36 && r2.evaluated == 1);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }

    // 7c. Rollback into prefix (new_pos < prefix_len) MUST invalidate same_slot!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        w.checked_rows = 4; // simulate rollback reaching back into [0, 36)
        w.accept_or_rollback_speculative(0);
        CHECK(w.position == 32 && !w.same_slot.valid);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset);
    }

    // 7d. Decode cancellation and prefill cancellation both invalidate handle cleanly!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        (void)w.decode_tokens(6, /*simulate_cancel=*/true);
        CHECK(w.last_cancelled && !w.same_slot.valid);
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset && r2.reason == InvalidateReason::CancelledOrUnusable);
        CHECK(r2.next_tok == ref2.next_tok);

        auto t3 = t2;
        for (int i = 0; i < 6; ++i) t3.push_back(9150 + i);
        const auto ref3 = cold_reference(t3);
        const auto rc = w.run_kp(t3, {}, 63740ULL, /*simulate_prefill_cancel=*/true);
        CHECK(rc.next_tok == -1 && rc.reason == InvalidateReason::CancelledOrUnusable && !w.same_slot.valid);
        const auto r_after = w.run_kp(t3, {}, 63740ULL);
        CHECK(!r_after.used_same_slot && r_after.performed_full_reset);
        CHECK(r_after.next_tok == ref3.next_tok && r_after.final_logits_digest == ref3.final_logits_digest);
    }
    std::printf("[PASS] speculative_unchecked_rows_and_cancellation (draft accept/reject + cancel)\n");
}

// ---------------------------------------------------------------------------
// Test 8: Stale VA address reuse, plane corruption detection, negative mutation
//         (post-reset bug drops hits 100% -> 0%), and portable snapshot format invariance.
// ---------------------------------------------------------------------------
void test_stale_va_corruption_negative_mutation_and_portable_invariance() {
    const auto t1 = make_seq(36, 600);
    auto t2 = t1;
    t2.push_back(9200);
    const auto ref2 = cold_reference(t2);

    // 8a. Stale VA reuse: release_vmm_kv() bumps alloc_generation even with identical va_tags -> MUST fail closed!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        const SameSlotHandle stale = w.same_slot;
        w.vmm.release_vmm_kv();
        w.vmm.ensure_committed(36);
        CHECK(w.vmm.va_tags == stale.va_tags); // same VA
        CHECK(w.vmm.alloc_generation != stale.alloc_generation);
        w.same_slot = stale; // attempt to present stale handle after release
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.reason == InvalidateReason::AllocGenerationMismatch);
        CHECK(r2.next_tok == ref2.next_tok);
    }

    // 8b. Single-element corruption in any of the 16 live planes [0, 36) is caught fail-closed!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, 63740ULL);
        w.vmm.v_planes[7][15U * w.vmm.current_pitch + 35U] ^= 0x0001U; // flip 1 bit in plane 15 (V7)
        const auto r2 = w.run_kp(t2, {}, 63740ULL);
        CHECK(!r2.used_same_slot && r2.reason == InvalidateReason::PlaneCountOrDigestMismatch);
        CHECK(w.trace.miss_digest_corrupt == 1);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }

    // 8c. Negative mutation (#819 c1): calling reset() BEFORE pre-reset observation drops T2 warm hit 36 -> 0!
    {
        SimInklingWorker w_good(256), w_bad(256);
        (void)w_good.run_kp(t1, {}, 63740ULL);
        (void)w_bad.run_kp(t1, {}, 63740ULL);
        (void)w_good.decode_tokens(4);
        (void)w_bad.decode_tokens(4);

        const auto rg = w_good.run_kp(t2, {}, 63740ULL, false, /*force_post_reset_bug=*/false);
        const auto rb = w_bad.run_kp(t2, {}, 63740ULL, false, /*force_post_reset_bug=*/true);
        CHECK(rg.used_same_slot && rg.restored == 36 && rg.evaluated == 1);
        CHECK(!rb.used_same_slot && rb.restored == 0 && rb.evaluated == 37);
        CHECK(rg.next_tok == rb.next_tok && rg.final_logits_digest == rb.final_logits_digest);
    }

    // 8d. Portable full-snapshot format remains 100% intact (all 8 K + 8 V planes captured when within cap,
    //     mutually exclusive with same_slot so combined retained bytes never exceed cap).
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, /*logical_pos_for_cap=*/36ULL); // 36 pos fits well under 1024 MiB cap
        CHECK(w.full_snap.valid && !w.same_slot.valid && w.full_snap.tokens == t1);
        CHECK(w.full_snap.total_bytes == portable_full_snapshot_bytes(36ULL));
        CHECK(w.retained_host_bytes() == w.full_snap.total_bytes);
        for (int v = 0; v < kFullVisits; ++v) {
            CHECK(w.full_snap.full_k[static_cast<size_t>(v)].size() == 36U * kSimChannels);
            CHECK(w.full_snap.full_v[static_cast<size_t>(v)].size() == 36U * kSimChannels);
        }
    }
    std::printf("[PASS] stale_va_corruption_negative_mutation_and_portable_invariance\n");
}

// ---------------------------------------------------------------------------
// Test 9 (#819 c2): Aggregate #815 cap & mutual exclusivity at logical 20K
//         (full 863.96 MiB + mut 238.96 MiB = 1,102.91 MiB > 1,024 MiB),
//         actual portable full-host snapshot fallback restore (used_full_host_snap),
//         small->64K full->mutable transition, held-file cap, capture-OOM rollback,
//         and actual HTTP session_id auto-forcing R (universal_server.py:9619).
// ---------------------------------------------------------------------------
void test_819c2_aggregate_cap_20k_portable_fallback_and_http_session_r() {
    // 9a. Logical 20,000 positions: each individually fits 1,024 MiB, combined exceeds 1,024 MiB!
    const uint64_t full_20k = portable_full_snapshot_bytes(20000ULL);
    const uint64_t mut_20k = mutable_only_bytes(20000ULL);
    CHECK(full_20k <= kDefaultInkSnapCapBytes);
    CHECK(mut_20k <= kDefaultInkSnapCapBytes);
    CHECK(full_20k + mut_20k > kDefaultInkSnapCapBytes); // ~1,102.91 MiB > 1,024 MiB

    const auto t1 = make_seq(36, 700);
    auto t2 = t1;
    for (int i = 0; i < 8; ++i) t2.push_back(9300 + i);
    auto t3 = t2;
    for (int i = 0; i < 8; ++i) t3.push_back(9400 + i);
    const auto ref1 = cold_reference(t1);
    const auto ref2 = cold_reference(t2);
    const auto ref3 = cold_reference(t3);

    // 9b. Prefer portable full_snap at 20K (mutually exclusive with same_slot) AND actually restore
    //     from full_snap on T2 (even after explicit HTTP R!), proving real full-host fallback!
    {
        SimInklingWorker w(256);
        const auto r1 = w.run_kp(t1, {}, /*logical_pos_for_cap=*/20000ULL);
        CHECK(r1.restored == 0 && r1.evaluated == 36 && r1.next_tok == ref1.next_tok);
        CHECK(w.full_snap.valid && !w.same_slot.valid);
        CHECK(w.retained_host_bytes() == full_20k && w.retained_host_bytes() <= kDefaultInkSnapCapBytes);

        (void)w.decode_tokens(4);

        // T2 arrives (even with explicit_http_r=true): portable full_snap restores all 16 full KV planes!
        RequestConfig cfg_r{};
        cfg_r.explicit_http_r = true;
        const auto r2 = w.run_kp(t2, cfg_r, /*logical_pos_for_cap=*/20000ULL);
        CHECK(r2.used_full_host_snap && !r2.used_same_slot);
        CHECK(r2.restored == 36 && r2.evaluated == 8);
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
        CHECK(w.full_snap.valid && !w.same_slot.valid && w.full_snap.tokens == t2);

        // 9c. Small (20K full_snap) -> 64K transition: superseded full_snap MUST be released BEFORE
        //     admitting same_slot so combined retained bytes NEVER exceed 1,024 MiB!
        const auto r3 = w.run_kp(t3, {}, /*logical_pos_for_cap=*/63740ULL);
        // On T3 entry, full_snap (t2, 44 tokens) is still valid and restores 44 tokens!
        CHECK(r3.used_full_host_snap && !r3.used_same_slot && r3.restored == 44 && r3.evaluated == 8);
        CHECK(r3.next_tok == ref3.next_tok && r3.final_logits_digest == ref3.final_logits_digest);
        // At T3 prompt-end (64K > 1 GiB cap), full_snap is released and replaced by same_slot (~239 MiB)!
        CHECK(!w.full_snap.valid && w.same_slot.valid);
        CHECK(w.retained_host_bytes() == mutable_only_bytes(63740ULL));
        CHECK(w.retained_host_bytes() <= kDefaultInkSnapCapBytes);

        // Subsequent 64K warm turn (T4) now hits same_slot directly with bit-exact parity!
        (void)w.decode_tokens(4);
        auto t4 = t3;
        t4.push_back(9500);
        const auto ref4 = cold_reference(t4);
        const auto r4 = w.run_kp(t4, {}, /*logical_pos_for_cap=*/63740ULL);
        CHECK(r4.used_same_slot && !r4.used_full_host_snap && !r4.performed_full_reset);
        CHECK(r4.restored == t3.size() && r4.evaluated == 1);
        CHECK(r4.next_tok == ref4.next_tok && r4.final_logits_digest == ref4.final_logits_digest);
    }

    // 9d. Held-file inclusion (#815): 200 MiB held file leaves 824 MiB free -> 20K full (863.96 MiB)
    //     does NOT fit, so full_snap is skipped and same_slot (238.96 MiB <= 824 MiB) is cleanly admitted!
    {
        SimInklingWorker w(256);
        w.held_file_bytes = 200ULL * kMiB;
        (void)w.run_kp(t1, {}, /*logical_pos_for_cap=*/20000ULL);
        CHECK(!w.full_snap.valid && w.same_slot.valid);
        CHECK(w.full_snap_skipped == 1 && w.same_slot_captured == 1);
        CHECK(w.retained_host_bytes() + w.held_file_bytes <= kDefaultInkSnapCapBytes);
    }

    // 9e. Failed capture OOM rollback: preserves prior valid full_snap without exceeding cap or losing it!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, /*logical_pos_for_cap=*/20000ULL);
        CHECK(w.full_snap.valid && w.full_snap.tokens == t1);
        // Attempt 64K capture with simulated OOM: rollback leaves prior full_snap intact & valid!
        const auto r2 = w.run_kp(t2, {}, /*logical_pos_for_cap=*/63740ULL, false, false, /*simulate_capture_oom=*/true);
        CHECK(r2.used_full_host_snap && r2.restored == 36 && r2.evaluated == 8);
        CHECK(r2.next_tok == ref2.next_tok);
        CHECK(w.capture_oom_rollbacks == 1);
        CHECK(w.full_snap.valid && !w.same_slot.valid && w.full_snap.tokens == t1);
        CHECK(w.retained_host_bytes() <= kDefaultInkSnapCapBytes);
    }

    // 9f. Actual HTTP API `http_session_id` (nonempty, even with explicit_http_r=false) automatically
    //     forces `R` BEFORE `KP` per universal_server.py:9619 — never aliases same_slot!
    {
        SimInklingWorker w(256);
        (void)w.run_kp(t1, {}, /*logical_pos_for_cap=*/63740ULL);
        CHECK(w.same_slot.valid);

        RequestConfig api_sess_req{};
        api_sess_req.http_session_id = "api-session-123";
        api_sess_req.explicit_http_r = false; // server derives R from nonempty http_session_id!
        CHECK(api_sess_req.forces_http_reset());
        const auto r2 = w.run_kp(t2, api_sess_req, /*logical_pos_for_cap=*/63740ULL);
        CHECK(!r2.used_same_slot && r2.performed_full_reset && r2.reason == InvalidateReason::ExplicitResetR);
        CHECK(r2.restored == 0 && r2.evaluated == t2.size());
        CHECK(r2.next_tok == ref2.next_tok && r2.final_logits_digest == ref2.final_logits_digest);
    }
    std::printf("[PASS] 819c2_aggregate_cap_20k_portable_fallback_and_http_session_r\n");
}

} // namespace

int main() {
    test_geometry_and_1gib_cap_math();
    test_c1_discriminator_post_reset_release_invalidates();
    test_pre_reset_t1_t2_t3_rolling_agent_reuse();
    test_exact_match_extension_and_mid_prefix_divergence();
    test_v_pitch_relocation_and_growth_fault_rollback();
    test_security_isolation_and_explicit_http_r_matrix();
    test_speculative_unchecked_rows_and_cancellation();
    test_stale_va_corruption_negative_mutation_and_portable_invariance();
    test_819c2_aggregate_cap_20k_portable_fallback_and_http_session_r();
    std::printf("ALL ISSUE #819 INKLING SAME-SLOT PREFIX REUSE CPU ORACLE CHECKS PASSED (%d checks, 0 failures)\n",
                g_checks_passed);
    return 0;
}
