// Phase 1A wide multi-sequence admission and workspace planning. Host-only: no SYCL types or device allocations.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef INK_WIDE_MULTI
#include <cstddef>
#include <cstdlib>
#include <array>
#include <exception>
#include <utility>
#include <vector>
#include "moe_wide_plan.hpp"
#include "xmx_dense_wide_plan.hpp"
#endif

namespace ink::multi {

inline constexpr int MAX_SEQS = 32;
inline constexpr int SB_MAX = 8;

inline void validate_slot_count(int n_seqs) {
    if (n_seqs < 1 || n_seqs > MAX_SEQS)
        throw std::runtime_error("multi: INK_SEQS must be in 1.." + std::to_string(MAX_SEQS));
}

inline void validate_admission(int n_seqs, int ubatch) {
    validate_slot_count(n_seqs);
    if (ubatch < 1) throw std::runtime_error("multi: the forward row count must be positive");
}

// Validate the shared-step contract before any descriptor is written. past(s) is the occupied position count of slot s.
template <class Past>
inline void validate_rows(const int *seq, int n, int n_seqs, int ubatch, int capacity, bool have_descriptors, Past &&past) {
    validate_admission(n_seqs, ubatch);
    if (n < 1 || n > n_seqs || n > ubatch || !have_descriptors)
        throw std::runtime_error("step_rows: rows must satisfy 1 <= n <= INK_SEQS and n <= INK_UBATCH");
    if (!seq) throw std::runtime_error("step_rows: missing sequence rows");
    for (int t = 0; t < n; ++t) {
        if (seq[t] < 0 || seq[t] >= n_seqs) throw std::runtime_error("step_rows: no sequence " + std::to_string(seq[t]));
        for (int u = 0; u < t; ++u)
            if (seq[u] == seq[t]) throw std::runtime_error("step_rows: a sequence twice");
        const int p = past(seq[t]);
        if (p < 0 || p >= capacity) throw std::runtime_error("engine: context full");
    }
}

// Phase 1A retains the incumbent power-of-two ring addressing. In particular, 1,152 is Phase 1B, not this plan.
constexpr bool phase1a_ring_supported(int ring) { return ring > 0 && (ring & (ring - 1)) == 0; }

constexpr void validate_phase1a_ring(int ring) {
    if (!phase1a_ring_supported(ring)) throw std::runtime_error("multi: Phase 1A needs a power-of-two SWA ring");
}

struct FlashPlan {
    int rows = 0;
    int group_size = 0;
    int group_count = 0;
    bool direct = false; // max_blocks <= dec_cap: every group can use attn_flash_dec<3,1> without block chunking
};

// Contiguous groups of g = min(rows, max(1, dec_cap / max_blocks)). Division avoids rows * max_blocks overflow.
// If max_blocks > dec_cap, g = 1 and direct = false: the caller must use the existing 128-block chunked one-row path.
constexpr FlashPlan plan_flash_groups(int rows, int max_blocks, uint64_t dec_cap) {
    if (rows < 1 || rows > MAX_SEQS) throw std::runtime_error("multi: flash rows must be in 1..32");
    if (max_blocks < 1) throw std::runtime_error("multi: flash block count must be positive");
    const uint64_t room = dec_cap / (uint64_t)max_blocks;
    const int g = (int)std::min<uint64_t>((uint64_t)rows, std::max<uint64_t>(1, room));
    return FlashPlan{rows, g, (rows - 1) / g + 1, (uint64_t)max_blocks <= dec_cap};
}

struct FlashGroup {
    int first = 0;
    int rows = 0;
};

constexpr FlashGroup flash_group(const FlashPlan &p, int index) {
    if (index < 0 || index >= p.group_count) throw std::runtime_error("multi: flash group index out of range");
    const int first = index * p.group_size;
    return FlashGroup{first, std::min(p.group_size, p.rows - first)};
}

constexpr bool flash_group_fits(int rows, int max_blocks, uint64_t dec_cap) {
    return rows > 0 && max_blocks > 0 && (uint64_t)rows <= dec_cap / (uint64_t)max_blocks;
}

constexpr uint64_t checked_mul(uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) throw std::overflow_error("multi: workspace byte overflow");
    return a * b;
}

constexpr uint64_t checked_add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) throw std::overflow_error("multi: workspace byte overflow");
    return a + b;
}

constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    if (!alignment || (alignment & (alignment - 1))) throw std::runtime_error("multi: alignment must be a power of two");
    const uint64_t mask = alignment - 1;
    if (value > std::numeric_limits<uint64_t>::max() - mask) throw std::overflow_error("multi: alignment byte overflow");
    return (value + mask) & ~mask;
}

struct SlotBytes {
    uint64_t swa = 0;
    uint64_t full = 0;
    uint64_t convolution = 0;
    uint64_t total = 0;
};

// One slot's persistent FP16 K/V and two FP32 convolution banks. V's full-attention stride rounds capacity up to 16.
constexpr SlotBytes phase1a_slot_bytes(uint64_t capacity, int ring = 2048) {
    if (capacity < 1) throw std::runtime_error("multi: slot capacity must be positive");
    validate_phase1a_ring(ring);
    SlotBytes s;
    s.swa = checked_mul(40 * 4096, (uint64_t)ring);
    const uint64_t aligned = checked_mul(capacity / 16 + (capacity % 16 != 0), 16);
    s.full = checked_mul(16384, checked_add(capacity, aligned));
    s.convolution = 7667712;
    s.total = checked_add(checked_add(s.swa, s.full), s.convolution);
    return s;
}

struct Workspace {
    uint64_t descriptors = 0;
    uint64_t bias = 0;
    uint64_t logits = 0;
    uint64_t positions = 0;
    uint64_t parts = 0;
    uint64_t argmax_delta = 0;
    uint64_t total = 0;
    int dec_rows = 0;
};

// Exact Phase 1A incremental ledger from codex-c32-design.md section 2, for 48 applications, 24 heads,
// 1,024 relative distances, 201,024 padded logits, 128-channel heads and 128-position full-attention blocks.
// base includes the legacy eight-row argmax scratch. Batched greedy adds 64 floats + 64 ints for each row past eight.
constexpr Workspace phase1a_workspace(int slots, uint64_t capacity, uint64_t base = 0, bool batched_greedy = true) {
    if (slots < 1 || slots > MAX_SEQS) throw std::runtime_error("multi: workspace slots must be in 1..32");
    if (capacity < 1) throw std::runtime_error("multi: workspace capacity must be positive");
    Workspace w;
    w.dec_rows = std::max(16, slots);
    w.descriptors = checked_mul(2304, (uint64_t)slots);
    w.bias = checked_mul(98304, (uint64_t)std::max(15, slots));
    w.logits = checked_mul(804096, (uint64_t)std::max(SB_MAX, slots));
    w.positions = checked_mul(4, capacity);
    const uint64_t blocks = checked_add(capacity / 128, 2);
    w.parts = checked_mul(checked_mul(12480, (uint64_t)w.dec_rows), blocks);
    w.argmax_delta = batched_greedy ? checked_mul(512, (uint64_t)std::max(0, slots - SB_MAX)) : 0;
    w.total = base;
    for (uint64_t bytes : {w.descriptors, w.bias, w.logits, w.positions, w.parts, w.argmax_delta})
        w.total = checked_add(w.total, bytes);
    return w;
}

#ifdef INK_WIDE_MULTI
// Strict wide-only switches: absent means the documented default; every other spelling is an error.
inline bool parse_bool(const char *name, const char *value, bool fallback) {
    if (!value) return fallback;
    if (value[0] == '0' && value[1] == '\0') return false;
    if (value[0] == '1' && value[1] == '\0') return true;
    throw std::runtime_error(std::string(name) + ": expected exactly 0 or 1");
}
inline bool env_bool(const char *name, bool fallback) { return parse_bool(name, std::getenv(name), fallback); }

inline int parse_seq_count(const char *value) {
    if (!value) return 1;
    if (!*value) throw std::runtime_error("INK_SEQS: expected an integer in 1..32");
    int n = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9') throw std::runtime_error("INK_SEQS: expected an integer in 1..32");
        const int digit = *p - '0';
        if (n > (MAX_SEQS - digit) / 10) throw std::runtime_error("INK_SEQS: expected an integer in 1..32");
        n = n * 10 + digit;
    }
    validate_slot_count(n);
    return n;
}

enum class Ring9Mode { Off, On, Auto };
inline Ring9Mode parse_ring9(const char *value) {
    if (!value || (value[0] == 'a' && value[1] == 'u' && value[2] == 't' && value[3] == 'o' && value[4] == '\0'))
        return Ring9Mode::Auto;
    if (value[0] == '0' && value[1] == '\0') return Ring9Mode::Off;
    if (value[0] == '1' && value[1] == '\0') return Ring9Mode::On;
    throw std::runtime_error("INK_RING9: expected exactly 0, 1 or auto");
}
inline constexpr uint64_t GIB = 1073741824ull;
inline constexpr int RING9_STANDARD = 2048;
inline constexpr int RING9_TIGHT = 1152;
inline constexpr int RING9_STAGE = 2048;
inline constexpr int RING9_MAX_UBATCH = 896;
inline constexpr uint64_t RING9_STAGING_BYTES = 8388608;
inline constexpr int RING9_BASE_UBATCH = 512;
// The calibrated fixed ledger is for T=512. Larger requested buffers are budgeted conservatively at 1 MiB/token.
inline constexpr uint64_t RING9_WORKSPACE_BYTES_PER_TOKEN = 1048576;
// Transient expert/attention layout copies coexist with the final resident copies. Keep a conservative 512 MiB peak
// allowance separate from the 2 GiB post-construction driver reserve.
inline constexpr uint64_t RING9_REPACK_PEAK_BYTES = 512 * 1048576ull;
inline constexpr uint64_t B70_AVAILABLE_BYTES = 34241626767ull; // 31.89 GiB

inline uint64_t phase1a_fixed_bytes(int seqs, uint64_t capacity, int ubatch) {
    if (ubatch < 1) throw std::runtime_error("multi: workspace ubatch must be positive");
    const uint64_t extra_tokens = (uint64_t)std::max(0, ubatch - RING9_BASE_UBATCH);
    return checked_add(phase1a_workspace(seqs, capacity, 611967416).total,
                       checked_mul(extra_tokens, RING9_WORKSPACE_BYTES_PER_TOKEN));
}

// A pre-allocation ledger for one stage. fixed_bytes covers activations, descriptors, logits, attention scratch and
// other non-slot allocations at the requested T; resident_bytes covers resident weights, repacks and padded arenas.
// repack_peak_bytes is the transient layout-copy allowance. swa_bytes_per_position includes K and V for every local
// SWA application. The two free-memory thresholds avoid staging prompts when the standard layout is already comfortable,
// while still selecting the tight layout whenever it restores required headroom. Both thresholds are driver headroom,
// not memory the engine may allocate.
struct Ring9Memory {
    uint64_t available_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t fixed_bytes = 0;
    uint64_t repack_peak_bytes = 0;
    uint64_t full_kv_per_slot = 0;
    uint64_t full_swa_kv_per_slot = 0; // actual standard layout when INK_RING=0, INK_VT=0 or ring_w >= capacity
    uint64_t convolution_per_slot = 0;
    uint64_t swa_bytes_per_position = 0;
    uint64_t staging_bytes = RING9_STAGING_BYTES;
    uint64_t required_free_bytes = 2 * GIB;
    uint64_t preferred_free_bytes = 4 * GIB;
};

// Host-side pre-upload ledger for the fixed Inkling-2-Mini/B70 shape. split uses the limiting local tail on both stages.
// available is live free memory before upload; vt selects the aligned full-attention V stride.
inline Ring9Memory b70_ring9_memory(int seqs, uint64_t ctx, int ubatch, bool split,
                                    uint64_t available = B70_AVAILABLE_BYTES, bool vt = true) {
    Ring9Memory m;
    m.available_bytes = available;
    m.resident_bytes = split ? 11706444800ull : 15329512448ull;
    m.fixed_bytes = phase1a_fixed_bytes(seqs, ctx, ubatch);
    m.repack_peak_bytes = RING9_REPACK_PEAK_BYTES;
    const uint64_t aligned = vt ? checked_mul(ctx / 16 + (ctx % 16 != 0), 16) : ctx;
    const uint64_t kv_lengths = checked_add(ctx, aligned);
    m.full_kv_per_slot = checked_mul(split ? 8192ull : 16384ull, kv_lengths);
    const uint64_t swa_k = align_up_u64(checked_mul(ctx, 2048ull), 4096ull);
    const uint64_t swa_v = align_up_u64(checked_mul(aligned, 2048ull), 4096ull);
    m.full_swa_kv_per_slot = checked_mul(split ? 20ull : 40ull, checked_add(swa_k, swa_v));
    m.convolution_per_slot = 7667712;
    m.swa_bytes_per_position = (split ? 20ull : 40ull) * 4096;
    return m;
}

enum class Ring9Fit { NoFit, Fits };
struct Ring9Estimate {
    uint64_t available_bytes = 0;
    uint64_t required_free_bytes = 0;
    uint64_t standard_total = 0;
    uint64_t ring9_total = 0;
    uint64_t standard_free = 0;
    uint64_t ring9_free = 0;
    int standard_ring = RING9_STANDARD; // zero means full-context SWA, not a ring
    Ring9Fit fit = Ring9Fit::NoFit;
    bool standard_required = false;
    bool ring9_required = false;
    bool standard_preferred = false;
    bool ring9_valid = true;
};
inline std::string ring9_headroom(const Ring9Estimate &e, bool tight) {
    const uint64_t total = tight ? e.ring9_total : e.standard_total;
    if (e.available_bytes >= total) return "+" + std::to_string(e.available_bytes - total);
    return "-" + std::to_string(total - e.available_bytes);
}
inline Ring9Estimate estimate_ring9(int seqs, const Ring9Memory &m, int standard_ring = RING9_STANDARD,
                                    bool ring9_valid = true) {
    validate_slot_count(seqs);
    if ((standard_ring != 0 && standard_ring < RING9_TIGHT) || m.preferred_free_bytes < m.required_free_bytes)
        throw std::runtime_error("INK_RING9: invalid memory-plan geometry or reserve");
    auto persistent = [&](int ring, bool staging) {
        const uint64_t swa = ring ? checked_mul(m.swa_bytes_per_position, (uint64_t)ring) : m.full_swa_kv_per_slot;
        uint64_t slot = checked_add(m.full_kv_per_slot, m.convolution_per_slot);
        slot = checked_add(slot, swa);
        uint64_t total = checked_add(m.resident_bytes, m.fixed_bytes);
        total = checked_add(total, m.repack_peak_bytes);
        total = checked_add(total, checked_mul((uint64_t)seqs, slot));
        return staging ? checked_add(total, m.staging_bytes) : total;
    };
    Ring9Estimate e;
    e.available_bytes = m.available_bytes;
    e.required_free_bytes = m.required_free_bytes;
    e.standard_ring = standard_ring;
    e.ring9_valid = ring9_valid;
    e.standard_total = persistent(standard_ring, false);
    e.ring9_total = persistent(RING9_TIGHT, true);
    e.standard_free = m.available_bytes > e.standard_total ? m.available_bytes - e.standard_total : 0;
    e.ring9_free = m.available_bytes > e.ring9_total ? m.available_bytes - e.ring9_total : 0;
    e.standard_required = e.standard_total <= m.available_bytes && e.standard_free >= m.required_free_bytes;
    e.ring9_required = ring9_valid && e.ring9_total <= m.available_bytes && e.ring9_free >= m.required_free_bytes;
    e.standard_preferred = e.standard_total <= m.available_bytes && e.standard_free >= m.preferred_free_bytes;
    e.fit = e.standard_required || e.ring9_required ? Ring9Fit::Fits : Ring9Fit::NoFit;
    return e;
}
inline bool plan_ring9(Ring9Mode mode, const Ring9Estimate &e) {
    if (mode == Ring9Mode::On) return true;
    if (mode == Ring9Mode::Off) return false;
    if (e.fit == Ring9Fit::NoFit) {
        const std::string tight = e.ring9_valid ? "headroom=" + ring9_headroom(e, true) + " B" : "geometry=invalid";
        throw std::runtime_error("INK_RING9=auto: no_fit; standard R=" + std::to_string(e.standard_ring) +
                                 " headroom=" + ring9_headroom(e, false) + " B, tight R=1152 " + tight +
                                 ", required reserve=" + std::to_string(e.required_free_bytes) + " B");
    }
    return e.ring9_required && !e.standard_preferred;
}
inline void validate_ring9_geometry(int ubatch, int stage, int sliding_window) {
    if (ubatch < 1 || ubatch > RING9_MAX_UBATCH)
        throw std::runtime_error("engine: INK_RING9 needs 1 <= INK_UBATCH <= 896");
    if (stage != RING9_STAGE)
        throw std::runtime_error("engine: INK_RING9 needs the incumbent 2,048-position staging layout");
    if (sliding_window < 1 || sliding_window > 1024)
        throw std::runtime_error("engine: INK_RING9 needs 1 <= sliding_window <= 1,024");
}

// One device allocation owns every local SWA K/V slice of a slot. Every slice begins on a 4,096-byte boundary;
// only the base pointer is registered with Device, so destruction and constructor unwind free it exactly once.
struct SwaSlabSlice {
    size_t k_offset = 0;
    size_t v_offset = 0;
    bool present = false;
};
struct SwaSlabPlan {
    size_t bytes = 0;
    std::vector<SwaSlabSlice> slices;
};
inline size_t swa_align_up(size_t value, size_t alignment) {
    if (!alignment || (alignment & (alignment - 1))) throw std::runtime_error("multi: SWA slab alignment must be a power of two");
    const size_t mask = alignment - 1;
    if (value > std::numeric_limits<size_t>::max() - mask) throw std::overflow_error("multi: SWA slab alignment overflow");
    return (value + mask) & ~mask;
}
inline SwaSlabPlan plan_swa_slab(const std::vector<uint64_t> &k_bytes, const std::vector<uint64_t> &v_bytes,
                                 const std::vector<char> &local_swa, size_t alignment = 4096) {
    if (k_bytes.size() != v_bytes.size() || k_bytes.size() != local_swa.size())
        throw std::runtime_error("multi: SWA slab shape mismatch");
    (void)swa_align_up(0, alignment);
    SwaSlabPlan p;
    p.slices.resize(local_swa.size());
    size_t at = 0;
    auto append = [&](uint64_t bytes) {
        if (!bytes || bytes > std::numeric_limits<size_t>::max()) throw std::runtime_error("multi: invalid SWA slab slice");
        at = swa_align_up(at, alignment);
        const size_t offset = at;
        if ((size_t)bytes > std::numeric_limits<size_t>::max() - at) throw std::overflow_error("multi: SWA slab byte overflow");
        at += (size_t)bytes;
        return offset;
    };
    for (size_t a = 0; a < local_swa.size(); ++a) {
        if (!local_swa[a]) {
            if (k_bytes[a] || v_bytes[a]) throw std::runtime_error("multi: remote SWA bytes in a local slab");
            continue;
        }
        p.slices[a].present = true;
        p.slices[a].k_offset = append(k_bytes[a]);
        p.slices[a].v_offset = append(v_bytes[a]);
    }
    p.bytes = swa_align_up(at, alignment);
    return p;
}

inline void validate_split_wide_admission(int seqs, int ubatch) {
    validate_slot_count(seqs);
    if (seqs < 2 || ubatch < seqs || ubatch > RING9_MAX_UBATCH)
        throw std::runtime_error("INK_SPLIT: split-wide needs 2 <= seqs <= INK_UBATCH <= 896");
}
struct SplitWideSwitches {
    bool planar = true, dec = true, q6skip = true, embd_host = true, vt = true;
    bool flash = true, flash_dec = true, dec_attn = true, att_winf = true;
    bool mix_tab = true, mix_v1 = false, ring = true;
};
inline SplitWideSwitches split_wide_switches_from_env() {
    SplitWideSwitches s;
    s.planar = env_bool("INK_PLANAR", true);
    s.dec = env_bool("INK_DEC", true);
    s.q6skip = env_bool("INK_Q6K_SKIP", true);
    s.embd_host = env_bool("INK_EMBD_HOST", true);
    s.vt = env_bool("INK_VT", true);
    s.flash = env_bool("INK_FLASH", true);
    s.flash_dec = env_bool("INK_FLASH_DEC", true);
    s.dec_attn = env_bool("INK_DEC_ATTN", true);
    s.att_winf = env_bool("INK_ATT_WINF", true);
    s.mix_tab = env_bool("INK_MIX_TAB", true);
    s.mix_v1 = env_bool("INK_MIX_V1", false);
    s.ring = env_bool("INK_RING", true);
    return s;
}
inline void validate_split_wide_switches(const SplitWideSwitches &s) {
    if (!s.planar || !s.dec || !s.q6skip || !s.embd_host)
        throw std::runtime_error("INK_SPLIT: split-wide requires INK_PLANAR=1, INK_DEC=1, INK_Q6K_SKIP=1 and INK_EMBD_HOST=1");
    if (!s.vt || !s.flash || !s.flash_dec || !s.dec_attn || !s.att_winf)
        throw std::runtime_error("INK_SPLIT: split-wide requires INK_VT/INK_FLASH/INK_FLASH_DEC/INK_DEC_ATTN/INK_ATT_WINF=1");
    if (!s.mix_tab || s.mix_v1)
        throw std::runtime_error("INK_SPLIT: split-wide requires INK_MIX_TAB=1 and INK_MIX_V1=0");
}
inline int split_ring_width(int ubatch, int sliding_window = 1024) {
    if (ubatch < 1 || sliding_window < 1 || sliding_window > std::numeric_limits<int>::max() - ubatch - 128)
        throw std::runtime_error("INK_SPLIT: invalid effective SWA ring inputs");
    int ring = 128;
    const int need = sliding_window + ubatch + 128; // h.n_swa + T + fz::PVB
    while (ring < need) {
        if (ring > std::numeric_limits<int>::max() / 2) throw std::runtime_error("INK_SPLIT: effective SWA ring overflow");
        ring <<= 1;
    }
    return ring;
}
inline bool split_ring_active(int capacity, int ring_width, bool vt, bool ring_enabled) {
    return vt && ring_enabled && ring_width < capacity;
}
constexpr bool ring9_geometry_valid(bool ring, int ubatch, int stage, int sliding_window) {
    return ring && ubatch >= 1 && ubatch <= RING9_MAX_UBATCH && stage == RING9_STAGE &&
           sliding_window >= 1 && sliding_window <= 1024;
}
inline void validate_effective_ring9(bool active, bool ring, int ubatch, int stage, int sliding_window) {
    if (!active) return;
    if (!ring) throw std::runtime_error("engine: INK_RING9 needs the incumbent ring (INK_RING=0, INK_VT=0 or ring_w >= ctx is refused)");
    validate_ring9_geometry(ubatch, stage, sliding_window);
}
inline void invalidate_split_slot(int &position, int &parity) noexcept {
    position = -1;
    parity = 0;
}
inline bool split_slot_state_equal(int apos, int apar, int bpos, int bpar) {
    return apos == bpos && apar == bpar;
}
// A row-wise step uses a participating row for scalar launch setup; its bound slot may be a different, poisoned slot.
inline int split_step_position(bool rowwise, const int *participating_positions, int rows, int bound_position) {
    if (rowwise) {
        if (!participating_positions || rows < 1 || participating_positions[0] < 0)
            throw std::runtime_error("step_rows: invalid participating row position");
        return participating_positions[0];
    }
    if (bound_position < 0)
        throw std::runtime_error("engine: sequence is invalid after a failed split batch; bind and reset it");
    return bound_position;
}

// The only Phase-1 split-wide topology: applications [0,24) on card 0 and [24,48) on card 1.
inline void validate_split_wide_topology(int cut, int head_card, int tail_card, int n_app, int seqs) {
    validate_slot_count(seqs);
    if (seqs < 2 || n_app != 48 || cut != 24 || head_card != 0 || tail_card != 1)
        throw std::runtime_error("INK_SPLIT: wide multi requires exactly cut 24, head card 0, tail card 1 and 2..32 slots");
}
inline void validate_split_wide_stage(int app_lo, int app_hi, int n_app, int seqs, int device_index) {
    validate_split_wide_topology(24, 0, 1, n_app, seqs);
    if (!((app_lo == 0 && app_hi == 24) || (app_lo == 24 && app_hi == 48)))
        throw std::runtime_error("engine: wide split stage must own applications [0,24) or [24,48)");
    const int expected_card = app_lo == 0 ? 0 : 1;
    if (device_index != expected_card)
        throw std::runtime_error("engine: wide split stage is on card " + std::to_string(device_index) +
                                 ", expected card " + std::to_string(expected_card));
}
inline uint64_t split_carry_bytes(int rows, size_t carry_slots, int n_embd, int mix_nqa, bool mix_tab = true) {
    if (rows < 1 || rows > MAX_SEQS || !carry_slots || n_embd < 1 || mix_nqa < 0 || (!mix_tab && mix_nqa))
        throw std::runtime_error("multi: invalid split carry geometry");
    const uint64_t values = mix_tab ? checked_add((uint64_t)n_embd, checked_add(1, (uint64_t)mix_nqa)) : (uint64_t)n_embd;
    return checked_mul(sizeof(float), checked_mul((uint64_t)rows, checked_mul(carry_slots, values)));
}
inline uint64_t validate_cut24_carry(const std::vector<int> &slots, int n_embd, int mix_nqa, int rows = 1) {
    const std::vector<int> expected = {0, 6, 12, 18, 24};
    if (slots != expected || n_embd != 2304 || mix_nqa != 56)
        throw std::runtime_error("multi: cut 24 requires lbuf rows 0,6,12,18,24, 2,304 embeddings and 56 mix scores");
    return split_carry_bytes(rows, slots.size(), n_embd, mix_nqa);
}

// Phase 2 split pipeline. Candidates are already writers: an inactive candidate is a programming error, while an
// active request still reading its prompt has no pending input and is not counted. Validation covers the complete list
// before either cohort is formed, so a rejected command cannot result in a partial submission.
inline constexpr int SPLIT_PIPE_COHORT_ROWS = 16;
inline constexpr std::array<int, 5> SPLIT_PIPE_CARRY_ROWS{0, 6, 12, 18, 24};
enum class SplitPipeCohort : uint8_t { A = 0, B = 1 };
constexpr size_t split_pipe_cohort_index(SplitPipeCohort c) { return static_cast<size_t>(c); }

struct SplitPipeWriter {
    int slot = -1;
    bool active = true;
    bool pending_input = true;
};
struct SplitPipeCohorts {
    std::vector<int> a;
    std::vector<int> b;
    size_t size() const { return a.size() + b.size(); }
    bool empty() const { return a.empty() && b.empty(); }
    const std::vector<int> &operator[](SplitPipeCohort c) const { return c == SplitPipeCohort::A ? a : b; }
};
inline SplitPipeCohorts split_pipe_cohorts(const std::vector<SplitPipeWriter> &writers, int n_seqs) {
    validate_slot_count(n_seqs);
    std::vector<char> seen((size_t)n_seqs, 0);
    for (const SplitPipeWriter &w : writers) {
        if (w.slot < 0 || w.slot >= n_seqs) throw std::runtime_error("split-pipe: writer slot out of range");
        if (seen[(size_t)w.slot]) throw std::runtime_error("split-pipe: duplicate writer slot");
        if (!w.active) throw std::runtime_error("split-pipe: inactive writer candidate");
        seen[(size_t)w.slot] = 1;
    }
    SplitPipeCohorts p;
    for (const SplitPipeWriter &w : writers) {
        if (!w.pending_input) continue;
        (p.a.size() < SPLIT_PIPE_COHORT_ROWS ? p.a : p.b).push_back(w.slot);
    }
    return p;
}
inline SplitPipeCohorts split_pipe_cohorts(const std::vector<int> &writers, int n_seqs) {
    std::vector<SplitPipeWriter> w;
    w.reserve(writers.size());
    for (int slot : writers) w.push_back(SplitPipeWriter{slot, true, true});
    return split_pipe_cohorts(w, n_seqs);
}

inline bool split_pipe_enabled_from_env() { return env_bool("INK_SPLIT_PIPE", false); }
struct SplitPipeTopology {
    int cut = 24;
    int head_card = 0;
    int tail_card = 1;
    int n_app = 48;
    int seqs = 32;
    int ubatch = 32;
    bool distinct_contexts = true;
    bool matching_slot_counts = true;
    bool head_memory_admitted = true;
    bool tail_memory_admitted = true;
    SplitWideSwitches switches;
};
inline void validate_split_pipe_topology(const SplitPipeTopology &t) {
    validate_split_wide_topology(t.cut, t.head_card, t.tail_card, t.n_app, t.seqs);
    validate_split_wide_admission(t.seqs, t.ubatch);
    validate_split_wide_switches(t.switches);
    if (!t.distinct_contexts || !t.matching_slot_counts)
        throw std::runtime_error("INK_SPLIT_PIPE: two distinct contexts with matching slot counts are required");
    if (!t.head_memory_admitted || !t.tail_memory_admitted)
        throw std::runtime_error("INK_SPLIT_PIPE: memory admission is required on both cards");
}

// carry_copy() is part-major: n embeddings, n inverse values, then n x 56 mix scores for each of the five rows.
// A partial cohort uses compact n rather than a 16-row stride. These offsets refer to host storage only.
struct SplitPipeCarryLayout {
    int rows = 0;
    size_t part_bytes = 0;
    size_t bytes = 0;
    std::array<size_t, 5> part_offset{};
    std::array<size_t, 5> inverse_offset{};
    std::array<size_t, 5> mix_offset{};
};
constexpr SplitPipeCarryLayout split_pipe_carry_layout(int rows) {
    if (rows < 0 || rows > SPLIT_PIPE_COHORT_ROWS) throw std::runtime_error("split-pipe: carry rows must be in 0..16");
    SplitPipeCarryLayout l;
    l.rows = rows;
    l.part_bytes = (size_t)rows * (2304 + 1 + 56) * sizeof(float);
    l.bytes = l.part_bytes * SPLIT_PIPE_CARRY_ROWS.size();
    for (size_t p = 0; p < SPLIT_PIPE_CARRY_ROWS.size(); ++p) {
        l.part_offset[p] = p * l.part_bytes;
        l.inverse_offset[p] = l.part_offset[p] + (size_t)rows * 2304 * sizeof(float);
        l.mix_offset[p] = l.inverse_offset[p] + (size_t)rows * sizeof(float);
    }
    return l;
}
inline constexpr size_t SPLIT_PIPE_CARRY_BUFFER_BYTES = 755520;
static_assert(split_pipe_carry_layout(16).bytes == SPLIT_PIPE_CARRY_BUFFER_BYTES);
static_assert(2 * split_pipe_carry_layout(16).bytes == 1511040);

// The two host carries are independently fenced. All completion calls are event transitions: a real queue fence or a
// deterministic fake event can drive the same production state machine. Epoch mismatch is always rejected in place.
enum class SplitPipeCarryState : uint8_t { Free, HeadFilling, Ready, TailCopying };
class SplitPipeCarryTracker {
    struct Buffer {
        SplitPipeCarryState state = SplitPipeCarryState::Free;
        uint64_t epoch = 0;
    };
    std::array<Buffer, 2> buffers_;
    static Buffer &at(std::array<Buffer, 2> &b, SplitPipeCohort c) { return b[split_pipe_cohort_index(c)]; }
public:
    void reset() { buffers_ = {}; }
    SplitPipeCarryState state(SplitPipeCohort c) const { return buffers_[split_pipe_cohort_index(c)].state; }
    uint64_t epoch(SplitPipeCohort c) const { return buffers_[split_pipe_cohort_index(c)].epoch; }
    void begin_head(SplitPipeCohort c, uint64_t epoch) {
        Buffer &b = at(buffers_, c);
        if (!epoch || epoch <= b.epoch || b.state != SplitPipeCarryState::Free)
            throw std::runtime_error("split-pipe: carry is not free for this epoch");
        b.epoch = epoch;
        b.state = SplitPipeCarryState::HeadFilling;
    }
    void complete_d2h(SplitPipeCohort c, uint64_t epoch) {
        Buffer &b = at(buffers_, c);
        if (b.epoch != epoch || b.state != SplitPipeCarryState::HeadFilling)
            throw std::runtime_error("split-pipe: stale or early carry D2H completion");
        b.state = SplitPipeCarryState::Ready;
    }
    void begin_tail(SplitPipeCohort c, uint64_t epoch) {
        Buffer &b = at(buffers_, c);
        if (b.epoch != epoch || b.state != SplitPipeCarryState::Ready)
            throw std::runtime_error("split-pipe: carry is not ready for tail input");
        b.state = SplitPipeCarryState::TailCopying;
    }
    void complete_h2d(SplitPipeCohort c, uint64_t epoch) {
        Buffer &b = at(buffers_, c);
        if (b.epoch != epoch || b.state != SplitPipeCarryState::TailCopying)
            throw std::runtime_error("split-pipe: stale or early carry H2D completion");
        b.state = SplitPipeCarryState::Free;
    }
};

// Immutable launch metadata. pre_position/pre_cpar are captured before either stage advances its slot. A row with no
// remaining budget or no context room is rejected before the carry or either worker is touched.
struct SplitPipeRow {
    uint64_t request = 0;
    int slot = -1;
    uint64_t slot_epoch = 0;
    uint64_t generation = 0;
    int32_t input_id = -1;
    int pre_position = -1;
    int pre_cpar = -1;
    int remaining_rounds = 0;
    bool active = true;
    bool pending_input = true;
};
inline void validate_split_pipe_rows(const std::vector<SplitPipeRow> &rows, int n_seqs, int vocab, int context_capacity) {
    validate_slot_count(n_seqs);
    if (rows.empty() || rows.size() > SPLIT_PIPE_COHORT_ROWS || vocab < 1 || context_capacity < 1)
        throw std::runtime_error("split-pipe: a cohort needs 1..16 rows, a vocabulary and context capacity");
    std::vector<char> seen((size_t)n_seqs, 0);
    for (const SplitPipeRow &r : rows) {
        if (r.slot < 0 || r.slot >= n_seqs) throw std::runtime_error("split-pipe: row slot out of range");
        if (seen[(size_t)r.slot]) throw std::runtime_error("split-pipe: duplicate row slot");
        seen[(size_t)r.slot] = 1;
        if (!r.active || !r.pending_input) throw std::runtime_error("split-pipe: row is not a pending active writer");
        if (r.remaining_rounds < 1) throw std::runtime_error("split-pipe: row has exhausted its round budget");
        if (r.pre_position < 0 || r.pre_position >= context_capacity) throw std::runtime_error("split-pipe: row context is full");
        if (r.pre_cpar < 0 || r.pre_cpar > 1) throw std::runtime_error("split-pipe: invalid pre-head convolution parity");
        if (r.input_id < 0 || r.input_id >= vocab) throw std::runtime_error("split-pipe: input token outside the vocabulary");
    }
}
struct SplitPipeFeedback {
    uint64_t request = 0;
    int slot = -1;
    uint64_t slot_epoch = 0;
    uint64_t generation = 0;
    int32_t output_id = -1;
    int post_position = -1;
    int post_cpar = -1;
    bool terminal = false;
};
enum class SplitPipeWorker : uint8_t { Head = 0, Tail = 1 };
enum class SplitPipeFailureStage : uint8_t {
    WorkerStart, HeadSubmit, D2H, H2D, TailSubmit, Sample, Readback, Publication
};
enum class SplitPipeBatchState : uint8_t { Empty, HeadFilling, CarryReady, TailRunning, Retired };

// Single-threaded state, externally synchronized by the engine coordinator. It deliberately contains no queue, event,
// thread or device type. The head/tail owners call the transitions from their worker loops; fake events use exactly the
// same calls. A slot may have one outstanding generation across both cohorts, and publication is its sole feedback gate.
class SplitPipeExecution {
    struct Slot {
        bool used = false;
        bool outstanding = false;
        bool poisoned = false;
        bool cancelled = false;
        bool finished = false;
        uint64_t slot_epoch = 0;
        uint64_t generation = 0;
        SplitPipeCohort cohort = SplitPipeCohort::A;
        uint64_t batch_epoch = 0;
    };
    struct Batch {
        bool present = false;
        bool d2h_done = false;
        bool tail_started = false;
        bool h2d_done = false;
        bool sampled = false;
        bool ids_ready = false;
        bool logits_requested = false;
        bool logits_ready = true;
        bool retired = false;
        uint64_t epoch = 0;
        uint64_t order = 0;
        std::vector<SplitPipeRow> rows;
        std::vector<SplitPipeFeedback> feedback;
    };
    int n_seqs_;
    int vocab_;
    int context_capacity_;
    std::vector<Slot> slots_;
    std::array<Batch, 2> batches_;
    SplitPipeCarryTracker carries_;
    bool head_busy_ = false;
    bool tail_busy_ = false;
    uint64_t next_epoch_ = 1;
    uint64_t next_order_ = 0;
    uint64_t next_tail_order_ = 0;
    uint64_t submissions_ = 0;
    uint64_t tail_submissions_ = 0;
    uint64_t retired_tokens_ = 0;
    bool failed_ = false;
    bool waiters_released_ = false;
    bool head_drained_ = false;
    bool tail_drained_ = false;
    uint32_t failure_mask_ = 0;
    SplitPipeFailureStage failure_stage_ = SplitPipeFailureStage::WorkerStart;
    std::exception_ptr failure_error_;

    static constexpr uint32_t bit(int slot) { return uint32_t{1} << slot; }
    const Batch &batch(SplitPipeCohort c) const { return batches_[split_pipe_cohort_index(c)]; }
    Batch &batch(SplitPipeCohort c) { return batches_[split_pipe_cohort_index(c)]; }
    const Batch &live_batch(SplitPipeCohort c, uint64_t epoch) const {
        const Batch &b = batch(c);
        if (!b.present || b.epoch != epoch) throw std::runtime_error("split-pipe: stale cohort epoch");
        return b;
    }
    Batch &live_batch(SplitPipeCohort c, uint64_t epoch) {
        Batch &b = batch(c);
        if (!b.present || b.epoch != epoch) throw std::runtime_error("split-pipe: stale cohort epoch");
        return b;
    }
    void require_open() const {
        if (failed_) throw std::runtime_error("split-pipe: dispatch is closed after a failure");
    }
    void validate_slot_available(const SplitPipeRow &r) const {
        const Slot &s = slots_[(size_t)r.slot];
        if (s.poisoned) throw std::runtime_error("split-pipe: poisoned slot needs bind and reset");
        if (s.outstanding) throw std::runtime_error("split-pipe: slot already has an outstanding token");
        if (s.used && s.slot_epoch == r.slot_epoch) {
            if (s.cancelled) throw std::runtime_error("split-pipe: cancelled slot epoch cannot launch again");
            if (s.finished) throw std::runtime_error("split-pipe: finished slot epoch cannot launch again");
            if (s.generation == std::numeric_limits<uint64_t>::max() || r.generation != s.generation + 1)
                throw std::runtime_error("split-pipe: nonconsecutive generation in slot epoch");
        }
    }
    void maybe_release_tail(Batch &b) {
        if (b.tail_started && b.sampled && b.ids_ready && b.logits_ready) tail_busy_ = false;
    }
    uint32_t unretired_mask() const {
        uint32_t mask = 0;
        for (const Batch &b : batches_) if (b.present && !b.retired)
            for (const SplitPipeRow &r : b.rows) mask |= bit(r.slot);
        return mask;
    }
public:
    SplitPipeExecution(int n_seqs, int vocab, int context_capacity)
        : n_seqs_(n_seqs), vocab_(vocab), context_capacity_(context_capacity) {
        validate_slot_count(n_seqs_);
        if (vocab_ < 1 || context_capacity_ < 1) throw std::runtime_error("split-pipe: invalid execution geometry");
        slots_.resize((size_t)n_seqs_);
    }

    uint64_t begin_head(SplitPipeCohort c, const std::vector<SplitPipeRow> &rows, bool logits_requested = false) {
        require_open();
        validate_split_pipe_rows(rows, n_seqs_, vocab_, context_capacity_);
        if (head_busy_) throw std::runtime_error("split-pipe: head scratch is still in use");
        Batch &old = batch(c);
        if (old.present && !(old.retired && old.h2d_done))
            throw std::runtime_error("split-pipe: cohort still has unretired work or a live carry");
        if (carries_.state(c) != SplitPipeCarryState::Free)
            throw std::runtime_error("split-pipe: cohort carry is not free");
        for (const SplitPipeRow &r : rows) validate_slot_available(r);
        if (next_epoch_ == 0 || next_order_ == std::numeric_limits<uint64_t>::max())
            throw std::runtime_error("split-pipe: execution epoch exhausted");

        // Allocate and populate all immutable host metadata before arming either the carry or a participant.
        Batch prepared;
        prepared.present = true;
        prepared.epoch = next_epoch_;
        prepared.order = next_order_;
        prepared.logits_requested = logits_requested;
        prepared.logits_ready = !logits_requested;
        prepared.rows = rows;
        prepared.feedback.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const SplitPipeRow &r = rows[i];
            SplitPipeFeedback &f = prepared.feedback[i];
            f.request = r.request;
            f.slot = r.slot;
            f.slot_epoch = r.slot_epoch;
            f.generation = r.generation;
            f.post_position = r.pre_position + 1;
            f.post_cpar = r.pre_cpar ^ 1;
        }
        carries_.begin_head(c, prepared.epoch);
        old = std::move(prepared);
        ++next_epoch_;
        ++next_order_;
        ++submissions_;
        head_busy_ = true;
        for (const SplitPipeRow &r : rows) {
            Slot &s = slots_[(size_t)r.slot];
            if (!s.used || s.slot_epoch != r.slot_epoch) {
                s.cancelled = false;
                s.finished = false;
            }
            s.used = true;
            s.outstanding = true;
            s.slot_epoch = r.slot_epoch;
            s.generation = r.generation;
            s.cohort = c;
            s.batch_epoch = old.epoch;
        }
        return old.epoch;
    }
    void complete_d2h(SplitPipeCohort c, uint64_t epoch) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (b.d2h_done) throw std::runtime_error("split-pipe: duplicate head D2H completion");
        carries_.complete_d2h(c, epoch);
        b.d2h_done = true;
        head_busy_ = false; // the final carry D2H, not merely head kernel completion, releases head scratch
    }
    void begin_tail(SplitPipeCohort c, uint64_t epoch) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.d2h_done || b.tail_started) throw std::runtime_error("split-pipe: tail launch is early or duplicated");
        if (tail_busy_) throw std::runtime_error("split-pipe: tail scratch or logits are still in use");
        if (b.order != next_tail_order_) throw std::runtime_error("split-pipe: tail cohorts must retire in submission order");
        carries_.begin_tail(c, epoch);
        b.tail_started = true;
        tail_busy_ = true;
        ++next_tail_order_;
        ++tail_submissions_;
    }
    void complete_h2d(SplitPipeCohort c, uint64_t epoch) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.tail_started || b.h2d_done) throw std::runtime_error("split-pipe: early or duplicate tail H2D completion");
        carries_.complete_h2d(c, epoch);
        b.h2d_done = true;
    }
    void complete_sample(SplitPipeCohort c, uint64_t epoch) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.h2d_done || b.sampled) throw std::runtime_error("split-pipe: early or duplicate sampling completion");
        b.sampled = true;
        maybe_release_tail(b);
    }
    void complete_ids(SplitPipeCohort c, uint64_t epoch, const std::vector<int32_t> &ids) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.sampled || b.ids_ready || ids.size() != b.rows.size())
            throw std::runtime_error("split-pipe: early, duplicate or short ID readback");
        for (int32_t id : ids)
            if (id < 0 || id >= vocab_) throw std::runtime_error("split-pipe: sampled token outside the vocabulary");
        for (size_t i = 0; i < ids.size(); ++i) b.feedback[i].output_id = ids[i];
        b.ids_ready = true;
        maybe_release_tail(b);
    }
    void complete_logits(SplitPipeCohort c, uint64_t epoch) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.h2d_done || !b.logits_requested || b.logits_ready)
            throw std::runtime_error("split-pipe: early, duplicate or unrequested logits completion");
        b.logits_ready = true;
        maybe_release_tail(b);
    }
    // feedback() is complete only after H2D and every tail result fence. publish() atomically retires the planner rows;
    // the engine calls it before emitting their wire records, polling input or preparing another generation.
    const std::vector<SplitPipeFeedback> &feedback(SplitPipeCohort c, uint64_t epoch) const {
        const Batch &b = live_batch(c, epoch);
        if (!b.h2d_done || !b.ids_ready || !b.logits_ready) throw std::runtime_error("split-pipe: feedback is not complete");
        return b.feedback;
    }
    void publish(SplitPipeCohort c, uint64_t epoch, const std::vector<bool> &terminal) {
        require_open();
        Batch &b = live_batch(c, epoch);
        if (!b.h2d_done || !b.sampled || !b.ids_ready || !b.logits_ready || b.retired || terminal.size() != b.rows.size())
            throw std::runtime_error("split-pipe: early, duplicate or malformed publication");
        for (const SplitPipeRow &r : b.rows) {
            const Slot &s = slots_[(size_t)r.slot];
            if (!s.outstanding || s.slot_epoch != r.slot_epoch || s.generation != r.generation ||
                s.cohort != c || s.batch_epoch != epoch)
                throw std::runtime_error("split-pipe: immutable row identity changed before publication");
        }
        for (size_t i = 0; i < b.rows.size(); ++i) {
            const SplitPipeRow &r = b.rows[i];
            Slot &s = slots_[(size_t)r.slot];
            b.feedback[i].terminal = terminal[i];
            s.outstanding = false;
            if (terminal[i]) s.finished = true;
        }
        b.retired = true;
        retired_tokens_ += b.rows.size();
    }

    bool request_cancel(int slot, uint64_t slot_epoch) {
        require_open();
        if (slot < 0 || slot >= n_seqs_) throw std::runtime_error("split-pipe: cancel slot out of range");
        Slot &s = slots_[(size_t)slot];
        if (!s.used) {
            s.used = true;
            s.slot_epoch = slot_epoch;
            s.cancelled = true;
            return true;
        }
        if (s.slot_epoch != slot_epoch || s.finished) return false;
        s.cancelled = true;
        return true;
    }
    void fail(SplitPipeFailureStage stage, std::exception_ptr error = {}) {
        if (failed_) return; // latch the first failure, including an asynchronous queue error
        failed_ = true;
        waiters_released_ = true;
        failure_stage_ = stage;
        failure_error_ = error;
        failure_mask_ = unretired_mask();
    }
    void notify_drained(SplitPipeWorker worker) {
        if (!failed_) throw std::runtime_error("split-pipe: drain notification without a failure");
        bool &drained = worker == SplitPipeWorker::Head ? head_drained_ : tail_drained_;
        if (drained) return;
        drained = true;
        if (!head_drained_ || !tail_drained_) return;
        for (int slot = 0; slot < n_seqs_; ++slot) if (failure_mask_ & bit(slot)) {
            Slot &s = slots_[(size_t)slot];
            s.poisoned = true;
            s.outstanding = false;
        }
    }
    // The mask states which slots the caller bound and reset on both engines. No partially executed epoch is retried.
    void reset_after_failure(uint32_t reset_mask) {
        if (!failed_ || !head_drained_ || !tail_drained_ || reset_mask != poisoned_mask())
            throw std::runtime_error("split-pipe: reset requires both drains and every poisoned slot");
        for (int slot = 0; slot < n_seqs_; ++slot) if (reset_mask & bit(slot)) slots_[(size_t)slot] = Slot{};
        batches_ = {};
        carries_.reset();
        head_busy_ = tail_busy_ = false;
        failed_ = waiters_released_ = head_drained_ = tail_drained_ = false;
        failure_mask_ = 0;
        failure_error_ = {};
        next_tail_order_ = next_order_; // abandoned head orders will never become tail work
    }

    SplitPipeBatchState state(SplitPipeCohort c) const {
        const Batch &b = batch(c);
        if (!b.present) return SplitPipeBatchState::Empty;
        if (b.retired) return SplitPipeBatchState::Retired;
        if (b.tail_started) return SplitPipeBatchState::TailRunning;
        if (b.d2h_done) return SplitPipeBatchState::CarryReady;
        return SplitPipeBatchState::HeadFilling;
    }
    uint64_t batch_epoch(SplitPipeCohort c) const { return batch(c).present ? batch(c).epoch : 0; }
    const std::vector<SplitPipeRow> &rows(SplitPipeCohort c) const {
        const Batch &b = batch(c);
        if (!b.present) throw std::runtime_error("split-pipe: no submitted cohort");
        return b.rows;
    }
    SplitPipeCarryState carry_state(SplitPipeCohort c) const { return carries_.state(c); }
    bool head_scratch_free() const { return !head_busy_; }
    bool tail_scratch_free() const { return !tail_busy_; }
    bool slot_outstanding(int slot) const { return slots_.at((size_t)slot).outstanding; }
    bool slot_poisoned(int slot) const { return slots_.at((size_t)slot).poisoned; }
    bool slot_cancelled(int slot) const { return slots_.at((size_t)slot).cancelled; }
    uint32_t outstanding_mask() const {
        uint32_t mask = 0;
        for (int slot = 0; slot < n_seqs_; ++slot) if (slots_[(size_t)slot].outstanding) mask |= bit(slot);
        return mask;
    }
    uint32_t submitted_unretired_mask() const { return failed_ ? failure_mask_ : unretired_mask(); }
    uint32_t poisoned_mask() const {
        uint32_t mask = 0;
        for (int slot = 0; slot < n_seqs_; ++slot) if (slots_[(size_t)slot].poisoned) mask |= bit(slot);
        return mask;
    }
    bool dispatch_open() const { return !failed_; }
    bool waiters_released() const { return waiters_released_; }
    bool drained(SplitPipeWorker w) const { return w == SplitPipeWorker::Head ? head_drained_ : tail_drained_; }
    bool failure_drained() const { return failed_ && head_drained_ && tail_drained_; }
    SplitPipeFailureStage failure_stage() const { return failure_stage_; }
    std::exception_ptr failure_error() const { return failure_error_; }
    uint64_t submissions() const { return submissions_; }
    uint64_t tail_submissions() const { return tail_submissions_; }
    uint64_t retired_tokens() const { return retired_tokens_; }
};

constexpr bool wide_moe_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }
constexpr bool wide_out_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }
constexpr bool wide_out_paired(int ntok) { return ntok > 16; }
constexpr bool wide_prep_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }
constexpr bool wide_attn_win_rows(int ntok, bool is_ring9) { return ntok >= (is_ring9 ? 9 : 16) && ntok <= xw::TOK_MAX; }
constexpr bool wide_attn_prep_rows(int ntok) { return ntok >= 20 && ntok <= xw::TOK_MAX; }

// INK_WIDE_DENSE (the Q8E / BFE / Q6E attention matrices of steps of 9-32 tokens, engine.hpp): 0 = xd::dense on 64
// padded rows (the control), 1 = XWideEJ one job per matrix, 2 = the attention inputs of an application in one XWideEJ
// launch and every other product one job. Absent: 2; every other spelling is an error.
inline int parse_wide_dense(const char *value) {
    if (!value) return 2;
    if ((value[0] == '0' || value[0] == '1' || value[0] == '2') && value[1] == '\0') return value[0] - '0';
    throw std::runtime_error("INK_WIDE_DENSE: expected exactly 0, 1 or 2");
}
constexpr bool wide_dense_rows(int ntok) { return ntok >= xdw::TOK_MIN && ntok <= xdw::TOK_MAX; }
// the kernel shape (xdw::SHAPES index) for a step of n (9-32) tokens: wide16<2,1> up to 16, wide32<2,2> past (the
// Tier-1 choice, 2026-11-28 card 0); its parts width xdw::shape_mp(shape) is xdw::mp_for(n)
constexpr int wide_dense_shape(int n) { return n <= 16 ? 0 : 3; }
// The wide parts buffer (engine.hpp xdPw): WIDE_PE_SLOTS slots, slots 0-2 for an application's distinct attention
// inputs, slot 3 for single products. A slot holds the three bf16 parts of xdw::TOK_MAX tokens x cols_max inputs in
// xd::splite<16|32>'s PE layout, rounded up to whole 256-byte units so that every slot starts 256-byte aligned.
inline constexpr int WIDE_PE_SLOTS = 4;
constexpr size_t wide_pe_slot_elems(int cols_max) {
    if (!xdw::cols_ok(cols_max)) throw std::runtime_error("multi: wide parts: inputs a multiple of 256, at most 3,072");
    return (3 * xdw::pe_part(xdw::TOK_MAX, cols_max) + 127) / 128 * 128;
}
constexpr size_t wide_pe_elems(int cols_max) { return (size_t)WIDE_PE_SLOTS * wide_pe_slot_elems(cols_max); }
constexpr size_t wide_pe_bytes(int cols_max) { return wide_pe_elems(cols_max) * sizeof(uint16_t); }
// a step of n tokens at cols inputs fits one slot: the last value splite<mp> writes (part 2, last group, block 7, step 1,
// row mp - 1, value 15), which is also past the last the kernel reads, and splite3's slot-stride rule (ss >= 3 parts, ss
// a multiple of 8 values)
constexpr bool wide_pe_fits(int n, int cols, int cols_max) {
    if (!wide_dense_rows(n) || !xdw::cols_ok(cols) || !xdw::cols_ok(cols_max) || cols > cols_max) return false;
    const int mp = xdw::mp_for(n);
    const size_t ps = xdw::pe_part(mp, cols), ss = wide_pe_slot_elems(cols_max);
    const size_t last = 2 * ps + xdw::pe_index(mp, cols / 256 - 1, 7, 1, mp - 1, 15);
    return n <= mp && last < ss && ss >= 3 * ps && ss % 8 == 0;
}

struct WideConfig {
    bool wide_moe = true;
    bool wide_fullk = true;
    bool wide_fullk_v3 = true;
    bool wide_xq = true;
    bool wide_out = true;
    bool wide_prep = true;
    bool wide_ctl3 = true;
    bool wide_q6_out = true;
    bool ctl_wide_fused = true;
    bool ctl_wide_pack16 = true;
    bool wide_router = true;
    bool wide_ej_tail = true;
    bool wide_attn_win = true;
    bool wide_attn_prep = true;
    bool split_pipe = false;
    Ring9Mode ring9 = Ring9Mode::Auto;
    // default 1 since 8f2e25bd3a (B=32: bit-identical, -1.47 ms per step); INK_SWA_CS1=0 = CS2
    bool swa_cs1 = true;
    int wide_dense = 2;
};
inline WideConfig wide_config_from_env() {
    WideConfig c;
    c.wide_moe = env_bool("INK_WIDE_MOE", true);
    c.wide_fullk = env_bool("INK_WIDE_FULLK", true);
    c.wide_fullk_v3 = env_bool("INK_WIDE_FULLK_V3", true);
    c.wide_xq = env_bool("INK_WIDE_XQ", true);
    c.wide_out = env_bool("INK_WIDE_OUT", true);
    c.wide_prep = env_bool("INK_WIDE_PREP", true);
    c.wide_ctl3 = env_bool("INK_WIDE_CTL3", true);
    c.wide_q6_out = env_bool("INK_WIDE_Q6_OUT", true);
    c.ctl_wide_fused = env_bool("INK_CTL_WIDE_FUSED", true);
    c.ctl_wide_pack16 = env_bool("INK_CTL_WIDE_PACK16", true);
    c.wide_router = env_bool("INK_WIDE_ROUTER", true);
    c.wide_ej_tail = env_bool("INK_WIDE_EJ_TAIL", true);
    c.wide_attn_win = env_bool("INK_WIDE_ATTN_WIN", true);
    c.wide_attn_prep = env_bool("INK_WIDE_ATTN_PREP", true);
    c.split_pipe = split_pipe_enabled_from_env();
    const char *r = std::getenv("INK_RING9");
    c.ring9 = parse_ring9(r);
    c.swa_cs1 = env_bool("INK_SWA_CS1", true);
    c.wide_dense = parse_wide_dense(std::getenv("INK_WIDE_DENSE"));
    return c;
}

// Expose the new header's host-only arithmetic through this planner for the wide integration tests.
using xw::WideScratchCarve;
using xw::WideScratchLayout;
using xw::wide_plan_carve;
using xw::wide_scratch_carve;
using xw::wide_scratch_layout;

inline int checked_routed_slots(int tokens, int n_used) {
    if (tokens < 1 || n_used < 1) throw std::runtime_error("multi: routed slot counts must be positive");
    if (tokens > std::numeric_limits<int>::max() / n_used)
        throw std::overflow_error("multi: routed slot count overflow");
    return tokens * n_used;
}

struct WidePScratch {
    size_t wide_moe_bytes = 0;
    size_t wide_moe_floats = 0;
    size_t wide_q_bytes = 0;
    size_t wide_q_floats = 0;
    size_t xq_x_off = 0;       // float offset of xqX from P
    size_t xq_g_off = 0;       // float offset of xqXG from P
    size_t xq_end_floats = 0;  // exclusive float end of xqXG from P
    size_t p_alloc_floats = 0; // total float allocation for P
};

// Checked P sizing and XQ sum-buffer offsets for wide builds.
// xnp/xnh are uint16_t element counts (even); p_floats/xdense_floats/xqx/xqg are float counts.
inline WidePScratch plan_wide_p_scratch(bool xq, size_t p_floats, size_t xdense_floats,
                                        size_t xnp, size_t xnh, size_t xqx, size_t xqg,
                                        size_t wide_moe_bytes, size_t wide_q_bytes) {
    if (wide_q_bytes > 0 && !xq) throw std::runtime_error("multi: wide XQ scratch requires XQ");
    WidePScratch s;
    s.wide_moe_bytes = wide_moe_bytes;
    if (wide_moe_bytes > 0)
        s.wide_moe_floats = xw::wide_add(wide_moe_bytes, sizeof(float) - 1) / sizeof(float);
    s.wide_q_bytes = wide_q_bytes;
    if (wide_q_bytes > 0) s.wide_q_floats = xw::wide_align256(wide_q_bytes) / sizeof(float);

    const size_t prompt_u16 = xw::wide_add(xnp, xnh);
    if (prompt_u16 % 2 != 0) throw std::runtime_error("multi: prompt scratch uint16 count must be even");
    const size_t prompt_floats = prompt_u16 / 2;

    if (xq) {
        s.xq_x_off = std::max(prompt_floats, s.wide_q_floats);
        s.xq_g_off = xw::wide_add(s.xq_x_off, xqx);
        s.xq_end_floats = xw::wide_add(s.xq_g_off, xqg);
    }

    const size_t base_need = xq ? s.xq_end_floats : prompt_floats;
    s.p_alloc_floats = std::max({p_floats, base_need, xdense_floats, s.wide_moe_floats, s.wide_q_floats});
    const size_t p_bytes = xw::wide_bytes(s.p_alloc_floats, sizeof(float));
    if (s.wide_moe_bytes > 0 && p_bytes < s.wide_moe_bytes)
        throw std::runtime_error("multi: wide MoE scratch exceeds P");
    if (s.wide_q_bytes > 0) {
        const size_t xq_x_bytes = xw::wide_bytes(s.xq_x_off, sizeof(float));
        if (p_bytes < s.wide_q_bytes || xq_x_bytes < s.wide_q_bytes)
            throw std::runtime_error("multi: wide XQ scratch exceeds P or overlaps xqX");
    }
    if (xq && (s.xq_x_off > s.xq_g_off || s.xq_g_off > s.xq_end_floats || s.xq_end_floats > s.p_alloc_floats))
        throw std::runtime_error("multi: XQ sum offsets exceed P");
    return s;
}
#endif

} // namespace ink::multi
