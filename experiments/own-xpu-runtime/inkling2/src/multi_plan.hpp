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

enum class Ring9Mode { Off, On, Auto };
inline Ring9Mode parse_ring9(const char *value) {
    if (!value || (value[0] == 'a' && value[1] == 'u' && value[2] == 't' && value[3] == 'o' && value[4] == '\0'))
        return Ring9Mode::Auto;
    if (value[0] == '0' && value[1] == '\0') return Ring9Mode::Off;
    if (value[0] == '1' && value[1] == '\0') return Ring9Mode::On;
    throw std::runtime_error("INK_RING9: expected exactly 0, 1 or auto");
}
constexpr bool ring9_enabled(Ring9Mode mode, int seqs, int ctx) {
    return mode == Ring9Mode::On || (mode == Ring9Mode::Auto && seqs > 16 && ctx > 4096);
}
constexpr bool wide_moe_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }
constexpr bool wide_out_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }
constexpr bool wide_out_paired(int ntok) { return ntok > 16; }
constexpr bool wide_prep_rows(int ntok) { return ntok >= 9 && ntok <= xw::TOK_MAX; }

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
    bool wide_xq = true;
    bool wide_out = true;
    bool wide_prep = true;
    Ring9Mode ring9 = Ring9Mode::Auto;
    // default 1 since 8f2e25bd3a (B=32: bit-identical, -1.47 ms per step); INK_SWA_CS1=0 = CS2
    bool swa_cs1 = true;
    int wide_dense = 2;
};
inline WideConfig wide_config_from_env() {
    WideConfig c;
    c.wide_moe = env_bool("INK_WIDE_MOE", true);
    c.wide_fullk = env_bool("INK_WIDE_FULLK", true);
    c.wide_xq = env_bool("INK_WIDE_XQ", true);
    c.wide_out = env_bool("INK_WIDE_OUT", true);
    c.wide_prep = env_bool("INK_WIDE_PREP", true);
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
