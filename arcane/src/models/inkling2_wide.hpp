#pragma once
// models/inkling2_wide.hpp — Inkling-2-Mini wide multi-sequence decode on one card (Wave-8U M6).
//
// Up to 32 sequences ("slots"), each with its own position, KV history and convolution histories. A wide step advances
// W listed sequences by one token each as W rows of one forward pass; a prompt step feeds up to `chunk` tokens of one
// sequence. In lossless mode every row is bit for bit the row a one-sequence Inkling2Graph would compute:
//   - row-wise work (embedding, depth mixes, norms, loop controls, every projection, router, experts, head, arg-max) runs
//     at M = W rows through the shared kernels, whose rows do not depend on the step's other rows (the Inkling kernel
//     contract; a native M-row step's rows equal its one-row steps' logits, Wave-8U probe M 2..32);
//   - per-sequence work (Q/K/V/R prep with the K/V short convolutions, windowed and full attention, the attention and FFN
//     post convolutions) runs through the wide kernels of shared/xe2_swa_relpe.hpp, the one-token kernels with each row
//     addressing its own sequence's caches, states and position;
//   - one-row steps (W = 1, or a one-token prompt chunk) take the one-card graph's M = 1 path with the fused convolution
//     tails pointed at the sequence's states.
// Windowed (SWA) histories keep 1,152 positions per sequence (the Ring9 map: nine 128-position blocks, position p at
// p mod 1,152); full-attention histories are linear to the context. Prompt steps run the windowed applications on a
// shared 2,048-position staging ring: the sequence's last window is gathered there, the step's K / V are written and
// read there, and the step's positions are committed back to the sequence's ring (bit copies for FP16, quantized for Q8/Q4).
//
// Clean-room: built only from shared/ primitives and this engine's model loader conventions (no inkling2/ sources).
// One dedicated SYCL context; device allocations keep a 512 MiB reserve; host staging is ordinary 4 KiB-aligned
// pageable memory (no USM host allocations, no mlock). A failed step drains the queue and leaves the graph unusable
// until init().

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// Pure loop-alias helpers: no SYCL dependency, shared with the GPU paths below and CPU-tested directly.
namespace b70::ink_wide_loop_detail {

inline bool is_loop_alias(const std::unordered_map<std::string, int64_t>& meta_i) noexcept {
    return meta_i.contains("inkling2_loop.embedding_length");
}

inline constexpr const char* meta_prefix(bool loop_alias) noexcept {
    return loop_alias ? "inkling2_loop." : "inkling2.";
}

inline constexpr int physical_of(int il) noexcept {
    return il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;
}

inline const char* controller_stem(bool per_block, int j) {
    constexpr const char* legacy[] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
    constexpr const char* local[] = {"loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"};
    return per_block ? local[j] : legacy[j];
}

inline int64_t attention_at(const std::unordered_map<std::string, std::vector<int64_t>>& meta_ia,
                            const std::string& full_key, size_t index, size_t expected_size) {
    const auto it = meta_ia.find(full_key);
    if (it == meta_ia.end() || it->second.size() != expected_size || index >= it->second.size())
        throw std::invalid_argument("Unsupported Inkling attention pattern: " + full_key);
    return it->second[index];
}

// Concatenated blk.6..17 loop_msg_query rows ([Q,K,V,FFN] each) -> [Q,FFN] loop_query and [K,V] loop_kv_query,
// 24 rows of `width` in each destination bank (identical row order and bits to Inkling2Graph).
inline void repack_loop_queries(const float* msg, float* query, float* kv_query, size_t width) {
    for (size_t k = 0; k < 12; ++k) {
        const char* src = reinterpret_cast<const char*>(msg + k * 4 * width);
        char* dst_q = reinterpret_cast<char*>(query + 2 * k * width);
        char* dst_kv = reinterpret_cast<char*>(kv_query + 2 * k * width);
        std::memcpy(dst_q, src, width * sizeof(float));
        std::memcpy(dst_q + width * sizeof(float), src + 3 * width * sizeof(float), width * sizeof(float));
        std::memcpy(dst_kv, src + width * sizeof(float), 2 * width * sizeof(float));
    }
}

} // namespace b70::ink_wide_loop_detail

#ifndef B70_INK_WIDE_LOOP_DETAIL_ONLY
#ifdef B70_SHARED_HOST_ONLY
#include "../../include/runtime/xe2_host_cache.hpp"
#include "../../include/runtime/prefix_lcp_tracker.hpp"
#else
#include "xe2_host_cache.hpp"
#include "prefix_lcp_tracker.hpp"
#include "model_sampling.hpp"
#include "device.hpp"
#include "xe2_depth_mix.hpp"
#include "xe2_inkling_ops.hpp"
#include "xe2_inkling_wide_fast.hpp"
#include "xe2_nvfp4_moe_dpas_wide.hpp"
#include "xe2_swa_relpe.hpp"
#include "xe2_swa_relpe_q8.hpp"
#include "xe2_swa_relpe_q8_xmx.hpp"
#endif
#include "xe2_swa_relpe_q4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::ink_wide_cache_detail {

inline bool enabled_by_default(const char* raw) {
    if (!raw || !*raw) return true;
    std::string mode(raw);
    for (char &c : mode) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return mode != "0" && mode != "false" && mode != "off" && mode != "no";
}

inline int lcp_target(size_t planned, size_t restored, int n, size_t minimum, int hint,
                      int capacity, bool enabled) noexcept {
    if (!enabled) return 0;
    const size_t lo = std::max(minimum, restored + PrefixLcpTracker::kMinGainTokens);
    const size_t hi = size_t(std::min(n, capacity) - 1);
    if (lo > hi) return 0;
    // Learned targets already reserve the tracker's tail. A burst hint can leave just one WC row.
    if (hint > 0) planned = std::max(planned, std::clamp(size_t(hint), lo, hi));
    return planned >= lo && planned <= hi ? int(planned) : 0;
}

inline constexpr bool clear_lcp_on_pos0(bool armed, size_t saved) noexcept {
    return !armed || saved > 0;
}

// A peer may have saved a shared prefix since this slot's WR. Exclude the full
// prompt so that an exact entry can still be refreshed with a new next token.
inline size_t snapshot_protection(HostPrefixCache& cache, const HostCacheKey& key,
                                  const std::vector<int32_t>& ids, int32_t next_tok, size_t protect) {
    if (protect == 0 && next_tok >= 0 && ids.size() >= 2) {
        if (const auto* pfx = cache.find_longest_prefix(key, ids.data(), ids.size() - 1, false, true))
            protect = pfx->tokens.size();
    }
    return protect;
}

// The TU passes use_q8_kv only for non-Lossless wide mode without an FP16 override.
inline bool use_q4(bool use_q8_kv, const char *flag) {
    if (!use_q8_kv || !flag || std::string_view(flag) != "1") return false;
#ifdef B70_XE_LPG
    throw std::invalid_argument("B70_INK_WIDE_KV_Q4=1 requires BMG XMX");
#else
    return true;
#endif
}

// Canonical KV format string reported by the graph and CLI ("q4" matches qualify_wide_tasks.py).
inline const char* kv_fmt_name(bool q8_kv, bool q4_kv) noexcept {
    return q4_kv ? "q4" : (q8_kv ? "q8_0" : "f16");
}

// The shared key has only a Boolean for compressed KV. Reserve a bit in
// this graph's private arithmetic fingerprint to distinguish Q4 at lookup.
inline constexpr int q4_tag = 4;
inline int cache_format(const HostCacheKey& key) {
    if (key.quality_mode & q4_tag) return key.q8_kv ? 2 : -1;
    return key.q8_kv ? 1 : 0;
}

struct SnapshotHeader {
    uint32_t magic = 0x494e4b57;
    uint16_t version = 1, kv_format = 0;  // 0 = FP16, 1 = Q8 + FP32 scales, 2 = asymmetric Q4
    uint32_t pos = 0, conv_bytes = 0;
    uint64_t kv_bytes = 0;
    std::array<uint32_t, 48> keep{};
    bool operator==(const SnapshotHeader&) const = default;
};
static_assert(sizeof(SnapshotHeader) == 216);

// Each application stores consecutive chunks of K rows followed by the same chunk of V rows.
inline size_t snapshot_layout(SnapshotHeader& hdr, int pos, int tail, size_t conv_bytes, size_t kv_width,
                              int format = 0) {
    if (pos <= 0 || conv_bytes > UINT32_MAX || conv_bytes > SIZE_MAX - sizeof(hdr) ||
        kv_width == 0 || kv_width > SIZE_MAX / (2 * sizeof(uint16_t))) return 0;
    // PackLayout aligns scales to 256 bytes. Inkling rows already meet that alignment for every chunk.
    if (format < 0 || format > 2 || (format == 1 && kv_width % 256 != 0) ||
        (format == 2 && kv_width != swa_relpe_q4::heads * 128)) return 0;
    hdr = {};
    hdr.kv_format = uint16_t(format);
    hdr.pos = uint32_t(pos);
    hdr.conv_bytes = uint32_t(conv_bytes);
    const size_t row = format == 2 ? 2 * swa_relpe_q4::side_bytes :
                       format == 1 ? 2 * (kv_width + kv_width / 128 * sizeof(float)) : kv_width * 2 * sizeof(uint16_t);
    size_t bytes = sizeof(hdr) + conv_bytes;
    for (size_t il = 0; il < hdr.keep.size(); ++il) {
        const size_t keep = il % 6 == 5 ? pos : std::min(pos, tail);
        if (keep > (SIZE_MAX - bytes) / row) return 0;
        hdr.keep[il] = uint32_t(keep);
        bytes += keep * row;
    }
    hdr.kv_bytes = bytes - sizeof(hdr) - conv_bytes;
    return bytes;
}

inline bool valid_snapshot(const HostCacheEntry& entry, const SnapshotHeader& expected, size_t bytes) {
    if (bytes < sizeof(expected) || entry.payload_bytes != bytes || entry.rank_blobs.size() != 1 ||
        entry.rank_blobs[0].count != bytes || !entry.rank_blobs[0].data()) return false;
    SnapshotHeader actual;
    std::memcpy(&actual, entry.rank_blobs[0].data(), sizeof(actual));
    return actual.kv_format == cache_format(entry.key) && actual == expected;
}

#ifdef B70_SHARED_HOST_ONLY
// Host tests use the same element mapping without the SYCL attention header.
namespace swa_relpe { inline constexpr int RING9 = 9 * 128; }
#endif
static_assert(swa_relpe::RING9 == 1152);

inline constexpr int history_row(bool ring9, int p0, int p) noexcept {
    return ring9 ? ((p0 + p) % swa_relpe::RING9) : (p0 + p);
}

template<bool Pack, typename Half>
struct KvCopy {
    Half *key, *value, *stage_key, *stage_value;
    int kv_width, vld, p0;
    bool ring9;

    void copy(size_t i) const {
        const int p = int(i / kv_width), c = int(i % kv_width);
        const int slot_p = history_row(ring9, p0, p);
        const size_t k = size_t(slot_p) * kv_width + c, v = size_t(c) * vld + slot_p;
        if constexpr (Pack) {
            stage_key[i] = key[k];
            stage_value[i] = value[v];
        } else {
            key[k] = stage_key[i];
            value[v] = stage_value[i];
        }
    }
#ifndef B70_SHARED_HOST_ONLY
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const { copy(it.get_global_linear_id()); }
#endif
};
#ifndef B70_SHARED_HOST_ONLY
using InkWideKvPackKernel = KvCopy<true, sycl::half>;
using InkWideKvUnpackKernel = KvCopy<false, sycl::half>;
#endif
} // namespace b70::ink_wide_cache_detail

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

// ---- Selective table save (#232) ----------------------------------------------------------------------------------
// A step saves a block state's table row (its scale and its scores with all 56 table query rows: seven groups of 8) the
// first time a table mix reads that state. Most groups of most rows are never read. replay() walks the step's schedule
// (Inkling2WideGraph::forward_blocks: its 48 visits, the bank save / restore of the looped passes and every table mix)
// once and keeps, per state buffer, the groups of every query row a table mix reads against it; the graph saves only
// those groups (depth_mix::MixArgs::save_qg_mask) and block_mix_args refuses any table read outside them.
// The previous pass's messages read no table scores at any step size: rows <= FeedbackMessages::max_rows take bank[0]'s
// saved scale only (always saved), larger steps mix loop_res_query / loop_kv_res_query rows, which have no table rows.
namespace ink_wide_save {
inline constexpr int visits = 24, applications = 48;
// State buffers: 0 the embedding rows, 1 + k boundary k (k = 0..7), 9 + i rolling row i (never saved).
inline constexpr int embedding_id = 0, boundary_id = 1, rolling_id = 9, states = 11;
enum Kind : int { ATTENTION = 0, FFN = 1, FINAL = 2 };
// The table query rows in order (Inkling2WideGraph::init_mix_tables): visit p's attention-input query (p > 0; three
// rows when p % 6 == 5), then its FFN query, for p = 0..23; then the final query. f(kind, visit, rows).
template <class F> constexpr void for_each_query(F &&f) {
    for (int p = 0; p < visits; ++p) {
        if (p > 0) f(ATTENTION, p, p % 6 == 5 ? 3 : 1);
        f(FFN, p, 1);
    }
    f(FINAL, 0, 1);
}
inline constexpr int group_rows = 8;   // query rows per saved group (depth_mix SAVE_QG)
// bit q / group_rows of every query row q in [q0, q0 + rows)
constexpr uint32_t query_groups(int q0, int rows) {
    uint32_t g = 0;
    for (int q = q0; q < q0 + rows; ++q) g |= 1u << (q / group_rows);
    return g;
}
struct Reads {
    std::array<uint32_t, states> groups{};   // per state buffer: the query groups read against its saved row
    int nqa = 0;                             // table query rows
    int mixes = 0;                           // table mixes of a step
    bool ok = true;                          // false: a list overflowed (not Inkling's schedule)
};
constexpr Reads replay() {
    std::array<int, visits> attention{}, ffn{};
    int final_row = 0, nqa = 0;
    for_each_query([&](int kind, int p, int rows) {
        (kind == ATTENTION ? attention[size_t(p)] : kind == FFN ? ffn[size_t(p)] : final_row) = nqa;
        nqa += rows;
    });
    Reads r{};
    r.nqa = nqa;
    struct List {
        std::array<int, 12> id{};
        int n = 0;
    };
    List saved{}, prelude{};
    int cur = embedding_id, prelude_cur = embedding_id;
    // a table mix of query rows [q0, q0 + rows): every saved state (none: no table) is read for those rows
    auto mix = [&](int q0, int rows) {
        if (saved.n == 0) return;
        ++r.mixes;
        for (int i = 0; i < saved.n; ++i) r.groups[size_t(saved.id[size_t(i)])] |= query_groups(q0, rows);
    };
    for (int il = 0; il < applications; ++il) {
        const int p = il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;
        if (il == 6) { prelude = saved; prelude_cur = cur; }
        if (il == 18 || il == 30) { saved = prelude; cur = prelude_cur; }   // (the bank: no table scores, above)
        if (p > 0) mix(attention[size_t(p)], p % 6 == 5 ? 3 : 1);           // attention_inputs (both paths)
        if (p % 6 == 0) {
            if (saved.n == int(saved.id.size())) { r.ok = false; return r; }
            saved.id[size_t(saved.n++)] = cur;
        }
        mix(ffn[size_t(p)], 1);
        cur = il % 6 == 5 ? boundary_id + il / 6 : rolling_id + il % 2;
    }
    mix(final_row, 1);
    return r;
}
} // namespace ink_wide_save
static_assert(ink_wide_save::group_rows == depth_mix::detail::SAVE_QG, "Inkling selective save: query group rows");

class Inkling2WideGraph final : public ModelGraph {
public:
    static constexpr int width = 2304, expert_width = 1152, experts_per_layer = 128, top_k = 8;
    static constexpr int vocab = 200058, padded_vocab = 201024;
    static constexpr int max_slots = 32;
    static constexpr int block_width = 2304, query_heads = 24, kv_heads = 8, head_width = 128;
    static constexpr int kv_width = kv_heads * head_width, query_width = query_heads * head_width;
    static constexpr int rel_width = 16, window = 1024, applications = 48;
    // The prompt gather rounds its first read down by up to 15 positions. Wide decode needs only window - 1.
    static constexpr int swa_snapshot_tail = window + 16;
    static_assert(swa_snapshot_tail <= swa_relpe::RING9);
    static constexpr size_t conv_stride = 3 * (2 * kv_width + 2 * block_width);
    static constexpr size_t conv_all = size_t(applications) * conv_stride;
    static constexpr float norm_epsilon = 1.0e-6f;
    static constexpr size_t reserve_bytes = size_t(512) << 20;
    static constexpr int verify_max = 8;
    static constexpr int stage_ring = 2048;                                  // prompt staging ring (positions)
    static constexpr int max_prompt_chunk = stage_ring - window - 15;        // a prompt step + its window fit the ring

private:
    GGUFFile gg;
    DeviceContext dc;
    const int capacity, nslots, chunk, batch;
    const bool q8_kv = false;
    const bool q4_kv = ink_wide_cache_detail::use_q4(q8_kv, std::getenv("B70_INK_WIDE_KV_Q4"));
    size_t memory_budget = 0;
    bool usable = false;

    std::unordered_map<std::string, const uint8_t*> weights;
    std::unordered_map<const uint8_t*, const uint32_t*> expanded, compact_projections;
    std::unordered_map<const uint8_t*, bool> scalar_layout;
    nvfp4::Workspace nv_ws{};
    const bool compact_nv = [] {
        const char *v = std::getenv("B70_INKLING_NV_COMPACT");
        return !v || std::string_view(v) != "0";
    }();
    const bool nvfp4_dpas_on = [this] {
        const char* v = std::getenv("INK_NVFP4_DPAS_NONLOSSLESS");
        return nvfp4_dpas_wide::supported && compact_nv && batch >= 2 && v && std::string_view(v) == "1";
    }();
    // Wave-25V: single-plane kernels for wide steps of 9..32 rows, non-lossless mode only. Each group has an opt-out
    // ("0" restores the lossless kernels): projections, output head, blk.20..23 experts, controllers + router.
    bool fast_group(const char* name) const {
        return inkling_wide_fast::supported && nvfp4_dpas_on && ink_wide_cache_detail::enabled_by_default(std::getenv(name));
    }
    const bool wide_fast_proj_on = fast_group("B70_INK_WIDE_FAST_PROJ");
    const bool wide_fast_head_on = fast_group("B70_INK_WIDE_FAST_HEAD");
    const bool wide_fast_tail_on = fast_group("B70_INK_WIDE_FAST_TAIL");
    const bool wide_fast_ctl_on = fast_group("B70_INK_WIDE_FAST_CTL");
    // Wave-25W: finer GateUp K split for the blk.0..19 experts; XMX windowed attention and prep on the Q8 KV cache.
    const bool wide_fast_nvf4_on = fast_group("B70_INK_WIDE_FAST_NVF4");
    const bool wide_fast_attn_on = fast_group("B70_INK_WIDE_FAST_ATTN");
    bool fast_rows = false;   // the running step is a wide step inside the fast kernels' row range
    nvfp4_dpas_wide::Workspace dpas_wide_ws{};
    int32_t *group_offsets = nullptr;
    uint16_t *grouped_hidden = nullptr;
    struct RawScales { const uint32_t *gu = nullptr, *dn = nullptr; };
    std::array<RawScales, 20> raw_scales{};
    float *embedding = nullptr, *router_logits = nullptr, *route_weights = nullptr;
    float *expert_hidden = nullptr, *logits_buf = nullptr, *head_lanes = nullptr;
    size_t head_lanes_cap = 0;   // floats of head_lanes: inkling_ops::head_lanes_capacity(32, width)
    int32_t *head_part_ids = nullptr, *route_ids = nullptr, *next_ids = nullptr;
    // Step inputs as separately typed device buffers (zero reinterpret_cast object-lifetime UB).
    int32_t *input_ids = nullptr;
    swa_relpe::WideRow *rows_dev = nullptr;
    int logit_rows = 1;

    struct VisitWeights {
        std::string prefix;
        const float *query = nullptr, *ffn_query = nullptr, *ffn_norm = nullptr;
        const float *norm[3]{};
        const float *qclip = nullptr, *rclip = nullptr, *bias = nullptr;
        const float *kconv = nullptr, *vconv = nullptr, *aconv = nullptr, *fconv = nullptr;
        const void *down[4]{}, *gain[4]{}, *forget[4]{};
        bool packed_control = false;
    };
    const inkling_ops::FeedbackMessages feedback_mix{/*wide=*/true};
    struct BlockScratch {
        std::array<float*, 8> boundary{};
        float *rolling[2]{};
        uint16_t *proj_parts = nullptr;
        size_t proj_parts_elems = 0;
        float *decode_messages = nullptr;
        float *loop_messages = nullptr, *mixed = nullptr, *controlled = nullptr, *normalized = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *r = nullptr, *rc = nullptr;
        float *table = nullptr, *tau = nullptr, *gate = nullptr;
        float *sink = nullptr, *kdyn = nullptr, *vdyn = nullptr, *att = nullptr, *projected = nullptr;
        float *attn_out = nullptr, *ffn_in = nullptr, *ffn_out = nullptr, *combined = nullptr, *z = nullptr;
    } bs;
    // Per application, every slot's history: K [slot][npos][kv_width], V transposed [slot][kv_width][vld].
    struct History {
        swa_relpe_q4::Cache q4;
        sycl::half *key = nullptr, *value = nullptr;
        size_t slot_halves = 0;
        int8_t *key_q8 = nullptr, *val_q8 = nullptr;
        float *key_sc = nullptr, *val_sc = nullptr;
        size_t slot_elems = 0, slot_scales = 0;
        int vld = 0;
        bool ring9 = false;
    };
    std::array<History, applications> history{};
    sycl::half *stage_key = nullptr, *stage_value = nullptr;   // [stage_ring][kv_width], [kv_width][stage_ring]
    float *states = nullptr;                                    // [2][nslots][conv_all]
    std::array<VisitWeights, 24> visit_weights{};
    swa_relpe::Workspace attn_workspace;
    const float *loop_query = nullptr, *loop_kv_query = nullptr;
    const float *final_query = nullptr, *final_norm = nullptr;

    std::unordered_map<const float*, int> mix_query_index;
    std::array<const float*, 9> saved_boundaries{};
    size_t num_saved = 0;
    int query_count = 0;
    const float **decode_queries = nullptr;
    float *decode_inv = nullptr, *decode_scores = nullptr;
    // Selective table save (#232; B70_INK_WIDE_SELECTIVE_SAVE=0 saves every group): per state buffer (ink_wide_save
    // ids) its rows and the query groups its table row keeps, from ink_wide_save::replay() at init.
    const bool selective_save = env_flag("B70_INK_WIDE_SELECTIVE_SAVE", true);
    // Wave-25C (WC): slot-addressed chunked prefill (prefill_slot_chunk). B70_INK_WIDE_XMX_PREFILL=0|false|off|no
    // (any case) withdraws slot_chunk=1 so the server falls back to masked wide prompt rows.
    const bool wide_xmx_prefill_on = ink_wide_cache_detail::enabled_by_default(std::getenv("B70_INK_WIDE_XMX_PREFILL"));
    const bool wide_host_cache_on = ink_wide_cache_detail::enabled_by_default(std::getenv("B70_INK_WIDE_HOST_CACHE"));
    HostPrefixCache hc_ = [] {
        const auto cfg = parse_host_cache_env(1, true); // One LRU budget per replica, shared by all slots.
        return HostPrefixCache(cfg.enabled, cfg.max_bytes, cfg.min_tokens);
    }();
    PrefixLcpTracker prefix_lcp_;
    std::vector<std::vector<int32_t>> slot_token_history_;
    std::vector<int> slot_lcp_target_;
    std::vector<size_t> slot_lcp_saved_;
    std::vector<uint8_t> slot_lcp_armed_;
    std::array<const float*, ink_wide_save::states> save_states{};
    std::array<uint32_t, ink_wide_save::states> save_groups{};

    // Host side (declared after the context; the destructor drains the queue first).
    PageAlignedBuffer<swa_relpe::WideRow> staged_rows;
    PageAlignedBuffer<int32_t> staged_ids, pick_host;
    std::vector<int> seq_position, seq_parity;
    int valid_rows = 0;
    // Opt-in profiler (B70_PROF=1; diagnostics only, never a speed measurement): decode steps (wide, and one row of slot 0
    // through forward_chunk) and prompt steps.
    ProfAccum wide_prof{"inkling-wide"}, prompt_prof{"inkling-wide-prompt"};
    ProfAccum* prof = nullptr;
    bool serial_decode_ = false;   // of the running forward_chunk
    // Last set_prefill_future_tokens: a chunk is announced, more follow it, the prompt loop's closing call is due.
    bool prompt_hint_ = false, prompt_more_ = false, prompt_closing_ = false;

    // ---- allocation with the card reserve ----------------------------------------------------------------------
    template<class T> T* alloc(size_t count) {
        if (dc.total_vram_bytes > memory_budget || count > (memory_budget - dc.total_vram_bytes) / sizeof(T))
            throw std::runtime_error("Inkling2WideGraph allocation would exhaust the 512 MiB card reserve");
        const size_t free = dc.effective_free_mem();
        if (free < reserve_bytes || count > (free - reserve_bytes) / sizeof(T))
            throw std::runtime_error("Insufficient free memory for this Inkling wide allocation");
        return dc.alloc_dev<T>(count);
    }
    bool room(size_t bytes) const {
        const size_t free = dc.effective_free_mem();
        return free >= reserve_bytes && bytes <= free - reserve_bytes && dc.total_vram_bytes <= memory_budget &&
               bytes <= memory_budget - dc.total_vram_bytes;
    }
    const float* weight_f32(const std::string& name) const {
        return reinterpret_cast<const float*>(weights.at(name));
    }
    float* state_block(int par, int slot) { return states + (size_t(par) * nslots + size_t(slot)) * conv_all; }

    static int checked_slots(int slots) {
        if (slots < 1 || slots > max_slots) throw std::invalid_argument("Inkling2WideGraph: slots must be 1..32");
        return slots;
    }
    static int checked_chunk(int ctx, int chunk) {
        if (ctx < 1 || chunk < 1) throw std::invalid_argument("Inkling2WideGraph: context and prompt chunk must be positive");
        return std::min({ctx, chunk, max_prompt_chunk});
    }
    static int physical_of(int il) { return ink_wide_loop_detail::physical_of(il); }
    static const char* controller_stem(bool per_block, int j) {
        return ink_wide_loop_detail::controller_stem(per_block, j);
    }

    // ---- model validation and upload (the one-card graph's layouts) ----------------------------------------------
    static std::vector<const TensorInfo*> validate_model(GGUFFile& gg) {
        std::vector<const TensorInfo*> model_weights;
        if (gg.cfg.arch != "inkling2" && gg.cfg.arch != "inkling2_loop")
            throw std::invalid_argument("Inkling2WideGraph requires an Inkling-2-Mini GGUF");
        const bool loop_alias = ink_wide_loop_detail::is_loop_alias(gg.meta_i);
        const std::string meta_prefix = ink_wide_loop_detail::meta_prefix(loop_alias);
        auto integer = [&](const char* key, int expected) {
            const auto full = meta_prefix + key;
            const auto it = gg.meta_i.find(full);
            if (it == gg.meta_i.end() || it->second != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling geometry: ") + full);
        };
        integer("embedding_length", width); integer("block_count", loop_alias ? 24 : 48);
        if (loop_alias) {
            integer("loop.varying", 0); integer("loop.start", 6); integer("loop.end", 18); integer("loop.count", 3);
        } else {
            integer("loop.core_start", 6); integer("loop.core_end", 18); integer("num_loops", 3);
        }
        integer("loop.gate_rank", 64); integer("attn_res.block_size", 6);
        integer("shortconv.l_cache", 4); integer("expert_count", experts_per_layer);
        integer("expert_used_count", top_k); integer("expert_feed_forward_length", expert_width);
        integer("attention.sliding_window", 1024); integer("attention.relative_extent", 1024);
        integer("attention.relative_length", 16); integer("attention.key_length", 128);
        integer("attention.value_length", 128); integer("vocab_size", padded_vocab);
        integer("vocab_size_unpadded", vocab);
        auto param = [&](const char* key, float expected) {
            const auto full = meta_prefix + key;
            const auto it = gg.meta_f.find(full);
            if (it == gg.meta_f.end() || float(it->second) != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling parameter: ") + full);
        };
        param("attention.layer_norm_rms_epsilon", 1e-6f); param("attention.qk_clip", std::sqrt(512.f));
        param("attention.relative_clip", 8); integer("attention.log_scale_floor", 8192);
        param("attention.log_scale_alpha", .1f); param("activation.situ_beta", 4);
        param("activation.situ_linear_beta", 25); param("expert_weights_scale", 8);
        param("final_logit_softcapping", 30);
        for (int i = 0; i < 48; ++i) {
            auto check = [&](const char* key, int value) {
                const auto full = meta_prefix + "attention." + key;
                const size_t ai = size_t(loop_alias ? physical_of(i) : i);
                if (ink_wide_loop_detail::attention_at(gg.meta_ia, full, ai, loop_alias ? 24u : 48u) != value)
                    throw std::invalid_argument(std::string("Unsupported Inkling attention pattern: ") + full);
            };
            check("head_count", 24); check("head_count_kv", 8); check("sliding_window_pattern", i % 6 != 5);
        }
        auto shape = [&](const std::string& key, uint32_t type, int k, int n = 1, int e = 1) {
            const auto& t = gg.require(key);
            if (t.type != type || t.ne[0] != unsigned(k) || t.ne[1] != unsigned(n) ||
                t.ne[2] != unsigned(e) || t.ne[3] != 1)
                throw std::invalid_argument("Unexpected Inkling weight type or shape: " + key);
            model_weights.push_back(&t);
        };
        shape("token_embd.weight", GGML_Q8_0, width, padded_vocab);
        shape("output.weight", GGML_Q6_K, width, padded_vocab);
        for (auto key : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"})
            shape(key, GGML_F32, width);
        if (!loop_alias)
            for (auto key : {"loop_res_query.weight", "loop_kv_res_query.weight"}) shape(key, GGML_F32, width, 24);
        for (int p = 0; p < 24; ++p) {
            auto prefix = "blk." + std::to_string(p) + ".";
            auto f = [&](const std::string& name, int k, int n = 1) { shape(prefix + name, GGML_F32, k, n); };
            auto mat = [&](const char* name, int k, int n) {
                auto key = prefix + name;
                auto type = gg.require(key).type;
                if (type != GGML_Q8_0 && type != GGML_Q6_K && type != GGML_Q5_K)
                    throw std::invalid_argument("Unsupported attention projection: " + key);
                shape(key, type, k, n);
            };
            for (auto key : {"attn_q.weight", "attn_gate.weight"}) mat(key, width, 3072);
            for (auto key : {"attn_k.weight", "attn_v.weight"}) mat(key, width, 1024);
            mat("attn_output.weight", 3072, width); mat("attn_rel.weight", width, 384);
            shape(prefix + "attn_sink_proj.weight", GGML_BF16, width, 24);
            f("attn_q_clip.weight", 128, 24); f("attn_rel_clip.weight", 16, 24);
            f("attn_rel_bias.weight", 16, 1024);
            for (auto key : {"attn_k_conv.weight","attn_v_conv.weight"}) f(key, 4, 1024);
            for (auto key : {"attn_post_conv.weight","ffn_post_conv.weight"}) f(key, 4, width);
            if (p % 6 == 5) {
                for (auto key : {"attn_k_conv_proj.weight","attn_v_conv_proj.weight"})
                    shape(prefix + key, GGML_BF16, width, 32);
                for (auto key : {"attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"})
                    f(key, width);
            } else f("attn_norm.weight", width);
            if (p > 0) f("attn_res_query.weight", width, p % 6 == 5 ? 3 : 1);
            f("ffn_res_query.weight", width); f("ffn_norm.weight", width);
            f("ffn_gate_inp.weight", width, 128); f("exp_probs_b.bias", 128);
            shape(prefix + "ffn_gate_up_exps.weight", p < 20 ? GGML_NVFP4 : p < 22 ? GGML_Q5_K :
                  p == 22 ? GGML_Q4_K : GGML_IQ4_XS, width, 2 * expert_width, 128);
            shape(prefix + "ffn_down_exps.weight", p < 20 ? GGML_NVFP4 : p < 23 ? GGML_Q5_0 : GGML_IQ4_NL,
                  expert_width, width, 128);
            for (auto scale : {"ffn_gate_up_exps.scale", "ffn_down_exps.scale"})
                if (gg.find(prefix + scale) || p < 20) f(scale, 128);
            if (p >= 6 && p < 18) {
                if (loop_alias) f("loop_msg_query.weight", width, 4);
                for (int j = 0; j < 4; ++j) {
                    const std::string stem = controller_stem(loop_alias, j);
                    f(stem + "down.weight", width * 2, 64);
                    f(stem + "gain.weight", 64, width); f(stem + "forget.weight", 64, width);
                }
            }
        }
        std::sort(model_weights.begin(), model_weights.end(), [](auto a, auto b) { return a->offset < b->offset; });
        return model_weights;
    }

    // Each host layout is prepared in 4 KiB-aligned pageable memory and copied; any wait failure drains first so
    // caller-local staging never unwinds while a copy is still in flight.
    void upload(uint8_t* dst, const void* src, size_t bytes) {
        try {
            dc.q.memcpy(dst, src, bytes);
            dc.q.wait_and_throw();
        } catch (...) {
            drain();
            throw;
        }
    }
    void download(void* dst, const void* src, size_t bytes) {
        try {
            dc.q.memcpy(dst, src, bytes);
            dc.q.wait_and_throw();
        } catch (...) {
            drain();
            throw;
        }
    }
    void load_weights(const std::vector<const TensorInfo*>& ordered) {
        PageAlignedBuffer<uint8_t> stage;
        stage.resize(8u << 20);
        for (const auto* t : ordered) {
            // Only the per-block controllers are deferred. The two global loop queries stay F32.
            if (t->name.find(".loop_") != std::string::npos &&
                (t->name.ends_with("_down.weight") || t->name.ends_with("_gain.weight") ||
                 t->name.ends_with("_forget.weight"))) continue;
            const int k = int(t->ne[0]), n = int(t->ne[1]);
            const bool packed = t->name.starts_with("blk.") && t->ne[2] == 1 &&
                                (t->type == GGML_Q8_0 || t->type == GGML_Q6_K || t->type == GGML_BF16);
            const bool is_head = t->name == "output.weight";
            const bool tail = t->ne[2] == experts_per_layer && t->type != GGML_NVFP4;
            const bool scalar = t->name.ends_with("ffn_gate_inp.weight") || (t->type == GGML_Q5_K && !tail);
            const bool high16 = scalar && t->type == GGML_F32 && inkling_ops::exact_high16(t->host_ptr, size_t(n) * k);
            const size_t bytes = scalar ? size_t(n) * k * (high16 ? 2 : 4)
                               : tail ? size_t(experts_per_layer) * inkling_ops::packed_tail_bytes(t->type, n, k)
                               : is_head ? inkling_ops::head_bytes(n, k)
                               : packed ? inkling_ops::dense_bytes(t->type, n, k) : t->nbytes;
            uint8_t* dst = alloc<uint8_t>(bytes);
            weights.emplace(t->name, dst);
            if (t->ne[2] == experts_per_layer) {
                const size_t raw_stride = t->nbytes / experts_per_layer;
                const size_t packed_stride = bytes / experts_per_layer;
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(packed_stride / sizeof(uint32_t));
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto* raw = t->host_ptr + size_t(e) * raw_stride;
                    if (tail) inkling_ops::pack_tail_host(t->type, raw, n, k, tile.data());
                    else if (compact_nv) nvfp4::pack_tiles_compact_host(raw, n, k, tile.data());
                    else nvfp4::pack_tiles_host(raw, n, k, tile.data());
                    upload(dst + size_t(e) * packed_stride, tile.data(), packed_stride);
                }
            } else if (scalar) {
                PageAlignedBuffer<uint8_t> tile;
                tile.resize(bytes);
                inkling_ops::pack_scalar_rows(t->type, t->host_ptr, n, k, high16, tile.data());
                upload(dst, tile.data(), bytes);
                scalar_layout.emplace(dst, high16);
            } else if (is_head) {
                constexpr int stripe = 2048;
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(inkling_ops::head_bytes(stripe, k) / sizeof(uint32_t));
                for (int first = 0; first < n; first += stripe) {
                    const int count = std::min(stripe, n - first);
                    const size_t raw_stride = ggml_row_bytes(GGML_Q6_K, k);
                    inkling_ops::pack_head(count, k, t->host_ptr + size_t(first) * raw_stride, tile.data());
                    upload(dst + size_t(first) * inkling_ops::head_bytes(1, k), tile.data(), inkling_ops::head_bytes(count, k));
                }
            } else if (packed) {
                PageAlignedBuffer<uint8_t> tile;
                tile.resize(bytes);
                inkling_ops::pack_dense(t->type, n, k, t->host_ptr, tile.data());
                upload(dst, tile.data(), bytes);
            } else {
                for (size_t off = 0; off < bytes; off += stage.count) {
                    const size_t amount = std::min(stage.count, bytes - off);
                    std::memcpy(stage.data(), t->host_ptr + off, amount);
                    upload(dst + off, stage.data(), amount);
                }
            }
            t->file_ptr->release_pages(t->host_ptr, t->nbytes);
        }
    }

    // Optional operands: only from memory left after every mandatory allocation (KV of every slot included).
    void load_prefill_operands(const std::vector<const TensorInfo*>& model_weights) {
        if (batch < 8) return;
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 || (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const size_t bytes = inkling_ops::projection_xmx_bytes(n, k);
            if (!room(bytes)) break;
            const auto* raw = weights.at(t->name);
            PageAlignedBuffer<uint8_t> packed;
            packed.resize(inkling_ops::dense_bytes(t->type, n, k));
            download(packed.data(), raw, packed.count);
            PageAlignedBuffer<uint32_t> operand;
            operand.resize(bytes / 4);
            inkling_ops::expand_projection_xmx(t->type, n, k, packed.data(), operand.data());
            auto* dst = alloc<uint32_t>(operand.count);
            upload(reinterpret_cast<uint8_t*>(dst), operand.data(), bytes);
            expanded.emplace(raw, dst);
        }
    }
    void load_decode_operands(const std::vector<const TensorInfo*>& model_weights) {
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 || (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const size_t bytes = inkling_ops::projection_decode_bytes(t->type, n, k);
            if (!room(bytes)) break;
            PageAlignedBuffer<uint32_t> operand;
            operand.resize(bytes / 4);
            inkling_ops::pack_projection_decode(t->type, n, k, t->host_ptr, operand.data());
            t->file_ptr->release_pages(t->host_ptr, t->nbytes);
            auto* dst = alloc<uint32_t>(operand.count);
            upload(reinterpret_cast<uint8_t*>(dst), operand.data(), bytes);
            compact_projections.emplace(weights.at(t->name), dst);
        }
    }
    void load_nv_raw_scales() {
        if (nvfp4_dpas_on && batch <= nvfp4_dpas_wide::max_tokens) return;
        if (!compact_nv || batch < 512) return;
        const char *setting = std::getenv("B70_INKLING_NV_RAW8");
        if (setting && std::string_view(setting) == "0") return;
        constexpr std::array<int, 20> order{6,7,8,9,10,11,12,13,14,15,16,17,0,1,2,3,4,5,18,19};
        for (int physical : order) {
            const auto prefix = "blk." + std::to_string(physical) + ".ffn_";
            const auto &gu = gg.require(prefix + "gate_up_exps.weight");
            const auto &dn = gg.require(prefix + "down_exps.weight");
            const size_t bytes = (gu.nbytes + dn.nbytes) / 9;
            const size_t free = dc.effective_free_mem();
            if (!(free > reserve_bytes && bytes <= free - reserve_bytes && bytes <= memory_budget - dc.total_vram_bytes)) break;
            uint32_t* pair = alloc<uint32_t>(bytes / sizeof(uint32_t));
            auto pack = [&](const TensorInfo &t, size_t word_offset) {
                const size_t blocks = t.ne[0] / 64, rows = t.ne[1];
                PageAlignedBuffer<uint32_t> tile;
                tile.resize(blocks * rows);
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto *raw = t.host_ptr + size_t(e) * rows * blocks * 36;
                    for (size_t row = 0; row < rows; ++row)
                        for (size_t j = 0; j < blocks; ++j)
                            std::memcpy(&tile[((row / 16) * blocks + j) * 16 + row % 16], raw + (row * blocks + j) * 36,
                                        sizeof(uint32_t));
                    upload(reinterpret_cast<uint8_t*>(pair + word_offset + size_t(e) * tile.count), tile.data(),
                           tile.count * sizeof(uint32_t));
                }
                t.file_ptr->release_pages(t.host_ptr, t.nbytes);
            };
            pack(gu, 0); pack(dn, gu.nbytes / 36);
            raw_scales[size_t(physical)] = {pair, pair + gu.nbytes / 36};
        }
    }

    void init_moe() {
        auto& w = nv_ws;
        w.max_tokens = batch; w.top_k = top_k; w.n_exp = experts_per_layer;
        w.max_k = width; w.max_n = width;
        w.max_tiles = nvfp4::max_tiles_for(batch, top_k, experts_per_layer);
        if (compact_nv && batch >= 256) group_offsets = alloc<int32_t>((size_t(batch) * 8 + 255) / 256 * 128);
        w.ntiles = alloc<int32_t>(1); w.tile_exp = alloc<int32_t>(w.max_tiles);
        w.tile_n = alloc<int32_t>(w.max_tiles); w.tile_slot = alloc<int32_t>(size_t(w.max_tiles) * nvfp4::TS);
        w.parts = alloc<uint16_t>(size_t(w.max_tiles) * width * 3 * nvfp4::TS);
        if (compact_nv && batch > 8)
            grouped_hidden = alloc<uint16_t>(size_t(w.max_tiles) * expert_width * 3 * nvfp4::TS);
        constexpr size_t small = size_t(width) * 3 * 8;
        w.xparts = alloc<uint16_t>(small); w.hparts = alloc<uint16_t>(small * nvfp4::SMALL_SLOTS);
        w.lead = alloc<uint32_t>(1 + nvfp4::detail::LEAD_W * nvfp4::SMALL_SLOTS);
        w.y = alloc<float>(size_t(batch) * top_k * width);
        expert_hidden = alloc<float>(size_t(batch) * top_k * expert_width);
        route_ids = alloc<int32_t>(size_t(batch) * top_k);
        route_weights = alloc<float>(size_t(batch) * top_k);
        router_logits = alloc<float>(size_t(batch) * experts_per_layer);
        if (nvfp4_dpas_on) {
            static_assert(width == nvfp4_dpas_wide::width && expert_width == nvfp4_dpas_wide::expert_width &&
                          top_k == nvfp4_dpas_wide::top_k && experts_per_layer == nvfp4_dpas_wide::local_experts);
            const int dpas_cap = std::min(batch, nvfp4_dpas_wide::max_tokens);
            const auto s = nvfp4_dpas_wide::workspace_sizes(dpas_cap);
            // DeviceContext owns the original allocation, including the alignment padding.
            uint8_t* raw = alloc<uint8_t>(s.total() + 63);
            const uintptr_t aligned = (reinterpret_cast<uintptr_t>(raw) + 63u) & ~uintptr_t(63u);
            auto* base = reinterpret_cast<uint8_t*>(aligned);
            dc.q.memset(base, 0, s.total());
            dc.q.wait_and_throw();
            dpas_wide_ws = {};
            dpas_wide_ws.max_tokens_cap = dpas_cap;
            size_t at = 0;
            auto carve = [&](auto*& p, size_t bytes) {
                p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
                at += bytes;
            };
            carve(dpas_wide_ws.d_n_groups, s.n_groups);
            carve(dpas_wide_ws.d_g_exp, s.g_exp);
            carve(dpas_wide_ws.d_g_cnt, s.g_cnt);
            carve(dpas_wide_ws.d_g_off, s.g_off);
            carve(dpas_wide_ws.d_row_tok, s.row_tok);
            carve(dpas_wide_ws.d_slot_pos, s.slot_pos);
            carve(dpas_wide_ws.d_block_off, s.block_off);
            carve(dpas_wide_ws.d_x_f16, s.x_f16);
            carve(dpas_wide_ws.d_act_hf, s.act_hf);
        }
    }

    void init_blocks() {
        const int max_step = batch;
        if (capacity > std::numeric_limits<int>::max() - window - 256) throw std::invalid_argument("Inkling context");
        const size_t cells = size_t(max_step) * block_width;
        for (auto &p : bs.boundary) p = alloc<float>(cells);
        for (auto &p : bs.rolling) p = alloc<float>(cells);
        bs.loop_messages = alloc<float>(4 * cells);
        bs.decode_messages = alloc<float>(feedback_mix.cells(max_step));
        bs.mixed = alloc<float>(3 * cells);
        bs.controlled = alloc<float>(3 * cells);
        bs.normalized = alloc<float>(3 * cells);
        bs.proj_parts_elems = inkling_ops::proj_parts_elems(max_step, block_width, query_width);
        bs.proj_parts = alloc<uint16_t>(bs.proj_parts_elems);
        auto matrix = [&](int cols) { return alloc<float>(size_t(max_step) * cols); };
        bs.q = matrix(query_width); bs.k = matrix(kv_width); bs.v = matrix(kv_width);
        bs.r = matrix(query_heads * rel_width); bs.rc = matrix(query_heads * rel_width);
        bs.gate = matrix(query_width); bs.att = matrix(query_width); bs.sink = matrix(query_heads);
        bs.kdyn = matrix(kv_heads * 4); bs.vdyn = matrix(kv_heads * 4);
        bs.projected = matrix(block_width); bs.attn_out = matrix(block_width);
        bs.ffn_in = matrix(block_width); bs.ffn_out = matrix(block_width); bs.combined = matrix(block_width);
        bs.z = matrix(3 * depth_mix::RANK);
        bs.table = alloc<float>(size_t(std::min(max_step, 15)) * query_heads * window);
        bs.tau = alloc<float>(size_t(capacity));
        {
            PageAlignedBuffer<float> tau;
            tau.resize(size_t(capacity));
            for (int i = 0; i < capacity; ++i) {
                const float x = (float(i) + 1.0f) * (1.0f / 8192.0f);
                tau[size_t(i)] = std::log(std::max(x, 1.0f)) * 0.1f + 1.0f;
            }
            upload(reinterpret_cast<uint8_t*>(bs.tau), tau.data(), tau.count * sizeof(float));
        }

        // Histories of every slot (mandatory, before any optional operand). Zeroed once so no read ever meets
        // uninitialized bits (every read position is written by its sequence first; the zeros are never used).
        const size_t linear = (size_t(capacity) + 15) / 16 * 16;
        for (int il = 0; il < applications; ++il) {
            auto &h = history[size_t(il)];
            h.ring9 = il % 6 != 5;
            h.vld = h.ring9 ? swa_relpe::RING9 : int(linear);
            if (q4_kv) {
                static_assert(head_width == 128 && kv_heads == swa_relpe_q4::heads);
                const size_t words = size_t(nslots) * h.vld * kv_heads * swa_relpe_q4::words;
                h.q4 = {alloc<uint32_t>(words), alloc<uint32_t>(words), h.vld, h.ring9};
                dc.q.memset(h.q4.key, 0, words * sizeof(uint32_t));
                dc.q.memset(h.q4.value, 0, words * sizeof(uint32_t));
                continue;
            }
            if (q8_kv) {
                h.slot_elems = size_t(h.vld) * kv_width;
                h.slot_scales = size_t(h.vld) * kv_heads;
                const size_t elems = size_t(nslots) * h.slot_elems, scales = size_t(nslots) * h.slot_scales;
                h.key_q8 = alloc<int8_t>(elems);
                h.key_sc = alloc<float>(scales);
                h.val_q8 = alloc<int8_t>(elems);
                h.val_sc = alloc<float>(scales);
                dc.q.memset(h.key_q8, 0, elems);
                dc.q.memset(h.key_sc, 0, scales * sizeof(float));
                dc.q.memset(h.val_q8, 0, elems);
                dc.q.memset(h.val_sc, 0, scales * sizeof(float));
                continue;
            }
            h.slot_halves = size_t(h.vld) * kv_width;
            h.key = alloc<sycl::half>(size_t(nslots) * h.slot_halves);
            h.value = alloc<sycl::half>(size_t(nslots) * h.slot_halves);
            dc.q.memset(h.key, 0, size_t(nslots) * h.slot_halves * sizeof(sycl::half));
            dc.q.memset(h.value, 0, size_t(nslots) * h.slot_halves * sizeof(sycl::half));
        }
        // The FP16 prompt ring doubles as scratch for packed snapshots.
        const size_t stage_bytes = size_t(stage_ring) * kv_width * sizeof(sycl::half);
        stage_key = alloc<sycl::half>(stage_bytes / sizeof(sycl::half));
        stage_value = alloc<sycl::half>(stage_bytes / sizeof(sycl::half));
        dc.q.memset(stage_key, 0, stage_bytes);
        dc.q.memset(stage_value, 0, stage_bytes);
        states = alloc<float>(2 * size_t(nslots) * conv_all);
        dc.q.wait_and_throw();

        // Flash parts for every wide row (or eight prompt queries) through up to 128 blocks per chunk.
        const size_t rows = size_t(std::max(std::min(8, max_step), nslots)) * query_heads;
        attn_workspace.part_rows_blocks = rows * std::min<size_t>((size_t(capacity) + 127) / 128, 128);
        attn_workspace.part = alloc<float>(attn_workspace.part_rows_blocks * head_width);
        attn_workspace.pml = alloc<float>(attn_workspace.part_rows_blocks * 2);
        attn_workspace.st_rows = rows;
        attn_workspace.st = alloc<float>(rows * (head_width + 2));
        if (max_step > 8) {
            attn_workspace.scr_floats = ((size_t(max_step) + 3) / 4 * 4) * query_heads * swa_relpe::win_tile_span(window);
            attn_workspace.scr = alloc<float>(attn_workspace.scr_floats);
        }

        if (ink_wide_loop_detail::is_loop_alias(gg.meta_i)) {
            // The local rows are Q,K,V,FFN. The graph consumes Q,FFN and K,V in two banks (owned by dc.allocs).
            float* res = alloc<float>(24 * width);
            float* kv = alloc<float>(24 * width);
            std::vector<float> msg(size_t(12) * 4 * width), q(size_t(24) * width), kv_host(size_t(24) * width);
            for (int p = 6; p < 18; ++p) {
                download(msg.data() + size_t(p - 6) * 4 * width,
                         weight_f32("blk." + std::to_string(p) + ".loop_msg_query.weight"),
                         size_t(4) * width * sizeof(float));
            }
            ink_wide_loop_detail::repack_loop_queries(msg.data(), q.data(), kv_host.data(), size_t(width));
            upload(reinterpret_cast<uint8_t*>(res), q.data(), q.size() * sizeof(float));
            upload(reinterpret_cast<uint8_t*>(kv), kv_host.data(), kv_host.size() * sizeof(float));
            loop_query = res;
            loop_kv_query = kv;
        } else {
            loop_query = weight_f32("loop_res_query.weight");
            loop_kv_query = weight_f32("loop_kv_res_query.weight");
        }
        final_query = weight_f32("output_res_query.weight");
        final_norm = weight_f32("output_norm.weight");
        for (int p = 0; p < 24; ++p) {
            auto &w = visit_weights[size_t(p)];
            w.prefix = "blk." + std::to_string(p) + ".";
            auto get = [&](const std::string &name) { return weight_f32(w.prefix + name + ".weight"); };
            if (p > 0) w.query = get("attn_res_query");
            w.ffn_query = get("ffn_res_query"); w.ffn_norm = get("ffn_norm");
            if (p % 6 == 5) {
                w.norm[0] = get("attn_q_inp_norm"); w.norm[1] = get("attn_k_inp_norm"); w.norm[2] = get("attn_v_inp_norm");
            } else {
                w.norm[0] = w.norm[1] = w.norm[2] = get("attn_norm");
            }
            w.qclip = get("attn_q_clip"); w.rclip = get("attn_rel_clip"); w.bias = get("attn_rel_bias");
            w.kconv = get("attn_k_conv"); w.vconv = get("attn_v_conv");
            w.aconv = get("attn_post_conv"); w.fconv = get("ffn_post_conv");
            if (p >= 6 && p < 18) pack_layer_controls(p);
        }
    }

    // Certify all twelve tensors before allocating any of them. launch_control has one layout flag per layer.
    void pack_layer_controls(int p) {
        struct Packed {
            const TensorInfo &tensor;
            const void *&slot;
            PageAlignedBuffer<uint32_t> words;
        };
        std::vector<Packed> tensors;
        tensors.reserve(12);
        auto &w = visit_weights[size_t(p)];
        const bool loop_alias = ink_wide_loop_detail::is_loop_alias(gg.meta_i);
        bool exact_all = true;
        for (int j = 0; j < 4; ++j) {
            const std::string base = w.prefix + controller_stem(loop_alias, j);
            auto prepare = [&](const char *suffix, const void *&slot, bool down) {
                const auto &ti = gg.require(base + suffix);
                auto &target = tensors.emplace_back(Packed{ti, slot, {}});
                if (!exact_all || reinterpret_cast<uintptr_t>(ti.host_ptr) % alignof(float)) {
                    exact_all = false;
                    return;
                }
                target.words.resize(ti.nbytes / (2 * sizeof(float)));
                const auto *src = reinterpret_cast<const float *>(ti.host_ptr);
                exact_all = down
                    ? depth_mix::pack_ctl_down_host(src, depth_mix::RANK, 2 * block_width, target.words.data())
                    : depth_mix::pack_ctl_out_host(src, block_width, target.words.data());
            };
            prepare("down.weight", w.down[j], true);
            prepare("gain.weight", w.gain[j], false);
            prepare("forget.weight", w.forget[j], false);
        }
        PageAlignedBuffer<uint8_t> stage;
        for (const auto &t : tensors) {
            const auto &ti = t.tensor;
            const size_t bytes = exact_all ? t.words.count * sizeof(uint32_t) : ti.nbytes;
            auto *device = alloc<uint8_t>(bytes);
            if (exact_all) {
                upload(device, t.words.data(), bytes);
            } else {
                if (stage.count < bytes) stage.resize(bytes);
                std::memcpy(stage.data(), ti.host_ptr, bytes);
                upload(device, stage.data(), bytes);
            }
            ti.file_ptr->release_pages(ti.host_ptr, ti.nbytes);
            weights.emplace(ti.name, device);
            t.slot = device;
        }
        w.packed_control = exact_all;
    }

    void init_mix_tables() {
        std::vector<const float*> queries;
        auto add = [&](const float* query, int rows) {
            if (!query) return;
            mix_query_index.emplace(query, int(queries.size()));
            for (int i = 0; i < rows; ++i) queries.push_back(query + size_t(i) * width);
        };
        ink_wide_save::for_each_query([&](int kind, int p, int rows) {
            const auto &w = visit_weights[size_t(p)];
            add(kind == ink_wide_save::ATTENTION ? w.query : kind == ink_wide_save::FFN ? w.ffn_query : final_query, rows);
        });
        query_count = int(queries.size());
        decode_queries = alloc<const float*>(queries.size());
        decode_inv = alloc<float>(saved_boundaries.size() * size_t(batch));
        decode_scores = alloc<float>(saved_boundaries.size() * queries.size() * size_t(batch));
        PageAlignedBuffer<const float*> staged;
        staged.resize(queries.size());
        std::copy(queries.begin(), queries.end(), staged.data());
        upload(reinterpret_cast<uint8_t*>(decode_queries), staged.data(), queries.size() * sizeof(const float*));
    }

    void init_tail_buffers() {
        init_mix_tables();
        logit_rows = nslots;
        staged_rows.resize(size_t(nslots));
        staged_ids.resize(size_t(batch));
        pick_host.resize(size_t(logit_rows));
        rows_dev = alloc<swa_relpe::WideRow>(size_t(nslots));
        input_ids = alloc<int32_t>(size_t(batch));
        embedding = alloc<float>(size_t(batch) * width);
        logits_buf = alloc<float>(size_t(padded_vocab) * logit_rows);
        head_lanes_cap = inkling_ops::head_lanes_capacity(32, width);   // every head of up to 32 rows
        head_lanes = alloc<float>(head_lanes_cap);
        next_ids = alloc<int32_t>(size_t(logit_rows));
        head_part_ids = alloc<int32_t>(size_t(logit_rows) * 64);
        init_selective_save();
    }

    // The state buffers' saved query groups (#232), keyed by their rows (never by save slot or visit).
    void init_selective_save() {
        namespace ws = ink_wide_save;
        constexpr ws::Reads reads = ws::replay();
        static_assert(reads.ok && reads.nqa >= 1 &&
                      (reads.nqa + depth_mix::detail::SAVE_QG - 1) / depth_mix::detail::SAVE_QG <=
                          depth_mix::detail::SAVE_QG_MAX);
        if (reads.nqa != query_count) throw std::logic_error("Inkling selective save: table query rows");
        save_states[size_t(ws::embedding_id)] = embedding;
        for (size_t k = 0; k < bs.boundary.size(); ++k) save_states[size_t(ws::boundary_id) + k] = bs.boundary[k];
        for (size_t i = 0; i < 2; ++i) save_states[size_t(ws::rolling_id) + i] = bs.rolling[i];
        save_groups = reads.groups;
    }
    uint32_t saved_query_groups(const float *state) const {
        for (size_t i = 0; i < save_states.size(); ++i)
            if (save_states[i] == state) return save_groups[i];
        return 0;
    }

    // ---- one step ----------------------------------------------------------------------------------------------
    // m rows. table: attention and convolutions address the row table (wide steps, and one-row steps of a prompt);
    // otherwise a prompt step of sequence `slot` at positions [pos0, pos0 + m). m == 1: the row is (slot, pos0, par).
    struct Plan {
        int m = 0, rows = 0;   // rows: head rows (the last `rows` rows; 0: no head)
        bool table = false;
        int slot = 0, pos0 = 0, par = 0, max_pos = 0;
        bool wide = false;     // a decode_wide step (profiler bucket only)
    };

    // Wide 9..32-row attention projections read their weights in one pass. The vocabulary head retains exact eight-row
    // XL groups; one-pass scalar head variants were slower in the matched microbenchmark. All row arithmetic is unchanged.

    void dense(const std::string& key, const float* x, float* y, int m) {
        ScopedProfSink sink(prof, key.ends_with("ffn_gate_inp.weight") ? "router_proj" : "dense_proj");
        const auto& t = gg.require(key);
        const auto* addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
            if (wide_fast_ctl_on && fast_rows && it->second &&
                inkling_wide_fast::rows_supported(addr, int(t.ne[1]), int(t.ne[0]), x, m, y))
                inkling_wide_fast::launch_router(dc.q, addr, int(t.ne[1]), int(t.ne[0]), x, m, y, prof_emit);
            else inkling_ops::packed_scalar(dc.q, addr, it->second, int(t.ne[1]), int(t.ne[0]), x, m, y, expert_hidden);
        } else inkling_ops::dense(dc.q, t.type, addr, int(t.ne[1]), int(t.ne[0]), x, m, y);
    }
    void moe(int physical, const float* x, float* combined, int m, const inkling_ops::compact_decode::Convolution &tail) {
        const auto prefix = "blk." + std::to_string(physical) + ".";
        const auto gu = prefix + "ffn_gate_up_exps", down = prefix + "ffn_down_exps";
        dense(prefix + "ffn_gate_inp.weight", x, router_logits, m);
        ScopedProfSink sink(prof, physical < 20 ? "nvfp4_experts" : "tail_experts");
        inkling_ops::route(dc.q, router_logits, weight_f32(prefix + "exp_probs_b.bias"), 8.0f, route_ids, route_weights, m);
        const auto *g = weights.at(gu + ".weight"), *d = weights.at(down + ".weight");
        const auto *gs = weights.contains(gu + ".scale") ? weight_f32(gu + ".scale") : nullptr;
        const auto *ds = weights.contains(down + ".scale") ? weight_f32(down + ".scale") : nullptr;
        if (compact_nv && physical < 20 && m == 1) {
            inkling_ops::compact_decode::launch(dc.q, nv_ws, g, d, gs, ds, bs.proj_parts, route_ids, route_weights, tail,
                                                raw_scales[size_t(physical)].gu, raw_scales[size_t(physical)].dn);
            return;
        }
        if (nvfp4_dpas_on && physical < 20 && m >= 2 && m <= dpas_wide_ws.max_tokens_cap) {
            nvfp4_dpas_wide::launch(dc.q, dpas_wide_ws, reinterpret_cast<const uint32_t*>(g),
                                    reinterpret_cast<const uint32_t*>(d), gs, ds, x, route_ids, route_weights,
                                    nv_ws.y, combined, m, experts_per_layer, prof_emit, wide_fast_nvf4_on);
            return;
        }
        if (compact_nv && physical < 20 && m > 8) {
            inkling_ops::compact_prefill(dc.q, nv_ws, g, d, gs, ds, x, route_ids, route_weights, grouped_hidden, combined, m,
                                         raw_scales[size_t(physical)].gu, raw_scales[size_t(physical)].dn, group_offsets);
            return;
        }
        if (wide_fast_tail_on && fast_rows && physical >= 20) {
            const auto gt = gg.require(gu + ".weight").type, dt = gg.require(down + ".weight").type;
            if (inkling_wide_fast::tail_supported(int(gt), int(dt), m, dpas_wide_ws)) {
                inkling_wide_fast::launch_tail(dc.q, dpas_wide_ws, g, int(gt), d, int(dt), gs, ds, x, route_ids, route_weights,
                                               nv_ws.y, combined, m, prof_emit);
                return;
            }
        }
        const auto fmt = physical < 20 && compact_nv ? nvfp4::WeightFormat::COMPACT : nvfp4::WeightFormat::NVT;
        inkling_ops::experts(dc.q, nv_ws, g, gg.require(gu + ".weight").type, d, gg.require(down + ".weight").type,
                             gs, ds, x, route_ids, route_weights, expert_hidden, combined, m,
                             width, expert_width, 4.0f, 25.0f, fmt, group_offsets);
    }

    using BlockList = std::vector<const float*>;
    depth_mix::MixArgs block_mix_args(const BlockList &saved, const float *current, const float *query, int queries, int m) {
        if (saved.size() >= depth_mix::MIX_MAX) throw std::logic_error("Inkling residual bank overflow");
        depth_mix::MixArgs mix{};
        mix.n = block_width; mix.ntok = m; mix.nq = queries; mix.ns = static_cast<int>(saved.size()) + 1;
        std::reverse_copy(saved.begin(), saved.end(), mix.st);
        mix.st[saved.size()] = current;
        mix.query = query; mix.eps = norm_epsilon;
        if (!saved.empty() && mix_query_index.contains(query)) {
            mix.tinv = decode_inv; mix.tsc = decode_scores; mix.T = batch;
            mix.NQA = query_count; mix.qi0 = mix_query_index.at(query);
            const uint32_t reads = selective_save ? ink_wide_save::query_groups(mix.qi0, queries) : 0u;
            for (size_t i = 0; i < saved.size(); ++i) {
                const auto* ptr = mix.st[i];
                // selective save: this state's row keeps the replay's groups, which must cover this mix's rows
                const uint32_t kept = selective_save ? saved_query_groups(ptr) : 0u;
                if ((kept & reads) != reads)
                    throw std::logic_error("Inkling selective save: a table mix reads a query group its state did not save");
                const auto end = saved_boundaries.begin() + num_saved;
                auto it = std::find(saved_boundaries.begin(), end, ptr);
                mix.slot[i] = int(it - saved_boundaries.begin());
                if (it != end) continue;
                if (num_saved == saved_boundaries.size()) throw std::logic_error("Inkling boundary table capacity");
                depth_mix::MixArgs save{};
                save.ntok = m; save.n = width; save.ns = 1; save.nq = 0; save.st[0] = ptr;
                save.T = batch; save.tinv = decode_inv; save.tsc = decode_scores; save.NQA = query_count;
                save.qall = decode_queries; save.save_slot = int(num_saved);
                save.save_qg_mask = kept;   // 0: every group
                depth_mix::launch_mix(dc.q, save, ::b70::prof_emit);
                saved_boundaries[num_saved++] = ptr;
            }
        }
        return mix;
    }
    void block_mix(const BlockList &saved, const float *cur, const float *query, int queries, int m, float *out) {
        auto mix = block_mix_args(saved, cur, query, queries, m);
        for (int j = 0; j < queries; ++j) mix.out[j] = out + size_t(j) * m * block_width;
        depth_mix::launch_mix(dc.q, mix, ::b70::prof_emit);
    }

    void prepare_decode_messages(const BlockList &bank, const float *last, int m) {
        if (bank.size() != 1) throw std::logic_error("Inkling previous-pass bank geometry");
        const auto end = saved_boundaries.begin() + num_saved;
        const auto it = std::find(saved_boundaries.begin(), end, bank[0]);
        const float *inv_a = it != end ? decode_inv + size_t(it - saved_boundaries.begin()) * batch : nullptr;
        feedback_mix.launch(dc.q, bank[0], last, loop_query, loop_kv_query, inv_a,
                            bs.loop_messages, bs.decode_messages, m);
    }

    void control(const depth_mix::CtlArgs &ctl) {
        ScopedProfSink sink(prof, "feedback_control");
        if (wide_fast_ctl_on && fast_rows && inkling_wide_fast::control_supported(ctl))
            inkling_wide_fast::launch_control(dc.q, ctl, prof_emit);
        else depth_mix::launch_control(dc.q, ctl, ::b70::prof_emit);
    }

    void attention_inputs(const BlockList &saved, const VisitWeights &w, const float *cur, bool full,
                          const float *messages, int m, const float *(&inputs)[3]) {
        const size_t cells = size_t(m) * block_width;
        const int queries = full ? 3 : 1;
        const bool feedback = messages != nullptr;
        for (int j = 0; j < 3; ++j) inputs[j] = bs.normalized + size_t(full || feedback ? j : 0) * cells;
        if (w.query && !feedback) {
            auto mix = block_mix_args(saved, cur, w.query, queries, m);
            mix.norm = true;
            for (int j = 0; j < queries; ++j) {
                mix.y[j] = bs.normalized + size_t(j) * cells;
                mix.norm_w[j] = w.norm[j];
                if (m == 1) { mix.ps = cells; mix.parts[j] = bs.proj_parts + 3 * size_t(j) * cells; }
            }
            depth_mix::launch_mix(dc.q, mix, ::b70::prof_emit);
            return;
        }
        depth_mix::NormArgs norm{};
        norm.n = block_width; norm.nrows = m; norm.eps = norm_epsilon;
        norm.nj = feedback ? 3 : queries;
        if (feedback) {
            block_mix(saved, cur, w.query, queries, m, bs.mixed);
            depth_mix::CtlArgs ctl{};
            ctl.n = block_width; ctl.ntok = m; ctl.nm = 3; ctl.half = w.packed_control; ctl.z = bs.z;
            constexpr int message_index[] = {0, 2, 3};
            for (int j = 0; j < 3; ++j) {
                ctl.cur[j] = bs.mixed + size_t(full ? j : 0) * cells;
                ctl.msg[j] = messages + size_t(message_index[j]) * cells;
                ctl.down[j] = w.down[j]; ctl.gain[j] = w.gain[j]; ctl.forget[j] = w.forget[j];
                ctl.y[j] = bs.controlled + size_t(j) * cells;
            }
            control(ctl);
        }
        for (int j = 0; j < norm.nj; ++j) {
            const float *x = feedback ? bs.controlled + size_t(j) * cells : cur;
            norm.j[j] = {x, block_width, w.norm[j], bs.normalized + size_t(j) * cells, block_width};
            if (m == 1) { norm.j[j].ps = cells; norm.j[j].parts = bs.proj_parts + 3 * size_t(j) * cells; }
        }
        depth_mix::launch_rmsnorm(dc.q, norm, ::b70::prof_emit);
    }

    static bool needs_parts(const inkling_ops::ProjectionList &jobs, int m) {
        if (m > verify_max) return true;
        for (int i = 0; i < jobs.n; ++i)
            if (!jobs.jobs[i].compact && jobs.jobs[i].type != GGML_BF16) return true;
        return false;
    }

    swa_relpe::WideCache wide_cache(int il) const {
        const auto &h = history[size_t(il)];
        return swa_relpe::WideCache{h.key, h.value, h.slot_halves, h.vld, h.ring9};
    }

    swa_relpe_q8::WideCacheQ8 wide_cache_q8(int il) const {
        const auto &h = history[size_t(il)];
        return {h.key_q8, h.key_sc, h.val_q8, h.val_sc, h.slot_elems, h.slot_scales, h.vld, h.ring9};
    }

    swa_relpe_q8::PackQ8 stage_pack_q8(int n) const {
        if (n <= 0 || n > stage_ring) throw std::logic_error("Invalid Inkling Q8 snapshot chunk");
        const auto layout = swa_relpe_q8::pack_layout(n, kv_heads);
        if (layout.side_bytes > size_t(stage_ring) * kv_width * sizeof(sycl::half) ||
            layout.side_bytes != size_t(n) * (kv_width + kv_heads * sizeof(float)) ||
            layout.sc_off != size_t(n) * kv_width ||
            (reinterpret_cast<uintptr_t>(stage_key) + layout.sc_off) % alignof(float) ||
            (reinterpret_cast<uintptr_t>(stage_value) + layout.sc_off) % alignof(float))
            throw std::logic_error("Invalid Inkling Q8 snapshot staging layout");
        return swa_relpe_q8::pack_view(stage_key, stage_value, n, kv_heads);
    }

    bool attention_product(int il, const Plan &plan, const VisitWeights &w, const float *const (&inputs)[3],
                           const float *residual, bool boundary) {
        const bool full = il % 6 == 5;
        const int m = plan.m;
        auto &q = dc.q;
        {
            ScopedProfSink projections(prof, "qkv_proj");
            const size_t stride = m == 1 ? 3 * size_t(m) * block_width : inkling_ops::projection_part_cells(m, block_width);
            inkling_ops::ProjectionList jobs{};
            auto add = [&](const char* key, int j, float* dst) {
                const auto name = w.prefix + key + ".weight";
                const auto& t = gg.require(name);
                const int plane = inputs[j] == inputs[0] ? 0 : j;
                const auto addr = weights.at(name);
                if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
                    ScopedProfSink scalar(prof, "scalar_attn_proj");
                    if (wide_fast_proj_on && fast_rows && !it->second &&
                        inkling_wide_fast::rows_supported(addr, int(t.ne[1]), block_width, inputs[j], m, dst))
                        inkling_wide_fast::launch_rows(q, addr, int(t.ne[1]), block_width, inputs[j], m, dst,
                                                       reinterpret_cast<uint16_t*>(expert_hidden),
                                                       size_t(batch) * top_k * expert_width * 2, prof_emit);
                    else inkling_ops::packed_scalar(q, addr, it->second, int(t.ne[1]), block_width, inputs[j], m, dst,
                                                    expert_hidden);
                    return;
                }
                const auto it = expanded.find(addr);
                jobs.jobs[jobs.n++] = {addr, inputs[j], bs.proj_parts + size_t(plane) * stride, dst, t.type,
                                       int(t.ne[1]), it == expanded.end() ? nullptr : it->second};
                if (const auto compact = compact_projections.find(addr); compact != compact_projections.end())
                    jobs.jobs[jobs.n - 1].compact = compact->second;
            };
            add("attn_q", 0, bs.q); add("attn_k", 1, bs.k); add("attn_v", 2, bs.v);
            add("attn_gate", 0, bs.gate); add("attn_rel", 0, bs.r); add("attn_sink_proj", 0, bs.sink);
            if (full) { add("attn_k_conv_proj", 1, bs.kdyn); add("attn_v_conv_proj", 2, bs.vdyn); }
            const bool split = m > 1 && (m <= verify_max || needs_parts(jobs, m));
            const bool use_fast = wide_fast_proj_on && fast_rows && inkling_wide_fast::dense_pays(jobs, m, false) &&
                                  inkling_wide_fast::dense_supported(jobs, m, block_width);
            // Decide on the whole request before splitting: PE parts are only readable by the PE kernels.
            const bool use_dense_esimd = !use_fast && m > 8 && m <= 32 && !std::getenv("B70_DISABLE_DENSE_ESIMD") &&
                                         inkling_ops::pe_projection_supported(jobs, m, block_width);
            if (use_fast) {
                inkling_wide_fast::launch_dense(q, jobs, m, block_width, bs.proj_parts, bs.proj_parts_elems, {}, prof_emit);
            } else if (use_dense_esimd) {
                const size_t pe_stride = inkling_ops::dense_detail::pe_part_cells(m, block_width);
                for (int i = 0; i < jobs.n; ++i) {
                    const int plane = jobs.jobs[i].x == inputs[0] ? 0 : jobs.jobs[i].x == inputs[1] ? 1 : 2;
                    jobs.jobs[i].parts = bs.proj_parts + size_t(plane) * pe_stride;
                }
                if (inputs[0] == inputs[1])
                    inkling_ops::dense_detail::split_projection_pe(q, inputs[0], bs.proj_parts, bs.proj_parts_elems, m,
                                                                   block_width);
                else
                    inkling_ops::dense_detail::split_projection_pe_inputs(q, inputs, bs.proj_parts, pe_stride,
                                                                          bs.proj_parts_elems, m, block_width);
            } else if (split) {
                if (inputs[0] == inputs[1]) inkling_ops::split_projection_input(q, inputs[0], bs.proj_parts, m, block_width);
                else inkling_ops::split_projection_inputs(q, inputs, bs.proj_parts, stride, m, block_width);
            }
            if (use_dense_esimd)
                inkling_ops::project_attention_pe(q, jobs, m, block_width, {}, false);
            else if (!use_fast)
                inkling_ops::project_attention(q, jobs, m, block_width, {}, split && m <= verify_max);
        }
        const float kv_scale = 1.0f / std::sqrt(full ? 9.0f : 5.0f);
        const float attn_scale = 1.0f / std::sqrt(float(head_width));
        std::optional<ScopedProfSink> attention_sink(std::in_place, prof, "attention");
        if (plan.table) {
            swa_relpe::WidePrepArgs prep{};
            prep.nrows = m; prep.nh = query_heads; prep.nkvh = kv_heads; prep.nr = rel_width; prep.slots = nslots;
            prep.full = full; prep.tau = bs.tau; prep.Q = bs.q; prep.q_clip = w.qclip; prep.qk_clip = std::sqrt(512.0f);
            prep.Kr = bs.k; prep.Vr = bs.v; prep.dynK = bs.kdyn; prep.dynV = bs.vdyn;
            prep.k_conv = w.kconv; prep.v_conv = w.vconv; prep.ktaps = 4; prep.kv_scale = kv_scale; prep.eps = norm_epsilon;
            prep.st = states; prep.st_slot = conv_all; prep.st_app = size_t(il) * conv_stride;
            prep.R = bs.r; prep.Rc = bs.rc; prep.rel_clip = w.rclip; prep.rel_clip_thr = 8.0f; prep.rows = rows_dev;
            swa_relpe::WideAttnArgs attn{};
            attn.nrows = m; attn.nh = query_heads; attn.nkvh = kv_heads;
            attn.win = full ? 0 : window; attn.ext = window; attn.scale = attn_scale;
            attn.Q = bs.q; attn.Rc = bs.rc; attn.rel_bias = w.bias; attn.nr = rel_width;
            attn.sink = bs.sink; attn.gate = bs.gate; attn.out = bs.att; attn.rows = rows_dev;
#ifndef B70_XE_LPG
            if (q4_kv) {
                const auto kv = history[il].q4;
                swa_relpe_q4::append_kv_q4(q, kv, prep, 0, m, false);
                swa_relpe_q4::attention(q, kv, attn, attn_workspace, 0, m, plan.max_pos);
            } else
#endif
            if (q8_kv) {
                const auto kv = wide_cache_q8(il);
                const swa_relpe_q8::WidePrepQ8Args qa{prep, kv};
                const swa_relpe_q8::WideAttnQ8Args aa{attn, kv};
                if (wide_fast_attn_on) swa_relpe_q8::launch_wide_prep_q8_fast(q, qa);
                else swa_relpe_q8::launch_wide_prep_q8(q, qa);
                if (full) swa_relpe_q8::launch_wide_attn_full_q8<3>(q, aa, attn_workspace, plan.max_pos);
                else if (wide_fast_attn_on) swa_relpe_q8::launch_wide_attn_window_q8_fast(q, aa, plan.max_pos);
                else swa_relpe_q8::launch_wide_attn_window_q8<3>(q, aa, plan.max_pos);
            } else {
                prep.kv = attn.kv = wide_cache(il);
                swa_relpe::launch_wide_prep(q, prep);
                if (full) swa_relpe::launch_wide_attn_full<3>(q, attn, attn_workspace, plan.max_pos);
                else swa_relpe::launch_wide_attn_window<3>(q, attn, plan.max_pos);
            }
        } else {
            const auto &h = history[size_t(il)];
            swa_relpe::CacheView own{};
            if (!q8_kv) {
                sycl::half *Kc = h.key + size_t(plan.slot) * h.slot_halves, *Vc = h.value + size_t(plan.slot) * h.slot_halves;
                own = {Kc, Vc, h.vld, full ? swa_relpe::CacheMap::linear : swa_relpe::CacheMap::ring9};
            }
            const swa_relpe::CacheView stage{stage_key, stage_value, stage_ring, swa_relpe::CacheMap::mask};
            const auto &source = full ? own : stage;
            int vld = h.vld, km = std::numeric_limits<int>::max();
            if (!full) {  // the window before the step, from the sequence's ring to the staging ring
                const int read_lo = std::max(0, plan.pos0 - (window - 1)) & ~15;
#ifndef B70_XE_LPG
                if (q4_kv) swa_relpe_q4::gather_q4_to_f16(q, h.q4, plan.slot, stage, read_lo, plan.pos0);
                else
#endif
                if (q8_kv)
                    swa_relpe_q8::launch_cache_gather_q8_to_f16(q, wide_cache_q8(il), plan.slot, kv_heads,
                                                               stage, read_lo, plan.pos0);
                else swa_relpe::launch_cache_copy(q, own, stage, read_lo, plan.pos0, kv_width);
                vld = stage_ring; km = stage_ring - 1;
            }
            swa_relpe::PrepArgs prep{};
            prep.ntok = m; prep.pos0 = plan.pos0; prep.nh = query_heads; prep.nkvh = kv_heads; prep.ext = window;
            prep.full = full; prep.tau = bs.tau + plan.pos0; prep.Q = bs.q; prep.q_clip = w.qclip;
            prep.qk_clip = std::sqrt(512.0f);
            prep.Kr = bs.k; prep.Vr = bs.v; prep.dynK = bs.kdyn; prep.dynV = bs.vdyn;
            prep.k_conv = w.kconv; prep.v_conv = w.vconv; prep.kv_scale = kv_scale;
            prep.eps = norm_epsilon;
            prep.st_in = state_block(plan.par, plan.slot) + size_t(il) * conv_stride;
            prep.st_out = state_block(plan.par ^ 1, plan.slot) + size_t(il) * conv_stride;
            prep.Kc = source.K; prep.Vc = source.Vt; prep.vld = vld; prep.km = km;
            prep.R = bs.r; prep.Rc = bs.rc; prep.rel_clip = w.rclip; prep.rel_clip_thr = 8.0f;
            // Full Q4 tiles consume Rc directly, including ragged final tiles.
            prep.rel_bias = w.bias; prep.tab = m < 16 && !(q4_kv && full) ? bs.table : nullptr;
            prep.tab_live = std::min(window, plan.pos0 + m);
#ifndef B70_XE_LPG
            if (q4_kv && full) swa_relpe_q4::prep_full_q4(q, h.q4, plan.slot, prep);
            else
#endif
            if (q8_kv && full) {
                const swa_relpe_q8::PrepFullQ8Args pqa{prep, wide_cache_q8(il), plan.slot};
                swa_relpe_q8::launch_prep_full_q8(q, pqa);
            } else swa_relpe::launch_prep(q, prep);
            swa_relpe::AttnArgs attn{};
            attn.ntok = m; attn.pos0 = plan.pos0; attn.nh = query_heads; attn.nkvh = kv_heads;
            attn.win = full ? 0 : window; attn.ext = window; attn.scale = attn_scale;
            attn.Q = bs.q; attn.K = source.K; attn.Vt = source.Vt; attn.vld = vld; attn.km = km;
            attn.tab = prep.tab; attn.Rc = bs.rc; attn.rel_bias = w.bias;
            attn.sink = bs.sink; attn.gate = bs.gate; attn.out = bs.att;
#ifndef B70_XE_LPG
            if (q4_kv && full) swa_relpe_q4::attn_full_q4(q, h.q4, plan.slot, attn);
            else
#endif
            if (q8_kv && full) {
                const swa_relpe_q8::AttnQ8Args aqa{attn, wide_cache_q8(il), plan.slot};
                swa_relpe_q8::launch_attn_full_q8<3>(q, aqa, attn_workspace);
            } else if (full) swa_relpe::launch_attn_full<3>(q, attn, attn_workspace);
            else {
                swa_relpe::launch_attn_window<3>(q, attn, attn_workspace);
                const int end = plan.pos0 + m;  // the step's positions back to the sequence's ring
                const int lo = std::max(plan.pos0, end - swa_relpe::RING9);
#ifndef B70_XE_LPG
                if (q4_kv) swa_relpe_q4::commit_f16_to_q4(q, stage, h.q4, plan.slot, lo, end);
                else
#endif
                if (q8_kv)
                    swa_relpe_q8::launch_cache_commit_f16_to_q8(q, stage, wide_cache_q8(il), plan.slot, kv_heads, lo, end);
                else swa_relpe::launch_cache_copy(q, stage, own, lo, end, kv_width);
            }
        }
        attention_sink.reset();
        ScopedProfSink output(prof, "wo_proj");
        const auto key = w.prefix + "attn_output.weight";
        const auto& t = gg.require(key);
        inkling_ops::ProjectionList jobs{};
        const auto addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
            inkling_ops::packed_scalar(q, addr, it->second, block_width, query_width, bs.att, m, bs.projected, expert_hidden);
            return false;
        }
        const auto it = expanded.find(addr);
        jobs.jobs[jobs.n++] = {addr, bs.att, bs.proj_parts, bs.projected, t.type, block_width,
                               it == expanded.end() ? nullptr : it->second};
        inkling_ops::ProjectionTail tail{};
        if (const auto compact = compact_projections.find(addr); compact != compact_projections.end())
            jobs.jobs[0].compact = compact->second;
        const bool split = m > 1 && (m <= verify_max || needs_parts(jobs, m));
        if (m == 1 && t.type == GGML_Q8_0) {
            const auto compact = compact_projections.find(addr);
            if (compact != compact_projections.end()) {
                jobs.jobs[0].compact = compact->second;
                const size_t off = size_t(il) * conv_stride + size_t(2 * kv_width) * 3;
                tail.w = w.aconv; tail.in = state_block(plan.par, plan.slot) + off;
                tail.state = state_block(plan.par ^ 1, plan.slot) + off;
                tail.scale = 1.0f / std::sqrt(5.0f);
                tail.y = boundary ? bs.attn_out : nullptr;
                if (!boundary) { tail.residual = residual; tail.out = bs.ffn_in; }
            }
        }
        if (m > 8 && plan.table && (jobs.jobs[0].compact || t.type == GGML_BF16)) {
            tail.w = w.aconv;
            tail.wide_rows = reinterpret_cast<const uint8_t*>(rows_dev);
            tail.wide_states = states; tail.wide_st_slot = conv_all;
            tail.wide_st_app = size_t(il) * conv_stride; tail.wide_slots = nslots; tail.wide_st_off = 2 * kv_width;
            tail.scale = 1.0f / std::sqrt(5.0f);
            tail.y = boundary ? bs.attn_out : nullptr;
            if (!boundary) { tail.residual = residual; tail.out = bs.ffn_in; }
        }
        if (wide_fast_proj_on && fast_rows && inkling_wide_fast::dense_pays(jobs, m, true) && tail.wide_rows &&
            inkling_wide_fast::dense_supported(jobs, m, query_width, tail)) {
            inkling_wide_fast::launch_dense(q, jobs, m, query_width, bs.proj_parts, bs.proj_parts_elems, tail, prof_emit);
            return true;
        }
        // Decide on the whole request (operand, tail, build mode) before splitting into the PE layout.
        const bool use_wo_esimd = m > 8 && m <= 32 && !std::getenv("B70_DISABLE_WO_ESIMD") && plan.table &&
                                  inkling_ops::pe_projection_supported(jobs, m, query_width, tail);
        if (use_wo_esimd)
            inkling_ops::dense_detail::split_projection_pe(q, bs.att, bs.proj_parts, bs.proj_parts_elems, m, query_width);
        else if (split)
            inkling_ops::split_projection_input(q, bs.att, bs.proj_parts, m, query_width);
        if (use_wo_esimd)
            inkling_ops::project_attention_pe(q, jobs, m, query_width, tail, false);
        else
            inkling_ops::project_attention(q, jobs, m, query_width, tail, split && m <= verify_max);
        return tail.w != nullptr;
    }

    // Post convolution + residual: prompt steps and one-row steps by the sequence's state pointers; wide steps by row.
    void block_convolution(int il, const Plan &plan, int state_offset, const float *w, const float *x,
                           float *convolved, const float *residual, float *out) {
        ScopedProfSink sink(prof, "convolution");
        if (plan.table && plan.m > 1) {
            swa_relpe::WideConvArgs conv{};
            conv.nrows = plan.m; conv.C = block_width; conv.ktaps = 4; conv.slots = nslots;
            conv.scale = 1.0f / std::sqrt(5.0f);
            conv.x = x; conv.w = w; conv.st = states; conv.st_slot = conv_all; conv.st_app = size_t(il) * conv_stride;
            conv.st_off = state_offset; conv.y = convolved; conv.res = residual; conv.out = out; conv.rows = rows_dev;
            swa_relpe::launch_wide_conv(dc.q, conv);
            return;
        }
        swa_relpe::ConvResArgs conv{};
        conv.ntok = plan.m; conv.C = block_width; conv.scale = 1.0f / std::sqrt(5.0f);
        conv.st_in = state_block(plan.par, plan.slot) + size_t(il) * conv_stride;
        conv.st_out = state_block(plan.par ^ 1, plan.slot) + size_t(il) * conv_stride;
        conv.st_off = state_offset; conv.w = w; conv.x = x; conv.y = convolved; conv.res = residual; conv.out = out;
        swa_relpe::launch_conv_residual(dc.q, conv);
    }

    float *forward_blocks(float *embedding_rows, const Plan &plan) {
        const int m = plan.m;
        const size_t cells = size_t(m) * block_width;
        num_saved = 0;
        const bool batch_messages = m <= feedback_mix.max_rows;
        BlockList saved, prelude, bank;
        const float *cur = embedding_rows, *prelude_cur = nullptr, *bank_last = nullptr;
        for (int il = 0; il < applications; ++il) {
            const int p = il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;
            const auto &w = visit_weights[size_t(p)];
            const bool feedback = il >= 18 && il < 42;
            if (il == 6) { prelude = saved; prelude_cur = cur; }
            if (il == 18 || il == 30) {
                bank.assign(saved.begin() + std::ptrdiff_t(prelude.size()) + 1, saved.end());
                bank_last = cur; saved = prelude; cur = prelude_cur;
                if (batch_messages) prepare_decode_messages(bank, bank_last, m);
            }
            const float *messages = nullptr;
            if (feedback && batch_messages) {
                messages = bs.decode_messages + size_t((p - 6) * 4) * cells;
            } else if (feedback) {
                messages = bs.loop_messages;
                const size_t row = size_t(2 * (p - 6)) * block_width;
                block_mix(bank, bank_last, loop_query + row, 2, m, bs.loop_messages);
                block_mix(bank, bank_last, loop_kv_query + row, 2, m, bs.loop_messages + 2 * cells);
            }
            const float *inputs[3]{};
            attention_inputs(saved, w, cur, il % 6 == 5, messages, m, inputs);
            const bool boundary = p % 6 == 0;
            const bool fused = attention_product(il, plan, w, inputs, cur, boundary);
            if (!fused) block_convolution(il, plan, 2 * kv_width, w.aconv, bs.projected, boundary ? bs.attn_out : nullptr,
                                          boundary ? nullptr : cur, boundary ? nullptr : bs.ffn_in);
            const float *ffn_input = boundary ? bs.attn_out : bs.ffn_in;
            if (boundary) saved.push_back(cur);
            auto mix = block_mix_args(saved, ffn_input, w.ffn_query, 1, m);
            if (feedback) {
                mix.out[0] = bs.mixed;
                depth_mix::launch_mix(dc.q, mix, ::b70::prof_emit);
                depth_mix::CtlArgs ctl{};
                ctl.n = block_width; ctl.ntok = m; ctl.half = w.packed_control; ctl.z = bs.z;
                ctl.cur[0] = bs.mixed; ctl.msg[0] = messages + cells; ctl.y[0] = bs.controlled;
                ctl.down[0] = w.down[3]; ctl.gain[0] = w.gain[3]; ctl.forget[0] = w.forget[3];
                control(ctl);
                depth_mix::NormArgs norm{};
                norm.n = block_width; norm.nrows = m; norm.nj = 1; norm.eps = norm_epsilon;
                norm.j[0] = {bs.controlled, block_width, w.ffn_norm, bs.normalized, block_width};
                if (m == 1 && p < 20 && compact_nv) { norm.j[0].parts = bs.proj_parts; norm.j[0].ps = block_width; }
                depth_mix::launch_rmsnorm(dc.q, norm, ::b70::prof_emit);
            } else {
                mix.norm = true; mix.norm_w[0] = w.ffn_norm; mix.y[0] = bs.normalized;
                if (m == 1 && p < 20 && compact_nv) { mix.parts[0] = bs.proj_parts; mix.ps = block_width; }
                depth_mix::launch_mix(dc.q, mix, ::b70::prof_emit);
            }
            float *next = il % 6 == 5 ? bs.boundary[size_t(il / 6)] : bs.rolling[il % 2];
            const size_t state = size_t(il) * conv_stride + 3 * (2 * kv_width + block_width);
            const inkling_ops::compact_decode::Convolution tail{
                w.fconv, state_block(plan.par, plan.slot) + state, ffn_input, state_block(plan.par ^ 1, plan.slot) + state,
                nullptr, next};
            moe(p, bs.normalized, bs.combined, m, tail);
            if (m != 1 || p >= 20 || !compact_nv)
                block_convolution(il, plan, 2 * kv_width + block_width, w.fconv, bs.combined, nullptr, ffn_input, next);
            cur = next;
        }
        auto mix = block_mix_args(saved, cur, final_query, 1, m);
        mix.norm = true; mix.norm_w[0] = final_norm; mix.y[0] = bs.normalized;
        depth_mix::launch_mix(dc.q, mix, ::b70::prof_emit);
        return bs.normalized;
    }

    // Embedding, the 48 applications and the head over the last plan.rows rows; ids_out receives their arg-maxes
    // (0 for an all-NaN row: the kernels' rule, and any id outside the vocabulary is clamped to 0 here).
    void run_step(const int32_t* tokens, const Plan &plan, int32_t* ids_out) {
        auto &q = dc.q;
        const int m = plan.m;
        prof = plan.wide || serial_decode_ ? &wide_prof : &prompt_prof;
        fast_rows = plan.table && inkling_wide_fast::rows_ok(m);
        ScopedProfSink sink(prof, "depth_mix");
        const auto start = prof->on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (plan.table)
            q.memcpy(rows_dev, staged_rows.data(), size_t(m) * sizeof(swa_relpe::WideRow));
        std::copy_n(tokens, m, staged_ids.data());
        q.memcpy(input_ids, staged_ids.data(), size_t(m) * sizeof(int32_t));
        inkling_ops::embedding_q8(q, weights.at("token_embd.weight"), input_ids, m, width, embedding);
        depth_mix::NormArgs a{};
        a.nj = 1; a.nrows = m; a.n = width; a.eps = norm_epsilon;
        a.j[0] = {embedding, width, weight_f32("token_embd_norm.weight"), embedding, width};
        depth_mix::launch_rmsnorm(q, a, ::b70::prof_emit);
        float* final = forward_blocks(embedding, plan);
        if (plan.rows) {
            ScopedProfSink head(prof, "output_head");
            const auto* head_w = reinterpret_cast<const uint32_t*>(weights.at("output.weight"));
            const float* head_x = final + size_t(m - plan.rows) * width;
            if (wide_fast_head_on && fast_rows &&
                inkling_wide_fast::head_supported(head_w, padded_vocab, width, head_x, plan.rows, logits_buf, head_lanes, head_lanes_cap))
                inkling_wide_fast::launch_head(q, head_w, padded_vocab, width, head_x, plan.rows, logits_buf, head_lanes,
                                               head_lanes_cap, prof_emit);
            else inkling_ops::output_q6(q, head_w, padded_vocab, width, head_x, plan.rows, logits_buf,
                                        inkling_ops::head_lanes_for(head_lanes, head_lanes_cap, plan.rows, width));
            inkling_ops::softcap_argmax(q, logits_buf, plan.rows, padded_vocab, vocab, 30.0f, next_ids, head_part_ids);
            q.memcpy(pick_host.data(), next_ids, size_t(plan.rows) * sizeof(int32_t));
        }
        q.wait_and_throw();
        for (int i = 0; i < plan.rows; ++i) {
            const int32_t k = pick_host[size_t(i)];
            ids_out[i] = (k >= 0 && k < vocab) ? k : 0;
        }
        if (prof->on)
            prof->collect(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), m);
    }

    void drain() noexcept {
        try { dc.q.wait(); } catch (...) {}
    }
    // Runs a step; any failure drains the queue and marks the graph unusable (init() restores it).
    void guarded(const int32_t* tokens, const Plan &plan, int32_t* ids_out) {
        if (!usable) throw std::logic_error("Inkling2WideGraph: init() after a failed step");
        usable = false;
        valid_rows = 0;
        try {
            run_step(tokens, plan, ids_out);
        } catch (...) {
            drain();
            throw;
        }
        usable = true;
    }
    void check_tokens(const int32_t* tokens, int n) const {
        if (!tokens) throw std::invalid_argument("Inkling2WideGraph: null tokens");
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= vocab) throw std::out_of_range("Inkling token ID");
    }
    void check_slot(int slot) const {
        if (slot < 0 || slot >= nslots) throw std::out_of_range("Inkling2WideGraph slot");
    }

    int active_quality_mode() const noexcept { return nvfp4_dpas_on ? 1 : 0; }
    HostCacheKey hc_key() const noexcept {
        HostCacheKey key{};
        key.quality_mode = active_quality_mode();
        key.q8_kv = q8_kv;
        if (q4_kv) key.quality_mode |= ink_wide_cache_detail::q4_tag;
        key.moe_top_k = top_k;
        return key;
    }
    void clear_slot_lcp(int slot) noexcept {
        slot_lcp_target_[slot] = 0;
        slot_lcp_saved_[slot] = 0;
        slot_lcp_armed_[slot] = false;
    }
    void append_history(int slot, const int32_t* tokens, int n) {
        auto& ids = slot_token_history_[slot];
        if (supports_wide_prefix_cache() && ids.size() == size_t(seq_position[slot]))
            ids.insert(ids.end(), tokens, tokens + n);
    }

    using SnapshotHeader = ink_wide_cache_detail::SnapshotHeader;
    size_t snapshot_bytes(SnapshotHeader& hdr, int pos) const {
        static_assert(applications == SnapshotHeader{}.keep.size());
        static_assert(sizeof(sycl::half) == sizeof(uint16_t) && head_width == swa_relpe::HD && kv_width % 256 == 0);
        return ink_wide_cache_detail::snapshot_layout(hdr, pos, swa_snapshot_tail, conv_all * sizeof(float), kv_width,
                                                       ink_wide_cache_detail::cache_format(hc_key()));
    }

    // The in-order queue completes each pack and download (or upload and scatter) before reusing
    // the staging buffers. Both planes are dead between steps. No host pointer survives the wait.
    template<bool Restore, typename Byte>
    void copy_slot_snapshot(int slot, const SnapshotHeader& hdr, Byte* blob) {
        using namespace ink_wide_cache_detail;
        with_host_cache_copy_batch(dc.q, [&] {
            auto* cursor = blob + sizeof(hdr);
            if constexpr (Restore) {
                dc.q.memcpy(state_block(0, slot), cursor, hdr.conv_bytes);
                dc.q.memset(state_block(1, slot), 0, hdr.conv_bytes);
            } else {
                dc.q.memcpy(cursor, state_block(seq_parity[slot], slot), hdr.conv_bytes);
            }
            cursor += hdr.conv_bytes;
            for (int il = 0; il < applications; ++il) {
                const auto& h = history[il];
                for (int p0 = int(hdr.pos - hdr.keep[il]); p0 < int(hdr.pos);) {
                    const int n = std::min(stage_ring, int(hdr.pos) - p0);
#ifndef B70_XE_LPG
                    if (q4_kv) {
                        static_assert(swa_relpe_q4::side_bytes <= kv_width * sizeof(sycl::half));
                        const size_t bytes = size_t(n) * swa_relpe_q4::side_bytes;
                        if constexpr (Restore) {
                            dc.q.memcpy(stage_key, cursor, bytes);
                            dc.q.memcpy(stage_value, cursor + bytes, bytes);
                            swa_relpe_q4::unpack_kv_q4(dc.q, h.q4, slot, p0, n, stage_key, stage_value);
                        } else {
                            swa_relpe_q4::pack_kv_q4(dc.q, h.q4, slot, p0, n, stage_key, stage_value);
                            dc.q.memcpy(cursor, stage_key, bytes);
                            dc.q.memcpy(cursor + bytes, stage_value, bytes);
                        }
                        cursor += 2 * bytes;
                        p0 += n;
                        continue;
                    }
#endif
                    if (q8_kv) {
                        const auto kv = wide_cache_q8(il);
                        const auto pack = stage_pack_q8(n);
                        const size_t bytes = swa_relpe_q8::pack_layout(n, kv_heads).side_bytes;
                        if constexpr (Restore) {
                            dc.q.memcpy(stage_key, cursor, bytes);
                            dc.q.memcpy(stage_value, cursor + bytes, bytes);
                            swa_relpe_q8::launch_unpack_kv_q8(dc.q, pack, kv, slot, kv_heads, p0, n);
                        } else {
                            swa_relpe_q8::launch_pack_kv_q8(dc.q, kv, slot, kv_heads, pack, p0, n);
                            dc.q.memcpy(cursor, stage_key, bytes);
                            dc.q.memcpy(cursor + bytes, stage_value, bytes);
                        }
                        cursor += 2 * bytes;
                        p0 += n;
                        continue;
                    }
                    auto* key = h.key + size_t(slot) * h.slot_halves;
                    auto* value = h.value + size_t(slot) * h.slot_halves;
                    const size_t items = size_t(n) * kv_width, bytes = items * sizeof(sycl::half);
                    const sycl::nd_range<1> grid(items, 128);
                    if constexpr (Restore) {
                        dc.q.memcpy(stage_key, cursor, bytes);
                        dc.q.memcpy(stage_value, cursor + bytes, bytes);
                        dc.q.parallel_for(grid, InkWideKvUnpackKernel{
                            key, value, stage_key, stage_value, kv_width, h.vld, p0, h.ring9});
                    } else {
                        dc.q.parallel_for(grid, InkWideKvPackKernel{
                            key, value, stage_key, stage_value, kv_width, h.vld, p0, h.ring9});
                        dc.q.memcpy(cursor, stage_key, bytes);
                        dc.q.memcpy(cursor + bytes, stage_value, bytes);
                    }
                    cursor += 2 * bytes;
                    p0 += n;
                }
            }
        });
    }

    bool save_slot_snapshot(int slot, int32_t next_tok, size_t protect) {
        const int pos = seq_position[slot];
        const auto& ids = slot_token_history_[slot];
        if (!usable || pos <= 0 || pos > capacity || size_t(pos) < hc_.min_tokens() || ids.size() != size_t(pos))
            return false;
        SnapshotHeader hdr;
        const size_t blob_bytes = snapshot_bytes(hdr, pos);
        HostCacheEntry entry;
        entry.key = hc_key();
        protect = ink_wide_cache_detail::snapshot_protection(hc_, entry.key, ids, next_tok, protect);
        if (!blob_bytes || !hc_.prepare_slot(entry.key, ids.data(), ids.size(), blob_bytes, next_tok, protect))
            return false;
        try {
            entry.tokens = ids;
            entry.next_tok = next_tok;
            entry.rank_blobs.resize(1);
            entry.rank_blobs[0].resize(blob_bytes);
        } catch (const std::bad_alloc&) {
            return false;
        }
        auto* blob = entry.rank_blobs[0].data();
        std::memcpy(blob, &hdr, sizeof(hdr));
        usable = false;
        copy_slot_snapshot<false>(slot, hdr, blob);
        usable = true;
        try {
            return hc_.insert(std::move(entry), protect);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
    // The prompt loop shared by prefill_seq and prefill_slot_chunk (arguments already checked): n tokens of sequence
    // `slot` at [seq_position, seq_position + n) in steps of up to `chunk`; only `slot`'s states, histories, position
    // and parity change. The head runs on the last step only, and only when the caller wants logits or
    // B70_WIDE_SKIP_UNUSED_LM=0 keeps it (then read_logits_row(0) is readable). Returns the last arg-max when
    // compute_logits, else -1.
    int32_t feed_slot(int slot, const int32_t* tokens, int n, bool compute_logits) {
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        int &pos = seq_position[size_t(slot)];
        int32_t id = -1;
        for (int done = 0; done < n;) {
            const int m = std::min(chunk, n - done);
            const bool last = done + m == n;
            const bool want = (compute_logits || !skip_unused) && last;
            Plan plan{};
            plan.m = m; plan.rows = want ? 1 : 0; plan.table = (m == 1);
            plan.slot = slot; plan.pos0 = pos; plan.par = seq_parity[size_t(slot)]; plan.max_pos = pos;
            if (plan.table)
                staged_rows[0] = swa_relpe::WideRow{slot, pos, plan.par, 0};
            int32_t out = -1;
            guarded(tokens + done, plan, want ? &out : nullptr);   // guarded() clears valid_rows
            append_history(slot, tokens + done, m);
            pos += m;
            seq_parity[size_t(slot)] ^= 1;
            done += m;
            if (want) {
                valid_rows = 1;
                if (compute_logits) id = out;
            }
        }
        return compute_logits ? id : -1;
    }

public:
    // ctx: positions per sequence; slots: 1..32 sequences; chunk: the largest prompt step (<= 1,009 positions).
    Inkling2WideGraph(const std::string& path, const sycl::device& device, int ctx, int slots, int prompt_chunk = 512,
                      bool use_q8_kv = false)
        : gg(path), dc(device, 0, true), capacity(ctx), nslots(checked_slots(slots)),
          chunk(checked_chunk(ctx, prompt_chunk)), batch(std::max(chunk, nslots)), q8_kv(use_q8_kv) {
        const bool loop_alias = ink_wide_loop_detail::is_loop_alias(gg.meta_i);
        const std::string meta_prefix = ink_wide_loop_detail::meta_prefix(loop_alias);
        const std::string alt_prefix = ink_wide_loop_detail::meta_prefix(!loop_alias);
        auto ctx_it = gg.meta_i.find(meta_prefix + "context_length");
        if (ctx_it == gg.meta_i.end() || ctx_it->second <= 0) ctx_it = gg.meta_i.find(alt_prefix + "context_length");
        if (ctx_it == gg.meta_i.end() || ctx_it->second <= 0 || ctx > ctx_it->second)
            throw std::invalid_argument("Invalid Inkling context");
        if (!dc.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("Free card memory unavailable (enable ZES_ENABLE_SYSMAN=1)");
        apply_vram_cap_from_env(dc, 0, 1);   // B70_VRAM_CAP_MIB. Nothing is allocated yet.
        const size_t available = dc.effective_free_mem();
        if (available <= reserve_bytes) throw std::runtime_error("Insufficient free card memory");
        memory_budget = available - reserve_bytes;
        const auto model_weights = validate_model(gg);
        if (q4_kv)
            std::fprintf(stderr, "[Inkling wide] B70_INK_WIDE_KV_Q4=1 overrides q8_0 with asymmetric Q4 KV (lossy)\n");
        try {
            load_weights(model_weights);
            init_moe();
            init_blocks();
            init_tail_buffers();
            load_prefill_operands(model_weights);
            load_nv_raw_scales();
            load_decode_operands(model_weights);
            seq_position.assign(size_t(nslots), 0);
            seq_parity.assign(size_t(nslots), 0);
            slot_token_history_.resize(nslots);
            slot_lcp_target_.resize(nslots);
            slot_lcp_saved_.resize(nslots);
            slot_lcp_armed_.resize(nslots);
            // No allocations between a successful step and committing its position.
            if (supports_wide_prefix_cache())
                for (auto& ids : slot_token_history_) ids.reserve(size_t(capacity));
            dc.q.memset(states, 0, 2 * size_t(nslots) * conv_all * sizeof(float));
            dc.q.wait_and_throw();
            usable = true;
        } catch (...) {
            drain();
            throw;
        }
    }
    ~Inkling2WideGraph() override {
        drain();
        wide_prof.report(stderr);
        prompt_prof.report(stderr);
    }

    Inkling2WideGraph(const Inkling2WideGraph&) = delete;
    Inkling2WideGraph& operator=(const Inkling2WideGraph&) = delete;

    const sycl::context& context() const { return dc.ctx; }
    int num_slots() const { return nslots; }
    int context_length() const { return capacity; }
    int seq_pos(int slot) const { check_slot(slot); return seq_position[size_t(slot)]; }
    bool is_usable() const { return usable; }
    // Optional operands actually admitted (informational).
    size_t expanded_count() const { return expanded.size(); }
    size_t compact_count() const { return compact_projections.size(); }
    int raw_scale_layers() const {
        return int(std::count_if(raw_scales.begin(), raw_scales.end(), [](const RawScales& r) { return r.gu != nullptr; }));
    }

    // Every sequence empty (also recovers from a failed step).
    void init() {
        drain();
        wide_prof.pending.clear();   // events of a failed step
        prompt_prof.pending.clear();
        usable = false;
        valid_rows = 0;
        try {
            dc.q.memset(states, 0, 2 * size_t(nslots) * conv_all * sizeof(float));
            dc.q.wait_and_throw();
        } catch (...) {
            drain();
            throw;
        }
        std::fill(seq_position.begin(), seq_position.end(), 0);
        std::fill(seq_parity.begin(), seq_parity.end(), 0);
        for (int slot = 0; slot < nslots; ++slot) {
            slot_token_history_[slot].clear();
            clear_slot_lcp(slot);
        }
        prefix_lcp_.clear();
        usable = true;
    }
private:
    void reset_seq_impl(int slot, bool clear_lcp) {
        check_slot(slot);
        if (!usable) throw std::logic_error("Inkling2WideGraph: init() after a failed step");
        usable = false;
        try {
            dc.q.memset(state_block(0, slot), 0, conv_all * sizeof(float));
            dc.q.memset(state_block(1, slot), 0, conv_all * sizeof(float));
            dc.q.wait_and_throw();
        } catch (...) {
            drain();
            throw;
        }
        seq_position[size_t(slot)] = 0;
        seq_parity[size_t(slot)] = 0;
        slot_token_history_[slot].clear();
        if (clear_lcp) clear_slot_lcp(slot);
        valid_rows = 0;
        usable = true;
    }
public:
    // Sequence `slot` empty; the others keep their state.
    void reset_seq(int slot) { reset_seq_impl(slot, true); }
    // Feeds n prompt tokens to sequence `slot` (in steps of up to `chunk`); returns the arg-max after the last one
    // (its logits: read_logits_row(0)).
    int32_t prefill_seq(int slot, const int32_t* tokens, int n) {
        check_slot(slot);
        if (n < 1 || n > capacity - seq_position[size_t(slot)])
            throw std::invalid_argument("Inkling prompt length or context overflow");
        check_tokens(tokens, n);
        clear_slot_lcp(slot);
        return feed_slot(slot, tokens, n, true);
    }
    // One token for each listed sequence (distinct slots, B in 1..slots), as rows 0..B-1 of one step; out_ids[i] is the
    // arg-max after row i (its logits: read_logits_row(i)). head = false (#128 arm A, no row needs logits): the same
    // trunk step (embedding, all 48 applications, every slot's KV / convolution state, positions and parities advance
    // exactly as with the head) without the 200,058 x 2304 vocabulary head and its arg-max; out_ids[i] = -1 and no
    // logits row is readable afterwards.
    void decode_wide(const int32_t* slots, const int32_t* tokens, int B, int32_t* out_ids, bool head = true) {
        if (!slots || !out_ids || B < 1 || B > nslots || B > batch) throw std::invalid_argument("Inkling wide rows");
        check_tokens(tokens, B);
        uint64_t seen = 0;
        std::array<int32_t, max_slots> snap_slots{};
        int max_pos = 0;
        for (int i = 0; i < B; ++i) {
            const int s = slots[i];
            check_slot(s);
            if ((seen >> s) & 1u) throw std::invalid_argument("Inkling wide rows: repeated slot");
            seen |= uint64_t(1) << s;
            snap_slots[size_t(i)] = s;
            const int p = seq_position[size_t(s)];
            if (p >= capacity) throw std::invalid_argument("Inkling wide rows: context overflow");
            staged_rows[size_t(i)] = swa_relpe::WideRow{s, p, seq_parity[size_t(s)], 0};
            max_pos = std::max(max_pos, p);
        }
        Plan plan{};
        plan.m = B; plan.rows = head ? B : 0; plan.table = true; plan.max_pos = max_pos; plan.wide = true;
        plan.slot = snap_slots[0]; plan.pos0 = staged_rows[0].pos; plan.par = staged_rows[0].par;
        guarded(tokens, plan, out_ids);
        if (!head) std::fill_n(out_ids, B, int32_t(-1));
        for (int i = 0; i < B; ++i) {
            const int s = snap_slots[size_t(i)];
            // out_ids may alias tokens. The staged copy still holds the input.
            append_history(s, staged_ids.data() + i, 1);
            clear_slot_lcp(s);
            ++seq_position[size_t(s)];
            seq_parity[size_t(s)] ^= 1;
        }
        valid_rows = head ? B : 0;
    }
    // Row r of the last step's head (FP32, the logical vocabulary), via 4 KiB-aligned pageable staging.
    std::vector<float> read_logits_row(int r) {
        if (!usable || r < 0 || r >= valid_rows) throw std::logic_error("Inkling wide logits row");
        PageAlignedBuffer<float> staged;
        staged.resize(size_t(vocab));
        download(staged.data(), logits_buf + size_t(r) * padded_vocab, size_t(vocab) * sizeof(float));
        return std::vector<float>(staged.data(), staged.data() + vocab);
    }

    // ---- ModelGraph: slot 0 as the single sequence; wide batches over the slots -----------------------------------
    void reset() override { init(); }
    // Profiler phase only. The prompt loop calls this before every chunk and once more when it ends: the last call feeds
    // nothing, so the one-row step after it is decode.
    void set_prefill_future_tokens(int n_future_tokens) override {
        prompt_hint_ = !std::exchange(prompt_closing_, false);
        prompt_more_ = n_future_tokens > 0;
    }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        const bool hinted = std::exchange(prompt_hint_, false);
        prompt_closing_ = hinted;   // also when the step throws: the feed loop still makes its closing call
        struct SerialScope {
            bool& flag;
            ~SerialScope() { flag = false; }
        } serial_scope{serial_decode_};
        serial_decode_ = M == 1 && !hinted && current_pos() > 0;
        const int32_t next = forward_slot0(tokens, M, compute_logits);
        prompt_closing_ = hinted && !prompt_more_;
        return next;
    }
private:
    int32_t forward_slot0(const int32_t* tokens, int M, bool compute_logits) {
        if (M < 1 || M > chunk) throw std::invalid_argument("Inkling prompt chunk");
        if (compute_logits) return prefill_seq(0, tokens, M);
        int &pos = seq_position[0];
        if (M > capacity - pos) throw std::invalid_argument("Inkling context overflow");
        check_tokens(tokens, M);
        Plan plan{};
        plan.m = M; plan.rows = 0; plan.table = M == 1; plan.slot = 0; plan.pos0 = pos; plan.par = seq_parity[0];
        plan.max_pos = pos;
        if (plan.table) staged_rows[0] = swa_relpe::WideRow{0, pos, plan.par, 0};
        guarded(tokens, plan, nullptr);
        append_history(0, tokens, M);
        clear_slot_lcp(0);
        pos += M;
        seq_parity[0] ^= 1;
        return -1;
    }
public:
    int current_pos() const override { return seq_position.empty() ? 0 : seq_position[0]; }
    size_t total_vram_bytes() const override { return dc.total_vram_bytes; }
    int max_prefill_chunk() const override { return chunk; }
    bool nvfp4_dpas_active() const noexcept { return nvfp4_dpas_on; }
    bool q8_kv_active() const noexcept { return q8_kv; }
    bool q4_kv_active() const noexcept { return q4_kv; }
    const char* kv_fmt() const noexcept { return ink_wide_cache_detail::kv_fmt_name(q8_kv, q4_kv); }

    bool supports_wide_prefix_cache() const noexcept {
        return nslots > 1 && wide_xmx_prefill_on && wide_host_cache_on && hc_.enabled();
    }
    bool restore_wide_slot_prefix(int slot, const int32_t* tokens, int n, int lcp_hint,
                                  int& out_restored, int& out_lcp_target) {
        if (!supports_wide_prefix_cache()) return false;
        if (!usable) throw std::logic_error("Inkling2WideGraph: init() after a failed step");
        check_slot(slot);
        if (n < 2 || n > capacity || lcp_hint < 0)
            throw std::invalid_argument("Inkling wide prefix: invalid length or LCP hint");
        check_tokens(tokens, n);
        int restored = 0;
        // Even an exact prompt match needs a fresh last row for WC.
        if (const auto* hit = hc_.find_longest_prefix(hc_key(), tokens, size_t(n - 1), true, true)) {
            restored = int(hit->tokens.size());
            usable = false;
            valid_rows = 0;
            SnapshotHeader hdr;
            const size_t bytes = snapshot_bytes(hdr, restored);
            if (!ink_wide_cache_detail::valid_snapshot(*hit, hdr, bytes))
                throw std::runtime_error("Inkling wide prefix: snapshot layout mismatch");
            copy_slot_snapshot<true>(slot, hdr, hit->rank_blobs[0].data());
            seq_position[slot] = restored;
            seq_parity[slot] = 0;
            slot_token_history_[slot].assign(tokens, tokens + restored);
            usable = true;
        }
        const bool lcp_on = host_cache_lcp_enabled();
        const size_t minimum = hc_.min_tokens();
        const size_t planned = prefix_lcp_.plan_checkpoint(tokens, size_t(n), size_t(restored), minimum, lcp_on);
        const int target = ink_wide_cache_detail::lcp_target(planned, restored, n, minimum, lcp_hint, capacity, lcp_on);
        if (lcp_on) prefix_lcp_.record(tokens, size_t(n));
        slot_lcp_target_[slot] = target;
        slot_lcp_saved_[slot] = size_t(restored);
        slot_lcp_armed_[slot] = true;
        out_restored = restored;
        out_lcp_target = target;
        return true;
    }

    // Wave-25C (WC, slot_chunk=1): rows [pos0, pos0 + M) of sequence `slot`, any M (steps of up to `chunk`), without
    // touching any other slot. pos0 == 0 restarts the slot (reset_seq when it holds positions); otherwise pos0 must be
    // the slot's position. Returns the next token after the last row when compute_logits, else -1.
    bool supports_slot_prefill() const noexcept override { return wide_xmx_prefill_on && nslots > 1 && chunk >= 2; }
    int32_t prefill_slot_chunk(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits) override {
        if (!supports_slot_prefill()) throw std::runtime_error("slot prefill unsupported");
        check_slot(slot);
        if (!tokens || M < 1) throw std::invalid_argument("Inkling slot prefill: empty chunk");
        if (pos0 < 0 || M > capacity - pos0) throw std::invalid_argument("Inkling slot prefill: context overflow");
        check_tokens(tokens, M);
        if (pos0 != 0 && pos0 != seq_position[size_t(slot)])
            throw std::invalid_argument("Inkling slot prefill must continue the slot or restart at zero");
        if (!supports_wide_prefix_cache()) {
            if (pos0 == 0 && seq_position[size_t(slot)] != 0) reset_seq(slot);
            return feed_slot(slot, tokens, M, compute_logits);
        }
        if (pos0 == 0) {
            // Only a newly armed miss belongs to this restart. A hit should continue at its restored position.
            const bool clear = ink_wide_cache_detail::clear_lcp_on_pos0(slot_lcp_armed_[slot], slot_lcp_saved_[slot]);
            if (seq_position[slot] != 0) reset_seq_impl(slot, clear);
            else if (clear) clear_slot_lcp(slot);
        }
        slot_lcp_armed_[slot] = false;
        const int32_t next = feed_slot(slot, tokens, M, compute_logits);
        const int target = slot_lcp_target_[slot], pos = seq_position[slot];
        if (target > 0 && pos >= target) {
            if (pos == target && !compute_logits && save_slot_snapshot(slot, -1, 0))
                slot_lcp_saved_[slot] = size_t(target);
            slot_lcp_target_[slot] = 0;
        }
        if (compute_logits) {
            save_slot_snapshot(slot, next, slot_lcp_saved_[slot]);
            clear_slot_lcp(slot);
        }
        return next;
    }
    bool supports_wide_batch() const override { return true; }
    int max_wide_slots() const override { return nslots; }
    int slot_ctx_limit() const override { return capacity; }
    void check_wide_rows(const int32_t* slots, const int32_t* pos_arr, int B) const {
        if (!slots || !pos_arr || B < 1 || B > nslots) throw std::invalid_argument("Inkling wide rows");
        for (int i = 0; i < B; ++i) {
            check_slot(slots[i]);
            if (pos_arr[i] != seq_position[size_t(slots[i])])
                throw std::invalid_argument("Inkling wide rows: position differs from the sequence's");
        }
    }
    void forward_wide_batch(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B,
                            int32_t* out_next_tokens) override {
        check_wide_rows(slots, pos_arr, B);
        decode_wide(slots, tokens, B, out_next_tokens);
    }
    // Wave-16X (#128 arm A): a tick whose rows all have needs_logits 0 (non-final prompt rows) runs the full wide trunk
    // and skips the vocabulary head (out_tokens all -1). Any row needing logits (or needs_logits == nullptr) runs
    // forward_wide_batch unchanged. B70_WIDE_SKIP_UNUSED_LM=0 keeps the head for A/B timing.
    bool supports_wide_mask() const override { return true; }
    void forward_wide_batch_masked(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int B,
                                   const uint8_t* needs_logits, int32_t* out_tokens) override {
        static const bool skip_unused_lm = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        check_wide_rows(slots, pos_arr, B);
        bool any_needed = needs_logits == nullptr;
        for (int b = 0; !any_needed && b < B; ++b) any_needed = needs_logits[b] != 0;
        decode_wide(slots, tokens, B, out_tokens, any_needed || !skip_unused_lm);
    }
};

} // namespace b70
#endif // B70_SHARED_HOST_ONLY
#endif // B70_INK_WIDE_LOOP_DETAIL_ONLY
