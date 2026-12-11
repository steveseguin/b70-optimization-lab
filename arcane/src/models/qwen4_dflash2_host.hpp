#pragma once
// b70-engine/src/models/qwen4_dflash2_host.hpp — host-only half of the native Qwen4 DFlash-2 drafter
// (Wave-8B, namespace b70::qdf2). No SYCL: geometry constants, the strict candidate order, the exact
// TP top-16 merge, the GGUF Q8_0 codebook quantizer and the greedy lattice walk. Unit-tested on CPU in
// shared/test_shared_cpu.cpp.
//
// Credit: the candidate order, bitonic top-16 and lattice walk follow the lab's own Inkling-2 DFlash-2
// port (experiments/own-xpu-runtime/inkling2/src/dflash2_kernels.hpp), itself matching the published
// DFlash-2 reference walk (common/speculative.cpp). Re-implemented here under b70::qdf2 so the Qwen4
// engine never includes Inkling headers (no ODR / device-symbol overlap).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace b70::qdf2 {

// Qwen4-35B-A3B-Dflash2 geometry (validated against config.json by b70::validate_dflash2_set).
inline constexpr int E          = 2048;   // hidden
inline constexpr int F          = 6144;   // MLP intermediate
inline constexpr int NL         = 5;      // drafter layers
inline constexpr int HQ         = 16;     // query heads
inline constexpr int HKV        = 2;      // kv heads
inline constexpr int HD         = 128;    // head dim
inline constexpr int GQ         = HQ / HKV;
inline constexpr int QD         = HQ * HD;   // 2048
inline constexpr int KVD        = HKV * HD;  // 256
inline constexpr int B          = 8;      // block: 1 anchor + 7 mask slots
inline constexpr int MAX_DRAFT  = B - 1;  // 7
inline constexpr int R          = 256;    // selector rank
inline constexpr int TOPK       = 16;     // selector top-k
inline constexpr int WIN        = 2048;   // sliding window
inline constexpr int RING       = 4096;   // power-of-two KV ring >= WIN + B
inline constexpr int CONV_K     = 2;      // dynamic conv taps
inline constexpr int CONV_G     = 16;     // channels per conv group
inline constexpr int NGROUPS    = E / CONV_G;              // 128
inline constexpr int CPROJ      = 2 * CONV_K * NGROUPS;    // 512 = [side][tap][group]
inline constexpr int NTAP       = 5;
inline constexpr int FCAT       = NTAP * E;                // 10240
inline constexpr int32_t MASK_ID = 248077;
inline constexpr int VOCAB      = 248320;
inline constexpr int GGUF_Q8_BLK   = 32;
inline constexpr int GGUF_Q8_BYTES = 34;
inline constexpr int ATTN_CH    = 128;    // keys per attention chunk
inline constexpr int ATTN_NCH   = 16;     // max attention spans per (kv head, row half)

static_assert(HQ % HKV == 0 && E % CONV_G == 0 && (RING & (RING - 1)) == 0 && RING >= WIN + B,
              "qdf2: geometry");

inline bool is_finite_f32(float x) noexcept {
    return (std::bit_cast<uint32_t>(x) & 0x7F800000u) != 0x7F800000u;
}

inline float bf16_to_f32(uint16_t b) noexcept { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

// Exact IEEE binary16 -> binary32.
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) return std::bit_cast<float>(s);
        return std::bit_cast<float>(std::bit_cast<uint32_t>(static_cast<float>(m) * 0x1p-24f) | s);
    }
    if (e == 31u) return std::bit_cast<float>(s | 0x7F800000u | (m << 13));
    return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}

// Exact IEEE binary32 -> binary16, round to nearest even (bit-identical to a sycl::half cast).
inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x03FFu));
    if (abs_u >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
    if (abs_u >= 0x38800000u) {
        const uint32_t exp_m = abs_u - 0x38000000u;
        const uint32_t round_bias = 0x0FFFu + ((exp_m >> 13) & 1u);
        return static_cast<uint16_t>(sign | ((exp_m + round_bias) >> 13));
    }
    if (abs_u <= 0x33000000u) return static_cast<uint16_t>(sign);
    const uint32_t e = abs_u >> 23;
    const uint32_t sh = 126u - e;
    const uint32_t mant = 0x00800000u | (abs_u & 0x007FFFFFu);
    uint32_t qv = mant >> sh;
    const uint32_t rem = mant & ((1u << sh) - 1u);
    const uint32_t half = 1u << (sh - 1u);
    if (rem > half || (rem == half && (qv & 1u) != 0u)) ++qv;
    return static_cast<uint16_t>(sign | qv);
}

// Strict total order on (value, token id): finite beats non-finite; larger value wins; ties -> smaller id.
struct Cand {
    float val;
    int32_t id;
};

inline Cand make_cand(float raw_val, int32_t id) noexcept {
    return is_finite_f32(raw_val) ? Cand{raw_val, id} : Cand{-std::numeric_limits<float>::infinity(), id};
}

inline Cand make_sentinel_cand() noexcept {
    return Cand{-std::numeric_limits<float>::infinity(), std::numeric_limits<int32_t>::max()};
}

inline bool cand_better(const Cand& a, const Cand& b) noexcept {
    const bool af = is_finite_f32(a.val);
    const bool bf = is_finite_f32(b.val);
    if (af != bf) return af;
    if (!af) return a.id < b.id;
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

// Exact multi-card top-16: every rank returns its slice's top-16 under cand_better (sorted or not);
// the global top-16 of the union equals the single-card top-16 because cand_better is a total order
// on distinct ids. Output is sorted best-first.
inline void merge_topk16(const Cand* lists, int n_lists, Cand out[TOPK]) {
    if (n_lists <= 0) throw std::invalid_argument("qdf2::merge_topk16: no lists");
    std::vector<Cand> all(lists, lists + static_cast<size_t>(n_lists) * TOPK);
    std::partial_sort(all.begin(), all.begin() + TOPK, all.end(), cand_better);
    for (int k = 0; k < TOPK; ++k) out[k] = all[static_cast<size_t>(k)];
}

// GGUF Q8_0 rows: per 32 elements one block of [fp16 d][int8 q[32]], d = amax / 127,
// q = round(v / d) clamped to [-127, 127] (same rounding as shared/device.hpp quantize_bf16_rows_to_q8p).
inline size_t q8_0_row_bytes(int K) {
    if (K <= 0 || (K % GGUF_Q8_BLK) != 0) throw std::invalid_argument("qdf2: Q8_0 row length must be a multiple of 32");
    return static_cast<size_t>(K / GGUF_Q8_BLK) * GGUF_Q8_BYTES;
}

inline void quantize_bf16_rows_to_q8_0_gguf(const uint8_t* src_bf16, int n_rows, int K, uint8_t* dst) {
    const size_t rb = q8_0_row_bytes(K);
    const int nb = K / GGUF_Q8_BLK;
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* row = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K) * 2u;
        uint8_t* out = dst + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            float vals[GGUF_Q8_BLK];
            float amax = 0.0f;
            for (int i = 0; i < GGUF_Q8_BLK; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, row + (static_cast<size_t>(b) * GGUF_Q8_BLK + static_cast<size_t>(i)) * 2u, 2);
                const float v = bf16_to_f32(bits);
                vals[i] = v;
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = f32_to_f16_bits(d);
            uint8_t* blk = out + static_cast<size_t>(b) * GGUF_Q8_BYTES;
            blk[0] = static_cast<uint8_t>(dh & 0xFFu);
            blk[1] = static_cast<uint8_t>(dh >> 8);
            for (int i = 0; i < GGUF_Q8_BLK; ++i) {
                long qv = std::lround(vals[i] * id);
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qv));
            }
        }
    }
}

inline float read_q8_0_elem(const uint8_t* base, int row, int col, int cols) noexcept {
    const size_t n_blks = static_cast<size_t>(cols / GGUF_Q8_BLK);
    const uint8_t* blk = base + (static_cast<size_t>(row) * n_blks + static_cast<size_t>(col / GGUF_Q8_BLK)) * GGUF_Q8_BYTES;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | static_cast<uint16_t>(static_cast<uint16_t>(blk[1]) << 8);
    return static_cast<float>(static_cast<int8_t>(blk[2 + (col % GGUF_Q8_BLK)])) * f16_to_f32(d_bits);
}

// ---- Wave-8I DDTree: best-first draft tree over the same lattice (B70_DDTREE) ----
// A verify block holds the anchor (node 0) plus up to MAX_DRAFT drafted nodes. In DFS pre-order every node's
// parent has a smaller index and the parent of node i is an ancestor-or-self of node i - 1, so:
//   * a node is the FIRST child of its parent  <=>  parent[i] == i - 1 (a chain is parent[i] == i - 1 for all i);
//   * a sequential per-row recurrence (GDN state) keeps node i - 1's state in registers for a first child and
//     reloads the parent's saved state for any later child. A node with >= 2 children saves its state once
//     after its own row; its last child frees the slot. With 8 nodes at most 3 slots are ever live (k live slots
//     need k branching ancestors, k pending later children and the current node: 2k + 1 <= 8), so 4 suffice.
inline constexpr int kDdTreeMaxNodes = MAX_DRAFT + 1;   // root (anchor) + 7 drafts = one verify block
inline constexpr int kDdTreeGdnSlots = 4;

struct DdTreeMeta {
    bool is_tree = false;                       // true only when some node is NOT the first child (branching)
    int8_t parent[MAX_DRAFT + 1]{};             // parent[0] = -1, 0 <= parent[i] < i (DFS pre-order)
    int8_t depth[MAX_DRAFT + 1]{};              // depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint8_t anc_mask[MAX_DRAFT + 1]{};          // bit a set iff a is an ancestor of i (i itself and 0 included)
    int8_t gdn_save_slot[MAX_DRAFT + 1]{};      // -1, or the slot (0..3) node i saves its state to (>= 2 children)
    int8_t gdn_restore_slot[MAX_DRAFT + 1]{};   // -1 (i == 0 or first child), else gdn_save_slot[parent[i]]
};

// Completes and checks the meta of an n_nodes tree whose parent[0 .. n_nodes) is filled in: depth, ancestor
// masks, GDN save / restore slots and is_tree. Throws std::logic_error on any broken invariant (not a DFS
// pre-order tree, depth > MAX_DRAFT, more than kDdTreeGdnSlots live slots). Entries >= n_nodes are cleared.
inline void finalize_ddtree_meta(DdTreeMeta& m, int n_nodes) {
    if (n_nodes < 1 || n_nodes > kDdTreeMaxNodes) throw std::invalid_argument("qdf2::finalize_ddtree_meta: node count");
    if (m.parent[0] != -1) throw std::logic_error("qdf2::ddtree: root parent must be -1");
    m.depth[0] = 0;
    m.anc_mask[0] = 1u;
    int nchild[kDdTreeMaxNodes] = {};
    int last_child[kDdTreeMaxNodes];
    for (int i = 0; i < kDdTreeMaxNodes; ++i) last_child[i] = -1;
    for (int i = 1; i < n_nodes; ++i) {
        const int p = m.parent[i];
        if (p < 0 || p >= i) throw std::logic_error("qdf2::ddtree: parent must precede its child");
        if (((m.anc_mask[i - 1] >> p) & 1u) == 0u)
            throw std::logic_error("qdf2::ddtree: nodes are not in DFS pre-order");
        m.depth[i] = static_cast<int8_t>(m.depth[p] + 1);
        if (m.depth[i] > MAX_DRAFT) throw std::logic_error("qdf2::ddtree: depth exceeds MAX_DRAFT");
        m.anc_mask[i] = static_cast<uint8_t>(m.anc_mask[p] | (1u << i));
        ++nchild[p];
        last_child[p] = i;
    }
    unsigned live = 0u;
    m.is_tree = false;
    for (int i = 0; i < n_nodes; ++i) {
        m.gdn_restore_slot[i] = -1;
        if (i > 0 && m.parent[i] != i - 1) {
            m.is_tree = true;
            const int p = m.parent[i];
            const int s = m.gdn_save_slot[p];
            if (s < 0 || s >= kDdTreeGdnSlots || ((live >> s) & 1u) == 0u)
                throw std::logic_error("qdf2::ddtree: restore of a slot that is not live");
            m.gdn_restore_slot[i] = static_cast<int8_t>(s);
            if (last_child[p] == i) live &= ~(1u << s);
        }
        m.gdn_save_slot[i] = -1;
        if (nchild[i] >= 2) {
            int s = 0;
            while (s < kDdTreeGdnSlots && ((live >> s) & 1u) != 0u) ++s;
            if (s >= kDdTreeGdnSlots) throw std::logic_error("qdf2::ddtree: more than 4 live GDN slots");
            live |= 1u << s;
            m.gdn_save_slot[i] = static_cast<int8_t>(s);
        }
    }
    if (live != 0u) throw std::logic_error("qdf2::ddtree: GDN slot left live");
    for (int i = n_nodes; i < kDdTreeMaxNodes; ++i) {
        m.parent[i] = -1;
        m.depth[i] = 0;
        m.anc_mask[i] = 0u;
        m.gdn_save_slot[i] = -1;
        m.gdn_restore_slot[i] = -1;
    }
}

// Chain meta (parent[i] = i - 1) for n_nodes nodes.
inline void set_chain_meta(DdTreeMeta& m, int n_nodes) {
    if (n_nodes < 1 || n_nodes > B) throw std::out_of_range("qdf2::set_chain_meta: n_nodes");
    m.parent[0] = -1;
    for (int i = 1; i < n_nodes; ++i) m.parent[i] = static_cast<int8_t>(i - 1);
    finalize_ddtree_meta(m, n_nodes);
}

// First leaf in DFS order: nodes 0 .. L are the first-child chain (the highest-probability path in a best-first
// tree). DC-GDN writes the state after row L to the spare slab, so a step that accepts exactly 0 .. L flips.
inline int ddtree_first_leaf(const DdTreeMeta& m, int n_nodes) noexcept {
    for (int i = 0; i < n_nodes; ++i)
        if (!(i + 1 < n_nodes && m.parent[i + 1] == i)) return i;
    return n_nodes - 1;
}

// Greedy lattice walk over the selector scores (scores[s][pred_k][succ_k], pred 0 = anchor at s = 0).
// Wave-8I: use_tree builds the best-first DDTree instead (see walk_lattice).
struct WalkParams {
    int n_draft = 0;        // 1..MAX_DRAFT (lattice rows available; the tree's depth limit)
    int n_min = 0;          // fewer than n_min accepted -> 0 drafts
    float p_min = 0.0f;     // per-step softmax(argmax) cutoff in [0, 1]; 0 disables
    float temp = 1.0f;      // > 0
    int vocab_limit = 0;    // > 0: reject ids >= vocab_limit
    bool use_tree = false;  // Wave-8I: best-first DDTree (false: the greedy chain, unchanged)
    float tree_temp = 1.0f; // > 0: softmax temperature of the tree's per-edge log-probabilities
    float tree_cut = 0.0f;  // [0, 1]: stop expanding once exp(cum_logp) of the best frontier node falls below it
    int tree_nodes = 0;     // drafted-node budget (0 -> n_draft); <= MAX_DRAFT
};

struct WalkResult : DdTreeMeta {
    int n_out = 0;
    int32_t draft[MAX_DRAFT] = {};    // tokens of nodes 1 .. n_out (DFS pre-order)
    float probs[MAX_DRAFT] = {};      // per-edge softmax probability of each node
    int32_t chosen_k[MAX_DRAFT] = {}; // candidate slot of each node in its lattice row
};

// Best-first DDTree over the lattice (Wave-8I). Root = node 0 (the anchor, cum_logp 0, lattice slot 0). A node u at
// depth d < n_draft with lattice slot ku has the candidate children cand_ids[d][k] scored scores[d][ku][k]; their
// log-probabilities are a temperature-tree_temp log-softmax over the valid candidates (duplicate ids under one parent
// keep the better score). The frontier node with the highest cum_logp = cum_logp[u] + logp(k) is added next (ties:
// smaller u, then the better-ranked k) until the budget is filled or exp(best cum_logp) < tree_cut. Nodes are then
// renumbered in DFS pre-order with siblings by descending cum_logp, so the first-child chain is the best path.
inline WalkResult build_ddtree(const int32_t* cand_ids, const float* scores, const WalkParams& p) {
    auto id_ok = [&](int32_t tok) noexcept {
        if (tok < 0 || tok == std::numeric_limits<int32_t>::max()) return false;
        return !(p.vocab_limit > 0 && tok >= p.vocab_limit);
    };
    struct Kids {
        int n = 0;
        int next = 0;
        int k[TOPK] = {};
        float lp[TOPK] = {};
        float pr[TOPK] = {};
    };
    struct Node {
        int parent = -1;
        int depth = 0;
        int k = 0;
        int32_t tok = -1;
        float cum = 0.0f;
        float prob = 1.0f;
    };
    Node nodes[kDdTreeMaxNodes];
    Kids kids[kDdTreeMaxNodes];
    const float T = p.tree_temp;
    auto build_kids = [&](int u) {
        Kids& kd = kids[u];
        kd = Kids{};
        const int d = nodes[u].depth;
        if (d >= p.n_draft) return;
        const int32_t* rc = cand_ids + static_cast<size_t>(d) * TOPK;
        const float* rs = scores + (static_cast<size_t>(d) * TOPK + static_cast<size_t>(nodes[u].k)) * TOPK;
        bool use[TOPK] = {};
        float best_v = -std::numeric_limits<float>::infinity();
        bool any = false;
        for (int k = 0; k < TOPK; ++k) {
            if (!id_ok(rc[k]) || !is_finite_f32(rs[k])) continue;
            int dup = -1;
            for (int j = 0; j < k; ++j)
                if (use[j] && rc[j] == rc[k]) { dup = j; break; }
            if (dup >= 0) {
                if (rs[k] > rs[dup]) { use[dup] = false; use[k] = true; }
            } else {
                use[k] = true;
            }
            if (!any || rs[k] > best_v) best_v = rs[k];
            any = true;
        }
        if (!any) return;
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k)
            if (use[k]) sum += std::exp((rs[k] - best_v) / T);
        if (!(sum > 0.0f) || !is_finite_f32(sum)) return;
        if (p.p_min > 0.0f && (1.0f / sum) < p.p_min) return;   // same cut as the greedy walk's argmax prob
        const float log_sum = std::log(sum);
        for (int k = 0; k < TOPK; ++k) {
            if (!use[k]) continue;
            const float z = (rs[k] - best_v) / T;
            int at = kd.n;
            // Insertion sort: larger log-probability first, ties -> smaller k (k ascends, so keep stable).
            while (at > 0 && kd.lp[at - 1] < z - log_sum) {
                kd.k[at] = kd.k[at - 1];
                kd.lp[at] = kd.lp[at - 1];
                kd.pr[at] = kd.pr[at - 1];
                --at;
            }
            kd.k[at] = k;
            kd.lp[at] = z - log_sum;
            kd.pr[at] = std::exp(z) / sum;
            ++kd.n;
        }
    };
    const int budget_req = (p.tree_nodes > 0) ? p.tree_nodes : p.n_draft;
    const int budget = 1 + std::min(budget_req, MAX_DRAFT);
    int nn = 1;
    build_kids(0);
    while (nn < budget) {
        int bu = -1;
        float bc = 0.0f;
        for (int u = 0; u < nn; ++u) {
            const Kids& kd = kids[u];
            if (kd.next >= kd.n) continue;
            const float c = nodes[u].cum + kd.lp[kd.next];
            if (bu < 0 || c > bc) {
                bu = u;
                bc = c;
            }
        }
        if (bu < 0) break;
        if (p.tree_cut > 0.0f && std::exp(bc) < p.tree_cut) break;
        Kids& kb = kids[bu];
        const int k = kb.k[kb.next];
        Node& nd = nodes[nn];
        nd.parent = bu;
        nd.depth = nodes[bu].depth + 1;
        nd.k = k;
        nd.tok = cand_ids[static_cast<size_t>(nodes[bu].depth) * TOPK + static_cast<size_t>(k)];
        nd.cum = bc;
        nd.prob = kb.pr[kb.next];
        ++kb.next;
        build_kids(nn);
        ++nn;
    }
    // DFS pre-order; siblings were created best-first, so creation order is the sibling order.
    int order[kDdTreeMaxNodes];
    int new_of[kDdTreeMaxNodes];
    int stack[kDdTreeMaxNodes];
    int sp = 0;
    int no = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int u = stack[--sp];
        new_of[u] = no;
        order[no++] = u;
        for (int c = nn - 1; c > u; --c)   // push children in reverse creation order -> popped best first
            if (nodes[c].parent == u) stack[sp++] = c;
    }
    if (no != nn) throw std::logic_error("qdf2::build_ddtree: DFS lost nodes");
    WalkResult res{};
    res.parent[0] = -1;
    for (int i = 1; i < nn; ++i) {
        const Node& nd = nodes[order[i]];
        res.parent[i] = static_cast<int8_t>(new_of[nd.parent]);
        res.draft[i - 1] = nd.tok;
        res.probs[i - 1] = nd.prob;
        res.chosen_k[i - 1] = nd.k;
    }
    res.n_out = nn - 1;
    if (res.n_out < p.n_min) {
        WalkResult none{};
        set_chain_meta(none, 1);
        return none;
    }
    finalize_ddtree_meta(res, nn);
    return res;
}

inline WalkResult walk_lattice(const int32_t* cand_ids, const float* scores, const WalkParams& p) {
    if (p.n_draft < 1 || p.n_draft > MAX_DRAFT) throw std::invalid_argument("qdf2::walk_lattice: n_draft out of range");
    if (p.n_min < 0 || p.n_min > p.n_draft) throw std::invalid_argument("qdf2::walk_lattice: n_min out of range");
    if (!is_finite_f32(p.p_min) || p.p_min < 0.0f || p.p_min > 1.0f) throw std::invalid_argument("qdf2::walk_lattice: p_min");
    if (!is_finite_f32(p.temp) || p.temp <= 0.0f) throw std::invalid_argument("qdf2::walk_lattice: temp");
    if (!cand_ids || !scores) throw std::invalid_argument("qdf2::walk_lattice: null input");
    if (p.use_tree) {
        if (!is_finite_f32(p.tree_temp) || p.tree_temp <= 0.0f) throw std::invalid_argument("qdf2::walk_lattice: tree_temp");
        if (!is_finite_f32(p.tree_cut) || p.tree_cut < 0.0f || p.tree_cut > 1.0f)
            throw std::invalid_argument("qdf2::walk_lattice: tree_cut");
        if (p.tree_nodes < 0 || p.tree_nodes > MAX_DRAFT) throw std::invalid_argument("qdf2::walk_lattice: tree_nodes");
        return build_ddtree(cand_ids, scores, p);
    }
    auto id_ok = [&](int32_t tok) noexcept {
        if (tok < 0 || tok == std::numeric_limits<int32_t>::max()) return false;
        return !(p.vocab_limit > 0 && tok >= p.vocab_limit);
    };
    WalkResult res{};
    int predecessor = 0;
    for (int s = 0; s < p.n_draft; ++s) {
        const int32_t* rc = cand_ids + static_cast<size_t>(s) * TOPK;
        const float* rs = scores + (static_cast<size_t>(s) * TOPK + static_cast<size_t>(predecessor)) * TOPK;
        int best_k = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < TOPK; ++k) {
            if (!id_ok(rc[k]) || !is_finite_f32(rs[k])) continue;
            if (best_k < 0 || rs[k] > best_v) {
                best_k = k;
                best_v = rs[k];
            }
        }
        if (best_k < 0) break;
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            if (!id_ok(rc[k]) || !is_finite_f32(rs[k])) continue;
            sum += std::exp((rs[k] - best_v) / p.temp);
        }
        const float prob = (sum > 0.0f && is_finite_f32(sum)) ? (1.0f / sum) : 0.0f;
        if (p.p_min > 0.0f && prob < p.p_min) break;
        res.draft[res.n_out] = rc[best_k];
        res.probs[res.n_out] = prob;
        res.chosen_k[res.n_out] = best_k;
        ++res.n_out;
        predecessor = best_k;
    }
    if (res.n_out < p.n_min) res.n_out = 0;
    set_chain_meta(res, 1 + res.n_out);
    return res;
}

// Wave-8I tree acceptance (identical inputs on every TP rank -> identical result). Generalises spec_accept
// (shared/dispatch_m.hpp) from a chain to a DDTree of n_nodes rows (row i verifies node i):
//   ver_toks[i]  : token of node i (ver_toks[0] = anchor); pred[i]: exact target argmax of row i;
//   best_vals[i] : target logit of pred[i] on row i; draft_vals[i - 1]: target logit of ver_toks[i] on row parent[i].
// From the root, a child c of the current node is accepted exactly when ver_toks[c] == pred[cur]; with delta > 0
// (speed mode) and no exact child, the relaxed child with the highest draft logit (>= best - delta, never a stop
// token; ties -> smaller c) is accepted. path[0 .. k) receives the accepted nodes (path[0] = 0), emit[0 .. k) the
// emitted tokens (the accepted nodes' tokens, then the target argmax of the last accepted node).
// On a chain this is spec_accept exactly.
template <class StopFn>
inline int tree_accept(const int32_t* ver_toks, const int32_t* pred, const DdTreeMeta& tm, int n_nodes, int max_new,
                       float delta, const float* best_vals, const float* draft_vals, StopFn&& is_stop,
                       int32_t* emit, int32_t* path, int* n_relaxed = nullptr) noexcept {
    const bool relax = (delta > 0.0f) && (best_vals != nullptr) && (draft_vals != nullptr);
    int cur = 0;
    int k = 1;
    int relaxed = 0;
    path[0] = 0;
    for (;;) {
        if (is_stop(pred[cur]) || k >= max_new) break;
        int exact = -1;
        for (int c = cur + 1; c < n_nodes; ++c) {
            if (tm.parent[c] == cur && ver_toks[c] == pred[cur]) { exact = c; break; }
        }
        int pick = exact;
        bool was_relaxed = false;
        if (pick < 0 && relax) {
            float best_dv = 0.0f;
            for (int c = cur + 1; c < n_nodes; ++c) {
                if (tm.parent[c] != cur || is_stop(ver_toks[c])) continue;
                const float dv = draft_vals[c - 1];
                if (!(dv >= best_vals[cur] - delta)) continue;
                if (pick < 0 || dv > best_dv) {
                    pick = c;
                    best_dv = dv;
                }
            }
            was_relaxed = (pick >= 0);
        }
        if (pick < 0) break;
        emit[k - 1] = was_relaxed ? ver_toks[pick] : pred[cur];
        relaxed += was_relaxed ? 1 : 0;
        cur = pick;
        path[k] = pick;
        ++k;
    }
    emit[k - 1] = pred[cur];
    if (n_relaxed) *n_relaxed = relaxed;
    return k;
}

// Wave-8I B70_DDTREE_TEMP / B70_DDTREE_CUT parsing: non-finite or out-of-range values fall back to the default.
inline float parse_ddtree_temp(const char* s) noexcept {
    if (s == nullptr || *s == '\0') return 1.0f;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !is_finite_f32(v) || v <= 0.0f) return 1.0f;
    return std::min(std::max(v, 0.05f), 20.0f);
}

inline float parse_ddtree_cut(const char* s) noexcept {
    if (s == nullptr || *s == '\0') return 0.0f;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || !is_finite_f32(v) || v < 0.0f) return 0.0f;
    return std::min(v, 1.0f);
}

// Attention span split shared by host planning and the device launcher.
struct SpanPlan {
    int lo = 0;     // first cached position admitted for slot 0
    int nctx = 0;   // cached keys [lo, P0)
    int nk = 0;     // nctx + B block keys
    int span = 0;   // keys per span (multiple of ATTN_CH)
    int nch = 0;    // spans
};

inline SpanPlan plan_spans(int P0) {
    if (P0 < 0) throw std::invalid_argument("qdf2::plan_spans: negative P0");
    SpanPlan sp;
    sp.lo = std::max(0, P0 - WIN + 1);
    sp.nctx = P0 - sp.lo;
    sp.nk = sp.nctx + B;
    sp.span = ATTN_CH * std::max(1, (sp.nk + ATTN_CH * ATTN_NCH - 1) / (ATTN_CH * ATTN_NCH));
    sp.nch = (sp.nk + sp.span - 1) / sp.span;
    if (sp.nch < 1 || sp.nch > ATTN_NCH) throw std::runtime_error("qdf2::plan_spans: span count out of range");
    return sp;
}

// ---- Wave-8H draft LM-head shortlist (host only; B70_DF2_SHORTLIST) ----
// The drafter scores its 7 mask rows against the target LM head only to pick per-row top-16 candidates; the target
// verify always runs the full-vocab head, so under exact greedy acceptance (lossless / balanced, speed_delta == 0)
// restricting the DRAFT head to rows [0, prefix_n) U [tail_start, vocab) can only change which tokens get proposed
// (acceptance), never the committed output. (Under relaxed speed_delta > 0, draft proposals can affect output.) On Qwen4 (vocab 248,320)
// the default 98,304 + 320 rows are 39.7 % of the head; ids 98,304 .. 247,999 are mostly CJK / multilingual /
// rare pieces, and the tail keeps every added / control token (248,044 .. 248,077, incl. <|MASK|>).
// No extra VRAM: the slices are read in place from the target head and written into the drafter's own logits
// buffer. A request that has seen a token outside the shortlist (prompt or output) widens to the full vocab.
inline constexpr int kDf2ShortlistPrefix    = 98304;   // auto prefix rows [0, 98304)
inline constexpr int kDf2ShortlistTailStart = 248000;  // tail rows [248000, vocab) (320 rows on 248,320)
inline constexpr int kDf2ShortlistMinPrefix = 1024;
inline constexpr int kDf2ShortlistPrefixAlign = 64;    // explicit prefixes are rounded down to a multiple of 64
inline constexpr int kDf2ShortlistTailAlign = 32;      // tail start rounded down to a multiple of 32

struct Df2Shortlist {
    int prefix_n = 0;      // rows [0, prefix_n)
    int tail_start = 0;    // rows [tail_start, tail_start + tail_n)
    int tail_n = 0;
    bool on() const noexcept { return prefix_n > 0; }
    int rows() const noexcept { return on() ? prefix_n + tail_n : 0; }
    // Shortlist column c in [0, rows()) -> global token id.
    int32_t id_of(int c) const noexcept { return (c < prefix_n) ? c : (tail_start + (c - prefix_n)); }
};

// A token the shortlist cannot propose (off shortlist: prefix_n = tail_start = 0 -> always false).
inline bool df2_token_outside_shortlist(int32_t tok, int prefix_n, int tail_start) noexcept {
    return tok >= prefix_n && tok < tail_start;
}

inline bool df2_shortlist_any_outside(const Df2Shortlist& sl, const int32_t* toks, size_t n) noexcept {
    if (!sl.on() || toks == nullptr) return false;
    for (size_t i = 0; i < n; ++i)
        if (df2_token_outside_shortlist(toks[i], sl.prefix_n, sl.tail_start)) return true;
    return false;
}

// Incremental widening check of one draft step: history rows hist[scanned, len) not seen yet (prompt / prefill
// rows and committed rows) plus the anchor (the token at position len, not yet in the history). Advances
// `scanned` to len (a shorter history clamps it). Returns true when any of them is outside the shortlist.
inline bool df2_shortlist_scan_step(const Df2Shortlist& sl, const int32_t* hist, size_t len, int32_t anchor,
                                    size_t& scanned) noexcept {
    if (scanned > len) scanned = len;
    const bool out = df2_shortlist_any_outside(sl, hist ? hist + scanned : nullptr, len - scanned) ||
                     df2_shortlist_any_outside(sl, &anchor, 1);
    scanned = len;
    return out;
}

// ---- Wave-8I: widening of the MTP draft shortlist (B70_MTP_SHORTLIST, default 81,920 ids) ----
// When the drafter scores the compact MTP shortlist head, CJK / rare prompts lose most proposals (Wave-8H live run:
// 14.5 % vs 45.6 % acceptance on 1x XeBit4). in_vocab[id] = 1 for every shortlist id (one byte per vocab row); a
// request that has seen any other token (prompt or output) drafts on the full target head for the rest of the request.
inline std::vector<uint8_t> build_shortlist_membership(const int32_t* ids, size_t n, int vocab) {
    if (vocab <= 0) throw std::invalid_argument("qdf2: shortlist membership needs a positive vocab");
    std::vector<uint8_t> in_vocab(static_cast<size_t>(vocab), 0u);
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id >= vocab) throw std::out_of_range("qdf2: shortlist id outside the vocab");
        in_vocab[static_cast<size_t>(id)] = 1u;
    }
    return in_vocab;
}

// Any token the membership table does not hold (ids outside the table count as outside). Empty table -> false.
inline bool df2_membership_any_outside(const std::vector<uint8_t>& in_vocab, const int32_t* toks, size_t n) noexcept {
    if (in_vocab.empty() || toks == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = toks[i];
        if (t < 0 || static_cast<size_t>(t) >= in_vocab.size() || in_vocab[static_cast<size_t>(t)] == 0u) return true;
    }
    return false;
}

// Incremental twin of df2_shortlist_scan_step for the membership table.
inline bool df2_membership_scan_step(const std::vector<uint8_t>& in_vocab, const int32_t* hist, size_t len,
                                     int32_t anchor, size_t& scanned) noexcept {
    if (scanned > len) scanned = len;
    const bool out = df2_membership_any_outside(in_vocab, hist ? hist + scanned : nullptr, len - scanned) ||
                     df2_membership_any_outside(in_vocab, &anchor, 1);
    scanned = len;
    return out;
}

// Wave-8I widening hysteresis: a single rare English token ("cstdint", "**.") must not permanently switch the
// drafter from the fast compact shortlist (~0.26 ms) to the full 248K head (~0.88 ms). Widen only when outside
// tokens are sustained: >= 6 outside tokens in the last 32 (>= 18.75%), or >= 4 outside and >= 50% of a short
// prefix (4..11 tokens, so short CJK prompts widen on Step 0). History rows are pushed once; anchor is peeked
// without mutating the window so it is never double-counted on the next step.
inline constexpr int kDf2WidenWindow     = 32;
inline constexpr int kDf2WidenWindowHits = 6;
inline constexpr int kDf2WidenShortMin   = 4;

struct Df2WidenTracker {
    uint32_t mask = 0;
    int len = 0;
    bool widened = false;

    void reset() noexcept {
        mask = 0;
        len = 0;
        widened = false;
    }

    static bool should_widen(uint32_t m, int n) noexcept {
        const int hits = std::popcount(m);
        return (hits >= kDf2WidenWindowHits) || (n >= kDf2WidenShortMin && hits >= kDf2WidenShortMin && hits * 2 >= n);
    }

    void push(bool outside) noexcept {
        mask = (mask << 1) | (outside ? 1u : 0u);
        if (len < kDf2WidenWindow) ++len;
        if (should_widen(mask, len)) widened = true;
    }

    bool would_widen_with(bool outside) const noexcept {
        if (widened) return true;
        const uint32_t nm = (mask << 1) | (outside ? 1u : 0u);
        const int nl = (len < kDf2WidenWindow) ? (len + 1) : kDf2WidenWindow;
        return should_widen(nm, nl);
    }

    bool scan_shortlist(const Df2Shortlist& sl, const int32_t* hist, size_t hlen, int32_t anchor,
                        size_t& scanned) noexcept {
        if (!sl.on()) return false;
        if (scanned > hlen) {
            reset();
            scanned = 0;
        }
        if (!widened) {
            if (hist != nullptr) {
                for (size_t i = scanned; i < hlen && !widened; ++i)
                    push(df2_token_outside_shortlist(hist[i], sl.prefix_n, sl.tail_start));
            }
            if (!widened && would_widen_with(df2_token_outside_shortlist(anchor, sl.prefix_n, sl.tail_start)))
                widened = true;
        }
        scanned = hlen;
        return widened;
    }

    bool scan_membership(const std::vector<uint8_t>& in_vocab, const int32_t* hist, size_t hlen, int32_t anchor,
                         size_t& scanned) noexcept {
        if (in_vocab.empty()) return false;
        auto is_out = [&](int32_t t) noexcept {
            return t < 0 || static_cast<size_t>(t) >= in_vocab.size() || in_vocab[static_cast<size_t>(t)] == 0u;
        };
        if (scanned > hlen) {
            reset();
            scanned = 0;
        }
        if (!widened) {
            if (hist != nullptr) {
                for (size_t i = scanned; i < hlen && !widened; ++i) push(is_out(hist[i]));
            }
            if (!widened && would_widen_with(is_out(anchor))) widened = true;
        }
        scanned = hlen;
        return widened;
    }
};

// B70_DF2_SHORTLIST: unset / "" / "auto" / "-1" -> -1 (auto); "0" / "off" -> 0; a positive integer -> explicit
// prefix. Anything else is a configuration error (fail closed, like B70_DF2_WTYPE).
inline int parse_df2_shortlist_env(const char* s) {
    if (s == nullptr || *s == '\0') return -1;
    const std::string v(s);
    if (v == "auto" || v == "AUTO" || v == "-1") return -1;
    if (v == "off" || v == "OFF" || v == "0") return 0;
    if (v.size() > 9 || v.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("qdf2: B70_DF2_SHORTLIST must be auto, off/0 or a prefix row count (got '" + v + "')");
    return std::stoi(v);
}

// Plan for a full-vocab head of `vocab` rows: req -1 -> auto prefix kDf2ShortlistPrefix, 0 -> off, N -> explicit
// prefix (>= kDf2ShortlistMinPrefix, rounded down to a multiple of 64, must stay below the tail start). The tail
// start is min(kDf2ShortlistTailStart, vocab) rounded down to a multiple of 32; tail_n = vocab - tail_start.
// Auto turns itself off when the prefix would not save rows; an explicit out-of-range prefix throws.
inline Df2Shortlist plan_df2_shortlist(int req, int vocab) {
    Df2Shortlist sl;
    if (req == 0 || vocab <= 0) return sl;
    if (req < -1) throw std::invalid_argument("qdf2: B70_DF2_SHORTLIST request out of range");
    const int ts = (std::min(kDf2ShortlistTailStart, vocab) / kDf2ShortlistTailAlign) * kDf2ShortlistTailAlign;
    int pre = kDf2ShortlistPrefix;
    if (req > 0) {
        if (req < kDf2ShortlistMinPrefix)
            throw std::invalid_argument("qdf2: B70_DF2_SHORTLIST=" + std::to_string(req) + " is below the " +
                                        std::to_string(kDf2ShortlistMinPrefix) + "-row minimum");
        pre = (req / kDf2ShortlistPrefixAlign) * kDf2ShortlistPrefixAlign;
        if (pre >= ts)
            throw std::invalid_argument("qdf2: B70_DF2_SHORTLIST=" + std::to_string(req) + " must be below the tail start " +
                                        std::to_string(ts));
    } else if (pre >= ts) {
        return sl;   // auto: nothing to save on this vocab
    }
    sl.prefix_n = pre;
    sl.tail_start = ts;
    sl.tail_n = vocab - ts;
    return sl;
}

// Planar Q8_0_P [N][K] (all int8 rows, then all fp16 block scales) as seen by the stock planar kernels:
// qs(row) = W + row * K and scales(row) = W + N * K + row * (K / 32) * 2. Rows [r0, ...) are addressed exactly by
// the view (W + r0 * K, N_view) with N_view = N - r0 + r0 / 16 (needs r0 % 16 == 0, K % 32 == 0); the kernel then
// writes row r0 + i of input m to Y[m * N_view + i]. Returns N_view, or -1 when no exact view exists.
inline int q8p_row_view_n(int N, int K, int r0) noexcept {
    if (N <= 0 || K <= 0 || (K % 32) != 0 || r0 < 0 || r0 >= N || (r0 % 16) != 0) return -1;
    return N - r0 + r0 / 16;
}

// Where the shortlist logits live inside the drafter's [MAX_DRAFT][lm_cap] float buffer (offsets in floats).
//   row-major head: prefix rows [n][prefix_n] at 0 (ld prefix_n), tail rows [n][tail_n] right after (ld tail_n);
//   planar Q8_0_P : the prefix view keeps the full row stride (ld N); the tail view (ld q8p_row_view_n(N, K, ts))
//                   sits in row 0's unused gap [align16(prefix_n), N) and must fit there for n = MAX_DRAFT rows.
struct Df2ShortlistLayout {
    size_t pre_off = 0;
    int pre_ld = 0;
    size_t tail_off = 0;
    int tail_ld = 0;
};

inline bool df2_shortlist_layout(const Df2Shortlist& sl, int N, int K, bool planar_q8p, int n_rows, Df2ShortlistLayout& out) {
    if (!sl.on() || n_rows < 1 || n_rows > MAX_DRAFT || N <= 0 || sl.tail_n < 0 || sl.tail_start + sl.tail_n != N ||
        sl.prefix_n >= sl.tail_start)
        return false;
    out = Df2ShortlistLayout{};
    if (!planar_q8p) {
        out.pre_ld = sl.prefix_n;
        out.tail_off = static_cast<size_t>(n_rows) * static_cast<size_t>(sl.prefix_n);
        out.tail_ld = std::max(1, sl.tail_n);
        return true;   // n * (prefix_n + tail_n) < n * N <= MAX_DRAFT * N always fits
    }
    // Stock planar ESIMD grids are exact only for whole 16-row (R1) / 32-row (R2) groups.
    if ((sl.prefix_n % 32) != 0 || (sl.tail_n % 32) != 0) return false;
    out.pre_ld = N;
    if (sl.tail_n == 0) return true;
    const int tv = q8p_row_view_n(N, K, sl.tail_start);
    if (tv < sl.tail_n) return false;
    out.tail_ld = tv;
    out.tail_off = (static_cast<size_t>(sl.prefix_n) + 15u) & ~static_cast<size_t>(15u);
    const size_t need = out.tail_off + static_cast<size_t>(MAX_DRAFT - 1) * static_cast<size_t>(tv) + static_cast<size_t>(sl.tail_n);
    return need <= static_cast<size_t>(N);
}

// ---- Wave-8G prompt-lookup n-gram drafter (host only; B70_LOOKUP_N, `O lookup_n`) ----
// Lossless by construction: it only proposes tokens. The target verifies them under VerifyScope exactly like
// DFlash-2 drafts, so the committed tokens are those of plain greedy decode whatever the proposal.
//
// Index: hash(hist[e - n + 1 .. e]) -> e + 1 (the position of the token that followed that n-gram) for every e
// whose follower is already in the history (e + 1 < indexed length); newer occurrences overwrite older ones.
// A lookup re-checks all n tokens against the history, so a 64-bit hash collision or a stale entry can only
// lose a proposal, never change one. A history shorter than what was indexed (reset / rewind) rebuilds.
inline constexpr int   kLookupMinLen     = 2;      // a proposal must carry >= 2 drafts to replace DFlash-2
inline constexpr float kLookupYieldRatio = 0.85f;  // lookup skips the whole drafter pass, so it may yield less
inline constexpr float kLookupEwmaAlpha  = 0.2f;
inline constexpr float kLookupYieldInit  = 3.5f;   // accepted drafts per proposal (EWMA start)
inline constexpr float kDf2YieldInit     = 3.0f;   // accepted DFlash-2 drafts per step (EWMA start)

inline float lookup_ewma(float prev, float x) noexcept { return prev + kLookupEwmaAlpha * (x - prev); }

// Use the lookup proposal (and skip the DFlash-2 draft pass) on this step?
inline bool lookup_wins(int lk_nd, float lk_yield, float df2_yield) noexcept {
    return lk_nd >= kLookupMinLen && lk_yield >= df2_yield * kLookupYieldRatio;
}

class PromptLookup {
public:
    static constexpr int MAX_N = 16;

    // n = 0 disables; values are clamped to [0, MAX_N]. Always clears the index.
    void configure(int n) {
        n_ = std::max(0, std::min(n, MAX_N));
        clear();
        if (n_ > 0 && map_.bucket_count() < 4096u) map_.reserve(4096u);
    }
    int n() const noexcept { return n_; }
    bool enabled() const noexcept { return n_ > 0; }
    void clear() noexcept {
        map_.clear();
        indexed_ = 0;
    }
    size_t entries() const noexcept { return map_.size(); }
    int indexed() const noexcept { return indexed_; }

    static uint64_t hash_ngram(const int32_t* t, int n) noexcept {
        uint64_t h = 0xCBF29CE484222325ull ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            uint64_t z = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(t[i]))) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            h = z ^ (z >> 31);
        }
        return h;
    }

    // Index every n-gram of hist[0 .. len) whose follower exists (incremental: only the new tail).
    void sync(const int32_t* hist, int len) {
        if (n_ <= 0 || len < 0) return;
        if (len < indexed_) clear();
        for (int e = std::max(n_ - 1, indexed_ - 1); e + 1 < len; ++e) {
            map_[hash_ngram(hist + (e - n_ + 1), n_)] = e + 1;
        }
        indexed_ = std::max(indexed_, len);
    }

    // History hist[0 .. len) holds positions 0 .. len - 1 and cur_tok sits at position len (not yet in hist).
    // Query = hist[len - (n - 1) .. len - 1] + cur_tok. On a verified earlier match ending at j - 1, copies
    // hist[j .. min(j + max_out, len)) into out and returns the count (0 = no proposal).
    int propose(const int32_t* hist, int len, int32_t cur_tok, int max_out, int32_t* out) {
        if (n_ <= 0 || max_out <= 0 || len < n_ - 1) return 0;
        sync(hist, len);
        int32_t q[MAX_N];
        for (int i = 0; i < n_ - 1; ++i) q[i] = hist[len - (n_ - 1) + i];
        q[n_ - 1] = cur_tok;
        const auto it = map_.find(hash_ngram(q, n_));
        if (it == map_.end()) return 0;
        const int j = it->second;
        if (j < n_ || j >= len) return 0;
        for (int i = 0; i < n_; ++i) {
            if (hist[j - n_ + i] != q[i]) return 0;   // hash collision or stale entry: no proposal
        }
        const int cnt = std::min(max_out, len - j);
        std::copy_n(hist + j, cnt, out);
        return cnt;
    }

    // Test hook: plant an arbitrary (hash -> follower) entry, e.g. a forged collision.
    void insert_raw(uint64_t h, int32_t next_pos) { map_[h] = next_pos; }

private:
    int n_ = 0;
    int indexed_ = 0;
    std::unordered_map<uint64_t, int32_t> map_;
};

// A lookup proposal that was NOT verified (DFlash-2 drafted instead) is scored against the tokens the target
// committed after it, across as many steps as it takes, so the lookup yield EWMA stays calibrated.
struct LookupShadow {
    std::array<int32_t, MAX_DRAFT> toks{};
    int n = 0;        // 0 = idle
    int matched = 0;

    bool active() const noexcept { return n > 0; }
    void reset() noexcept { n = matched = 0; }
    void start(const int32_t* d, int cnt) noexcept {
        n = std::max(0, std::min(cnt, MAX_DRAFT));
        std::copy_n(d, n, toks.begin());
        matched = 0;
    }
    // emitted[0 .. k): the committed continuation (the first entry follows the token the proposal was made
    // after). Returns the accepted-prefix length once resolved (mismatch or fully matched), else -1.
    int feed(const int32_t* emitted, int k) noexcept {
        if (n <= 0) return -1;
        for (int t = 0; t < k; ++t) {
            if (toks[static_cast<size_t>(matched)] != emitted[t]) {
                const int s = matched;
                reset();
                return s;
            }
            if (++matched == n) {
                const int s = matched;
                reset();
                return s;
            }
        }
        return -1;
    }
};

} // namespace b70::qdf2
