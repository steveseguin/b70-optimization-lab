#pragma once
// shared/xe2_qsa_decode.hpp — Wave-8Y: tiled QSA decode / verify attention for head_dim 256 (Qwen4 QSA layers).
//
// What it replaces (shared/xe2_ops.hpp, M <= kMaxRows rows, decode / MTP / DFlash-2 verify / DDTree / prompt tails):
//   dense rows  (no top-k selection for the row): GqaFlashDecode256SplitKernel<Q8, NSG, TREE> (+ the
//               GqaFlashDecode256ReduceKernel merge), i.e. launch_gqa_flash_decode_256[_tree];
//   sparse rows (the row attends its top n_top_pool blocks + tail): the generic launch_qsa_sparse_attn_256<Q8, TREE>
//               kernel (16 sub-groups, sub-group s takes the attended positions idx = s, s + 16, ...).
//
// Same bits. Every softmax chain (one flash-decode split, or one sparse sub-group stream) is evaluated with the
// legacy kernel's arithmetic, expression for expression: the same per-lane head-dim slice and dot-product order, the
// same sycl::reduce_over_group, the same online-softmax update per key in key order and the same merges. What changes
// is where the K/V bytes come from, when each value is computed, and how many threads share a head:
//   * each work-group owns one chain of one row for all G = n_heads / n_kv_heads query heads of a KV head and stages
//     the chain's keys / values through shared local memory, 2 G keys per tile, double-buffered: the next tile's
//     global loads (per-lane words, or sub-group block reads that land directly in the legacy sparse lane layout)
//     stay in registers while the current tile is computed and are written to SLM after it;
//   * the scores of a tile do not depend on the chain, so they are computed up front (P > 1: split over the head's
//     P sub-groups and shared through SLM); the running maximum is a sub-group scan of them (max is exact in any
//     order) and the exp() terms are computed one key per lane;
//   * the update left per key is sum = sum * x + y, acc = acc * x + y * v, with (x, y) = (alpha, 1) or (1, beta) for
//     the legacy dense branches (multiplying by 1 is exact) and (alpha, beta) for the sparse update; with P > 1 each
//     sub-group of a head updates 16 / P of every lane's accumulators (element-wise, so the order per element holds);
//   * the merge runs 4 sub-groups per (row, head), each a quarter of the dims, with the legacy per-dim order.
// P (1 / 2 / 4) follows the number of active chains so a launch fills the machine; every P gives the same bits.
//
// Row invariance. The legacy engine chose dense vs sparse per launch (from its last row), so a verify block that
// straddled the sparse threshold ran its earlier rows through the sparse kernel's dense mode, which is not what M = 1
// decode runs for those positions. Here each row takes the path its own position selects, i.e. exactly the kernel a
// serial M = 1 decode at that position runs. That is the only place results differ from the legacy launch, and there
// they now equal the legacy M = 1 result.
//
// No #include from inkling2/. 128-GRF, SIMD16 kernels. B70_QSA_FAST=0 restores the legacy kernels.
#include "platform.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace b70 {
namespace qsa_decode {

inline bool fast_on() {
    static const bool on = env_flag("B70_QSA_FAST", true);
    return on;
}

inline constexpr int kSG = 16;
inline constexpr int kHD = 256;
inline constexpr int kMaxChains = 32;  // partial-result slots per (row, head): fd256 splits <= 32, sparse streams 16
inline constexpr int kStreams = 16;    // legacy sparse kernel sub-groups (stream s takes idx = s + 16 k)
inline constexpr int kMaxRows = 15;    // rows per launch (the legacy routes for M <= 15 are the two kernels above)
// Fast-path length cap. The unit is POOLED BLOCKS: the fast top-k handles at most 32768 visible blocks per row
// (= 131072 tokens at kpool 4, so 131K fast top-512 stays on the fast path). The fast attention path takes rows of
// at most kMaxFastTokens logical positions (pos0 + depth/row offset + 1, checked in 64-bit). Longer rows return
// false and the caller runs the legacy kernels.
inline constexpr int64_t kMaxFastBlocks = 32768;
inline constexpr int64_t kMaxFastTokens = kMaxFastBlocks * 4;

// Scratch floats the launcher needs (partial O + (max, sum) per chain).
inline size_t scratch_floats_needed(int M, int n_heads) {
    return static_cast<size_t>(M) * static_cast<size_t>(n_heads) * kMaxChains * (kHD + 2u);
}

// Per-row attention plan. seq_len = keys the row attends in the dense case (its logical position + 1).
struct RowPlan {
    bool sparse = false;
    int n_chains = 1;   // dense: flash-decode splits; sparse: kStreams
    int blk = 0;        // dense: keys per split
    int nv = 0;         // complete kpool blocks visible to the row
    int n_attend = 0;   // keys attended
};

inline RowPlan row_plan(int seq_len, bool sparse_ok, int kpool, int n_top_pool) noexcept {
    RowPlan p;
    p.nv = (kpool > 0) ? (seq_len / kpool) : 0;
    p.sparse = sparse_ok && kpool > 0 && p.nv > n_top_pool;
    if (p.sparse) {
        p.n_chains = kStreams;
        p.n_attend = n_top_pool * kpool + (seq_len % kpool);
        p.blk = 0;
    } else {
        const int b = fd256_block_size(seq_len);
        int n = (seq_len + b - 1) / b;
        if (n > kMaxChains) n = kMaxChains;
        p.n_chains = n;
        p.blk = (n == 1) ? seq_len : b;
        p.n_attend = seq_len;
    }
    return p;
}

// Parts per head: the largest of 4 / 2 / 1 whose sub-groups (active chains x G x P) still fit the machine at once.
// `forced` (B70_QSA_PARTS = 1 / 2 / 4, diagnostics) wins. Any choice gives the same bits.
inline constexpr int kThreadBudget = 2048;   // B70: 32 Xe cores x 8 vector engines x 8 threads (128-GRF mode)

inline int pick_parts_for(long active_chains, int G, int forced) noexcept {
    if (forced == 1 || forced == 2 || forced == 4) return forced;
    for (int P = 4; P > 1; P >>= 1)
        if (active_chains * G * P <= kThreadBudget) return P;
    return 1;
}
inline int pick_parts(long active_chains, int G) {
    static const int forced = [] {
        const char* e = std::getenv("B70_QSA_PARTS");
        return e ? std::atoi(e) : 0;
    }();
    return pick_parts_for(active_chains, G, forced);
}

// What one launch runs: active chain work-groups per kernel, the dense grid width and whether a merge is needed.
struct RowsPlan {
    long dense_chains = 0;   // sum over dense rows of splits x KV heads
    long sparse_chains = 0;  // sum over sparse rows of 16 x KV heads
    int dense_grid = 1;      // widest dense row's split count
    int dense_blk = 0;       // longest dense split (keys)
    bool need_merge = false;
};
inline RowsPlan plan_rows(int M, int pos0, bool sparse_ok, int kpool, int n_top_pool, int n_kv_heads,
                          const DdTreePlan* tree) noexcept {
    RowsPlan pl;
    for (int m = 0; m < M; ++m) {
        const int row_off = tree ? ddt_depth(*tree, m) : m;
        const RowPlan rp = row_plan(pos0 + row_off + 1, sparse_ok, kpool, n_top_pool);
        if (rp.sparse) {
            pl.sparse_chains += static_cast<long>(rp.n_chains) * n_kv_heads;
            pl.need_merge = true;
        } else {
            pl.dense_chains += static_cast<long>(rp.n_chains) * n_kv_heads;
            if (rp.n_chains > pl.dense_grid) pl.dense_grid = rp.n_chains;
            if (rp.blk > pl.dense_blk) pl.dense_blk = rp.blk;
            if (rp.n_chains > 1) pl.need_merge = true;
        }
    }
    return pl;
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------- block I/O helpers
// Sub-group block reads / writes: element e of lane L is p[L + 16 e] (the legacy sparse lane layout), one message per
// call. The host versions only keep the single-source host pass compiling; these kernels never run on the host.
namespace detail {
typedef unsigned short us4 __attribute__((ext_vector_type(4)));
typedef unsigned short us8 __attribute__((ext_vector_type(8)));
typedef unsigned char uc4 __attribute__((ext_vector_type(4)));
typedef unsigned char uc8 __attribute__((ext_vector_type(8)));
typedef unsigned char uc16 __attribute__((ext_vector_type(16)));
typedef unsigned int ui4 __attribute__((ext_vector_type(4)));
typedef unsigned int ui2 __attribute__((ext_vector_type(2)));

inline float h2f(uint32_t bits) { return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(bits))); }
inline float i8f(uint8_t bits) { return static_cast<float>(static_cast<int8_t>(bits)); }

template <class V, class E>
inline V gblk(const E* p, int lane) {   // p in global memory
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<V>(mp.get_decorated());
#else
    V r;
    for (int e = 0; e < static_cast<int>(sizeof(V) / sizeof(E)); ++e) r[e] = p[lane + kSG * e];
    return r;
#endif
}
template <class V, class E>
inline V lblk(const E* p, int lane) {   // p in shared local memory
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(p);
    return __spirv_SubgroupBlockReadINTEL<V>(mp.get_decorated());
#else
    V r;
    for (int e = 0; e < static_cast<int>(sizeof(V) / sizeof(E)); ++e) r[e] = p[lane + kSG * e];
    return r;
#endif
}
template <class V, class E>
inline void lblk_st(E* p, V v, int lane) {   // p in shared local memory
#ifdef __SYCL_DEVICE_ONLY__
    (void)lane;
    const auto mp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(p);
    __spirv_SubgroupBlockWriteINTEL(mp.get_decorated(), v);
#else
    for (int e = 0; e < static_cast<int>(sizeof(V) / sizeof(E)); ++e) p[lane + kSG * e] = v[e];
#endif
}
}  // namespace detail
// ---------------------------------------------------------------------------------------------- chain kernel
// One work-group per (row m, KV head, chain c): G query heads x P sub-groups per head (sub-group s: head g = s / P,
// part p = s % P); T = 2 G keys per tile. Part p computes the scores of keys [p T/P, (p+1) T/P) of a tile (whole
// 256-dim dot products, shared through SLM when P > 1) and owns accumulator elements [p 16/P, (p+1) 16/P) of each
// lane. The running max and sum are evaluated identically by all P parts of a head.
template <bool Q8, bool SPARSE, int G, int P, bool TREE>
struct QsaChainKernel {
    static constexpr int SG = kSG;
    static constexpr int HD = kHD;
    static constexpr int T = 2 * G;              // keys per tile
    static constexpr int ITEMS = 2 * T;          // staged rows per tile (K rows 0..T-1, V rows T..2T-1)
    static constexpr int NSG = G * P;            // sub-groups per work-group
    static constexpr int IPS = ITEMS / NSG;      // staged rows per sub-group per tile
    static constexpr int EPS = 16 / P;           // accumulator elements per lane per part
    static constexpr int KPS = T / P;            // scores per part per tile
    static constexpr int ROWB = Q8 ? HD : 2 * HD;     // payload bytes per staged row
    static constexpr int SCB = Q8 ? 16 : 0;           // Q8_0 scale bytes per staged row (8 halfs)
    static constexpr int BUFB = ITEMS * (ROWB + SCB); // bytes per tile buffer
    static constexpr int SC_OFF = 2 * BUFB;           // shared scores [G][T] (P > 1)
    static constexpr int SLM_BYTES = 2 * BUFB + (P > 1 ? G * T * 4 : 0);
    // SLM is allocated in 16-byte units (sycl::uint4) so the 16-byte row / vector accesses below are aligned.
    static constexpr int SLM_U4 = (SLM_BYTES + 15) / 16;
    static_assert(BUFB % 16 == 0 && ROWB % 16 == 0 && SC_OFF % 16 == 0, "16-byte aligned SLM sub-buffers");
    static_assert(G == 4 || G == 8, "GQA group size");
    static_assert(P == 1 || P == 2 || P == 4, "parts per head");
    static_assert(IPS >= 1 && IPS * NSG == ITEMS, "tile geometry");

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t* top_blocks;   // [M, n_top_pool]; nullptr = no row is sparse
    float* part_o;               // [M * n_heads, kMaxChains, HD]
    float* part_ms;              // [M * n_heads, kMaxChains, 2]
    float* out;                  // [M * n_heads, HD] (dense rows with one split write here directly)
    int M, pos0, n_heads, n_kv_heads, kpool, n_top_pool;
    int n_ch_grid;               // chain slots in the grid per (row, KV head): dense widest split count, sparse 16
    float scale;
    DdTreePlan tree;
    sycl::local_accessor<sycl::uint4, 1> slm;   // SLM_U4 16-byte units

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    // Physical cache slot of logical key position t for row m (TREE: ancestors at positions >= pos0).
    inline int key_slot(int t, uint32_t anc_m) const {
        if constexpr (TREE) {
            if (t >= pos0) return pos0 + ddt_anc_at_depth(anc_m, t - pos0);
        }
        (void)anc_m;
        return t;
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;
        using h8 = sycl::vec<sycl::half, 8>;
        using h4 = sycl::vec<sycl::half, 4>;
        using u4 = detail::ui4;
        using u2 = detail::ui2;
        using detail::us4;
        using detail::us8;
        using detail::uc4;
        using detail::uc8;
        using detail::uc16;
        using detail::h2f;
        using detail::i8f;
        using detail::lblk;

        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int s     = static_cast<int>(sg.get_group_linear_id());
        const int g     = s / P;
        const int p     = s % P;
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        const int c   = wg_id % n_ch_grid;
        const int tmp = wg_id / n_ch_grid;
        const int kvh = tmp % n_kv_heads;
        const int m   = tmp / n_kv_heads;

        int row_off = m;
        uint32_t anc_m = 0u;
        if constexpr (TREE) {
            row_off = ddt_depth(tree, m);
            anc_m = ddt_anc(tree, m);
        }
        const int seq_len = pos0 + row_off + 1;
        const RowPlan rp = row_plan(seq_len, top_blocks != nullptr, kpool, n_top_pool);
        if (rp.sparse != SPARSE) return;           // the other kernel owns this row
        if (c >= rp.n_chains) return;

        // Keys of this chain, in chain order: dense split [t_lo, t_lo + n_tok); sparse stream idx = c + 16 k.
        int t_lo = 0, n_tok = 0;
        if constexpr (SPARSE) {
            n_tok = (rp.n_attend - c + kStreams - 1) / kStreams;
        } else {
            t_lo = c * rp.blk;
            const int t_hi = (t_lo + rp.blk < seq_len) ? (t_lo + rp.blk) : seq_len;
            n_tok = t_hi - t_lo;
        }
        const int n_top_toks = n_top_pool * kpool;
        const int32_t* tb = SPARSE ? (top_blocks + static_cast<size_t>(m) * n_top_pool) : nullptr;

        const int qh = kvh * G + g;
        const size_t head_idx = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;
        const int e0 = p * EPS;                                      // first accumulator element of this part
        const int vdim = (e0 < 8) ? (d0 + e0) : (d1 + (e0 - 8));     // dense: its first dim (EPS <= 8: one run)

        // Query registers in the legacy lane layouts: dense q0..q3 at [d0, d0+8) / [d1, d1+8); sparse q_reg[e] at lane+16e.
        const float* qptr = Q + head_idx * HD;
        f4 q0(0.0f), q1(0.0f), q2(0.0f), q3(0.0f);
        float q_reg[16];
        if constexpr (SPARSE) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[j] = qptr[lane + j * SG];
        } else {
            q0 = *reinterpret_cast<const f4*>(qptr + d0);
            q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
            q2 = *reinterpret_cast<const f4*>(qptr + d1);
            q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);
            #pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[j] = 0.0f;
        }

        // ---- staging: sub-group s stages tile rows r = s + NSG i (i < IPS); r < T: K of key r, else V of key r - T.
        //   FP16 dense : per-lane 16-byte words, halfs [d0, d0+8) and [d1, d1+8)
        //   FP16 sparse: two sub-group block reads (lane L, element e = half L + 16 e, then L + 16 (8 + e))
        //   Q8 dense   : per-lane 8-byte words, int8 [d0, d0+8) and [d1, d1+8); Q8 sparse: one 16-element block read
        //   Q8 scales  : the row's 8 halfs (16 bytes), lane L < 4 holds 32-bit word L.
        // SLM rows keep the natural element order. Global loads land in registers as raw words and are written to SLM
        // only after the tile's math, so their latency overlaps it.
        u4 st_w[IPS][2];
        us8 st_b[IPS][2];
        u2 st_q[IPS][2];
        uc16 st_c[IPS];
        uint32_t st_s[IPS];
        #pragma unroll
        for (int i = 0; i < IPS; ++i) {
            st_w[i][0] = u4(0u); st_w[i][1] = u4(0u);
            st_b[i][0] = us8(0); st_b[i][1] = us8(0);
            st_q[i][0] = u2(0u); st_q[i][1] = u2(0u);
            st_c[i] = uc16(0);
            st_s[i] = 0u;
        }

        uint8_t* slm_base = reinterpret_cast<uint8_t*>(&slm[0]);
        const int n_tiles = (n_tok + T - 1) / T;

        // Lane j < T: key j of a tile. key_raw issues the sparse top-block lookup (a tile ahead of its use);
        // key_slot_of turns it into the physical cache slot (legacy idx -> t mapping, then the tree remap).
        auto key_raw = [&](int tile) -> int {
            if constexpr (SPARSE) {
                const int k = tile * T + lane;
                if (lane >= T || k >= n_tok) return 0;
                const int idx = c + kStreams * k;
                return (idx < n_top_toks) ? tb[idx / kpool] : 0;
            } else {
                (void)tile;
                return 0;
            }
        };
        auto key_slot_of = [&](int tile, int raw) -> int {
            const int k = tile * T + lane;
            if (lane >= T || k >= n_tok) return 0;
            int t;
            if constexpr (SPARSE) {
                const int idx = c + kStreams * k;
                t = (idx < n_top_toks) ? (raw * kpool + (idx % kpool)) : (rp.nv * kpool + (idx - n_top_toks));
            } else {
                (void)raw;
                t = t_lo + k;
            }
            return key_slot(t, anc_m);
        };
        // Items are expanded with compile-time indices so the staging registers never become private memory.
        auto issue_item = [&](auto I, int base, int slot_lane) {
            constexpr int i = decltype(I)::value;
            const int r = s + NSG * i;
            const bool is_v = (r >= T);
            const int j = is_v ? (r - T) : r;
            if (base + j < n_tok) {   // uniform per sub-group
                const int tg = sycl::select_from_group(sg, slot_lane, static_cast<uint32_t>(j));
                const size_t row = static_cast<size_t>(tg) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
                if constexpr (!Q8) {
                    const sycl::half* src = (is_v ? v_f16 : k_f16) + row;
                    if constexpr (SPARSE) {
                        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
                        st_b[i][0] = detail::gblk<us8>(s16, lane);
                        st_b[i][1] = detail::gblk<us8>(s16 + 128, lane);
                    } else {
                        st_w[i][0] = *reinterpret_cast<const u4*>(src + d0);
                        st_w[i][1] = *reinterpret_cast<const u4*>(src + d1);
                    }
                } else {
                    const int8_t* src = (is_v ? v_q8 : k_q8) + row;
                    if constexpr (SPARSE) {
                        st_c[i] = detail::gblk<uc16>(reinterpret_cast<const uint8_t*>(src), lane);
                    } else {
                        st_q[i][0] = *reinterpret_cast<const u2*>(src + d0);
                        st_q[i][1] = *reinterpret_cast<const u2*>(src + d1);
                    }
                    const uint32_t* ssrc = reinterpret_cast<const uint32_t*>(
                        (is_v ? v_sc : k_sc) + static_cast<size_t>(tg) * static_cast<size_t>(kv_blks) +
                        static_cast<size_t>(kvh) * hd_blks);
                    st_s[i] = ssrc[lane & 3];
                }
            }
        };
        auto issue_tile = [&](int tile, int slot_lane) {
            const int base = tile * T;
            issue_item(std::integral_constant<int, 0>{}, base, slot_lane);
            if constexpr (IPS > 1) issue_item(std::integral_constant<int, 1>{}, base, slot_lane);
            if constexpr (IPS > 2) {
                issue_item(std::integral_constant<int, 2>{}, base, slot_lane);
                issue_item(std::integral_constant<int, 3>{}, base, slot_lane);
            }
        };
        auto store_item = [&](auto I, int base, uint8_t* B) {
            constexpr int i = decltype(I)::value;
            const int r = s + NSG * i;   // K rows 0..T-1, V rows T..2T-1
            const int j = (r >= T) ? (r - T) : r;
            if (base + j < n_tok) {
                uint8_t* rowp = B + static_cast<size_t>(r) * ROWB;
                if constexpr (!Q8) {
                    if constexpr (SPARSE) {
                        uint16_t* r16 = reinterpret_cast<uint16_t*>(rowp);
                        detail::lblk_st(r16, st_b[i][0], lane);
                        detail::lblk_st(r16 + 128, st_b[i][1], lane);
                    } else {
                        *reinterpret_cast<u4*>(rowp + 2 * d0) = st_w[i][0];
                        *reinterpret_cast<u4*>(rowp + 2 * d1) = st_w[i][1];
                    }
                } else {
                    if constexpr (SPARSE) {
                        detail::lblk_st(rowp, st_c[i], lane);
                    } else {
                        *reinterpret_cast<u2*>(rowp + d0) = st_q[i][0];
                        *reinterpret_cast<u2*>(rowp + d1) = st_q[i][1];
                    }
                    uint32_t* sc = reinterpret_cast<uint32_t*>(B + static_cast<size_t>(ITEMS) * ROWB +
                                                               static_cast<size_t>(r) * SCB);
                    if (lane < 4) sc[lane] = st_s[i];
                }
            }
        };
        auto store_tile = [&](int tile, int buf) {
            const int base = tile * T;
            uint8_t* B = slm_base + static_cast<size_t>(buf) * BUFB;
            store_item(std::integral_constant<int, 0>{}, base, B);
            if constexpr (IPS > 1) store_item(std::integral_constant<int, 1>{}, base, B);
            if constexpr (IPS > 2) {
                store_item(std::integral_constant<int, 2>{}, base, B);
                store_item(std::integral_constant<int, 3>{}, base, B);
            }
        };

        auto scale_row = [&](const uint8_t* B, int r) {
            return reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(ITEMS) * ROWB + static_cast<size_t>(r) * SCB);
        };
        // Q8_0 dense: lane scales lane>>2 (dims [d0, d0+8)) and 4 + (lane>>2) ([d1, d1+8)).
        auto lane_scales = [&](const uint8_t* B, int r, float& s0, float& s1) {
            const u4 sw = *reinterpret_cast<const u4*>(scale_row(B, r));
            const bool hw = (lane >> 3) != 0;
            const bool hh = ((lane >> 2) & 1) != 0;
            const uint32_t w0 = hw ? sw[1] : sw[0];
            const uint32_t w1 = hw ? sw[3] : sw[2];
            s0 = h2f(hh ? (w0 >> 16) : (w0 & 0xFFFFu));
            s1 = h2f(hh ? (w1 >> 16) : (w1 & 0xFFFFu));
        };

        // This lane's partial dot product for key j (the legacy expression, element for element).
        auto k_dot = [&](const uint8_t* B, int j) -> float {
            const uint8_t* kp = B + static_cast<size_t>(j) * ROWB;
            if constexpr (!Q8) {
                if constexpr (SPARSE) {
                    const us8 ka = lblk<us8>(reinterpret_cast<const uint16_t*>(kp), lane);
                    const us8 kb = lblk<us8>(reinterpret_cast<const uint16_t*>(kp) + 128, lane);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[e] * h2f(ka[e]);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[8 + e] * h2f(kb[e]);
                    return dot;
                } else {
                    // half vectors, as the legacy kernel loads them (32-bit words cost a shift / mask per half)
                    const h8 k0 = *reinterpret_cast<const h8*>(kp + 2 * d0);
                    const h8 k1 = *reinterpret_cast<const h8*>(kp + 2 * d1);
                    return (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                            q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                           (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                            q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                           (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                            q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                           (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                            q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));
                }
            } else {
                if constexpr (SPARSE) {
                    const u4 sw = *reinterpret_cast<const u4*>(scale_row(B, j));
                    float sc[8];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        sc[2 * w]     = h2f(sw[w] & 0xFFFFu);
                        sc[2 * w + 1] = h2f(sw[w] >> 16);
                    }
                    const uc16 kb = lblk<uc16>(kp, lane);
                    float dot = 0.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[e] * (sc[e >> 1] * i8f(kb[e]));
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[8 + e] * (sc[(8 + e) >> 1] * i8f(kb[8 + e]));
                    return dot;
                } else {
                    float ks0, ks1;
                    lane_scales(B, j, ks0, ks1);
                    const u2 k0 = *reinterpret_cast<const u2*>(kp + d0);
                    const u2 k1 = *reinterpret_cast<const u2*>(kp + d1);
                    auto b = [](uint32_t w, int sh) { return i8f(static_cast<uint8_t>(w >> (8 * sh))); };
                    return (q0[0] * (ks0 * b(k0[0], 0)) + q0[1] * (ks0 * b(k0[0], 1)) +
                            q0[2] * (ks0 * b(k0[0], 2)) + q0[3] * (ks0 * b(k0[0], 3))) +
                           (q1[0] * (ks0 * b(k0[1], 0)) + q1[1] * (ks0 * b(k0[1], 1)) +
                            q1[2] * (ks0 * b(k0[1], 2)) + q1[3] * (ks0 * b(k0[1], 3))) +
                           (q2[0] * (ks1 * b(k1[0], 0)) + q2[1] * (ks1 * b(k1[0], 1)) +
                            q2[2] * (ks1 * b(k1[0], 2)) + q2[3] * (ks1 * b(k1[0], 3))) +
                           (q3[0] * (ks1 * b(k1[1], 0)) + q3[1] * (ks1 * b(k1[1], 1)) +
                            q3[2] * (ks1 * b(k1[1], 2)) + q3[3] * (ks1 * b(k1[1], 3)));
                }
            }
        };
        // This part's value terms of key j as the legacy update used them (FP16: v; Q8_0: scale * v), in accumulator
        // order (dense element e: dim e < 8 ? d0 + e : d1 + e - 8; sparse element e: dim lane + 16 e).
        auto v_vals = [&](const uint8_t* B, int j, float (&vv)[EPS]) {
            const int r = T + j;
            const uint8_t* vp = B + static_cast<size_t>(r) * ROWB;
            if constexpr (!Q8) {
                const uint16_t* v16 = reinterpret_cast<const uint16_t*>(vp);
                if constexpr (SPARSE) {
                    if constexpr (EPS == 16) {
                        const us8 va = lblk<us8>(v16, lane);
                        const us8 vb = lblk<us8>(v16 + 128, lane);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) { vv[e] = h2f(va[e]); vv[8 + e] = h2f(vb[e]); }
                    } else if constexpr (EPS == 8) {
                        const us8 va = lblk<us8>(v16 + 16 * e0, lane);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) vv[e] = h2f(va[e]);
                    } else {
                        const us4 va = lblk<us4>(v16 + 16 * e0, lane);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) vv[e] = h2f(va[e]);
                    }
                } else {
                    if constexpr (EPS == 16) {
                        const h8 v0 = *reinterpret_cast<const h8*>(vp + 2 * d0);
                        const h8 v1 = *reinterpret_cast<const h8*>(vp + 2 * d1);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            vv[e]     = static_cast<float>(v0[e]);
                            vv[8 + e] = static_cast<float>(v1[e]);
                        }
                    } else if constexpr (EPS == 8) {
                        const h8 v0 = *reinterpret_cast<const h8*>(vp + 2 * vdim);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) vv[e] = static_cast<float>(v0[e]);
                    } else {
                        const h4 v0 = *reinterpret_cast<const h4*>(vp + 2 * vdim);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) vv[e] = static_cast<float>(v0[e]);
                    }
                }
            } else {
                if constexpr (SPARSE) {
                    // element e uses scale (e0 + e) >> 1: word (e0 + e) >> 2 of the row's scales, half ((e0 + e) >> 1) & 1
                    const uint32_t* sw = scale_row(B, r);
                    if constexpr (EPS == 16) {
                        const u4 w4 = *reinterpret_cast<const u4*>(sw);
                        const uc16 vc = lblk<uc16>(vp, lane);
                        #pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            const uint32_t w = w4[e >> 2];
                            vv[e] = h2f(((e >> 1) & 1) ? (w >> 16) : (w & 0xFFFFu)) * i8f(vc[e]);
                        }
                    } else if constexpr (EPS == 8) {
                        const u2 w2 = *reinterpret_cast<const u2*>(sw + 2 * p);
                        const uc8 vc = lblk<uc8>(vp + 16 * e0, lane);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const uint32_t w = w2[e >> 2];
                            vv[e] = h2f(((e >> 1) & 1) ? (w >> 16) : (w & 0xFFFFu)) * i8f(vc[e]);
                        }
                    } else {
                        const uint32_t w = sw[p];
                        const uc4 vc = lblk<uc4>(vp + 16 * e0, lane);
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) vv[e] = h2f(((e >> 1) & 1) ? (w >> 16) : (w & 0xFFFFu)) * i8f(vc[e]);
                    }
                } else {
                    float vs0, vs1;
                    lane_scales(B, r, vs0, vs1);
                    if constexpr (EPS == 16) {
                        const u2 v0 = *reinterpret_cast<const u2*>(vp + d0);
                        const u2 v1 = *reinterpret_cast<const u2*>(vp + d1);
                        #pragma unroll
                        for (int sh = 0; sh < 4; ++sh) {
                            vv[sh]      = vs0 * i8f(static_cast<uint8_t>(v0[0] >> (8 * sh)));
                            vv[4 + sh]  = vs0 * i8f(static_cast<uint8_t>(v0[1] >> (8 * sh)));
                            vv[8 + sh]  = vs1 * i8f(static_cast<uint8_t>(v1[0] >> (8 * sh)));
                            vv[12 + sh] = vs1 * i8f(static_cast<uint8_t>(v1[1] >> (8 * sh)));
                        }
                    } else if constexpr (EPS == 8) {
                        const float vs = (e0 < 8) ? vs0 : vs1;
                        const u2 v0 = *reinterpret_cast<const u2*>(vp + vdim);
                        #pragma unroll
                        for (int sh = 0; sh < 4; ++sh) {
                            vv[sh]     = vs * i8f(static_cast<uint8_t>(v0[0] >> (8 * sh)));
                            vv[4 + sh] = vs * i8f(static_cast<uint8_t>(v0[1] >> (8 * sh)));
                        }
                    } else {
                        const float vs = (e0 < 8) ? vs0 : vs1;
                        const uint32_t v0 = *reinterpret_cast<const uint32_t*>(vp + vdim);
                        #pragma unroll
                        for (int sh = 0; sh < 4; ++sh) vv[sh] = vs * i8f(static_cast<uint8_t>(v0 >> (8 * sh)));
                    }
                }
            }
        };

        // Chain state (legacy names): this part's accumulators, running max and sum.
        float acc[EPS];
        #pragma unroll
        for (int k = 0; k < EPS; ++k) acc[k] = 0.0f;
        float max_s = -1e38f;
        float sum_e = 0.0f;

        // One tile of the chain. Every legacy per-key update is written as sum = sum * x + y, acc = acc * x + y * v:
        //   dense taken     (score > max): x = (sum > 0 ? exp(max - score) : 0), y = 1   (legacy: sum*alpha + 1, a*alpha + v)
        //   dense not taken               : x = 1, y = exp(score - max)                   (legacy: sum + beta, a + beta*v)
        //   sparse                        : x = (sum > 0 ? exp(max - new_max) : 0), y = exp(score - new_max)
        // Multiplying by 1 and by 1.0f * v are exact, so the bits equal the legacy branches'.
        auto run_tile = [&](auto full_c, const uint8_t* B, int cnt) {
            constexpr bool FULL = decltype(full_c)::value;
            // 1) scores: lane j ends up with the score of key j.
            float my_s = -1e38f;
            if constexpr (P == 1) {
                #pragma unroll
                for (int j = 0; j < T; ++j) {
                    if constexpr (!FULL) {
                        if (j >= cnt) break;
                    }
                    const float score = sycl::reduce_over_group(sg, k_dot(B, j), sycl::plus<float>()) * scale;
                    if (lane == j) my_s = score;
                }
            } else {
                float* scs = reinterpret_cast<float*>(slm_base + SC_OFF) + g * T;
                #pragma unroll
                for (int k = 0; k < KPS; ++k) {
                    const int j = p * KPS + k;
                    if constexpr (!FULL) {
                        if (j >= cnt) break;
                    }
                    const float score = sycl::reduce_over_group(sg, k_dot(B, j), sycl::plus<float>()) * scale;
                    if (lane == 0) scs[j] = score;
                }
                sycl::group_barrier(it.get_group());
                if (lane < cnt) my_s = scs[lane];
            }
            // 2) running maximum: incl = max(max_s, s_0..s_lane), excl = max(max_s, s_0..s_{lane-1}).
            float incl = my_s;
            #pragma unroll
            for (int off = 1; off < SG; off <<= 1) {
                const float y = sycl::shift_group_right(sg, incl, static_cast<uint32_t>(off));
                if (lane >= off && y > incl) incl = y;
            }
            if (max_s > incl) incl = max_s;
            float excl = sycl::shift_group_right(sg, incl, 1u);
            if (lane == 0) excl = max_s;
            // 3) per-key factors (one key per lane), then the sequential sum / accumulator update in key order.
            float fa, fb;
            uint32_t tmask = 0u;
            if constexpr (!SPARSE) {
                const bool taken = my_s > excl;
                fa = taken ? sycl::exp(excl - my_s) : sycl::exp(my_s - excl);
                fb = 0.0f;
                tmask = sycl::reduce_over_group(sg, (lane < cnt && taken) ? (1u << lane) : 0u, sycl::bit_or<uint32_t>());
            } else {
                fa = sycl::exp(excl - incl);
                fb = sycl::exp(my_s - incl);
            }
            // Every x of the tile is exactly 1 (dense: no key raises the max; sparse: the sum is already positive, no
            // key raises the running max, so every lane's alpha is the same exp(max - max), and that value is 1.0f):
            // sum * 1 + y and acc * 1 + y * v are sum + y and acc + y * v, bit for bit.
            bool unit;
            if constexpr (!SPARSE) unit = (tmask == 0u);
            else unit = (sum_e > 0.0f) && (sycl::select_from_group(sg, incl, static_cast<uint32_t>(cnt - 1)) == max_s) &&
                        (sycl::select_from_group(sg, fa, 0u) == 1.0f);   // sub-group uniform by construction
            if (unit) {
                #pragma unroll
                for (int j = 0; j < T; ++j) {
                    if constexpr (!FULL) {
                        if (j >= cnt) break;
                    }
                    const float y = sycl::select_from_group(sg, SPARSE ? fb : fa, static_cast<uint32_t>(j));
                    float vv[EPS];
                    v_vals(B, j, vv);
                    sum_e = sum_e + y;
                    #pragma unroll
                    for (int k = 0; k < EPS; ++k) acc[k] = acc[k] + y * vv[k];
                }
                max_s = sycl::select_from_group(sg, incl, static_cast<uint32_t>(cnt - 1));
                return;
            }
            #pragma unroll
            for (int j = 0; j < T; ++j) {
                if constexpr (!FULL) {
                    if (j >= cnt) break;
                }
                const float ea = sycl::select_from_group(sg, fa, static_cast<uint32_t>(j));
                float x, y;
                if constexpr (!SPARSE) {
                    const bool tk = ((tmask >> j) & 1u) != 0u;
                    x = tk ? ((sum_e > 0.0f) ? ea : 0.0f) : 1.0f;
                    y = tk ? 1.0f : ea;
                } else {
                    const float eb = sycl::select_from_group(sg, fb, static_cast<uint32_t>(j));
                    x = (sum_e > 0.0f) ? ea : 0.0f;
                    y = eb;
                }
                float vv[EPS];
                v_vals(B, j, vv);
                sum_e = sum_e * x + y;
                #pragma unroll
                for (int k = 0; k < EPS; ++k) acc[k] = acc[k] * x + y * vv[k];
            }
            max_s = sycl::select_from_group(sg, incl, static_cast<uint32_t>(cnt - 1));
        };

        // Prologue: tile 0 staged; the sparse lookups of tile 1 requested.
        issue_tile(0, key_slot_of(0, key_raw(0)));
        int raw_next = (n_tiles > 1) ? key_raw(1) : 0;
        store_tile(0, 0);
        sycl::group_barrier(it.get_group());

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int buf = tile & 1;
            const int cnt = (n_tok - tile * T < T) ? (n_tok - tile * T) : T;
            const bool has_next = (tile + 1 < n_tiles);
            if (has_next) {
                const int slot_lane = key_slot_of(tile + 1, raw_next);
                raw_next = (tile + 2 < n_tiles) ? key_raw(tile + 2) : 0;
                issue_tile(tile + 1, slot_lane);
            }
            const uint8_t* B = slm_base + static_cast<size_t>(buf) * BUFB;
            if (cnt == T) run_tile(std::true_type{}, B, cnt);
            else          run_tile(std::false_type{}, B, cnt);
            if (has_next) store_tile(tile + 1, buf ^ 1);
            sycl::group_barrier(it.get_group());
        }

        // Dense rows store this part's dims: EPS 16 -> [d0, d0+8) and [d1, d1+8); EPS <= 8 -> [vdim, vdim + EPS).
        auto store_dense = [&](float* dst, float mul, bool scaled) {
            auto v4 = [&](int k) {
                const f4 a(acc[k], acc[k + 1], acc[k + 2], acc[k + 3]);
                return scaled ? a * mul : a;
            };
            if constexpr (EPS == 16) {
                *reinterpret_cast<f4*>(dst + d0)     = v4(0);
                *reinterpret_cast<f4*>(dst + d0 + 4) = v4(4);
                *reinterpret_cast<f4*>(dst + d1)     = v4(8);
                *reinterpret_cast<f4*>(dst + d1 + 4) = v4(12);
            } else if constexpr (EPS == 8) {
                *reinterpret_cast<f4*>(dst + vdim)     = v4(0);
                *reinterpret_cast<f4*>(dst + vdim + 4) = v4(4);
            } else {
                *reinterpret_cast<f4*>(dst + vdim) = v4(0);
            }
        };
        if constexpr (!SPARSE) {
            if (rp.n_chains == 1) {
                const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                store_dense(out + head_idx * HD, inv, true);
                return;
            }
        }
        const size_t sp_idx = head_idx * kMaxChains + static_cast<size_t>(c);
        float* pptr = part_o + sp_idx * HD;
        if constexpr (SPARSE) {
            #pragma unroll
            for (int k = 0; k < EPS; ++k) pptr[lane + (e0 + k) * SG] = acc[k];
        } else {
            store_dense(pptr, 1.0f, false);
        }
        if (p == 0 && lane == 0) {
            part_ms[sp_idx * 2 + 0] = max_s;
            part_ms[sp_idx * 2 + 1] = sum_e;
        }
    }
};

// ---------------------------------------------------------------------------------------------- direct dense kernel
// Dense rows of a launch that already fills the machine without splitting heads (P = 1 would be chosen): the legacy
// flash-decode split loop itself (GqaFlashDecode256SplitKernel's body, expression for expression), one sub-group per
// query head reading K / V from global memory, one work-group per (row, KV head, split) with the split plan of the
// row's own position, writing the merge kernel's partial layout. Same bits as QsaChainKernel<Q8, false, ...>.
template <bool Q8, int G, bool TREE>
struct QsaDenseDirectKernel {
    static constexpr int SG = kSG;
    static constexpr int HD = kHD;
    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;
    float* part_ms;
    float* out;
    int M, pos0, n_heads, n_kv_heads, kpool, n_top_pool, n_ch_grid;
    bool sparse_ok;
    float scale;
    DdTreePlan tree;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4  = sycl::vec<float, 4>;
        using h8  = sycl::vec<sycl::half, 8>;
        using i88 = sycl::vec<int8_t, 8>;
        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int g     = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int c   = wg_id % n_ch_grid;
        const int tmp = wg_id / n_ch_grid;
        const int kvh = tmp % n_kv_heads;
        const int m   = tmp / n_kv_heads;
        int row_off = m;
        [[maybe_unused]] uint32_t anc_m = 0u;
        if constexpr (TREE) {
            row_off = ddt_depth(tree, m);
            anc_m = ddt_anc(tree, m);
        }
        const int seq_len = pos0 + row_off + 1;
        const RowPlan rp = row_plan(seq_len, sparse_ok, kpool, n_top_pool);
        if (rp.sparse || c >= rp.n_chains) return;
        const int t_lo = c * rp.blk;
        const int t_hi = (t_lo + rp.blk < seq_len) ? (t_lo + rp.blk) : seq_len;

        const int qh = kvh * G + g;
        const size_t head_idx = static_cast<size_t>(m) * static_cast<size_t>(n_heads) + static_cast<size_t>(qh);
        const int kv_dim  = n_kv_heads * HD;
        const int kv_blks = kv_dim >> 5;
        const int hd_blks = HD >> 5;
        const int d0 = lane * 8;
        const int d1 = 128 + lane * 8;
        const float* qptr = Q + head_idx * HD;
        const f4 q0 = *reinterpret_cast<const f4*>(qptr + d0);
        const f4 q1 = *reinterpret_cast<const f4*>(qptr + d0 + 4);
        const f4 q2 = *reinterpret_cast<const f4*>(qptr + d1);
        const f4 q3 = *reinterpret_cast<const f4*>(qptr + d1 + 4);
        f4 a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
        float max_s = -1e38f;
        float sum_e = 0.0f;
        const int blk0 = lane >> 2;
        const int blk1 = 4 + (lane >> 2);

        for (int t = t_lo; t < t_hi; ++t) {
            size_t tg = static_cast<size_t>(t);
            if constexpr (TREE) {
                if (t >= pos0) tg = static_cast<size_t>(pos0 + ddt_anc_at_depth(anc_m, t - pos0));
            }
            const size_t kv_off = tg * static_cast<size_t>(kv_dim) + static_cast<size_t>(kvh) * HD;
            float dot;
            f4 w0, w1, w2, w3;   // this key's value terms (FP16: v; Q8_0: scale * v), legacy order
            if constexpr (!Q8) {
                const h8 k0 = *reinterpret_cast<const h8*>(k_f16 + kv_off + d0);
                const h8 k1 = *reinterpret_cast<const h8*>(k_f16 + kv_off + d1);
                dot = (q0[0] * static_cast<float>(k0[0]) + q0[1] * static_cast<float>(k0[1]) +
                       q0[2] * static_cast<float>(k0[2]) + q0[3] * static_cast<float>(k0[3])) +
                      (q1[0] * static_cast<float>(k0[4]) + q1[1] * static_cast<float>(k0[5]) +
                       q1[2] * static_cast<float>(k0[6]) + q1[3] * static_cast<float>(k0[7])) +
                      (q2[0] * static_cast<float>(k1[0]) + q2[1] * static_cast<float>(k1[1]) +
                       q2[2] * static_cast<float>(k1[2]) + q2[3] * static_cast<float>(k1[3])) +
                      (q3[0] * static_cast<float>(k1[4]) + q3[1] * static_cast<float>(k1[5]) +
                       q3[2] * static_cast<float>(k1[6]) + q3[3] * static_cast<float>(k1[7]));
                const h8 v0 = *reinterpret_cast<const h8*>(v_f16 + kv_off + d0);
                const h8 v1 = *reinterpret_cast<const h8*>(v_f16 + kv_off + d1);
                w0 = f4(static_cast<float>(v0[0]), static_cast<float>(v0[1]), static_cast<float>(v0[2]), static_cast<float>(v0[3]));
                w1 = f4(static_cast<float>(v0[4]), static_cast<float>(v0[5]), static_cast<float>(v0[6]), static_cast<float>(v0[7]));
                w2 = f4(static_cast<float>(v1[0]), static_cast<float>(v1[1]), static_cast<float>(v1[2]), static_cast<float>(v1[3]));
                w3 = f4(static_cast<float>(v1[4]), static_cast<float>(v1[5]), static_cast<float>(v1[6]), static_cast<float>(v1[7]));
            } else {
                const sycl::half* ksp = k_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float ks0 = static_cast<float>(ksp[blk0]);
                const float ks1 = static_cast<float>(ksp[blk1]);
                const i88 k0 = *reinterpret_cast<const i88*>(k_q8 + kv_off + d0);
                const i88 k1 = *reinterpret_cast<const i88*>(k_q8 + kv_off + d1);
                dot = (q0[0] * (ks0 * static_cast<float>(k0[0])) + q0[1] * (ks0 * static_cast<float>(k0[1])) +
                       q0[2] * (ks0 * static_cast<float>(k0[2])) + q0[3] * (ks0 * static_cast<float>(k0[3]))) +
                      (q1[0] * (ks0 * static_cast<float>(k0[4])) + q1[1] * (ks0 * static_cast<float>(k0[5])) +
                       q1[2] * (ks0 * static_cast<float>(k0[6])) + q1[3] * (ks0 * static_cast<float>(k0[7]))) +
                      (q2[0] * (ks1 * static_cast<float>(k1[0])) + q2[1] * (ks1 * static_cast<float>(k1[1])) +
                       q2[2] * (ks1 * static_cast<float>(k1[2])) + q2[3] * (ks1 * static_cast<float>(k1[3]))) +
                      (q3[0] * (ks1 * static_cast<float>(k1[4])) + q3[1] * (ks1 * static_cast<float>(k1[5])) +
                       q3[2] * (ks1 * static_cast<float>(k1[6])) + q3[3] * (ks1 * static_cast<float>(k1[7])));
                const sycl::half* vsp = v_sc + tg * static_cast<size_t>(kv_blks) + static_cast<size_t>(kvh) * hd_blks;
                const float vs0 = static_cast<float>(vsp[blk0]);
                const float vs1 = static_cast<float>(vsp[blk1]);
                const i88 v0 = *reinterpret_cast<const i88*>(v_q8 + kv_off + d0);
                const i88 v1 = *reinterpret_cast<const i88*>(v_q8 + kv_off + d1);
                w0 = f4(vs0 * static_cast<float>(v0[0]), vs0 * static_cast<float>(v0[1]),
                        vs0 * static_cast<float>(v0[2]), vs0 * static_cast<float>(v0[3]));
                w1 = f4(vs0 * static_cast<float>(v0[4]), vs0 * static_cast<float>(v0[5]),
                        vs0 * static_cast<float>(v0[6]), vs0 * static_cast<float>(v0[7]));
                w2 = f4(vs1 * static_cast<float>(v1[0]), vs1 * static_cast<float>(v1[1]),
                        vs1 * static_cast<float>(v1[2]), vs1 * static_cast<float>(v1[3]));
                w3 = f4(vs1 * static_cast<float>(v1[4]), vs1 * static_cast<float>(v1[5]),
                        vs1 * static_cast<float>(v1[6]), vs1 * static_cast<float>(v1[7]));
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            if (score > max_s) {
                const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - score) : 0.0f;
                sum_e = sum_e * alpha + 1.0f;
                max_s = score;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a0[k] = a0[k] * alpha + w0[k];
                    a1[k] = a1[k] * alpha + w1[k];
                    a2[k] = a2[k] * alpha + w2[k];
                    a3[k] = a3[k] * alpha + w3[k];
                }
            } else {
                const float beta = sycl::exp(score - max_s);
                sum_e += beta;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a0[k] += beta * w0[k];
                    a1[k] += beta * w1[k];
                    a2[k] += beta * w2[k];
                    a3[k] += beta * w3[k];
                }
            }
        }

        if (rp.n_chains == 1) {
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float* optr = out + head_idx * HD;
            *reinterpret_cast<f4*>(optr + d0)     = a0 * inv;
            *reinterpret_cast<f4*>(optr + d0 + 4) = a1 * inv;
            *reinterpret_cast<f4*>(optr + d1)     = a2 * inv;
            *reinterpret_cast<f4*>(optr + d1 + 4) = a3 * inv;
            return;
        }
        const size_t sp_idx = head_idx * kMaxChains + static_cast<size_t>(c);
        float* pptr = part_o + sp_idx * HD;
        *reinterpret_cast<f4*>(pptr + d0)     = a0;
        *reinterpret_cast<f4*>(pptr + d0 + 4) = a1;
        *reinterpret_cast<f4*>(pptr + d1)     = a2;
        *reinterpret_cast<f4*>(pptr + d1 + 4) = a3;
        if (lane == 0) {
            part_ms[sp_idx * 2 + 0] = max_s;
            part_ms[sp_idx * 2 + 1] = sum_e;
        }
    }
};

// ---------------------------------------------------------------------------------------------- merge kernel
// One work-group of kMergeParts sub-groups per (row, head); part p owns a quarter of the head's dims and evaluates
// the split weights itself. Dense rows: GqaFlashDecode256ReduceKernel's arithmetic over the row's splits. Sparse rows:
// the legacy sparse kernel's sub-group-0 merge of its 16 streams. Per dim, the same operations in the same order.
inline constexpr int kMergeParts = 4;

template <bool TREE>
struct QsaMergeKernel {
    static constexpr int SG = kSG;
    static constexpr int HD = kHD;
    const float* part_o;
    const float* part_ms;
    float* out;
    int pos0, n_heads, kpool, n_top_pool;
    bool sparse_ok;
    DdTreePlan tree;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        using f4 = sycl::vec<float, 4>;
        auto sg = it.get_sub_group();
        const size_t head_idx = static_cast<size_t>(it.get_group(0));
        const int p = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = static_cast<int>(head_idx / static_cast<size_t>(n_heads));
        int row_off = m;
        if constexpr (TREE) row_off = ddt_depth(tree, m);
        const RowPlan rp = row_plan(pos0 + row_off + 1, sparse_ok, kpool, n_top_pool);
        const float* ms_base = part_ms + head_idx * kMaxChains * 2;
        const float* po_base = part_o + head_idx * kMaxChains * HD;
        float* optr = out + head_idx * HD;

        if (!rp.sparse) {
            const int n_splits = rp.n_chains;
            if (n_splits == 1) return;   // the chain kernel wrote the row
            float m0 = -1e38f, se0 = 0.0f;
            if (lane < n_splits) {
                m0  = ms_base[lane * 2 + 0];
                se0 = ms_base[lane * 2 + 1];
            }
            const float lm0 = (se0 > 0.0f) ? m0 : -1e38f;
            const bool max16 = (n_splits <= 16);
            float m1 = -1e38f, se1 = 0.0f;
            float g_max = lm0;
            if (!max16) {
                if (lane + 16 < n_splits) {
                    m1  = ms_base[(lane + 16) * 2 + 0];
                    se1 = ms_base[(lane + 16) * 2 + 1];
                }
                const float lm1 = (se1 > 0.0f) ? m1 : -1e38f;
                if (lm1 > g_max) g_max = lm1;
            }
            g_max = sycl::reduce_over_group(sg, g_max, sycl::maximum<float>());
            const float w0 = (se0 > 0.0f) ? sycl::exp(m0 - g_max) : 0.0f;
            float w1 = 0.0f;
            float my_sum = se0 * w0;
            if (!max16) {
                w1 = (se1 > 0.0f) ? sycl::exp(m1 - g_max) : 0.0f;
                my_sum += se1 * w1;
            }
            const float g_sum = sycl::reduce_over_group(sg, my_sum, sycl::plus<float>());
            const float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

            // part p = the legacy accumulator a<p>: dims [d0, d0+4), [d0+4, d0+8), [d1, d1+4), [d1+4, d1+8)
            const int dim = (p < 2) ? (lane * 8 + 4 * p) : (128 + lane * 8 + 4 * (p - 2));
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (int sp = 0; sp < n_splits; ++sp) {
                const float x0 = sycl::select_from_group(sg, w0, static_cast<uint32_t>(sp & 15));
                const float x1 = sycl::select_from_group(sg, w1, static_cast<uint32_t>(sp & 15));
                const float ws = (sp < 16) ? x0 : x1;
                const f4 v = *reinterpret_cast<const f4*>(po_base + static_cast<size_t>(sp) * HD + dim);
                // legacy: if (ws == 0) skip the split, else a += v * ws
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float t = a[k] + v[k] * ws;
                    a[k] = (ws == 0.0f) ? a[k] : t;
                }
            }
            *reinterpret_cast<f4*>(optr + dim) = f4(a[0], a[1], a[2], a[3]) * inv;
            return;
        }

        // Sparse: stream `lane` holds (smax, ssum); merge in stream order exactly as the legacy sub-group 0 did.
        const float sm_l = ms_base[lane * 2 + 0];
        const float ss_l = ms_base[lane * 2 + 1];
        float g_max = -1e38f;
        for (int st = 0; st < kStreams; ++st) {
            const float sm = sycl::select_from_group(sg, sm_l, static_cast<uint32_t>(st));
            const float ss = sycl::select_from_group(sg, ss_l, static_cast<uint32_t>(st));
            if (ss > 0.0f && sm > g_max) g_max = sm;
        }
        const float ws_l = (ss_l > 0.0f) ? sycl::exp(sm_l - g_max) : 0.0f;
        float g_sum = 0.0f;
        for (int st = 0; st < kStreams; ++st) {
            const float ss = sycl::select_from_group(sg, ss_l, static_cast<uint32_t>(st));
            const float ws = sycl::select_from_group(sg, ws_l, static_cast<uint32_t>(st));
            g_sum += ss * ws;
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        // part p: elements j in [4p, 4p + 4) (dims lane + 16 j)
        float val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int st = 0; st < kStreams; ++st) {
            const float ws = sycl::select_from_group(sg, ws_l, static_cast<uint32_t>(st));
            const float* pp = po_base + static_cast<size_t>(st) * HD;
            #pragma unroll
            for (int k = 0; k < 4; ++k) val[k] += pp[lane + (4 * p + k) * SG] * ws;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) optr[lane + (4 * p + k) * SG] = val[k] * inv_sum;
    }
};

// ---------------------------------------------------------------------------------------------- top-k block selection
// Replaces launch_qsa_topk_blocks[_tree] (8-pass 4-bit MSB radix select over the row's visible block scores). The
// result is a set, so any exact method gives the same bytes: the n_top_pool largest keys u = (v > 0 ? bits(v) : 0),
// ties to the lowest block index, emitted in ascending block order. Here the row's scores are read once into
// registers (work-item t owns blocks [t VPT, t VPT + VPT)); each 4-bit pass counts the 16 bins in 16-bit fields of
// four 64-bit words per work-item, adds them over the sub-group and then over the work-group's sub-groups (no shared
// counter, so no atomic contention when most scores share their high bits), and sub-group 0 picks the bin with two
// sub-group scans. The emission is the legacy one: an exclusive scan of (greater, equal) counts per work-item.
template <int NSG, int VPT, bool TREE>
struct QsaTopkKernel {
    static constexpr int SG = kSG;
    static constexpr int WG = NSG * SG;
    static_assert(NSG >= 1 && NSG <= 64, "sub-groups per work-group");
    static_assert(VPT >= 1 && VPT <= 32, "scores per work-item (16-bit bin fields)");
    const float* scores;
    int32_t* top_blocks;
    int pos0, kpool, n_top_pool, n_pool_stride;
    DdTreePlan tree;
    sycl::local_accessor<uint64_t, 1> hist;    // [NSG][4]
    sycl::local_accessor<uint32_t, 1> state;   // [0] prefix, [1] remaining rank

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int s = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        int row_off = m;
        if constexpr (TREE) row_off = ddt_depth(tree, m);
        const int nv = (pos0 + row_off + 1) / kpool;
        if (nv <= n_top_pool) return;   // uniform per work-group

        const float* srow = scores + static_cast<size_t>(m) * static_cast<size_t>(n_pool_stride);
        const int base = tid * VPT;
        const int n_mine = (nv - base >= VPT) ? VPT : ((nv - base > 0) ? (nv - base) : 0);
        uint32_t u[VPT];
        #pragma unroll
        for (int i = 0; i < VPT; ++i) {
            const float v = (i < n_mine) ? srow[base + i] : 0.0f;
            u[i] = (v > 0.0f) ? sycl::bit_cast<uint32_t>(v) : 0u;
        }

        uint32_t prefix = 0u, pmask = 0u, rem = static_cast<uint32_t>(n_top_pool);
        #pragma unroll 1
        for (int shift = 28; shift >= 0; shift -= 4) {
            // this work-item's bin counts: bin b in word b & 3, bits [16 (b >> 2), 16 (b >> 2) + 16)
            uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            #pragma unroll
            for (int i = 0; i < VPT; ++i) {
                const bool in = (i < n_mine) && ((u[i] & pmask) == prefix);
                const uint32_t b = (u[i] >> shift) & 0xFu;
                const uint64_t inc = in ? (uint64_t{1} << (16u * (b >> 2))) : uint64_t{0};
                const uint32_t lo = b & 3u;
                w0 += (lo == 0u) ? inc : uint64_t{0};
                w1 += (lo == 1u) ? inc : uint64_t{0};
                w2 += (lo == 2u) ? inc : uint64_t{0};
                w3 += (lo == 3u) ? inc : uint64_t{0};
            }
            w0 = sycl::reduce_over_group(sg, w0, sycl::plus<uint64_t>());
            w1 = sycl::reduce_over_group(sg, w1, sycl::plus<uint64_t>());
            w2 = sycl::reduce_over_group(sg, w2, sycl::plus<uint64_t>());
            w3 = sycl::reduce_over_group(sg, w3, sycl::plus<uint64_t>());
            if (lane == 0) {
                hist[s * 4 + 0] = w0;
                hist[s * 4 + 1] = w1;
                hist[s * 4 + 2] = w2;
                hist[s * 4 + 3] = w3;
            }
            sycl::group_barrier(it.get_group());
            if (s == 0) {
                uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                for (int k = lane; k < NSG; k += SG) {
                    t0 += hist[k * 4 + 0];
                    t1 += hist[k * 4 + 1];
                    t2 += hist[k * 4 + 2];
                    t3 += hist[k * 4 + 3];
                }
                t0 = sycl::reduce_over_group(sg, t0, sycl::plus<uint64_t>());
                t1 = sycl::reduce_over_group(sg, t1, sycl::plus<uint64_t>());
                t2 = sycl::reduce_over_group(sg, t2, sycl::plus<uint64_t>());
                t3 = sycl::reduce_over_group(sg, t3, sycl::plus<uint64_t>());
                // lane L = bin L
                const uint32_t lo = static_cast<uint32_t>(lane) & 3u;
                const uint64_t tw = (lo == 0u) ? t0 : (lo == 1u) ? t1 : (lo == 2u) ? t2 : t3;
                const uint32_t cnt = static_cast<uint32_t>((tw >> (16u * (static_cast<uint32_t>(lane) >> 2))) & 0xFFFFu);
                // at_or_above[L] = sum of counts of bins >= L
                uint32_t above = cnt;
                #pragma unroll
                for (int off = 1; off < SG; off <<= 1) {
                    const uint32_t y = sycl::shift_group_left(sg, above, static_cast<uint32_t>(off));
                    if (lane + off < SG) above += y;
                }
                // legacy: scan bins 15 .. 0, take the first whose count reaches the remaining rank
                const int pick = sycl::reduce_over_group(sg, (above >= rem) ? lane : -1, sycl::maximum<int>());
                const uint32_t above_p = sycl::select_from_group(sg, above, static_cast<uint32_t>(pick));
                const uint32_t cnt_p = sycl::select_from_group(sg, cnt, static_cast<uint32_t>(pick));
                if (lane == 0) {
                    state[0] = prefix | (static_cast<uint32_t>(pick) << shift);
                    state[1] = rem - (above_p - cnt_p);
                }
            }
            sycl::group_barrier(it.get_group());
            prefix = state[0];
            rem = state[1];
            pmask |= (0xFu << shift);
        }

        const uint32_t thresh = prefix;
        const uint32_t tie_budget = rem;
        uint32_t greater = 0, equal = 0;
        #pragma unroll
        for (int i = 0; i < VPT; ++i) {
            greater += (i < n_mine && u[i] > thresh) ? 1u : 0u;
            equal += (i < n_mine && u[i] == thresh) ? 1u : 0u;
        }
        const uint32_t packed = (greater << 16) | equal;
        const uint32_t before = sycl::exclusive_scan_over_group(it.get_group(), packed, sycl::plus<uint32_t>());
        uint32_t ties = before & 0xFFFFu;
        uint32_t slot = (before >> 16) + ((ties < tie_budget) ? ties : tie_budget);
        int32_t* out_row = top_blocks + static_cast<size_t>(m) * static_cast<size_t>(n_top_pool);
        #pragma unroll
        for (int i = 0; i < VPT; ++i) {
            if (i < n_mine) {
                if (u[i] > thresh || (u[i] == thresh && ties < tie_budget)) out_row[slot++] = base + i;
                ties += (u[i] == thresh) ? 1u : 0u;
            }
        }
    }
};

template <int NSG, int VPT, bool TREE>
inline void submit_topk(sycl::queue& q, const float* scores, int32_t* top_blocks, int rows, int pos0, int kpool,
                        int n_top_pool, int n_pool_stride, const DdTreePlan& tree) {
    using K = QsaTopkKernel<NSG, VPT, TREE>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> hist(static_cast<size_t>(NSG) * 4, h);
        sycl::local_accessor<uint32_t, 1> st(2, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * K::WG, K::WG),
                       K{scores, top_blocks, pos0, kpool, n_top_pool, n_pool_stride, tree, hist, st});
    }));
}

template <bool TREE>
inline bool submit_topk_for(sycl::queue& q, const float* scores, int32_t* top_blocks, int rows, int pos0, int kpool,
                            int n_top_pool, int n_pool_stride, int nv_max, const DdTreePlan& tree) {
    // 256 work-items up to 8192 blocks (32K positions at kpool 4), 1024 work-items up to 32768 blocks.
    if (nv_max <= 256 * 4)       submit_topk<16, 4, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else if (nv_max <= 256 * 8)  submit_topk<16, 8, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else if (nv_max <= 256 * 16) submit_topk<16, 16, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else if (nv_max <= 256 * 32) submit_topk<16, 32, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else if (nv_max <= 1024 * 16) submit_topk<64, 16, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else if (nv_max <= 1024 * 32) submit_topk<64, 32, TREE>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, tree);
    else return false;
    return true;
}

inline bool topk_fast_on() {
    static const bool on = env_flag("B70_QSA_TOPK_FAST", true);
    return on;
}

// Longest logical row (pos0 + row offset + 1; TREE: pos0 + max depth + 1) in 64-bit.
inline int64_t max_row_len64(int rows, int pos0, const DdTreePlan* tree) {
    int max_off = rows - 1;
    if (tree != nullptr) {
        max_off = 0;
        for (int r = 0; r < rows; ++r) max_off = std::max(max_off, ddt_depth(*tree, r));
    }
    return static_cast<int64_t>(pos0) + static_cast<int64_t>(max_off) + 1;
}

// Top-k block selection for rows 0..rows-1 at positions pos0 + row (TREE: pos0 + depth(row)), same output as
// launch_qsa_topk_blocks / launch_qsa_topk_blocks_tree. Returns false without launching (caller runs the legacy
// kernel) when B70_QSA_FAST=0 or B70_QSA_TOPK_FAST=0 or a row has more than kMaxFastBlocks (32768) visible pooled
// blocks (= 131072 tokens at kpool 4).
inline bool launch_qsa_topk_fast(sycl::queue& q, const float* scores, int32_t* top_blocks, int rows, int pos0,
                                 int kpool, int n_top_pool, int n_pool_stride, const DdTreePlan* tree = nullptr) {
    if (!fast_on() || !topk_fast_on()) return false;
    if (rows < 1 || kpool <= 0 || n_top_pool <= 0 || pos0 < 0 || scores == nullptr || top_blocks == nullptr) return false;
    if (tree != nullptr && (tree->n != rows || rows < 2 || rows > kDdTreeRows))
        throw std::invalid_argument("qsa_topk: tree rows");
    // Longest logical row in 64-bit (TREE: deepest node), so pos0 near INT_MAX cannot wrap.
    const int64_t len_max = max_row_len64(rows, pos0, tree);
    const int64_t nv_max64 = len_max / kpool;
    if (nv_max64 > kMaxFastBlocks) return false;              // > 32768 pooled blocks: legacy top-k
    if (nv_max64 > static_cast<int64_t>(n_pool_stride)) return false;   // the caller's score rows are narrower than the plan
    const int nv_max = static_cast<int>(nv_max64);
    if (tree != nullptr) return submit_topk_for<true>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, nv_max, *tree);
    return submit_topk_for<false>(q, scores, top_blocks, rows, pos0, kpool, n_top_pool, n_pool_stride, nv_max, DdTreePlan{});
}

// ---------------------------------------------------------------------------------------------- launcher
template <bool Q8, bool SPARSE, int G, int P, bool TREE>
inline void submit_chains(sycl::queue& q, const float* Q,
                          const sycl::half* k_f16, const sycl::half* v_f16,
                          const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
                          const int32_t* top_blocks, float* part_o, float* part_ms, float* out,
                          int M, int pos0, int n_heads, int n_kv_heads, int kpool, int n_top_pool, int n_ch_grid,
                          float scale, const DdTreePlan& tree) {
    using K = QsaChainKernel<Q8, SPARSE, G, P, TREE>;
    const size_t n_wg = static_cast<size_t>(M) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(n_ch_grid);
    constexpr size_t WG = static_cast<size_t>(K::NSG) * kSG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> slm(static_cast<size_t>(K::SLM_U4), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                       K{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, part_o, part_ms, out,
                         M, pos0, n_heads, n_kv_heads, kpool, n_top_pool, n_ch_grid, scale, tree, slm});
    }));
}

template <bool Q8, bool SPARSE, int G, bool TREE>
inline void submit_chains_p(int P, sycl::queue& q, const float* Q,
                            const sycl::half* k_f16, const sycl::half* v_f16,
                            const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
                            const int32_t* top_blocks, float* part_o, float* part_ms, float* out,
                            int M, int pos0, int n_heads, int n_kv_heads, int kpool, int n_top_pool, int n_ch_grid,
                            float scale, const DdTreePlan& tree) {
    if (P == 4)
        submit_chains<Q8, SPARSE, G, 4, TREE>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, part_o, part_ms,
                                              out, M, pos0, n_heads, n_kv_heads, kpool, n_top_pool, n_ch_grid, scale, tree);
    else if (P == 2)
        submit_chains<Q8, SPARSE, G, 2, TREE>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, part_o, part_ms,
                                              out, M, pos0, n_heads, n_kv_heads, kpool, n_top_pool, n_ch_grid, scale, tree);
    else
        submit_chains<Q8, SPARSE, G, 1, TREE>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, part_o, part_ms,
                                              out, M, pos0, n_heads, n_kv_heads, kpool, n_top_pool, n_ch_grid, scale, tree);
}

// Dense rows: FP16 launches that already give the direct kernel half the machine (>= 1024 sub-groups) over splits of
// >= 64 keys run the direct kernel (the tiled kernel's staging and per-tile synchronisation no longer pay there);
// everything else, and every Q8_0 launch, runs the tiled kernel. B70_QSA_DENSE_DIRECT = 0 / 1 forces one kernel
// (diagnostics). Every choice gives the same bits. (Wave-8Y bench: test_qsa_decode_gpu bench, tp1/2/4, M 1..8.)
inline constexpr long kDirectMinSubgroups = kThreadBudget / 2;
inline constexpr int kDirectMinBlk = 64;
inline bool use_dense_direct(bool q8, long dense_chains, int G, int dense_blk) {
    static const int forced = [] {
        const char* e = std::getenv("B70_QSA_DENSE_DIRECT");
        return e ? std::atoi(e) : -1;
    }();
    if (forced == 0 || forced == 1) return forced == 1;
    return !q8 && dense_chains * G >= kDirectMinSubgroups && dense_blk >= kDirectMinBlk;
}

template <bool Q8, int G, bool TREE>
inline void launch_g(sycl::queue& q, const float* Q,
                     const sycl::half* k_f16, const sycl::half* v_f16,
                     const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
                     const int32_t* top_blocks, float* out, float* scratch,
                     int M, int pos0, int n_heads, int n_kv_heads, int kpool, int n_top_pool, float scale,
                     const DdTreePlan& tree, long dense_chains, long sparse_chains, int dense_grid, int dense_blk,
                     bool need_merge) {
    float* part_o = scratch;
    float* part_ms = scratch + static_cast<size_t>(M) * static_cast<size_t>(n_heads) * kMaxChains * kHD;
    if (dense_chains > 0) {
        if (use_dense_direct(Q8, dense_chains, G, dense_blk)) {
            const size_t n_wg = static_cast<size_t>(M) * static_cast<size_t>(n_kv_heads) * static_cast<size_t>(dense_grid);
            constexpr size_t WG = static_cast<size_t>(G) * kSG;
            prof_emit(q.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                                     QsaDenseDirectKernel<Q8, G, TREE>{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, part_o,
                                                                       part_ms, out, M, pos0, n_heads, n_kv_heads, kpool,
                                                                       n_top_pool, dense_grid, top_blocks != nullptr,
                                                                       scale, tree}));
        } else {
            submit_chains_p<Q8, false, G, TREE>(pick_parts(dense_chains, G), q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, part_o,
                                                part_ms, out, M, pos0, n_heads, n_kv_heads, kpool, n_top_pool,
                                                dense_grid, scale, tree);
        }
    }
    if (sparse_chains > 0)
        submit_chains_p<Q8, true, G, TREE>(pick_parts(sparse_chains, G), q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
                                           top_blocks, part_o, part_ms, out, M, pos0, n_heads, n_kv_heads, kpool,
                                           n_top_pool, kStreams, scale, tree);
    if (need_merge) {
        const size_t heads = static_cast<size_t>(M) * static_cast<size_t>(n_heads);
        constexpr size_t WG = static_cast<size_t>(kMergeParts) * kSG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(heads * WG, WG),
                                 QsaMergeKernel<TREE>{part_o, part_ms, out, pos0, n_heads, kpool, n_top_pool,
                                                      top_blocks != nullptr, tree}));
    }
}

// QSA decode / verify attention (head_dim 256) for M = 1..kMaxRows rows at positions pos0 + row (TREE: pos0 +
// depth(row), keys >= pos0 from the row's ancestors). top_blocks != nullptr: rows whose visible block count exceeds
// n_top_pool attend their selected blocks + tail (legacy sparse arithmetic); every other row runs the legacy
// flash-decode split arithmetic. Returns false without launching anything when the call is outside this path
// (B70_QSA_FAST=0, B70_FLASH_DECODE=0, unsupported GQA group, too many rows, scratch too small, a row longer than
// kMaxFastTokens, an out-of-order queue); the caller then runs
// the legacy kernels.
template <bool Q8>
inline bool launch_qsa_decode_attn(sycl::queue& q, const float* Q,
                                   const sycl::half* k_f16, const sycl::half* v_f16,
                                   const int8_t* k_q8, const sycl::half* k_sc,
                                   const int8_t* v_q8, const sycl::half* v_sc,
                                   const int32_t* top_blocks, float* out,
                                   float* scratch, size_t scratch_floats,
                                   int M, int pos0, int kpool, int n_top_pool,
                                   int n_heads, int n_kv_heads, float scale,
                                   const DdTreePlan* tree = nullptr) {
    if (!fast_on()) return false;
    static const bool flash_dec = env_flag("B70_FLASH_DECODE", true);
    if (!flash_dec) return false;
    if (M < 1 || M > kMaxRows || n_kv_heads <= 0 || n_heads <= 0 || (n_heads % n_kv_heads) != 0) return false;
    const int G = n_heads / n_kv_heads;
    if (G != 4 && G != 8) return false;
    if (scratch == nullptr || scratch_floats < scratch_floats_needed(M, n_heads)) return false;
    if (pos0 < 0 || Q == nullptr || out == nullptr) return false;
    if (Q8 ? (k_q8 == nullptr || k_sc == nullptr || v_q8 == nullptr || v_sc == nullptr)
           : (k_f16 == nullptr || v_f16 == nullptr)) return false;
    if (top_blocks != nullptr && (kpool <= 0 || n_top_pool <= 0)) return false;
    if (tree != nullptr && (tree->n != M || M < 2 || M > kDdTreeRows))
        throw std::invalid_argument("qsa_decode: tree rows");
    // 64-bit length bound (TREE: deepest node): rows longer than kMaxFastTokens, or with more than kMaxFastBlocks
    // pooled blocks when sparse, run the legacy kernels.
    const int64_t len_max = max_row_len64(M, pos0, tree);
    if (len_max > kMaxFastTokens) return false;
    if (top_blocks != nullptr && len_max / kpool > kMaxFastBlocks) return false;
    // The chain / merge kernels communicate through scratch with no producer events: in-order queues only.
    if (!q.is_in_order()) return false;
    const RowsPlan pl = plan_rows(M, pos0, top_blocks != nullptr, kpool, n_top_pool, n_kv_heads, tree);
    const DdTreePlan tp = tree ? *tree : DdTreePlan{};
    if (G == 8) {
        if (tree) launch_g<Q8, 8, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out, scratch, M, pos0,
                                        n_heads, n_kv_heads, kpool, n_top_pool, scale, tp, pl.dense_chains, pl.sparse_chains, pl.dense_grid, pl.dense_blk,
                                        pl.need_merge);
        else launch_g<Q8, 8, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out, scratch, M, pos0,
                                    n_heads, n_kv_heads, kpool, n_top_pool, scale, tp, pl.dense_chains, pl.sparse_chains, pl.dense_grid, pl.dense_blk,
                                        pl.need_merge);
    } else {
        if (tree) launch_g<Q8, 4, true>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out, scratch, M, pos0,
                                        n_heads, n_kv_heads, kpool, n_top_pool, scale, tp, pl.dense_chains, pl.sparse_chains, pl.dense_grid, pl.dense_blk,
                                        pl.need_merge);
        else launch_g<Q8, 4, false>(q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, top_blocks, out, scratch, M, pos0,
                                    n_heads, n_kv_heads, kpool, n_top_pool, scale, tp, pl.dense_chains, pl.sparse_chains, pl.dense_grid, pl.dense_blk,
                                        pl.need_merge);
    }
    return true;
}

#endif // B70_SHARED_HOST_ONLY

} // namespace qsa_decode
} // namespace b70
