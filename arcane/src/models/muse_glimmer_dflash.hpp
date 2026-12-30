#pragma once
// Muse Glimmer's optional DFlash-2 companion. The proposal pass never owns
// token selection for the target, its logits, or its sampler state.
#include "muse_glimmer_dflash_host.hpp"
#include "platform.hpp"
#include "muse_glimmer_loader.hpp"
#ifndef B70_MUSE_DDTREE_STANDALONE
#include "xe2_q4k_muse_vnni_dpas.hpp"
#endif

namespace b70::muse::df2 {

// lxe/mgx 2eb3f4f3 (#134): whole prompt chunks before the final window
// cannot contribute to the first draft. Keep straddling chunks intact.
struct PrefillWindow {
    int prefill_target_end_ = -1;
    bool enabled = env_flag("B70_MUSE_DF2_PREFILL_SKIP", true);

    void reset() { prefill_target_end_ = -1; }
    void prepare(int pos, int rows) { prefill_target_end_ = rows ? pos + rows : -1; }
    bool skip(int pos, int n, bool logits) {
        if (logits) reset();  // also ends a short prefill
        return enabled && n > 0 && n <= prefill_target_end_ - window - pos;
    }
    void advance(int pos) {
        if (pos >= prefill_target_end_) reset();
    }
};

// Absolute positions drive both RoPE and ring addressing. A hole invalidates
// all earlier rows, even if a short prompt leaves some of them in the window.
struct History {
    int committed_ = 0, valid_from_ = 0;

    void reset() { committed_ = valid_from_ = 0; }
    int committed() const noexcept { return committed_; }
    int valid_from() const noexcept { return valid_from_; }
    void restore_history(int pos, int valid_from) {
        if (pos < 0 || valid_from < 0 || valid_from > pos)
            throw std::invalid_argument("Muse DFlash-2: invalid restored history");
        committed_ = pos;
        valid_from_ = valid_from;
    }
    void align(int pos) {
        if (pos < committed_) throw std::logic_error("Muse DFlash-2: out-of-order history");
        if (pos > committed_) committed_ = valid_from_ = pos;
    }
    void appended(int n) { committed_ += n; }
    int lower_bound() const { return std::max(valid_from_, committed_ - window + 1); }
    static int slot(int pos) { return pos & (ring - 1); }
};

#ifndef B70_MUSE_DDTREE_STANDALONE
// Wave-2B: Q4_K super-blocks whose eight sub-blocks share one scale code s and one minimum code m, with any s and m in 0..63.
// q4k_uniform::uniform() is the case s == 1. a, b, c are the 12 bytes of `scales`: low six bits of s0..s3 with the high two of
// s4..s7 above them, the same for m, then the low four bits of s4..s7 with those of m4..m7 above them. Every bit belongs to
// exactly one of the 16 codes, so a single differing sub-block is always seen.
inline constexpr bool uniform_const_sm(uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t s = a & 63u, m = b & 63u;
    return a == (s | ((s & 48u) << 2)) * 0x01010101u && b == (m | ((m & 48u) << 2)) * 0x01010101u &&
           c == ((s & 15u) | ((m & 15u) << 4)) * 0x01010101u;
}

inline constexpr bool finite_f16(uint16_t h) { return (h & 0x7c00u) != 0x7c00u; }

inline bool uniform_const_sm_rows(const uint8_t* raw, int n, int k) {
    if (!raw || n <= 0 || n % 16 || k < 256 || k % 256) return false;
    const size_t stride = 16 * (k / 256);
    return q4k_muse_vnni::for_tile_rows(n / 16, n / 16 >= 64 || size_t(n) * (k / 256) >= 16384, [&](int tr) {
        const auto* base = raw + size_t(tr) * stride * 144;
        for (size_t i = 0; i < stride; ++i) {
            uint32_t h[4];
            std::memcpy(h, base + i * 144, sizeof(h));
            if (!finite_f16(uint16_t(h[0])) || !finite_f16(uint16_t(h[0] >> 16)) || !uniform_const_sm(h[1], h[2], h[3]))
                return false;
        }
        return true;
    });
}

// q4k_muse_vnni::pack_uniform_q4k_rows_to_vnni with the scale code folded into d. Rejecting non-finite FP16 factors
// guarantees unconditional bit-exact FP32 equivalence: a finite FP16 value times a 6-bit code has at most 17 significant
// bits, and the reference order -(dmin * float(m)) matches even on signed zero. The kernels on the tiles read d,
// neg_min and q only, never a scale byte.
inline bool pack_const_sm_q4k_rows_to_vnni(const uint8_t* raw, int N, int K, uint8_t* out) {
    using Tile = q4k_muse_vnni::PackedUniformQ4KTile16x256;
    if (!raw || !out || uintptr_t(out) % 64 || N <= 0 || N % 16 || K < 256 || K % 256) return false;
    const int blocks = K / 256;
    return q4k_muse_vnni::for_tile_rows(N / 16, N / 16 >= 64, [&](int tr) {
        for (int b = 0; b < blocks; ++b) {
            auto* tile = reinterpret_cast<Tile*>(out + (size_t(tr) * blocks + b) * sizeof(Tile));
            for (int r = 0; r < 16; ++r) {
                const uint8_t* block = raw + (size_t(16 * tr + r) * blocks + b) * 144;
                uint32_t h[4];
                std::memcpy(h, block, sizeof(h));
                if (!finite_f16(uint16_t(h[0])) || !finite_f16(uint16_t(h[0] >> 16)) ||
                    !uniform_const_sm(h[1], h[2], h[3]))
                    return false;
                tile->d[r] = f16_bits_to_f32(uint16_t(h[0])) * float(h[1] & 63u);
                tile->neg_min[r] = -(f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u));
                std::memcpy(tile->q[r], block + 16, 128);
            }
        }
        return true;
    });
}
#endif

} // namespace b70::muse::df2

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_sampler.hpp"
#ifndef B70_XE_LPG
#include "muse_glimmer_tree.hpp"

namespace b70::muse::df2 {

// One subgroup owns a predecessor. Reuse its gated embedding across all
// successors, keeping Select's lane order and final unary-logit addition.
struct LatticeScoreKernel {
    const sampler::Cand* candidates;
    const uint32_t* counts;
    const uint16_t *pred, *succ;
    const float* gates;
    float* d_scores;
    int32_t* d_cand_ids;
    int anchor;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = int(it.get_group(0)), s = row / topk, kp = row % topk;
        if (!s && kp) return;
        const bool full = counts[s] == topk;
        const int prev_id = !s ? anchor : (counts[s - 1] == topk ? int(candidates[(s - 1) * topk + kp].id) : -1);
        const bool valid = full && prev_id >= 0 && prev_id < vocab;
        float gp[rank / 16];
#pragma unroll
        for (int j = 0; j < rank / 16; ++j) {
            const int d = lane + 16 * j;
            gp[j] = valid ? gates[s * rank + d] * bf16_bits_to_f32(pred[prev_id * rank + d]) : 0.f;
        }
#pragma nounroll
        for (int ks = 0; ks < topk; ++ks) {
            const auto c = full ? candidates[s * topk + ks] : sampler::Cand{0.f, 0};
            const bool valid_c = full && c.id < vocab;
            float dot = 0.f;
            if (valid && valid_c) {
#pragma unroll
                for (int j = 0; j < rank / 16; ++j)
                    dot += gp[j] * bf16_bits_to_f32(succ[c.id * rank + lane + 16 * j]);
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            if (lane == 0) {
                d_scores[row * topk + ks] = valid && valid_c && sampler::live_logit(score)
                    ? score : -std::numeric_limits<float>::infinity();
                if (!kp) d_cand_ids[s * topk + ks] = valid_c ? int32_t(c.id) : -1;
            }
        }
    }
};
// Wave-2AP Track B: shared-seed Gumbel candidate staging from kq_head_topk_'s 16 candidates into a pool buffer.
struct Df2CopyPoolKernel {
    const sampler::Cand* src;
    const uint32_t* src_n;
    sampler::Cand* dst;
    uint32_t* dst_n;
    int n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int s = int(it.get_group(0)), tid = int(it.get_local_id(0));
        if (s >= n) return;
        const uint32_t c = src_n ? sycl::min(src_n[s], uint32_t(topk)) : uint32_t(topk);
        dst[s * topk + tid] = uint32_t(tid) < c ? src[s * topk + tid]
                                              : sampler::Cand{-std::numeric_limits<float>::infinity(), 0u};
        if (tid == 0) dst_n[s] = c;
    }
};

// Truncate a sorted pool (top_k, top_p over pool, min_p relative to pool max) BEFORE adding Gumbel noise,
// then pick up to 16 winners by z = (L - gmax) * inv_temp + philox_gumbel(seed, base_pos + s, id) into out (raw L carried).
// Precondition: each pool row holds distinct (duplicate-free) token IDs, sorted by (logit desc, id asc) — the pool
// itself never re-sorts or deduplicates, and order_key uniqueness / taken-slot selection assume distinct IDs.
// Note on top_p: pool mass and top_p truncation are computed over the widened K_pool pool only (approximate prefix
// normalization relative to the full vocabulary); this is proposal-only — the unchanged target applies its own
// full-vocabulary top_p and verifies every emitted token.
// One 16-lane subgroup per slot; 4 blocked items per lane, scalar-only state (no runtime-indexed arrays).
struct Df2GumbelPoolSelectKernel {
    const sampler::Cand* pool;
    const uint32_t* pool_counts;
    sampler::Cand* out;
    uint32_t* out_n;
    int n, pool_ld, pool_n;
    Df2GumbelParams g_p;

    uint64_t key_at(int s, int lane, int r, float gmax, uint64_t prefix_lane, uint64_t total_mass,
                    uint64_t tp_target, uint32_t pc) const {
        const int j = 4 * lane + r;
        if (j >= pool_n || uint32_t(j) >= pc || (g_p.top_k > 0 && j >= g_p.top_k)) return sampler::kNoCut;
        const sampler::Cand c = pool[s * pool_ld + j];
        const float L = sampler::canon_logit(c.logit);
        if (!sampler::live_logit(L) || !sampler::live_logit(gmax)) return sampler::kNoCut;
        uint64_t before = prefix_lane;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < r) {
                const int jq = 4 * lane + q;
                if (jq < pool_n && uint32_t(jq) < pc) {
                    const float Lq = sampler::canon_logit(pool[s * pool_ld + jq].logit);
                    if (sampler::live_logit(Lq)) before += sampler::mass_q(sampler::rel_weight(Lq, gmax, g_p.inv_temp));
                }
            }
        }
        if (g_p.min_p > 0.0f && !(sampler::rel_weight(L, gmax, g_p.inv_temp) >= g_p.min_p)) return sampler::kNoCut;
        if (g_p.top_p < 1.0f && total_mass > 0 && !(before < tp_target)) return sampler::kNoCut;
        const float z = sampler::gumbel_score(L, c.id, gmax, g_p.inv_temp, g_p.seed, df2_gumbel_slot_abs_pos(g_p, s));
        return sampler::live_logit(z) ? sampler::order_key(z, c.id) : sampler::kNoCut;
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = int(it.get_group(0)), lane = int(sg.get_local_linear_id());
        if (s >= n) return;
        const uint32_t pc = sycl::min(pool_counts[s], uint32_t(pool_n));

        float my_max = -std::numeric_limits<float>::infinity();
        uint64_t my_mass = 0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * lane + r;
            if (j < pool_n && uint32_t(j) < pc) {
                const float L = sampler::canon_logit(pool[s * pool_ld + j].logit);
                if (sampler::live_logit(L)) my_max = sycl::max(my_max, L);
            }
        }
        const float gmax = sycl::reduce_over_group(sg, my_max, sycl::maximum<float>());
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * lane + r;
            if (j < pool_n && uint32_t(j) < pc) {
                const float L = sampler::canon_logit(pool[s * pool_ld + j].logit);
                if (sampler::live_logit(L)) my_mass += sampler::mass_q(sampler::rel_weight(L, gmax, g_p.inv_temp));
            }
        }
        const uint64_t total_mass = sycl::reduce_over_group(sg, my_mass, sycl::plus<uint64_t>());
        const uint64_t prefix_lane = sycl::exclusive_scan_over_group(sg, my_mass, sycl::plus<uint64_t>());
        const uint64_t tp_target = (g_p.top_p < 1.0f && total_mass > 0) ? sampler::top_p_target(total_mass, g_p.top_p)
                                                                         : sampler::kNoCut;

        // Pre-fill all 16 output slots with -inf padding, then overwrite surviving winners and publish the
        // ACTUAL live kept count in out_n[s] (<= topk). Downstream Gumbel kernels read counts_[s] and reject
        // padded slots slot >= counts_[s], so partial pools never feed -inf candidates into lattice/chain picks.
        out[s * topk + lane] = sampler::Cand{-std::numeric_limits<float>::infinity(), 0u};
        sycl::group_barrier(it.get_group());

        uint32_t taken = 0, live_kept = 0;
        for (int k_out = 0; k_out < topk; ++k_out) {
            uint64_t my_best = sampler::kNoCut;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (!(taken & (1u << r))) {
                    const uint64_t key = key_at(s, lane, r, gmax, prefix_lane, total_mass, tp_target, pc);
                    if (key < my_best) my_best = key;
                }
            }
            const uint64_t best = sycl::reduce_over_group(sg, my_best, sycl::minimum<uint64_t>());
            if (best == sampler::kNoCut) break;
            ++live_kept;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (!(taken & (1u << r)) &&
                    key_at(s, lane, r, gmax, prefix_lane, total_mass, tp_target, pc) == best) {
                    const int j = 4 * lane + r;
                    const sampler::Cand c = pool[s * pool_ld + j];
                    out[s * topk + k_out] = sampler::Cand{sampler::canon_logit(c.logit), c.id};
                    taken |= (1u << r);
                }
            }
        }
        sycl::group_barrier(it.get_group());
        if (lane == 0) out_n[s] = live_kept;
    }
};

// Lattice-refined Gumbel scores for tree drafting: z = (score - max_score) * inv_temp + G(seed, base_pos + s, c.id).
struct LatticeGumbelKernel {
    const sampler::Cand* candidates;
    const uint32_t* counts;
    const uint16_t *pred, *succ;
    const float* gates;
    float* d_scores;
    int32_t* d_cand_ids;
    int anchor;
    Df2GumbelParams g_p;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = int(it.get_group(0)), s = row / topk, kp = row % topk;
        if (!s && kp) return;
        // Live partial pools: predecessor kp is valid iff kp < counts[s-1], candidate ks iff ks < counts[s].
        const bool prev_slot_ok = !s || (kp < int(counts[s - 1]));
        const int prev_id = !s ? anchor : (prev_slot_ok ? int(candidates[(s - 1) * topk + kp].id) : -1);
        const bool valid = prev_slot_ok && prev_id >= 0 && prev_id < vocab;
        float gp[rank / 16];
#pragma unroll
        for (int j = 0; j < rank / 16; ++j) {
            const int d = lane + 16 * j;
            gp[j] = valid ? gates[s * rank + d] * bf16_bits_to_f32(pred[prev_id * rank + d]) : 0.f;
        }
        float max_score = -std::numeric_limits<float>::infinity();
#pragma nounroll
        for (int ks = 0; ks < topk; ++ks) {
            const bool slot_live = ks < int(counts[s]);   // reject padded slots (ks >= counts[s])
            const auto c = slot_live ? candidates[s * topk + ks]
                                     : sampler::Cand{-std::numeric_limits<float>::infinity(), 0u};
            const bool valid_c = slot_live && c.id < vocab && sampler::live_logit(c.logit);
            float dot = 0.f;
            if (valid && valid_c) {
#pragma unroll
                for (int j = 0; j < rank / 16; ++j)
                    dot += gp[j] * bf16_bits_to_f32(succ[c.id * rank + lane + 16 * j]);
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            if (valid && valid_c && sampler::live_logit(score)) max_score = sycl::max(max_score, score);
        }
        const bool live_row = sampler::live_logit(max_score);
        const uint64_t abs_pos = df2_gumbel_slot_abs_pos(g_p, s);
#pragma nounroll
        for (int ks = 0; ks < topk; ++ks) {
            const bool slot_live = ks < int(counts[s]);   // reject padded slots (ks >= counts[s])
            const auto c = slot_live ? candidates[s * topk + ks]
                                     : sampler::Cand{-std::numeric_limits<float>::infinity(), 0u};
            const bool valid_c = slot_live && c.id < vocab && sampler::live_logit(c.logit);
            float dot = 0.f;
            if (valid && valid_c) {
#pragma unroll
                for (int j = 0; j < rank / 16; ++j)
                    dot += gp[j] * bf16_bits_to_f32(succ[c.id * rank + lane + 16 * j]);
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            if (lane == 0) {
                const bool ok = valid && valid_c && live_row && sampler::live_logit(score);
                d_scores[row * topk + ks] = ok
                    ? (score - max_score) * g_p.inv_temp + sampler::philox_gumbel(g_p.seed, abs_pos, c.id)
                    : -std::numeric_limits<float>::infinity();
                if (!kp) d_cand_ids[s * topk + ks] = valid_c ? int32_t(c.id) : -1;
            }
        }
    }
};

// Chain Gumbel selection over the Gumbel-filtered 16 candidates per slot (same lattice score as Select).
struct SelectGumbel {
    const sampler::Cand* candidates;
    const uint32_t* counts;
    const uint16_t *pred, *succ;
    const float* gates;
    int32_t* out;
    int anchor, n;
    Df2GumbelParams g_p;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int slot = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        int prev = anchor;
        for (int s = 0; s < n; ++s) {
            const bool slot_live = slot < int(counts[s]);   // reject padded slots (slot >= counts[s])
            const auto c = slot_live ? candidates[s * topk + slot]
                                     : sampler::Cand{-std::numeric_limits<float>::infinity(), 0u};
            const bool valid = slot_live && c.id < uint32_t(vocab) && prev >= 0 && prev < vocab &&
                               sampler::live_logit(c.logit);
            float dot = 0.f;
            if (valid) {
                for (int d = lane; d < rank; d += 16) {
                    const float a = bf16_bits_to_f32(pred[prev * rank + d]);
                    const float b = bf16_bits_to_f32(succ[c.id * rank + d]);
                    dot += (gates[s * rank + d] * a) * b;
                }
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float row_max = sycl::reduce_over_group(it.get_group(),
                valid && sampler::live_logit(score) ? score : -std::numeric_limits<float>::infinity(),
                sycl::maximum<float>());
            const float z = valid && sampler::live_logit(row_max) && sampler::live_logit(score)
                ? (score - row_max) * g_p.inv_temp + sampler::philox_gumbel(g_p.seed, df2_gumbel_slot_abs_pos(g_p, s), c.id)
                : -std::numeric_limits<float>::infinity();
            // order_key(z, c.id) sorts (z desc, token id asc): equal z ties always go to the lowest token ID.
            const uint64_t key = valid && sampler::live_logit(z) ? sampler::order_key(z, c.id) : sampler::kNoCut;
            const uint64_t best = sycl::reduce_over_group(it.get_group(), key, sycl::minimum<uint64_t>());
            prev = best != sampler::kNoCut ? int(int32_t(uint32_t(best))) : -1;
            if (it.get_local_linear_id() == 0) out[s] = prev;
        }
    }
};

struct CompactTappedPathKernel {
    float* tapped;
    TreePathRows path;
    int count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_global_id(0));
        for (int j = 1; j < count; ++j) {
            const int r = path.at(j);
            if (r == j) continue;
            tapped[size_t(j) * features + c] = tapped[size_t(r) * features + c];
        }
    }
};

// sampler::LocalTopKKernel with its intermediate blocks in device memory instead of a sycl::buffer accessor; otherwise the
// same statements, so the same candidates in the same order. test_muse_1x_w1d_gpu.cpp compares the two bit by bit.
template<bool FromLogits, bool Final>
struct Df2TopKKernel {
    const float* logits;
    uint32_t n, vocab_offset, k, keep, tiles;
    size_t src, dst;
    uint64_t* scratch;
    sampler::Cand* out; uint32_t* out_n;
    sycl::local_accessor<uint32_t, 1> hist;
    sycl::local_accessor<uint64_t, 1> selected;
    void increment_bin(uint32_t digit) const {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>(hist[digit]).fetch_add(1);
    }

    struct Bucket { uint32_t digit, rank, count; };

    // The unique lane whose bin contains the requested (one-based) rank
    // broadcasts its digit, the rank within that bin, and its population.
    Bucket locate_bucket(sycl::group<1> g, uint32_t tid, uint32_t rank) const {
        sycl::group_barrier(g);
        const uint32_t count = hist[tid];
        const uint32_t before = sycl::exclusive_scan_over_group(g, count, sycl::plus<uint32_t>());
        if (before < rank && rank <= before + count) {
            hist[256] = tid;
            hist[257] = rank - before;
            hist[258] = count;
        }
        sycl::group_barrier(g);
        return {hist[256], hist[257], hist[258]};
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto g = it.get_group();
        const uint32_t tid = uint32_t(it.get_local_id(0));
        const size_t block = it.get_group(0);
        const size_t m = block / tiles;
        const size_t start = (block % tiles) * sampler::kTopKTile;
        uint64_t keys[sampler::kTopKItems];
        uint32_t live = 0;
        for (uint32_t j = 0; j < sampler::kTopKItems; ++j) {
            const size_t i = start + tid + j * sampler::kSamplerWG;
            uint64_t key = sampler::kNoCut;
            if (i < n) {
                if constexpr (FromLogits) {
                    const float value = sampler::canon_logit(logits[m * n + i]);
                    if (sampler::live_logit(value)) key = sampler::order_key(value, vocab_offset + uint32_t(i));
                } else {
                    key = scratch[src + m * n + i];
                }
            }
            keys[j] = key;
            live += key != sampler::kNoCut;
        }
        live = sycl::reduce_over_group(g, live, sycl::plus<uint32_t>());
        const uint32_t take = sycl::min(keep, live);
        uint64_t cut = sampler::kNoCut;
        if (live > take && take) {
            // A monotone linear binning often confines the final decision to
            // a handful of keys. Check the actual bin size before taking this
            // path. Skewed rows and extreme ranges use the exact radix path.
            float low = std::numeric_limits<float>::infinity();
            float high = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < sampler::kTopKItems; ++j) {
                if (keys[j] == sampler::kNoCut) continue;
                const float value = sampler::key_logit(keys[j]);
                low = sycl::min(low, value);
                high = sycl::max(high, value);
            }
            low = sycl::reduce_over_group(g, low, sycl::minimum<float>());
            high = sycl::reduce_over_group(g, high, sycl::maximum<float>());
            if (low == high) {
                // Earlier tiles cover lower global IDs. Verify the first
                // candidate block's maximum against the whole tile so this
                // also works for padded or unordered intermediate blocks.
                const uint64_t candidate = tid < take ? keys[0] : 0;
                const uint64_t pivot = sycl::reduce_over_group(g, candidate, sycl::maximum<uint64_t>());
                uint32_t preceding = 0;
                for (uint32_t j = 0; j < sampler::kTopKItems; ++j)
                    preceding += keys[j] != sampler::kNoCut && keys[j] <= pivot;
                if (sycl::reduce_over_group(g, preceding, sycl::plus<uint32_t>()) == take)
                    cut = pivot;
            }
            const float extent = high - low;
            const float scale = extent > 0.0f ? 255.0f / extent : 0.0f;
            if (sampler::finite_f(scale) && scale > 0.0f) {
                auto bin = [&](uint64_t key) {
                    return uint32_t(sycl::min(255.0f, (high - sampler::key_logit(key)) * scale));
                };
                hist[tid] = 0;
                sycl::group_barrier(g);
                for (uint32_t j = 0; j < sampler::kTopKItems; ++j) {
                    if (keys[j] == sampler::kNoCut) continue;
                    increment_bin(bin(keys[j]));
                }
                const auto bucket = locate_bucket(g, tid, take);
                if (bucket.count <= sampler::kMaxCand) {
                    uint32_t matches = 0;
                    for (uint32_t j = 0; j < sampler::kTopKItems; ++j)
                        matches += keys[j] != sampler::kNoCut && bin(keys[j]) == bucket.digit;
                    uint32_t slot = sycl::exclusive_scan_over_group(g, matches, sycl::plus<uint32_t>());
                    for (uint32_t j = 0; j < sampler::kTopKItems; ++j)
                        if (keys[j] != sampler::kNoCut && bin(keys[j]) == bucket.digit) selected[slot++] = keys[j];
                    sycl::group_barrier(g);
                    uint64_t pivot = sampler::kNoCut;
                    if (tid < bucket.count) {
                        const uint64_t key = selected[tid];
                        uint32_t preceding = 0;
                        for (uint32_t j = 0; j < bucket.count; ++j) preceding += selected[j] < key;
                        if (preceding + 1 == bucket.rank) pivot = key;
                    }
                    cut = sycl::reduce_over_group(g, pivot, sycl::minimum<uint64_t>());
                    sycl::group_barrier(g);
                }
            }
            if (cut == sampler::kNoCut) {
                uint64_t prefix = 0, mask = 0;
                uint32_t rank = take;
                for (int shift = 56; shift >= 0; shift -= 8) {
                    hist[tid] = 0;
                    sycl::group_barrier(g);
                    for (uint32_t j = 0; j < sampler::kTopKItems; ++j) {
                        const uint64_t key = keys[j];
                        if (key != sampler::kNoCut && (key & mask) == prefix) {
                            const uint32_t digit = uint32_t(key >> shift) & 255u;
                            increment_bin(digit);
                        }
                    }
                    const auto bucket = locate_bucket(g, tid, rank);
                    prefix |= uint64_t(bucket.digit) << shift;
                    mask |= uint64_t(255) << shift;
                    rank = bucket.rank;
                    if (bucket.count == rank) break;
                    sycl::group_barrier(g);
                }
                cut = prefix | ~mask;
            }
        }
        uint32_t count = 0;
        for (uint32_t j = 0; j < sampler::kTopKItems; ++j)
            count += keys[j] != sampler::kNoCut && keys[j] <= cut;
        uint32_t slot = sycl::exclusive_scan_over_group(g, count, sycl::plus<uint32_t>());
        for (uint32_t j = 0; j < sampler::kTopKItems && take; ++j) {
            if (keys[j] != sampler::kNoCut && keys[j] <= cut) {
                if constexpr (Final) selected[slot++] = keys[j];
                else scratch[dst + block * keep + slot++] = keys[j];
            }
        }
        if constexpr (Final) {
            if (tid >= take) selected[tid] = sampler::kNoCut;
            sycl::group_barrier(g);
            // Shuffle within SIMD16. Only exchanges crossing subgroups use SLM.
            uint64_t key = selected[tid];
            const auto sg = it.get_sub_group();
            for (uint32_t width = 2; width <= sampler::kSamplerWG; width *= 2) {
                for (uint32_t stride = width / 2; stride; stride /= 2) {
                    uint64_t other;
                    if (stride < sampler::kSamplerSG) {
                        other = sycl::permute_group_by_xor(sg, key, stride);
                    } else {
                        sycl::group_barrier(g);
                        selected[tid] = key;
                        sycl::group_barrier(g);
                        other = selected[tid ^ stride];
                    }
                    const bool want_min = ((tid & width) == 0) == ((tid & stride) == 0);
                    key = want_min ? sycl::min(key, other) : sycl::max(key, other);
                }
            }
            if (tid < take) out[m * k + tid] = sampler::Cand{sampler::key_logit(key), uint32_t(key)};
            if (tid == 0) out_n[m] = take;
        } else if (tid >= take && tid < keep) {
            scratch[dst + block * keep + tid] = sampler::kNoCut;
        }
    }
};

// Intermediate keys of a top-k over n_vocab values: two buffers of `topk` keys per tile and row, for every draft row.
inline constexpr size_t topk_workspace(int n_vocab) noexcept {
    return size_t(2) * ((n_vocab + sampler::kTopKTile - 1) / sampler::kTopKTile) * proposals * topk;
}

// Exact uint64_t workspace words needed by launch_df2_local_topk for `rows` rows and keep width `k` (0 when 1 tile).
inline size_t df2_topk_workspace_words(int rows, int n_vocab, uint32_t k) noexcept {
    if (rows <= 0 || n_vocab <= 0 || k == 0) return 0;
    const size_t tiles = size_t(1) + (size_t(n_vocab) - 1u) / size_t(sampler::kTopKTile);
    return tiles > 1 ? size_t(2) * size_t(rows) * tiles * size_t(k) : 0u;
}

// sampler::launch_local_topk for at most `proposals` rows and 1 <= k <= sampler::kMaxCand, on caller-supplied USM workspace.
// That launcher makes and destroys a sycl::buffer in every call; here nothing is allocated, and the in-order queue alone
// orders the passes. Df2TopKKernel's SLM `selected` array holds kMaxCand entries (>= kSamplerWG = 256), so take <= k <= 256
// never overflows it; out is indexed m * k + tid for tid < take and out_n[m] receives the live count `take`.
inline sycl::event launch_df2_local_topk(sycl::queue& q, const float* logits, int rows, int n_vocab, int vocab_offset,
                                         uint32_t k, sampler::Cand* out, uint32_t* out_n,
                                         uint64_t* workspace, size_t workspace_words) {
    static_assert(sampler::kSamplerWG <= sampler::kMaxCand, "selected SLM must cover a full work-group sort");
    if (rows < 1 || rows > proposals || n_vocab < 1 || vocab_offset < 0 || k < 1 || k > sampler::kMaxCand ||
        !logits || !out || !out_n)
        throw std::invalid_argument("Muse DFlash-2 top-k: shape, k or output");
    const size_t needed_words = df2_topk_workspace_words(rows, n_vocab, k);
    if (workspace_words < needed_words || (needed_words > 0 && !workspace))
        throw std::invalid_argument("Muse DFlash-2 top-k: workspace too small");
    sampler::validate_sampler_launch(q, logits, uint32_t(rows), uint32_t(n_vocab), uint32_t(vocab_offset));
    const auto tile_count = [](uint32_t n) { return 1u + (n - 1u) / sampler::kTopKTile; };
    uint32_t n = uint32_t(n_vocab), tiles = tile_count(n);
    size_t src = 0, dst = tiles > 1 ? size_t(rows) * tiles * size_t(k) : 0u;
    const auto launch = [&]<bool First, bool Final>() {
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(259), h);
            sycl::local_accessor<uint64_t, 1> selected(sycl::range<1>(sampler::kMaxCand), h);
            h.parallel_for(sycl::nd_range<1>(size_t(rows) * tiles * sampler::kSamplerWG, sampler::kSamplerWG),
                Df2TopKKernel<First, Final>{logits, n, uint32_t(vocab_offset), k, k, tiles, src, dst,
                                            workspace, out, out_n, hist, selected});
        });
    };
    if (tiles == 1) return launch.template operator()<true, true>();
    launch.template operator()<true, false>();
    for (;;) {
        n = tiles * k;
        tiles = tile_count(n);
        std::swap(src, dst);
        if (tiles == 1) return launch.template operator()<false, true>();
        launch.template operator()<false, false>();
    }
}

inline sycl::event launch_df2_local_topk(sycl::queue& q, const float* logits, int rows, int n_vocab, int vocab_offset,
                                         sampler::Cand* out, uint32_t* out_n, uint64_t* workspace) {
    return launch_df2_local_topk(q, logits, rows, n_vocab, vocab_offset, uint32_t(topk), out, out_n,
                                 workspace, topk_workspace(n_vocab));
}

} // namespace b70::muse::df2
#endif

#ifndef B70_MUSE_DDTREE_STANDALONE
#include "device.hpp"
#include "dispatch_m.hpp"
#include "gemv_plan_runtime.hpp"
#include "pinned_host_store.hpp"
#include "xe2_df2_attn.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "xe2_host_cache.hpp"
#include "xe2_q4k_muse_bf16x2_dpas.hpp"
#include "xe2_q4k_muse_vnni_dpas.hpp"
#include "muse_glimmer_int8_fast.hpp"
#include "muse_glimmer_bf16_fast.hpp"
#include "muse_glimmer_df2_fast.hpp"
#include "xe2_q4k_uniform.hpp"
#include "tp_row_gather.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace b70::muse {

#ifndef B70_XE_LPG
inline void vnni_simt_chunks(sycl::queue& q, const DevWeight& w, const float* src, float* dst, int rows) {
    for (int m0 = 0; m0 < rows; ) {
        const int step = verify_mode_on() ? verify_chunk_cap(rows - m0) : std::min(8, rows - m0);
        q4k_muse_vnni::simt_project(q, w.ptr, src + size_t(m0) * w.K, dst + size_t(m0) * w.N,
                                   w.N, w.K, step);
        m0 += step;
    }
}
#endif

#ifndef B70_XE_LPG
// q4k_muse_vnni::dpas_prefill takes 9 .. 256 rows. launch(first row, rows, same_input) gets up to 512 in one or two pieces.
inline constexpr int kBf16Rows = 256;
template<class Launch>
void bf16_prefill_pieces(int rows, bool same_input, Launch launch) {
    if (rows <= kBf16Rows) return launch(0, rows, same_input);
    const int first = std::min(kBf16Rows, rows - 16);
    launch(0, first, false);
    launch(first, rows - first, false);
}
#endif

// The queue's context owns the staging allocation for the life of this rank.
template<class T>
T* alloc_pinned_readback(DeviceContext& d, size_t count) {
    if (!env_flag("B70_MUSE_PINNED_READBACK", true)) return nullptr;
    T* p = sycl::malloc_host<T>(count, d.q);
    if (!p) throw std::runtime_error("Muse: pinned readback allocation failed");
    d.allocs.push_back(p);
    return p;
}

namespace df2 {

static_assert(max_rows == block);
inline constexpr int ratio = heads / kv_heads;
inline constexpr size_t partials = size_t(heads) * max_rows * chunks;

#ifndef B70_XE_LPG
struct Bf16x2Scratch {
    q4k_muse_bf16x2::bf16* packed = nullptr;
    q4k_muse_bf16x2::bf16* prefill_packed = nullptr;
    float* sums = nullptr;
    float* partials = nullptr;
    i8fast::ScratchUse use;   // int8 launches borrow prefill_packed
};
using Bf16x2Provider = std::function<Bf16x2Scratch&(int, int)>;
// logits = rows of x . head^T, where the target keeps its Q5_K / Q6_K head in tiles that launch_gemm cannot read.
using KqHeadFn = std::function<void(const float* x, float* logits, int rows)>;
// The same head and its best out_k tokens in one launch: rows x out_k candidates, sorted and distinct, and their counts. logits is scratch of
// logits_cap bytes. out_k is topk, or 16 to 64 for the pool of a sampled draft, which is_pool tells apart. False: nothing was submitted.
using KqHeadTopKFn = std::function<bool(const float* x, float* logits, size_t logits_cap, sampler::Cand* cand, uint32_t* counts, int rows, int out_k, bool is_pool)>;
#endif
// Rows of the target's token_embd that stay in host memory -> x.
using HostEmbedFn = std::function<void(sycl::queue&, const int32_t* ids, float* x, int rows)>;

// The target hands these buffers to the drafter on the same in-order queue,
// only between target forwards. No extra copy of the output table or logits.
struct Scratch {
    float *x, *norm, *q, *k, *v, *gate, *attn, *ff_gate, *up, *logits;
    // Floats in each of q, gate and attn. The caller has checked that they hold max_rows rows of Q.
    size_t proj_floats = size_t(max_rows) * q_dim;
};

// validate() has checked the tensor set. Only the five matrices loaded
// through rows() are sharded. K/V, FC and convolution weights are replicated.
inline size_t weight_bytes(const GGUFFile& model, size_t total, int tp, int r) {
    if (tp == 1) return r == 0 ? total : 0;
    size_t split = 0;
    for (int i = 0; i < layers; ++i) {
        const std::string pre = "blk." + std::to_string(i) + ".";
        for (const char* name : {"attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
            split += model.require(pre + name + ".weight").nbytes;
    }
    if (r != 0)
        for (const char* name : {"selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"})
            total -= model.require(name).nbytes;
    return total - split + split / tp;
}

inline size_t extra_bytes(int prefill, int tp = 1, int r = 0) {
    const size_t kv = size_t(2) * layers * ring * kv_dim * sizeof(sycl::half);
    const size_t tmp = (size_t(prefill) * features + max_rows * (embd + dynamic) +
                        partials * (head_dim + 2)) * sizeof(float);
    const size_t candidates = proposals * (topk * sizeof(sampler::Cand) + sizeof(uint32_t));
    const size_t picks = r == 0 ? candidates + proposals * sizeof(int32_t) : 0;
#ifndef B70_XE_LPG
    const size_t lattice = layers * sizeof(Df2KvLayerDesc) +
        (r == 0 ? proposals * topk * sizeof(int32_t) + proposals * topk * topk * sizeof(float) : 0);
#else
    const size_t lattice = 0;
#endif
    const size_t tiles = (vocab / tp + sampler::kTopKTile - 1) / sampler::kTopKTile;
    return kv + tmp + picks + lattice + (tp > 1 ? candidates : 0) + sizeof(uint32_t) +
           2 * tiles * proposals * topk * sizeof(uint64_t);
}

static_assert(embd % 256 == 0);
struct Capture {
    const float* src;
    float* dst;
    int slot;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int idx = int(it.get_global_id(0));
        dst[(idx / embd) * features + slot * embd + idx % embd] = src[idx];
    }
};

// One subgroup per successor, all following the same chain of predecessor
// tokens. A tie keeps the earlier slot in the original unary top-k list.
// Invalid inputs set a sentinel that the host checks before verification.
struct Select {
    const sampler::Cand* candidates;
    const uint32_t* counts;
    const uint16_t *pred, *succ;
    const float* gates;
    int32_t* out;
    int anchor, n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int slot = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        int prev = anchor;
        for (int s = 0; s < n; ++s) {
            const bool full = counts[s] == topk;
            const auto c = full ? candidates[s * topk + slot] : sampler::Cand{0.f, 0};
            const bool valid = full && c.id < vocab && prev >= 0 && prev < vocab;
            float dot = 0.f;
            if (valid) {
                for (int d = lane; d < rank; d += 16) {
                    const float a = bf16_bits_to_f32(pred[prev * rank + d]);
                    const float b = bf16_bits_to_f32(succ[c.id * rank + d]);
                    dot += (gates[s * rank + d] * a) * b;
                }
            }
            const float score = c.logit + sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            // Key zero sorts before every finite score. Never discard a malformed slot.
            const uint64_t key = valid && sampler::live_logit(score) ? sampler::order_key(score, slot) : 0;
            const uint64_t best = sycl::reduce_over_group(it.get_group(), key, sycl::minimum<uint64_t>());
            prev = best ? int(candidates[s * topk + uint32_t(best)].id) : -1;
            if (it.get_local_linear_id() == 0) out[s] = prev;
        }
    }
};

inline void select(sycl::queue& q, const float* logits, sampler::Cand* cand, uint32_t* counts,
                   const uint16_t* pred, const uint16_t* succ, const float* gates, int32_t* picks, int anchor, int n) {
    if (anchor < 0 || anchor >= vocab || n < 1 || n > proposals)
        throw std::invalid_argument("Muse DFlash-2: invalid anchor or draft length");
    prof_emit(sampler::launch_local_topk(q, logits, n, vocab, 0, topk, cand, counts));
    prof_emit(q.parallel_for(sycl::nd_range<1>(topk * 16, topk * 16),
                             Select{cand, counts, pred, succ, gates, picks, anchor, n}));
}

// One card's share when the assistant is split across two or four cards.
// Query, output, feed-forward and head rows are split; K/V projections, their
// cache and the small mixing projections are repeated on every card.
struct Shard {
    Scratch scratch;               // that card's target scratch
    float* full = nullptr;         // gather destination, at least max_rows x ff floats
    DevWeight embed, head;         // head: this card's vocabulary rows
    int head_start = 0;
    float* head_logits = nullptr;  // at least proposals x head.N floats
    bool head_vnni = false;
};

// Floats per card in the candidate gather: n rows of topk candidates, then n counts.
static_assert(sizeof(sampler::Cand) == 2 * sizeof(float) && sizeof(uint32_t) == sizeof(float));
inline int candidate_width(int n) { return (n * topk * 2 + n + 3) / 4 * 4; }

// Merge each card's sorted top-k (logit desc, global id asc) into the
// single-card list. Every global top-k entry is in its card's top k, and the
// keys are unique, so the merged list and its order match one card's.
struct MergeTopK {
    const float* all;
    sampler::Cand* out;
    uint32_t* counts;
    int tp, width, n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int s = int(it.get_global_id(0));
        if (s >= n) return;
        const float* list[4];
        uint32_t have[4], at[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* base = all + size_t(r < tp ? r : 0) * width;
            list[r] = base + size_t(s) * topk * 2;
            uint32_t c;
            std::memcpy(&c, base + n * topk * 2 + s, sizeof(c));
            have[r] = r < tp ? sycl::min(c, uint32_t(topk)) : 0u;
        }
        uint32_t taken = 0;
        for (int j = 0; j < topk; ++j) {
            uint64_t best = 0;
            int from = -1;
            sampler::Cand pick{0.f, 0u};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (at[r] < have[r]) {
                    sampler::Cand c;
                    std::memcpy(&c, list[r] + 2 * at[r], sizeof(c));
                    const uint64_t key = sampler::order_key(c.logit, c.id);
                    if (from < 0 || key < best) {
                        best = key;
                        from = r;
                        pick = c;
                    }
                }
            }
            if (from < 0) break;
#pragma unroll
            for (int r = 0; r < 4; ++r) at[r] += r == from ? 1u : 0u;
            out[s * topk + j] = pick;
            ++taken;
        }
        counts[s] = taken;
    }
};

struct NonUniformSplit : std::runtime_error {
    NonUniformSplit() : std::runtime_error("Muse DFlash-2: non-uniform split Q4_K weights") {}
};

class Assistant : private History {
#ifdef ARCANE_MUSE_TEST_PROBE
    friend struct Probe;
#endif
    struct AssistantWeight : DevWeight {
        bool vnni_packed = false;
    };
    struct Sublayer {
        const float *norm, *base;
        DevWeight proj;
    };
    struct Layer {
        Sublayer attn, ffn;
        const float *q_norm, *k_norm;
        AssistantWeight wq, wk, wv, wo, gate, up, down;
        sycl::half *keys, *values;
    };
    // One card's copy. On one card it holds every weight.
    struct Part {
        sycl::queue* q = nullptr;
        int rank_id = 0;
        int bf16x2_max_k = 0;
        Scratch s{};
        float* full = nullptr;
        std::array<Layer, layers> blocks{};
        DevWeight embed, head;
        AssistantWeight fc;
        int head_start = 0;
        float* head_logits = nullptr;
        bool head_vnni = false;
        sampler::Cand* local_cand = nullptr;
        uint32_t* local_counts = nullptr;
        uint64_t* topk_keys = nullptr;   // this card's top-k passes; null: launch_local_topk makes a buffer per call
        const float *encoder_norm = nullptr, *out_norm = nullptr;
        float *tapped = nullptr, *conv = nullptr, *dyn = nullptr, *pO = nullptr, *pM = nullptr, *pL = nullptr;
#ifndef B70_XE_LPG
        Df2KvLayerDesc* kv_table = nullptr;   // k_norm and rings of every block
#endif
    };
    const int tp_;
    std::vector<Part> parts_;
    TpRowGather* gather_ = nullptr;
    std::vector<DeviceContext>* devs_ = nullptr;
    std::optional<TpColumnPlan> q_cols_, ff_cols_, out_cols_;
    sycl::queue& queue_;  // card 0
    Scratch s_;           // card 0
    float* tapped_ = nullptr;
    DevWeight selector_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    sampler::Cand* cand_ = nullptr;
    uint32_t* counts_ = nullptr;
    int32_t* picks_ = nullptr;
    int32_t* picks_pinned_ = nullptr;
    bool uniform_ = false;
    bool host_nonuniform_ = false;
    size_t gumbel_dispatches_ = 0;
    size_t vnni_matrices_ = 0, const_sm_matrices_ = 0;
    // Wave-2B. 0: a scale code other than 1 keeps the raw matrix and the generic kernels, as before.
    const bool const_sm_ = env_flag("B70_MUSE_DFLASH_CONST_SM", true);
    bool async_commit_ = env_flag("B70_MUSE_ASYNC_COMMIT", true);
    bool fused_ffn_ = env_flag("B70_MUSE_DF2_FUSED_FFN", true);
    bool balanced_mode_ = false, xmx_enabled_ = false, bf16x2_enabled_ = false, uniform_prefill_ = false;
    const bool one_plane_dpas_ = env_flag("B70_MUSE_1PLANE_DPAS", false);
    bool one_plane_ = false;
    const int tp_bf16_policy_ = parse_muse_tp_bf16_mode(std::getenv("B70_MUSE_TP_BF16"));
    int quality_mode_ = 0;
    HostEmbedFn host_embed_;  // one card only; empty: p.embed is on the card
#ifndef B70_XE_LPG
    const int vnni_min_m_ = env_int("B70_MUSE_VNNI_MIN_M", 5);
    Bf16x2Provider bf16x2_scratch_;
    KqHeadFn kq_head_;        // one card only; empty: p.head through mm()
    KqHeadTopKFn kq_head_topk_;   // tried before kq_head_ and local_topk() where the drafter need not be exact
    int32_t *d_cand_ids_ = nullptr, *cand_ids_pinned_ = nullptr;
    float *d_scores_ = nullptr, *scores_pinned_ = nullptr;
    std::array<int32_t, proposals * topk> host_ids_;
    std::array<float, proposals * topk * topk> host_scores_;
    i8fast::Config int8_;     // off until set_quality() passes one
    // Wave-1D, auto | 1 | 0. BF16 and QKV3: Balanced and Speed only. TOPK_USM: every mode, the candidates are the same bits.
    const bool bf16_fast_ = env_auto_switch("B70_MUSE_DF2_BF16_FAST");
    const bool qkv3_ = env_auto_switch("B70_MUSE_DF2_QKV3");
    const bool topk_usm_ = env_auto_switch("B70_MUSE_DF2_TOPK_USM");
    // Wave-1G, auto | 1 | 0: fused launches with the bits of the separate ones, in every mode. Rounded rows come into it only
    // where the int8 launches run anyway.
    const bool commit_fuse_ = env_auto_switch("B70_MUSE_DF2_COMMIT_FUSE");
    const bool conv_fuse_ = env_auto_switch("B70_MUSE_DF2_CONV_FUSE");
    const bool qk_fuse_ = env_auto_switch("B70_MUSE_DF2_QK_FUSE");
    // Wave-1H, auto | 1 | 0: attention on the XMX units. Balanced and Speed only, one card.
    const bool attn_xmx_ = env_auto_switch("B70_MUSE_DF2_ATTN_XMX");
#endif
    const int prefill_;

    // B70_PROF=1: card 0's time by section of one proposal, as extra rows of the running step. They split up the caller's
    // df2_draft row and are not added to the busy time again. A section runs from the end of its mark to the end of the
    // next one, so it holds the gaps between its kernels, and with several cards the waits of its gathers. The marks are
    // queue barriers, never host waits, and are read after the drain at the end of the pass. Off: one test of a null pointer.
    struct Mark {
        const char* label;
        sycl::event at;
    };
    ProfAccum* prof_acc_ = nullptr;
    std::vector<Mark> marks_;

    // Begins section `label` on card 0. nullptr ends the last one.
    inline void mark(int r, const char* label) {
        if (!prof_acc_ || r != 0) return;
        marks_.push_back({label, queue_.ext_oneapi_submit_barrier()});
    }
    void fold_marks() {
        if (!prof_acc_ || marks_.empty()) return;
        using End = sycl::info::event_profiling::command_end;
        for (size_t i = 0; i + 1 < marks_.size(); ++i) {
            if (!marks_[i].label) continue;
            uint64_t from = 0, to = 0;
            try {
                from = marks_[i].at.get_profiling_info<End>();
                to = marks_[i + 1].at.get_profiling_info<End>();
            } catch (...) { continue; }   // as ProfAccum::collect: a missing time never stops a request
            auto& row = prof_acc_->rows[marks_[i].label];
            row.ms += to > from ? double(to - from) * 1e-6 : 0.0;
            ++row.launches;
        }
        marks_.clear();
    }
    static double wall_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    int q_loc() const { return q_dim / tp_; }
    int out_loc() const { return embd / tp_; }
    int ff_loc() const { return ff / tp_; }
    int heads_loc() const { return heads / tp_; }
    int kv_heads_loc() const { return kv_heads / tp_; }

    // Drafter layers include the anchor, the vocabulary projection does not.
    // Decide from the actual matrix rows, independently of target VerifyScope.
#ifndef B70_XE_LPG
    bool dpas_verify_for(int n, int k) const {
        const int min_n = k >= features ? 2 : 4;
        return balanced_mode_ && xmx_enabled_ && bf16x2_enabled_ && uniform_ && n >= min_n && n <= max_rows;
    }
    bool dpas_verify_enabled(int n) const {
        return dpas_verify_for(n, embd);
    }
    enum class VnniPath { None, VerifyDpas, PrefillDpas };
    VnniPath vnni_path(const Part& p, bool vnni, int n_out, int k_in, int rows) const {
        if (!vnni || !bf16x2_fits(k_in, p.bf16x2_max_k)) return VnniPath::None;
        if (dpas_verify_for(rows, k_in) && q4k_muse_vnni::vnni_verify_for(rows, n_out, k_in, vnni_min_m_))
            return VnniPath::VerifyDpas;
        if (balanced_mode_ && xmx_enabled_ && uniform_prefill_ && !verify_mode_on() && rows > max_rows)
            return VnniPath::PrefillDpas;
        return VnniPath::None;
    }

    // s8 activations on the packed Q4_K tiles, in Balanced and Speed only: up to 16 rows from B70_MUSE_INT8_MIN_M on, and
    // the longer prompt chunks of commit_part. False: nothing was submitted, take the path below.
    bool int8_rows(int n) const {
        if (!balanced_mode_ || !int8_.enabled(QualityMode(quality_mode_)) || !xmx_enabled_ || !bf16x2_enabled_) return false;
        return n > max_rows ? uniform_prefill_ && !verify_mode_on() : uniform_ && n >= int8_.min_m;
    }
    template<class Launch>
    bool int8_launch(const Part& p, int r, const float* src, int k, int n, bool same_input, Launch launch) {
        if (!int8_rows(n) || !bf16x2_fits(k, p.bf16x2_max_k)) return false;
        auto& s = bf16x2_scratch_(r, k);
        const i8fast::Mode mode = int8_.mode(QualityMode(quality_mode_));
        return s.use.run_int8({src, n, k, mode}, same_input, [&](bool same) {
            return launch(s.prefill_packed, i8fast::prefill_packed_bytes(p.bf16x2_max_k), mode, same);
        });
    }
    // ok(scratch, bytes, mode): would the launch that reads rows of k rounded values be accepted with them in the scratch? Only
    // then may the kernel before it leave them there instead of FP32 values.
    template<class Ok>
    bool int8_ready(const Part& p, int r, int k, int n, Ok ok) const {
        if (!int8_rows(n) || !bf16x2_fits(k, p.bf16x2_max_k)) return false;
        const auto& s = bf16x2_scratch_(r, k);
        return ok(s.prefill_packed, i8fast::prefill_packed_bytes(p.bf16x2_max_k), int8_.mode(QualityMode(quality_mode_)));
    }
    // The launch behind such a kernel. Its float input is stale, so there is no other path to fall back to.
    static void need_records(bool have, bool same) {
        if (have && !same) throw std::logic_error("Muse DFlash-2: the rounded rows of the last kernel were lost");
    }
    bool qkv3_ready(const Part& p, int r, const Layer& w, int n) const {
        if (!qkv3_ || !w.wq.vnni_packed || !w.wk.vnni_packed || !w.wv.vnni_packed) return false;
        return int8_ready(p, r, embd, n, [&](const void* act, size_t cap, i8fast::Mode mode) {
            return i8fast::project3_ok({w.wq.ptr, w.wk.ptr, w.wv.ptr}, p.conv, act, cap, {p.s.q, p.s.k, p.s.v},
                                       {w.wq.N, w.wk.N, w.wv.N}, embd, n, mode, true, 0);
        });
    }
    bool ffn_int8(const Layer& w) const {
        return fused_ffn_ && w.gate.vnni_packed && w.up.vnni_packed && w.up.N == w.gate.N;
    }
    bool ffn_ready(const Part& p, int r, const Layer& w, const float* out, int n) const {
        return ffn_int8(w) && int8_ready(p, r, embd, n, [&](const void* act, size_t cap, i8fast::Mode mode) {
            return i8fast::gate_up_ok(w.gate.ptr, w.up.ptr, p.conv, act, cap, out, w.gate.N, embd, n, mode, true, 0);
        });
    }
    // Q, K and V in one launch, with the bits of the three that follow it otherwise. records: before() left p.conv there.
    bool int8_qkv(const Part& p, int r, const Layer& w, int n, bool records) {
        if (!qkv3_ || !w.wq.vnni_packed || !w.wk.vnni_packed || !w.wv.vnni_packed) return false;
        return int8_launch(p, r, p.conv, embd, n, records, [&](void* act, size_t cap, i8fast::Mode mode, bool same) {
            need_records(records, same);
            return i8fast::try_project3(*p.q, {w.wq.ptr, w.wk.ptr, w.wv.ptr}, p.conv, act, cap, {p.s.q, p.s.k, p.s.v},
                                        {w.wq.N, w.wk.N, w.wv.N}, embd, n, mode, same);
        });
    }
    // conv_proj and the selector. Lossless keeps launch_gemm.
    bool bf16_project(const Part& p, const DevWeight& w, const float* src, float* dst, int n) const {
        return bf16_fast_ && balanced_mode_ && xmx_enabled_ && w.type == GGML_BF16 &&
               bf16fast::try_project(*p.q, w.ptr, src, dst, w.N, w.K, n);
    }
    bool int8_project(const Part& p, int r, const DevWeight& w, const float* src, float* dst, int n, bool same_input) {
        return int8_launch(p, r, src, w.K, n, same_input, [&](void* act, size_t cap, i8fast::Mode mode, bool same) {
            return i8fast::try_project(*p.q, w.ptr, src, act, cap, dst, w.N, w.K, n, mode, same, 0, int8_.team);
        });
    }

    // Projections of one unchanged src in a row share its packed activations. last: how the one before was launched.
    struct SharedInput {
        VnniPath path = VnniPath::None;
        bool int8 = false;
    };
    void mm_shared(Part& p, int r, const AssistantWeight& w, const float* src, float* dst, int n, SharedInput& last) {
        if (w.vnni_packed && int8_project(p, r, w, src, dst, n, last.int8)) {
            last = {VnniPath::None, true};
            return;
        }
        last.int8 = false;
        const VnniPath path = vnni_path(p, w.vnni_packed, w.N, w.K, n);
        const bool share = path != VnniPath::None && path == last.path;
        mm(p, r, w, src, dst, n, share);
        if (path == VnniPath::None && !w.vnni_packed) last.path = VnniPath::None;
        else if (path != VnniPath::None && last.path == VnniPath::None) last.path = path;
    }
#endif

    void mm(Part& p, [[maybe_unused]] int r, const AssistantWeight& w, const float* src, float* dst, int n,
            [[maybe_unused]] bool same_input = false) {
        mm(p, r, static_cast<const DevWeight&>(w), src, dst, n, w.vnni_packed, same_input);
    }

    void mm(Part& p, [[maybe_unused]] int r, const DevWeight& w, const float* src, float* dst, int n,
            [[maybe_unused]] bool vnni = false, [[maybe_unused]] bool same_input = false) {
#ifndef B70_XE_LPG
        if (vnni) {
            if (int8_project(p, r, w, src, dst, n, same_input)) return;
            const VnniPath path = vnni_path(p, true, w.N, w.K, n);
            if (path == VnniPath::VerifyDpas) {
                auto& scratch = bf16x2_scratch_(r, w.K);
                const bool same = scratch.use.reuse_bf16(same_input);
                const int ks = q4k_muse_vnni::select_project_ks(n, w.N, w.K);
                return q4k_muse_vnni::dpas_project(*p.q, w.ptr, src, scratch.packed, scratch.sums,
                    scratch.partials, dst, w.N, w.K, n, one_plane_ ? 1 : 2, ks, same,
                    q4k_muse_vnni::vnni_streaming_for(w.N, w.K));
            }
            if (path == VnniPath::PrefillDpas) {
                auto& scratch = bf16x2_scratch_(r, w.K);
                return bf16_prefill_pieces(n, scratch.use.reuse_bf16(same_input), [&](int m0, int m, bool same) {
                    q4k_muse_vnni::dpas_prefill(*p.q, w.ptr, src + size_t(m0) * w.K, dst + size_t(m0) * w.N, w.N, w.K, m,
                        scratch.prefill_packed, scratch.sums, one_plane_ ? 1 : 2, same);
                });
            }
            return vnni_simt_chunks(*p.q, w, src, dst, n);
        }
        if (dpas_verify_enabled(n) && n <= 8 && w.type == GGML_Q4_K && bf16x2_fits(w.K, p.bf16x2_max_k) &&
            q4k_muse_bf16x2::use_project(n, w.N, w.K)) {
            auto& s = bf16x2_scratch_(r, w.K);
            return q4k_muse_bf16x2::project(*p.q, w.ptr, src, s.packed, s.sums, dst, w.N, w.K, n, s.partials);
        }
#endif
        if (uniform_ && n <= max_rows && w.type == GGML_Q4_K) {
            for (int m0 = 0; m0 < n; ) {
                const int step = std::min(8, n - m0);
                q4k_uniform::project(*p.q, w, src + size_t(m0) * w.K, dst + size_t(m0) * w.N, step, ::b70::prof_emit);
                m0 += step;
            }
            return;
        }
#ifndef B70_XE_LPG
        if (balanced_mode_ && xmx_enabled_ && uniform_prefill_ && uniform_ && n > 32 &&
            !verify_mode_on() && w.type == GGML_Q4_K)
            return launch_gemm_xmx_dpas<GGML_Q4_K, 4, 8, false, true>(*p.q, w.ptr, src, dst, w.N, w.K, n, nullptr, false, false,
                                                                      kernel_plan::gemv_runtime_plan());
        if (bf16_project(p, w, src, dst, n)) return;
#endif
#ifndef B70_XE_LPG
        if (w.type == GGML_Q2_0) {
            if (!try_launch_iquant_gemm(*p.q, nullptr, GGML_Q2_0, w.ptr, src, dst, w.N, w.K, n))
                throw std::runtime_error("Muse DF2: Q2_0 GEMM launch failed");
            return;
        }
#endif
        launch_gemm(*p.q, w.type, w.ptr, src, dst, w.N, w.K, n, nullptr, false, false, false, std::nullopt,
                    kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }
    // normed: after() already wrote the norm. True: the mixed rows are only in the int8 scratch, as the rounded rows that the
    // next launch reads, and p.conv is stale. That needs `ready`, the answer of qkv3_ready or ffn_ready.
    bool before(Part& p, const Sublayer& w, int n, bool normed, [[maybe_unused]] bool ready) {
        if (!normed) launch_rmsnorm(*p.q, p.s.x, w.norm, p.s.norm, n, embd, eps);
        mm(p, p.rank_id, w.proj, p.s.norm, p.dyn, n);
#ifndef B70_XE_LPG
        if (ready) {
            auto& s = bf16x2_scratch_(p.rank_id, embd);
            const i8fast::Mode mode = int8_.mode(QualityMode(quality_mode_));
            if (try_conv_quant(*p.q, p.s.norm, w.base, p.dyn, s.prefill_packed, i8fast::prefill_packed_bytes(p.bf16x2_max_k), n, mode)) {
                s.use.int8 = {p.conv, n, embd, mode};
                return true;
            }
        }
#endif
        prof_emit(p.q->parallel_for(sycl::nd_range<1>(n * embd, 256), Conv<false>{p.s.norm, w.base, p.dyn, p.conv}));
        return false;
    }
    // Where wo and down leave their rows for after(). Its fused kernel reads the row above each of them while it writes the next
    // norm to p.s.norm, so they stay out of that buffer; `up` is free between the feed-forward projections.
    float* sublayer_out(const Part& p) const {
#ifndef B70_XE_LPG
        if (conv_fuse_) return p.s.up;
#endif
        return p.s.norm;
    }
    // next_norm: the norm that reads p.s.x next. last: that is the output norm, which leaves out the anchor's row. True: the
    // norm is in p.s.norm.
    bool after(Part& p, const Sublayer& w, int n, [[maybe_unused]] const float* next_norm, [[maybe_unused]] bool last) {
        const float* const src = sublayer_out(p);
#ifndef B70_XE_LPG
        if (conv_fuse_ && try_conv_norm(*p.q, {src, w.base, p.dyn, p.s.x, next_norm, p.s.norm, n, last})) return true;
#endif
        prof_emit(p.q->parallel_for(sycl::nd_range<1>(n * embd, 256), Conv<true>{src, w.base, p.dyn, p.s.x}));
        return false;
    }
    void local_topk(const Part& p, const float* logits, int n, int width, int first, sampler::Cand* cand, uint32_t* counts) {
#ifndef B70_XE_LPG
        if (p.topk_keys) {
            prof_emit(launch_df2_local_topk(*p.q, logits, n, width, first, cand, counts, p.topk_keys));
            return;
        }
#endif
        prof_emit(sampler::launch_local_topk(*p.q, logits, n, width, first, topk, cand, counts));
    }
    void normalize(Part& p, float* dst, const float* weight, int n, int h, int pos) {
        launch_head_rmsnorm(*p.q, dst, weight, n, h, head_dim, eps);
        // The assistant uses split-half RoPE, independently of the target's adjacent pairs.
        launch_rope(*p.q, dst, n, h, head_dim, head_dim, pos, theta, true);
    }
    // Split: card r computes query heads [r * count, (r + 1) * count) and reads the
    // matching K/V heads of its full K/V copy.
    // Each projection output is gathered in column order before the next use.
    // normed: the block before already wrote this one's attention norm. The result is the same for the norm behind this block:
    // of the next one, or the output norm (last).
    [[nodiscard]] bool layer(Part& p, int r, const Layer& w, int pos, int n, bool normed, const float* next_norm, bool last) {
        const bool split = tp_ > 1;
        float* const sub_out = sublayer_out(p);
#ifndef B70_XE_LPG
        const bool conv_records = before(p, w.attn, n, normed, conv_fuse_ && qkv3_ready(p, r, w, n));
#else
        before(p, w.attn, n, normed, false);
#endif
        mark(r, "df2_qkv");
#ifndef B70_XE_LPG
        const bool qkv_done = int8_qkv(p, r, w, n, conv_records);
        need_records(conv_records, qkv_done);
        if (!qkv_done) {
            SharedInput conv;
            mm_shared(p, r, w.wq, p.conv, p.s.q, n, conv);
            mm_shared(p, r, w.wk, p.conv, p.s.k, n, conv);
            mm_shared(p, r, w.wv, p.conv, p.s.v, n, conv);
        }
#else
        mm(p, r, w.wq, p.conv, p.s.q, n);
        mm(p, r, w.wk, p.conv, p.s.k, n);
        mm(p, r, w.wv, p.conv, p.s.v, n);
#endif
#ifndef B70_XE_LPG
        if (!qk_fuse_ || !try_qk_norm_rope(*p.q, p.s.q, p.s.k, w.q_norm, w.k_norm, n, heads_loc(), pos))
#endif
        {
            normalize(p, p.s.q, w.q_norm, n, heads_loc(), pos);
            normalize(p, p.s.k, w.k_norm, n, kv_heads, pos);
        }
        const size_t kv_off = size_t(r) * kv_heads_loc() * head_dim;
        df2_attn::Geom g{};
        g.q = p.s.q; g.q_ld = q_loc();
        g.kb = p.s.k + kv_off; g.vb = p.s.v + kv_off; g.kv_ld = kv_dim;
        g.K = w.keys + kv_off; g.V = w.values + kv_off; g.kd = kv_dim; g.km = ring - 1;
        g.P0 = pos; g.win = window; g.lo = lower_bound();
        g.nctx = pos - g.lo; g.nk = g.nctx + n;
        g.nr = max_rows * ratio; g.nch_ld = chunks; g.scale = 1.f / std::sqrt(float(head_dim));
        g.pO = p.pO; g.pM = p.pM; g.pL = p.pL;
        g.out = split ? gather_->partial(r) : p.s.attn; g.out_ld = q_loc();
        mark(r, "df2_attn");
#ifndef B70_XE_LPG
        if (split || !attn_xmx_ || !balanced_mode_ || !xmx_enabled_ || !try_df2_attn_xmx(*p.q, g, partials, kv_heads_loc(), n))
#endif
        {
            sycl::event span, combine;
            const int stages = df2_attn::launch<ratio, false>(*p.q, g, df2_attn::plan_for(g.nk, chunks),
                                                              kv_heads_loc(), n * ratio, &span, &combine);
            prof_emit(span);
            if (stages > 1) prof_emit(combine);
        }
        mark(r, "df2_wo");
        if (split) {
            const bool bf16_tp = muse_tp_bf16_active(quality_mode_, tp_bf16_policy_);
            gather_->gather(r, *p.q, *q_cols_, p.full, n, bf16_tp);
            mm(p, r, w.wo, p.full, gather_->partial(r), n);
            gather_->gather(r, *p.q, *out_cols_, sub_out, n, bf16_tp);
        } else {
            mm(p, r, w.wo, p.s.attn, sub_out, n);
        }
        mark(r, "df2_conv_proj");
        const bool ffn_normed = after(p, w.attn, n, w.ffn.norm, false);

        float* swiglu_out = split ? gather_->partial(r) : p.s.ff_gate;
#ifndef B70_XE_LPG
        const bool ffn_records = before(p, w.ffn, n, ffn_normed, conv_fuse_ && ffn_ready(p, r, w, swiglu_out, n));
#else
        before(p, w.ffn, n, ffn_normed, false);
#endif
        mark(r, "df2_ffn");
#ifndef B70_XE_LPG
        const bool int8_ffn = ffn_int8(w) &&
            int8_launch(p, r, p.conv, embd, n, ffn_records, [&](void* act, size_t cap, i8fast::Mode mode, bool same) {
                need_records(ffn_records, same);
                return i8fast::try_gate_up_swiglu(*p.q, w.gate.ptr, w.up.ptr, p.conv, act, cap, swiglu_out,
                                                  w.gate.N, embd, n, mode, same);
            });
        need_records(ffn_records, int8_ffn);
#else
        constexpr bool int8_ffn = false;
#endif
        if (int8_ffn) {
            // Done: SiLU(gate) * up is in swiglu_out.
        } else if (fused_ffn_ && n <= max_rows && w.gate.type == GGML_Q4_K && w.up.type == GGML_Q4_K &&
            w.gate.vnni_packed == w.up.vnni_packed && (w.gate.vnni_packed || uniform_)) {
#ifndef B70_XE_LPG
            if (w.gate.vnni_packed) {
                if (dpas_verify_enabled(n) && bf16x2_fits(embd, p.bf16x2_max_k) &&
                    q4k_muse_vnni::vnni_verify(n, w.gate.N + w.up.N, vnni_min_m_)) {
                    auto& s = bf16x2_scratch_(r, embd);
                    q4k_muse_vnni::dpas_gate_up_swiglu(*p.q, w.gate.ptr, w.up.ptr, p.conv, s.packed, s.sums,
                        s.partials, swiglu_out, w.gate.N, embd, n, one_plane_ ? 1 : 2,
                        q4k_muse_vnni::select_gate_up_ks(n, w.gate.N, embd), false,
                        q4k_muse_vnni::vnni_streaming_for(w.gate.N + w.up.N, embd));
                } else {
                    q4k_muse_vnni::simt_gate_up_swiglu(*p.q, w.gate.ptr, w.up.ptr, p.conv, swiglu_out,
                                                       w.gate.N, embd, n);
                }
            } else if (dpas_verify_enabled(n) && n <= 8 && bf16x2_fits(embd, p.bf16x2_max_k) &&
                       q4k_muse_bf16x2::use_gate_up(n, w.gate.N, embd)) {
                auto& s = bf16x2_scratch_(r, embd);
                q4k_muse_bf16x2::gate_up_swiglu(*p.q, w.gate.ptr, w.up.ptr, p.conv, s.packed, s.sums,
                                                swiglu_out, w.gate.N, embd, n, s.partials);
            } else
#endif
            {
                for (int m0 = 0; m0 < n; ) {
                    const int step = std::min(8, n - m0);
                    q4k_uniform::gate_up_swiglu(*p.q, w.gate, w.up, p.conv + size_t(m0) * embd,
                                                swiglu_out + size_t(m0) * w.gate.N, step, ::b70::prof_emit);
                    m0 += step;
                }
            }
        } else {
            mm(p, r, w.gate, p.conv, p.s.ff_gate, n);
            mm(p, r, w.up, p.conv, p.s.up, n);
            launch_swiglu(*p.q, p.s.ff_gate, p.s.up, swiglu_out, n, ff_loc());
        }
        if (split) {
            const bool bf16_tp = muse_tp_bf16_active(quality_mode_, tp_bf16_policy_);
            gather_->gather(r, *p.q, *ff_cols_, p.full, n, bf16_tp);
            mm(p, r, w.down, p.full, gather_->partial(r), n);
            gather_->gather(r, *p.q, *out_cols_, sub_out, n, bf16_tp);
        } else {
            mm(p, r, w.down, swiglu_out, sub_out, n);
        }
        mark(r, "df2_conv_proj");
        return after(p, w.ffn, n, next_norm, last);
    }

    // Loads card r's copy. Split rows go through the uniform kernel only, whose
    // rows do not depend on how many rows a matrix has.
    void load(DeviceContext& dev, Part& p, const GGUFFile& model, std::vector<uint8_t>& stage, int r,
              uint32_t* invalid, [[maybe_unused]] bool vnni_repack, FastLoader* loader = nullptr) {
        p.q = &dev.q;
        p.rank_id = r;
        auto matrix = [&](const std::string& name) {
            const auto& t = model.require(name + ".weight");
            auto* mf = t.file_ptr ? t.file_ptr : &model.file;
#ifndef B70_XE_LPG
            if (loader && loader->active()) {
                DevWeight w;
                w.type = t.type;
                w.K = static_cast<int>(t.ne[0]);
                w.N = static_cast<int>(t.ne[1]);
                w.n_experts = (t.n_dims >= 3 && t.ne[2] > 1) ? static_cast<int>(t.ne[2]) : 1;
                w.row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                w.expert_bytes = w.row_bytes * static_cast<size_t>(w.N);
                w.nbytes = t.nbytes;
                w.ptr = dev.alloc_dev<uint8_t>(w.nbytes);
                loader->upload_raw(w.ptr, t.host_ptr, t.nbytes, mf, true);
                if (invalid && t.type == GGML_Q4_K) q4k_uniform::check(dev.q, w, invalid);
                return w;
            }
#endif
            auto weight = dev.upload_weight(t, stage, mf);
            if (invalid && t.type == GGML_Q4_K) q4k_uniform::check(dev.q, weight, invalid);
            return weight;
        };
        auto q4k_matrix = [&](const std::string& name, int start, int count, [[maybe_unused]] bool release) {
            const auto& t = model.require(name + ".weight");
            if (start < 0 || count < 1 || size_t(start) + size_t(count) > size_t(t.ne[1]))
                throw std::logic_error("Muse DFlash-2: invalid matrix shard for " + t.name);
            auto* mf = t.file_ptr ? t.file_ptr : &model.file;
#ifndef B70_XE_LPG
            if (vnni_repack && t.type == GGML_Q4_K && count % 16 == 0 &&
                t.ne[0] >= 256 && t.ne[0] % 256 == 0) {
                const size_t raw_row = ggml_row_bytes(GGML_Q4_K, t.ne[0]);
                const uint8_t* src = t.host_ptr + size_t(start) * raw_row;
                using Tile = q4k_muse_vnni::PackedUniformQ4KTile16x256;
                const size_t bytes = q4k_muse_vnni::packed_bytes(count, int(t.ne[0]));
                // Scale code 1 first, with its own packer. Other constant codes give the same tiles, d scaled.
                const bool unit = q4k_muse_vnni::uniform_rows(src, count, int(t.ne[0]));
                if (unit || (const_sm_ && uniform_const_sm_rows(src, count, int(t.ne[0])))) {
                    const auto pack = unit ? q4k_muse_vnni::pack_uniform_q4k_rows_to_vnni : pack_const_sm_q4k_rows_to_vnni;
                    AssistantWeight w;
                    w.type = GGML_Q4_K; w.N = count; w.K = int(t.ne[0]);
                    w.row_bytes = bytes / size_t(count);
                    w.expert_bytes = w.nbytes = bytes; w.vnni_packed = true;
                    w.ptr = dev.alloc_dev<uint8_t>(bytes);
                    if (loader && loader->active()) {
                        loader->upload_q4k_vnni(w.ptr, src, count, w.K, raw_row, bytes / size_t(count),
                                                pack, mf, release);
                        ++vnni_matrices_;
                        const_sm_matrices_ += !unit;
                        return w;
                    }
                    const int chunk = std::min(2048, count);
                    auto tiles = std::make_unique_for_overwrite<Tile[]>(size_t(chunk) * w.row_bytes / sizeof(Tile));
                    auto* packed = reinterpret_cast<uint8_t*>(tiles.get());
                    for (int row = 0; row < count; row += chunk) {
                        const int nr = std::min(chunk, count - row);
                        const auto* raw = src + size_t(row) * raw_row;
                        if (!pack(raw, nr, w.K, packed))
                            throw std::runtime_error("Muse DFlash-2: Q4_K changed after uniformity scan for " + t.name);
                        dev.q.memcpy(w.ptr + size_t(row) * w.row_bytes, packed,
                                     size_t(nr) * w.row_bytes).wait_and_throw();
                        if (release) mf->release_pages(raw, size_t(nr) * raw_row);
                    }
                    ++vnni_matrices_;
                    const_sm_matrices_ += !unit;
                    return w;
                }
                host_nonuniform_ = true;
            }
#endif
            AssistantWeight w;
#ifndef B70_XE_LPG
            if (loader && loader->active()) {
                const bool whole = (start == 0 && size_t(count) == size_t(t.ne[1]));
                const size_t row_bytes = ggml_row_bytes(t.type, t.ne[0]);
                w.type = t.type;
                w.K = static_cast<int>(t.ne[0]);
                w.N = count;
                w.n_experts = 1;
                w.row_bytes = row_bytes;
                w.expert_bytes = row_bytes * size_t(count);
                w.nbytes = whole ? t.nbytes : w.expert_bytes;
                w.ptr = dev.alloc_dev<uint8_t>(w.nbytes);
                const uint8_t* src_rows = t.host_ptr + (whole ? 0 : size_t(start) * row_bytes);
                loader->upload_raw(w.ptr, src_rows, w.nbytes, mf, release);
                if (invalid && t.type == GGML_Q4_K) q4k_uniform::check(dev.q, w, invalid);
                return w;
            }
#endif
            static_cast<DevWeight&>(w) = (start == 0 && size_t(count) == size_t(t.ne[1]))
                ? dev.upload_weight(t, stage, mf)
                : dev.upload_weight_row_slice(t, start, count, stage, mf);
            if (invalid && t.type == GGML_Q4_K) q4k_uniform::check(dev.q, w, invalid);
            return w;
        };
        auto full_q4k = [&](const std::string& name) {
            const auto& t = model.require(name + ".weight");
            return q4k_matrix(name, 0, int(t.ne[1]), r == tp_ - 1);
        };
        auto rows = [&](const std::string& name, int count) {
            if (tp_ == 1) return full_q4k(name);
            const auto& t = model.require(name + ".weight");
            if (size_t(count) * size_t(tp_) != size_t(t.ne[1]))
                throw std::logic_error("Muse DFlash-2: uneven split of " + t.name);
            return q4k_matrix(name, r * count, count, true);
        };
        auto norm = [&](const std::string& name) { return dev.upload_f32(model.require(name + ".weight")); };
        auto sublayer = [&](const std::string& pre) {
            return Sublayer{norm(pre + "_norm"), dev.upload_f32(model.require(pre + "_conv_base")),
                            matrix(pre + "_conv_proj")};
        };
        p.fc = full_q4k("fc");
        p.encoder_norm = norm("enc.output_norm");
        p.out_norm = norm("output_norm");
        if (r == 0) {
            selector_ = matrix("selector_hidden");
            pred_ = reinterpret_cast<const uint16_t*>(matrix("selector_predecessor").ptr);
            succ_ = reinterpret_cast<const uint16_t*>(matrix("selector_successor").ptr);
        }
        for (int i = 0; i < layers; ++i) {
            Layer& w = p.blocks[i];
            const std::string pre = "blk." + std::to_string(i) + ".";
            w.attn = sublayer(pre + "attn");
            w.ffn = sublayer(pre + "ffn");
            w.q_norm = norm(pre + "attn_q_norm");
            w.k_norm = norm(pre + "attn_k_norm");
            w.wq = rows(pre + "attn_q", q_loc()); w.wk = full_q4k(pre + "attn_k");
            w.wv = full_q4k(pre + "attn_v"); w.wo = rows(pre + "attn_output", out_loc());
            w.gate = rows(pre + "ffn_gate", ff_loc()); w.up = rows(pre + "ffn_up", ff_loc());
            w.down = rows(pre + "ffn_down", out_loc());
            w.keys = dev.alloc_dev<sycl::half>(ring * kv_dim);
            w.values = dev.alloc_dev<sycl::half>(ring * kv_dim);
        }
        p.tapped = dev.alloc_dev<float>(size_t(prefill_) * features);
        p.conv = dev.alloc_dev<float>(max_rows * embd);
        p.dyn = dev.alloc_dev<float>(max_rows * dynamic);
        p.pO = dev.alloc_dev<float>(partials * head_dim);
        p.pM = dev.alloc_dev<float>(partials);
        p.pL = dev.alloc_dev<float>(partials);
#ifndef B70_XE_LPG
        // The last term of extra_bytes(), which stood for the buffer of launch_local_topk.
        static_assert(vocab % 4 == 0);
        if (topk_usm_) p.topk_keys = dev.alloc_dev<uint64_t>(topk_workspace(vocab / tp_));
        if (commit_fuse_) {
            Df2KvLayerDesc table[layers];
            for (int i = 0; i < layers; ++i) table[i] = {p.blocks[i].k_norm, p.blocks[i].keys, p.blocks[i].values};
            p.kv_table = dev.alloc_dev<Df2KvLayerDesc>(layers);
            dev.q.memcpy(p.kv_table, table, sizeof(table)).wait_and_throw();
        }
#endif
        if (tp_ > 1) {
            p.local_cand = dev.alloc_dev<sampler::Cand>(proposals * topk);
            p.local_counts = dev.alloc_dev<uint32_t>(proposals);
        }
        if (r == 0) {
            cand_ = dev.alloc_dev<sampler::Cand>(proposals * topk);
            counts_ = dev.alloc_dev<uint32_t>(proposals);
            picks_ = dev.alloc_dev<int32_t>(proposals);
            picks_pinned_ = alloc_pinned_readback<int32_t>(dev, proposals);
#ifndef B70_XE_LPG
            d_cand_ids_ = dev.alloc_dev<int32_t>(proposals * topk);
            d_scores_ = dev.alloc_dev<float>(proposals * topk * topk);
            cand_ids_pinned_ = alloc_pinned_readback<int32_t>(dev, host_ids_.size());
            scores_pinned_ = alloc_pinned_readback<float>(dev, host_scores_.size());
#endif
        }
    }

#ifndef B70_XE_LPG
    // K and V of all five blocks, each in its own slot of q, gate and attn, then one launch for norms, RoPE and rings. False:
    // nothing was submitted; p.s.x still holds the features.
    bool commit_fused(Part& p, int pos, int n) {
        if (!commit_fuse_ || !p.kv_table || !commit_slots_ok(tp_, n, p.s.proj_floats) ||
            !commit_kv_ok(p.s.q, p.s.gate, p.s.attn, p.kv_table, n, pos)) return false;
        const int r = p.rank_id;
        const uint8_t* w[2 * layers];
        float* y[2 * layers];
        bool vnni = true;
        for (int i = 0; i < layers; ++i) {
            const Layer& b = p.blocks[i];
            vnni = vnni && b.wk.vnni_packed && b.wv.vnni_packed && b.wk.N == kv_dim && b.wv.N == kv_dim;
            w[2 * i] = b.wk.ptr, w[2 * i + 1] = b.wv.ptr;
            y[2 * i] = commit_slot(p.s.q, p.s.gate, p.s.attn, i, n);
            y[2 * i + 1] = y[2 * i] + size_t(n) * kv_dim;
        }
        const int n4[4] = {kv_dim, kv_dim, kv_dim, kv_dim}, n2[2] = {kv_dim, kv_dim};
        static_assert(i8fast::fused_ks_ok({kv_dim, kv_dim, kv_dim, kv_dim}, embd) && i8fast::fused_ks_ok({kv_dim, kv_dim}, embd));
        const uint8_t* const wa[4] = {w[0], w[1], w[2], w[3]};
        const uint8_t* const wb[4] = {w[4], w[5], w[6], w[7]};
        const uint8_t* const wc[2] = {w[8], w[9]};
        float* const ya[4] = {y[0], y[1], y[2], y[3]};
        float* const yb[4] = {y[4], y[5], y[6], y[7]};
        float* const yc[2] = {y[8], y[9]};
        const float* const src = p.s.norm;
        // All three or none: with the rounded rows alone there is no norm to fall back to.
        const bool batch = vnni && int8_ready(p, r, embd, n, [&](const void* act, size_t cap, i8fast::Mode mode) {
            return i8fast::project4_ok(wa, src, act, cap, ya, n4, embd, n, mode, false, 0) &&
                   i8fast::project4_ok(wb, src, act, cap, yb, n4, embd, n, mode, true, 0) &&
                   i8fast::project2_ok(wc, src, act, cap, yc, n2, embd, n, mode, true, int8_.team) &&
                   i8fast::quant_ok(src, act, cap, n, embd, mode, false);
        });
        bool records = false;
        if (batch) {
            auto& s = bf16x2_scratch_(r, embd);
            const i8fast::Mode mode = int8_.mode(QualityMode(quality_mode_));
            records = try_rmsnorm_quant(*p.q, p.s.x, p.encoder_norm, s.prefill_packed,
                                        i8fast::prefill_packed_bytes(p.bf16x2_max_k), n, embd, mode);
            if (records) s.use.int8 = {src, n, embd, mode};
        }
        if (!records) launch_rmsnorm(*p.q, p.s.x, p.encoder_norm, p.s.norm, n, embd, eps);
        if (batch) {
            const auto four = [&](const uint8_t* const (&wi)[4], float* const (&yi)[4], bool have) {
                need_records(true, int8_launch(p, r, src, embd, n, have, [&](void* act, size_t cap, i8fast::Mode mode, bool same) {
                    need_records(have, same);
                    return i8fast::try_project4(*p.q, wi, src, act, cap, yi, n4, embd, n, mode, same, 0, int8_.team);
                }));
            };
            four(wa, ya, records);
            four(wb, yb, true);
            need_records(true, int8_launch(p, r, src, embd, n, true, [&](void* act, size_t cap, i8fast::Mode mode, bool same) {
                need_records(true, same);
                return i8fast::try_project2(*p.q, wc, src, act, cap, yc, n2, embd, n, mode, same, int8_.team);
            }));
        } else {
            SharedInput norm;
            for (int i = 0; i < layers; ++i) {
                mm_shared(p, r, p.blocks[i].wk, p.s.norm, y[2 * i], n, norm);
                mm_shared(p, r, p.blocks[i].wv, p.s.norm, y[2 * i + 1], n, norm);
            }
        }
        if (!try_commit_kv(*p.q, p.s.q, p.s.gate, p.s.attn, p.kv_table, n, pos))
            throw std::logic_error("Muse DFlash-2: the fused history launch was refused");
        return true;
    }
#endif

    void commit_part(Part& p, int pos, int n) {
        DrafterScope scope;
        mm(p, p.rank_id, p.fc, p.tapped, p.s.x, n);
#ifndef B70_XE_LPG
        if (commit_fused(p, pos, n)) return;
#endif
        launch_rmsnorm(*p.q, p.s.x, p.encoder_norm, p.s.norm, n, embd, eps);
        const int slot = History::slot(pos), first = std::min(n, ring - slot);
#ifndef B70_XE_LPG
        SharedInput norm;   // every block reads the same normalized features
#endif
        for (const Layer& w : p.blocks) {
            // q and gate each have at least [prefill, kv_dim] space.
#ifndef B70_XE_LPG
            mm_shared(p, p.rank_id, w.wk, p.s.norm, p.s.q, n, norm);
            mm_shared(p, p.rank_id, w.wv, p.s.norm, p.s.gate, n, norm);
#else
            mm(p, p.rank_id, w.wk, p.s.norm, p.s.q, n);
            mm(p, p.rank_id, w.wv, p.s.norm, p.s.gate, n);
#endif
            normalize(p, p.s.q, w.k_norm, n, kv_heads, pos);
            launch_kv_write_f16(*p.q, p.s.q, p.s.gate, w.keys, w.values, first, slot, kv_heads, head_dim);
            if (first < n)
                launch_kv_write_f16(*p.q, p.s.q + first * kv_dim, p.s.gate + first * kv_dim,
                                    w.keys, w.values, n - first, 0, kv_heads, head_dim);
        }
    }

    template<class Finish>
    void propose_part(int r, int pos, int32_t anchor, int n, int forward_rows, const Df2GumbelParams& gumbel, const Finish& finish) {
        DrafterScope scope;
        Part& p = parts_[size_t(r)];
        const int rows = forward_rows;
        mark(r, "df2_embed");
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int step = std::min(8, rows - r0);
            InlineTokens8 ids{};
            if (r0 == 0) {
                ids.ids[0] = anchor;
                std::fill_n(ids.ids + 1, step - 1, mask);
            } else {
                std::fill_n(ids.ids, step, mask);
            }
            if (host_embed_) host_embed_(*p.q, ids.ids, p.s.x + size_t(r0) * embd, step);
            else launch_embed_lookup(*p.q, p.embed.type, p.embed.ptr, nullptr,
                                     p.s.x + size_t(r0) * embd, step, embd, 1.f, ids);
        }
        mark(r, "df2_conv_proj");
        bool normed = false;
        for (int i = 0; i < layers; ++i) {
            const bool last = i + 1 == layers;
            normed = layer(p, r, p.blocks[i], pos, rows, normed, last ? p.out_norm : p.blocks[i + 1].attn.norm, last);
        }
        mark(r, "df2_head");
        if (!normed) launch_rmsnorm(*p.q, p.s.x + embd, p.out_norm, p.s.norm, n, embd, eps);
        if (tp_ == 1) {
#ifndef B70_XE_LPG
            // Shared-seed Gumbel drafts are proposal-only and run on card 0 (tp_ == 1).
            // eff_gumbel.active was already normalized in propose_with (includes pool scratch + USM workspace availability).
            sampler::Cand* pool_cand = nullptr;
            uint32_t* pool_counts = nullptr;
            const bool gumbel_pool_on = gumbel.active && gumbel_pool_scratch(p, pool_cand, pool_counts);
            // balanced_mode_ is on in Lossless too with fast_draft, see set_quality(). The target gives s.logits at least max_rows
            // rows; this pass may use only the `proposals` ones it could fill anyway.
            constexpr size_t logits_cap = size_t(proposals) * size_t(vocab) * sizeof(float);
            if (!gumbel_pool_on && kq_head_topk_ && balanced_mode_ && n >= 2 &&
                kq_head_topk_(p.s.norm, p.s.logits, logits_cap, cand_, counts_, n, topk, /*is_pool=*/false)) {
                mark(r, "df2_selector");
                mm(p, r, selector_, p.s.norm, p.s.gate, n);
                mark(r, "df2_lattice");
                finish(p.s.gate, gumbel);
                mark(r, nullptr);
                return;
            }
            // Wave-2AV: the pool of a sampled draft in the same way. It lies in p.conv, which no part of that launch touches.
            const int k_pool = gumbel_pool_on ? df2_gumbel_pool_width(gumbel) : 0;
            if (gumbel_pool_on && kq_head_topk_ && balanced_mode_ && n >= 2 && k_pool >= topk && k_pool <= 64 &&
                kq_head_topk_(p.s.norm, p.s.logits, logits_cap, pool_cand, pool_counts, n, k_pool, /*is_pool=*/true)) {
                mark(r, "df2_selector");
                mm(p, r, selector_, p.s.norm, p.s.gate, n);
                mark(r, "df2_topk");
                ++gumbel_dispatches_;
                prof_emit(p.q->parallel_for(sycl::nd_range<1>(size_t(n) * topk, topk),
                    Df2GumbelPoolSelectKernel{pool_cand, pool_counts, cand_, counts_, n, k_pool, k_pool, gumbel}));
                mark(r, "df2_lattice");
                finish(p.s.gate, gumbel);
                mark(r, nullptr);
                return;
            }
            if (kq_head_) kq_head_(p.s.norm, p.s.logits, n);
            else
#endif
                mm(p, r, p.head, p.s.norm, p.s.logits, n, p.head_vnni);
            mark(r, "df2_selector");
            mm(p, r, selector_, p.s.norm, p.s.gate, n);
            mark(r, "df2_topk");
#ifndef B70_XE_LPG
            if (gumbel_pool_on) {
                // Widen unary selection to K_pool in [16, 64] BEFORE truncation + Gumbel top-16 into cand_.
                const size_t need_words = df2_topk_workspace_words(n, vocab, uint32_t(k_pool));
                auto* const ws = reinterpret_cast<uint64_t*>(p.s.attn);
                int pool_width = k_pool;
                if (gumbel_attn_ws_ok(p, n, k_pool, pool_cand, pool_counts)) {
                    prof_emit(launch_df2_local_topk(*p.q, p.s.logits, n, vocab, 0, uint32_t(k_pool),
                                                    pool_cand, pool_counts, ws, need_words));
                } else if (p.topk_keys != nullptr) {
                    // Fallback on the preallocated USM top-k workspace (never sampler::launch_local_topk on Gumbel):
                    // stage 16 -> pool buffer -> truncate + Gumbel select.
                    pool_width = topk;
                    prof_emit(launch_df2_local_topk(*p.q, p.s.logits, n, vocab, 0, cand_, counts_, p.topk_keys));
                    prof_emit(p.q->parallel_for(sycl::nd_range<1>(size_t(n) * topk, topk),
                        Df2CopyPoolKernel{cand_, counts_, pool_cand, pool_counts, n}));
                } else {
                    pool_width = 0;
                }
                if (pool_width > 0) {
                    ++gumbel_dispatches_;
                    prof_emit(p.q->parallel_for(sycl::nd_range<1>(size_t(n) * topk, topk),
                        Df2GumbelPoolSelectKernel{pool_cand, pool_counts, cand_, counts_, n, pool_width, pool_width, gumbel}));
                }
            } else
#endif
                local_topk(p, p.s.logits, n, vocab, 0, cand_, counts_);
        } else {
            mm(p, r, p.head, p.s.norm, p.head_logits, n, p.head_vnni);
            float* part = gather_->partial(r);
            const int width = candidate_width(n);
            mark(r, "df2_topk");
            local_topk(p, p.head_logits, n, p.head.N, p.head_start, p.local_cand, p.local_counts);
            // The gather transports float4-sized packets as bytes. Only the
            // sampler and the merge access candidates and counts as values.
            p.q->memcpy(part, p.local_cand, n * topk * sizeof(sampler::Cand));
            p.q->memcpy(part + n * topk * 2, p.local_counts, n * sizeof(uint32_t));
            const TpColumnPlan plan(tp_, {width, width, width, width});
            gather_->gather(r, *p.q, plan, p.full, 1);
            if (r != 0) return;
            static_assert(proposals <= 16);
            prof_emit(p.q->parallel_for(sycl::nd_range<1>(16, 16), MergeTopK{p.full, cand_, counts_, tp_, width, n}));
            mark(r, "df2_selector");
            mm(p, r, selector_, p.s.norm, p.s.gate, n);
        }
        mark(r, "df2_lattice");   // or the greedy selection of propose(), and the readback
        finish(p.s.gate, gumbel);
        mark(r, nullptr);
    }

    // Borrowed target p.s.attn workspace check (dead after the last drafter block; exact byte bounds + overflow-safe overlap checks).
    bool gumbel_attn_ws_ok(const Part& p, int n, int k_pool, const sampler::Cand* pool_cand,
                           const uint32_t* pool_counts) const noexcept {
#ifndef B70_XE_LPG
        if (!p.s.attn || n < 1 || n > proposals || k_pool < 1) return false;
        const size_t need_words = df2_topk_workspace_words(n, vocab, uint32_t(k_pool));
        const size_t ws_bytes = need_words * sizeof(uint64_t);
        const size_t attn_bytes = p.s.proj_floats * sizeof(float);
        if (ws_bytes == 0 || attn_bytes < ws_bytes ||
            (reinterpret_cast<uintptr_t>(p.s.attn) % alignof(uint64_t)) != 0)
            return false;
        const auto overlaps = [](const void* a_ptr, size_t ab, const void* b_ptr, size_t bb) noexcept {
            if (!a_ptr || !b_ptr || ab == 0 || bb == 0) return false;
            const uintptr_t a = reinterpret_cast<uintptr_t>(a_ptr);
            const uintptr_t b = reinterpret_cast<uintptr_t>(b_ptr);
            constexpr uintptr_t kMax = std::numeric_limits<uintptr_t>::max();
            if (ab - 1 > kMax - a || bb - 1 > kMax - b) return true;   // unrepresentable range: refuse conservatively
            return a <= b + (bb - 1) && b <= a + (ab - 1);
        };
        const size_t logits_cap = size_t(proposals) * size_t(vocab) * sizeof(float);
        const size_t norm_bytes = size_t(n) * size_t(embd) * sizeof(float);
        const size_t gate_bytes = attn_bytes;
        const size_t pool_bytes = size_t(proposals) * 64u * sizeof(sampler::Cand);
        const size_t pool_n_bytes = size_t(proposals) * sizeof(uint32_t);
        const size_t cand_bytes = size_t(proposals) * size_t(topk) * sizeof(sampler::Cand);
        return !overlaps(p.s.attn, ws_bytes, p.s.logits, logits_cap) &&
               !overlaps(p.s.attn, ws_bytes, p.s.norm, norm_bytes) &&
               !overlaps(p.s.attn, ws_bytes, p.s.gate, gate_bytes) &&
               !overlaps(p.s.attn, ws_bytes, pool_cand, pool_bytes) &&
               !overlaps(p.s.attn, ws_bytes, pool_counts, pool_n_bytes) &&
               !overlaps(p.s.attn, ws_bytes, cand_, cand_bytes) &&
               !overlaps(p.s.attn, ws_bytes, counts_, pool_n_bytes);
#else
        (void)p; (void)n; (void)k_pool; (void)pool_cand; (void)pool_counts;
        return false;
#endif
    }

    // Pool scratch view over dead drafter conv buffer p.conv (0 B extra VRAM, exact byte + 64 B alignment bounds).
    bool gumbel_pool_scratch(const Part& p, sampler::Cand*& pool_cand, uint32_t*& pool_counts) const noexcept {
#ifndef B70_XE_LPG
        constexpr size_t kPoolCandBytes = size_t(proposals) * 64u * sizeof(sampler::Cand);
        constexpr size_t kPoolCountOffset = (kPoolCandBytes + 63u) & ~size_t(63u);
        constexpr size_t kPoolCountBytes = (size_t(proposals) * sizeof(uint32_t) + 63u) & ~size_t(63u);
        constexpr size_t kNeedBytes = kPoolCountOffset + kPoolCountBytes;
        constexpr size_t kConvBytes = size_t(max_rows) * size_t(embd) * sizeof(float);
        static_assert(kNeedBytes <= kConvBytes, "pool scratch must fit in dead p.conv");
        if (!p.conv || (reinterpret_cast<uintptr_t>(p.conv) % 64u) != 0) return false;
        if (kConvBytes < kNeedBytes) return false;
        auto* const base = reinterpret_cast<uint8_t*>(p.conv);
        pool_cand = reinterpret_cast<sampler::Cand*>(base);
        pool_counts = reinterpret_cast<uint32_t*>(base + kPoolCountOffset);
        return true;
#else
        (void)p; (void)pool_cand; (void)pool_counts;
        return false;
#endif
    }

    // Both selectors consume the same global candidate list on rank zero.
    template<class Finish>
    void propose_with(int pos, int32_t anchor, int n, int forward_rows, const Df2GumbelParams& gumbel_in, const Finish& finish) {
        const int eff_rows = resolve_dflash_forward_rows(n, forward_rows);
        if (eff_rows == 0 || anchor < 0 || anchor >= vocab)
            throw std::invalid_argument("Muse DFlash-2: invalid draft request");
        align(pos);
        // Draft slot s uses abs_pos = base_pos + s with base_pos = pos_ (position of anchor tokens[0] = cur).
        // Normalize Gumbel activity ONCE here so pool selection, selector stage and tree/chain finishing never
        // diverge: either all stages use eff_gumbel.active == true, or all stages run the legacy greedy path.
        sampler::Cand* pool_cand = nullptr;
        uint32_t* pool_counts = nullptr;
        Df2GumbelParams eff_gumbel = gumbel_in;
        eff_gumbel.base_pos = uint64_t(pos);
        eff_gumbel.active = gumbel_in.active && tp_ == 1 && n >= 1 && n <= proposals && !parts_.empty() &&
                            gumbel_pool_scratch(parts_[0], pool_cand, pool_counts) &&
                            (parts_[0].topk_keys != nullptr ||
                             gumbel_attn_ws_ok(parts_[0], n, df2_gumbel_pool_width(eff_gumbel), pool_cand, pool_counts));
        if (prof_acc_) marks_.clear();
        const double start = prof_acc_ ? wall_ms() : 0.0;
        try {
            if (tp_ == 1) {
                propose_part(0, pos, anchor, n, eff_rows, eff_gumbel, finish);
                const double submitted = prof_acc_ ? wall_ms() : 0.0;
                queue_.wait_and_throw();
                if (prof_acc_) {
                    const double done = wall_ms();
                    prof_acc_->add_host("df2_host_submit", submitted - start);
                    prof_acc_->add_host("df2_host_wait", done - submitted);
                }
            } else {
                // run() drains each queue with wait_and_throw(), including rank zero.
                gather_->run(*devs_, [&](int r) { propose_part(r, pos, anchor, n, eff_rows, eff_gumbel, finish); });
                if (prof_acc_) prof_acc_->add_host("df2_host_submit+wait", wall_ms() - start);
            }
        } catch (...) {
            // Drain any in-flight host->device copies (e.g. df2_extra_bands_ / skip masks) before unwinding.
            if (tp_ == 1) {
                try { queue_.wait(); } catch (...) {}
            } else {
                for (auto& d : *devs_) {
                    try { d.q.wait(); } catch (...) {}
                }
            }
            throw;
        }
    }

    void finish_load(uint32_t* const* invalid, int count) {
        if (!invalid[0]) return;
        uint32_t bad = 0;
        for (int r = 0; r < count; ++r) {
            uint32_t v = 1;
            parts_[size_t(r)].q->memcpy(&v, invalid[r], sizeof(v)).wait_and_throw();
            bad |= v;
        }
        uniform_ = (bad == 0) && !host_nonuniform_;
    }

public:
    Assistant(DeviceContext& dev, const GGUFFile& model, std::vector<uint8_t>& stage, Scratch scratch,
              DevWeight embed, DevWeight head, bool head_vnni, bool uniform_target, int prefill,
              bool vnni_repack = false, FastLoader* loader = nullptr, bool head_permuted = false)
        : tp_(1), parts_(1), queue_(dev.q), s_(scratch), prefill_(prefill) {
        validate(model);
        if (!queue_.is_in_order() || prefill < max_rows * kv_dim / 256 || prefill > ring)
            throw std::invalid_argument("Muse DFlash-2: insufficient target scratch or unordered queue");
        uint32_t* invalid = nullptr;
        if (uniform_target) {
            invalid = dev.alloc_dev<uint32_t>(1);
            queue_.memset(invalid, 0, sizeof(*invalid));
        }
        Part& p = parts_[0];
        p.s = scratch;
        p.embed = embed;
        p.head = head;
        p.head_vnni = head_vnni;
        load(dev, p, model, stage, 0, invalid, vnni_repack, loader);
        if (invalid && !p.head_vnni && !head_permuted && p.head.type == GGML_Q4_K) q4k_uniform::check(dev.q, p.head, invalid);
        tapped_ = p.tapped;
        finish_load(&invalid, 1);
        std::fprintf(stderr, "[Muse] DFlash-2: %d blocks, window=%d, Q4_K=%s, VNNI=%zu, const s/m=%zu\n", layers, window,
                     uniform_ ? "uniform (verified)" : "generic", vnni_matrices_, const_sm_matrices_);
    }

    // Split across devs.size() cards. Requires the uniform kernel for every Q4_K weight.
    Assistant(std::vector<DeviceContext>& devs, const GGUFFile& model, std::vector<uint8_t>& stage,
              const std::vector<Shard>& shards, TpRowGather& gather, int prefill, bool vnni_repack = false,
              const std::array<FastLoader*, 4>* loaders = nullptr)
        : tp_(int(devs.size())), parts_(devs.size()), gather_(&gather), devs_(&devs), queue_(devs[0].q),
          s_(shards.at(0).scratch), prefill_(prefill) {
        validate(model);
        if ((tp_ != 2 && tp_ != 4) || shards.size() != devs.size() || prefill < max_rows * kv_dim / 256 ||
            prefill > ring || heads % tp_ || kv_heads % tp_ || ff % tp_ || embd % tp_)
            throw std::invalid_argument("Muse DFlash-2: invalid split");
        std::array<int, 4> qs{}, ffs{}, outs{};
        std::array<uint32_t*, 4> invalid{};
        for (int r = 0; r < tp_; ++r) {
            qs[r] = q_loc();
            ffs[r] = ff_loc();
            outs[r] = out_loc();
            auto& dev = devs[size_t(r)];
            const Shard& sh = shards[size_t(r)];
            if (!dev.q.is_in_order() || !sh.full || !sh.head_logits || sh.head.type != GGML_Q4_K)
                throw std::invalid_argument("Muse DFlash-2: invalid split shard");
            invalid[r] = dev.alloc_dev<uint32_t>(1);
            dev.q.memset(invalid[r], 0, sizeof(uint32_t));
            Part& p = parts_[size_t(r)];
            p.s = sh.scratch;
            p.full = sh.full;
            p.embed = sh.embed;
            p.head = sh.head;
            p.head_vnni = sh.head_vnni;
            p.head_start = sh.head_start;
            p.head_logits = sh.head_logits;
            load(dev, p, model, stage, r, invalid[r], vnni_repack, loaders ? (*loaders)[size_t(r)] : nullptr);
            if (invalid[r] && !p.head_vnni && p.head.type == GGML_Q4_K) q4k_uniform::check(dev.q, p.head, invalid[r]);
        }
        q_cols_.emplace(tp_, qs);
        ff_cols_.emplace(tp_, ffs);
        out_cols_.emplace(tp_, outs);
        tapped_ = parts_[0].tapped;
        finish_load(invalid.data(), tp_);
        if (!uniform_) throw NonUniformSplit();
        std::fprintf(stderr, "[Muse] DFlash-2: %d blocks, window=%d, Q4_K=uniform (verified), split over %d cards, VNNI=%zu, const s/m=%zu\n",
                     layers, window, tp_, vnni_matrices_, const_sm_matrices_);
    }

    // The target keeps its token_embd in host memory.
    void set_host_embed(HostEmbedFn lookup) {
        if (tp_ != 1) throw std::logic_error("Muse DFlash-2: host token_embd needs one card");
        host_embed_ = std::move(lookup);
    }
#ifndef B70_XE_LPG
    void set_bf16x2_provider(int max_k, Bf16x2Provider provider) {
        bf16x2_scratch_ = std::move(provider);
        for (auto& p : parts_) p.bf16x2_max_k = max_k;
    }
    void set_kq_head(KqHeadFn head) {
        if (tp_ != 1) throw std::logic_error("Muse DFlash-2: a split head cannot be in Q5_K / Q6_K tiles");
        kq_head_ = std::move(head);
    }
    void set_kq_head_topk(KqHeadTopKFn head) {
        if (tp_ != 1) throw std::logic_error("Muse DFlash-2: a split head cannot be in Q5_K / Q6_K tiles");
        kq_head_topk_ = std::move(head);
    }
#endif
    // Without a Config the int8 kernels stay off. fast_draft: in Lossless the drafter runs as in Balanced. Everything set here is read by
    // this class alone. The target checks each draft in its own mode, so only the number of accepted tokens can change.
    void set_quality(QualityMode mode, bool xmx, bool bf16x2, bool uniform_prefill,
                     [[maybe_unused]] const i8fast::Config& int8 = {}, bool fast_draft = false) {
        if (fast_draft && mode == QualityMode::Lossless) mode = QualityMode::Balanced;
#ifndef B70_XE_LPG
        int8_ = int8;
#endif
        quality_mode_ = int(mode);
        balanced_mode_ = mode != QualityMode::Lossless;
        one_plane_ = balanced_mode_ && (mode == QualityMode::Speed || one_plane_dpas_);
        xmx_enabled_ = xmx;
        bf16x2_enabled_ = bf16x2;
        uniform_prefill_ = uniform_prefill;
    }
    // Of the running step, or null. Set before every proposal; call flush_prof() after closing the outer scope.
    void set_prof(ProfAccum* acc) { prof_acc_ = acc && acc->on ? acc : nullptr; }
    void flush_prof() {
        fold_marks();
        prof_acc_ = nullptr;
    }
    bool async_commit() const { return async_commit_; }
    // Every Q4_K matrix the drafter reads is verified uniform, whatever the target's types.
    bool uniform_tiles() const { return uniform_ && vnni_matrices_ > 0; }
    // Then it may run the uniform prompt kernels on its own account.
    bool own_uniform_prefill() const { return const_sm_ && uniform_tiles(); }
    bool split() const { return tp_ > 1; }
    size_t take_gumbel_dispatches() noexcept { return std::exchange(gumbel_dispatches_, 0); }
    using History::committed;
    using History::valid_from;
    using History::reset;
    void skip_to(int end) { align(end); }

    size_t host_cache_bytes(int pos) const {
        if (pos != committed()) throw std::logic_error("Muse DFlash-2: host cache pos mismatch");
        return hc_plan::df2_snapshot_bytes(hc_plan::plan_df2_slice(pos, valid_from(), window, ring).rows);
    }

    size_t save_host_cache(int pos, uint8_t* dst) const {
        if (pos != committed()) throw std::logic_error("Muse DFlash-2: host cache save pos mismatch");
        const auto sp = hc_plan::plan_df2_slice(pos, valid_from(), window, ring);
        const size_t total = hc_plan::df2_snapshot_bytes(sp.rows);
        if (total == 0) return 0;
        if (!dst) throw std::invalid_argument("Muse DFlash-2: null host cache buffer");
        const size_t row_bytes = size_t(kv_dim) * sizeof(sycl::half);
        const size_t b1 = size_t(sp.first) * row_bytes;
        const size_t b2 = size_t(sp.second) * row_bytes;
        const Part& p = parts_[0];
        with_host_cache_copy_batch(*p.q, [&] {
            uint8_t* out = dst;
            for (const Layer& w : p.blocks) {
                p.q->memcpy(out, w.keys + size_t(sp.s0) * kv_dim, b1);
                out += b1;
                if (b2) {
                    p.q->memcpy(out, w.keys, b2);
                    out += b2;
                }
                p.q->memcpy(out, w.values + size_t(sp.s0) * kv_dim, b1);
                out += b1;
                if (b2) {
                    p.q->memcpy(out, w.values, b2);
                    out += b2;
                }
            }
        });
        return total;
    }

    void restore_host_cache(int pos, int saved_valid_from, const uint8_t* src, size_t bytes) {
        if (pos < 0 || saved_valid_from < 0 || saved_valid_from > pos)
            throw std::invalid_argument("Muse DFlash-2: invalid restored valid_from");
        const auto sp = hc_plan::plan_df2_slice(pos, saved_valid_from, window, ring);
        const size_t expected = hc_plan::df2_snapshot_bytes(sp.rows);
        if (bytes != expected || (expected > 0 && !src))
            throw std::runtime_error("Muse DFlash-2: host cache layout mismatch");
        if (expected > 0) {
            const size_t row_bytes = size_t(kv_dim) * sizeof(sycl::half);
            const size_t b1 = size_t(sp.first) * row_bytes;
            const size_t b2 = size_t(sp.second) * row_bytes;
            for (Part& p : parts_) {
                with_host_cache_copy_batch(*p.q, [&] {
                    const uint8_t* in = src;
                    for (Layer& w : p.blocks) {
                        p.q->memcpy(w.keys + size_t(sp.s0) * kv_dim, in, b1);
                        in += b1;
                        if (b2) {
                            p.q->memcpy(w.keys, in, b2);
                            in += b2;
                        }
                        p.q->memcpy(w.values + size_t(sp.s0) * kv_dim, in, b1);
                        in += b1;
                        if (b2) {
                            p.q->memcpy(w.values, in, b2);
                            in += b2;
                        }
                    }
                });
            }
        }
        restore_history(pos, sp.row0);
    }

    void capture(int r, int il, int n) {
        if (n < 1 || n > prefill_) throw std::invalid_argument("Muse DFlash-2: invalid target row count");
        Part& p = parts_.at(size_t(r));
        for (int i = 0; i < int(taps.size()); ++i) {
            if (il != taps[i]) continue;
            prof_emit(p.q->parallel_for(sycl::nd_range<1>(n * embd, 256), Capture{p.s.x, p.tapped, i}));
            break;
        }
    }

    // Only target-committed input rows enter this private history. Scratch
    // from speculative rows is discarded, including all self-attention K/V.
    // Every card repeats the full K/V history, so no row needs an exchange.
    void commit(int pos, int n) {
        if (n < 1 || n > prefill_)
            throw std::logic_error("Muse DFlash-2: out-of-order history");
        align(pos);
        // Only device taps and rank-local buffers survive submission. Forward
        // and propose reuse that scratch on the very same in-order queues.
        if (async_commit_ || tp_ == 1) {
            size_t submitted = 0;
            try {
                for (; submitted < parts_.size(); ++submitted) commit_part(parts_[submitted], pos, n);
            } catch (...) {
                for (size_t r = 0; r < submitted; ++r) {
                    try { parts_[r].q->wait(); } catch (...) {}
                }
                throw;
            }
        } else {
            gather_->run(*devs_, [&](int r) { commit_part(parts_[size_t(r)], pos, n); });
        }
        appended(n);
    }

    void propose(int pos, int32_t anchor, int n, int32_t* out, const Df2GumbelParams& gumbel = {},
                 int forward_rows = 0) {
        propose_with(pos, anchor, n, forward_rows, gumbel, [&](const float* gates, const Df2GumbelParams& eff_gumbel) {
#ifdef B70_XE_LPG
            (void)eff_gumbel;
#endif
#ifndef B70_XE_LPG
            if (eff_gumbel.active) {
                prof_emit(queue_.parallel_for(sycl::nd_range<1>(topk * 16, topk * 16),
                    SelectGumbel{cand_, counts_, pred_, succ_, gates, picks_, anchor, n, eff_gumbel}));
            } else
#endif
            {
                prof_emit(queue_.parallel_for(sycl::nd_range<1>(topk * 16, topk * 16),
                                              Select{cand_, counts_, pred_, succ_, gates, picks_, anchor, n}));
            }
            if (picks_pinned_)
                b70::enqueue_pinned_host_store_words(queue_, picks_, picks_pinned_, n * sizeof(*out));
            else
                queue_.memcpy(out, picks_, n * sizeof(*out));
        });
        if (picks_pinned_) std::memcpy(out, picks_pinned_, n * sizeof(*out));
        for (int i = 0; i < n; ++i)
            if (out[i] < 0 || out[i] >= vocab) throw std::runtime_error("Muse DFlash-2: invalid candidate");
    }

#ifndef B70_XE_LPG
    // graft_toks: see build_ddtree_from_lattice().
    void propose_tree(int pos, int32_t anchor, int n_draft, int tree_nodes, float tree_temp, float tree_cut,
                      DdTreePlan& out_plan, const int32_t* graft_toks = nullptr, int graft_len = 0,
                      float wide_adapt_ratio = 0.f, bool* out_clipped = nullptr,
                      const Df2GumbelParams& gumbel = {}, int forward_rows = 0) {
        if (out_clipped) *out_clipped = false;
        Df2GumbelParams eff_used{};
        try {
            propose_with(pos, anchor, n_draft, forward_rows, gumbel, [&](const float* gates, const Df2GumbelParams& eff_gumbel) {
                eff_used = eff_gumbel;
                const size_t slots = n_draft * topk;
#ifndef B70_XE_LPG
                if (eff_gumbel.active) {
                    prof_emit(queue_.parallel_for(sycl::nd_range<1>(slots * 16, 16),
                        LatticeGumbelKernel{cand_, counts_, pred_, succ_, gates, d_scores_, d_cand_ids_, anchor, eff_gumbel}));
                } else
#endif
                {
                    prof_emit(queue_.parallel_for(sycl::nd_range<1>(slots * 16, 16),
                        LatticeScoreKernel{cand_, counts_, pred_, succ_, gates, d_scores_, d_cand_ids_, anchor}));
                }
                auto read = [&](const auto* device, auto* pinned, auto* fallback, size_t count) {
                    const size_t bytes = count * sizeof(*device);
                    if (pinned) b70::enqueue_pinned_host_store_words(queue_, device, pinned, bytes);
                    else queue_.memcpy(fallback, device, bytes);
                };
                read(d_cand_ids_, cand_ids_pinned_, host_ids_.data(), slots);
                read(d_scores_, scores_pinned_, host_scores_.data(), slots * topk);
            });
        } catch (...) {
            // Drain any in-flight copies referencing df2_extra_bands_ or pageable host buffers before unwind.
            try { queue_.wait(); } catch (...) {}
            throw;
        }
        const double start = prof_acc_ ? wall_ms() : 0.0;
        // LatticeGumbelKernel scores are already temperature-scaled Gumbel log-scores: use eff_gumbel.tree_temp (1.0 default).
        const float eff_tree_temp = eff_used.active ? eff_used.tree_temp : tree_temp;
        out_plan = build_ddtree_from_lattice(anchor, n_draft, cand_ids_pinned_ ? cand_ids_pinned_ : host_ids_.data(),
                                             scores_pinned_ ? scores_pinned_ : host_scores_.data(),
                                             tree_nodes, eff_tree_temp, tree_cut, graft_toks, graft_len,
                                             wide_adapt_ratio, out_clipped);
        if (prof_acc_) prof_acc_->add_host("df2_host_ddtree", wall_ms() - start);
    }

    void compact_tapped(int r, const int* path_rows, int keep_plus_1) {
        Part& p = parts_.at(size_t(r));
        static_assert(features % 256 == 0);
        prof_emit(p.q->parallel_for(sycl::nd_range<1>(features, 256),
            CompactTappedPathKernel{p.tapped, tree_path_rows(path_rows, keep_plus_1), keep_plus_1}));
    }
#endif
};

}  // namespace df2
}  // namespace b70::muse
#endif // B70_MUSE_DDTREE_STANDALONE
#endif // B70_SHARED_HOST_ONLY
