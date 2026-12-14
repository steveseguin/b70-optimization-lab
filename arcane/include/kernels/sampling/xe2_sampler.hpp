// shared/xe2_sampler.hpp — universal deterministic sampler (Wave-10A foundation).
//
// Header-only, host + SYCL. Host part compiles under plain g++ (-DB70_SHARED_HOST_ONLY);
// the SYCL kernels are compiled only when SYCL_LANGUAGE_VERSION is defined and
// B70_SHARED_HOST_ONLY is not.
//
// Law (identical for TP=1/2/4, spec=0/chain/DDTree, host and device):
//   L_i   = logit after repetition penalty (CTRL rule, each token once) and bans (-inf).
//   order = (L desc, global id asc); composite key order_key(L,id) ascending = that order.
//   e_i   = det_expf((L_i - max) * inv_temp)   (bitwise-deterministic exp, basic ops only)
//   q_i   = uint64(e_i * 2^40)                 (integer mass: sums are order-independent,
//                                               so TP partial sums are bit-identical)
//   kept  = live && (min_p == 0 || e_i >= min_p) && key_i <= cut
//   cut   = smallest key c with (top_k>0 && count_le(c) >= top_k) || (top_p<1 && mass_le(c) >= target),
//           target = max(1, floor(top_p * total_mass)), total over ALL live tokens; ~0 if neither.
//   pick  = argmax over kept of (L_i - max) * inv_temp + G(seed, abs_pos, id); ties -> lower id.
// The Gumbel-max pick has exactly the distribution p~_i ∝ e_i over the kept set (no logZ needed).
//
// Deviation notes vs. the Wave-10A brief (both are fixes):
//  * The brief's u = (float(r0>>8)+0.5f)/2^24 rounds to exactly 1.0f for r0>>8 == 0xFFFFFF
//    (16777215.5 is not representable), giving gumbel = +inf. We use 23 bits:
//    u = (2*(r0>>9)+1) * 2^-24 in [2^-24, 1-2^-24], always exact, always finite.
//  * log/exp are det_logf/det_expf built from IEEE basic ops only. Compile icpx with
//    -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div (in that order).
//    The host compiler otherwise may replace division by reciprocal multiplication,
//    changing repetition penalties by one ULP. For g++ use -ffp-contract=off without
//    fast math. sycl::log / std::log are not guaranteed to agree to the ULP.
//  * The fallback bisection runs over the 64-bit composite key (<= 64 rounds of a 12-byte
//    (mass u64, count u32) reduction) so exact logit ties are cut by global id.
//
// Wave-15M: optional allowed-token bitset hook (apply_allowed_mask_cpu / launch_apply_allowed_mask);
// conformance suite: b70-engine/tests/test_xe2_sampler.cpp (CPU + live single-card, TP=1/2/4, spec).
#pragma once

#include "sampler_params.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define B70_SAMPLER_HAS_SYCL 1
#endif

namespace b70::sampler {

inline constexpr uint64_t kNoCut = ~0ull;
inline constexpr float kMassScale = 1099511627776.0f;  // 2^40
inline constexpr uint32_t kMaxCand = 256;
// Each live token can contribute 2^40, including every token in a flat row.
inline constexpr uint32_t kMaxMassTokens = (1u << 24) - 1;

// ---------------------------------------------------------------- Philox-4x32-10
struct Philox4 { uint32_t v[4]; };

inline void mulhilo32(uint32_t a, uint32_t b, uint32_t& hi, uint32_t& lo) noexcept {
    const uint64_t p = uint64_t(a) * uint64_t(b);
    hi = uint32_t(p >> 32);
    lo = uint32_t(p);
}

inline Philox4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                             uint32_t k0, uint32_t k1) noexcept {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0, lo0, hi1, lo1;
        mulhilo32(M0, c0, hi0, lo0);
        mulhilo32(M1, c2, hi1, lo1);
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
        k0 += W0; k1 += W1;
    }
    return Philox4{{c0, c1, c2, c3}};
}

// Strictly-open (0,1): (2k+1) * 2^-24 with k = r >> 9 (23 bits). Exact; never 0 or 1.
inline float uniform_from_bits(uint32_t r) noexcept {
    return float(2u * (r >> 9) + 1u) * (1.0f / 16777216.0f);
}

inline float philox_uniform_open01(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) noexcept {
    const Philox4 r = philox4x32_10(vocab_id, uint32_t(abs_pos), uint32_t(abs_pos >> 32), 0x53414D50u,
                                    uint32_t(seed), uint32_t(seed >> 32));
    return uniform_from_bits(r.v[0]);
}

// ---------------------------------------------------------------- deterministic log / exp
// Built from +,-,*,/ and integer ops only -> bitwise identical on host and Xe2 (precise fp32 div).
inline float det_logf(float x) noexcept {   // x > 0, finite, normal
    const uint32_t b = std::bit_cast<uint32_t>(x);
    int e = int((b >> 23) & 0xFFu) - 127;
    float m = std::bit_cast<float>((b & 0x007FFFFFu) | 0x3F800000u);  // [1, 2)
    if (m > 1.41421356f) { m = m * 0.5f; e += 1; }
    const float f = m - 1.0f;
    const float s = f / (2.0f + f);
    const float z = s * s;
    const float poly = z * (0.33333333f + z * (0.2f + z * (0.14285715f + z * (0.11111111f + z * 0.09090909f))));
    const float lm = (s + s) + (s + s) * poly;
    const float fe = float(e);
    return fe * 0.693145751953125f + (fe * 1.428606765330187e-06f + lm);
}

inline float det_expf(float x) noexcept {   // intended for x <= 0; NaN/-inf -> 0
    if (!(x > -86.0f)) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    if (x < 1e-30f && x > -1e-30f) return 1.0f;
    const float t = x * 1.44269504f;
    const int n = int(t + (t >= 0.0f ? 0.5f : -0.5f));
    const float fn = float(n);
    float r = (x - fn * 0.693145751953125f) - fn * 1.428606765330187e-06f;
    if (r < 1e-30f && r > -1e-30f) r = 0.0f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f
                  + r * (0.0013888889f + r * (0.0001984127f + r * 2.4801588e-05f)))))));
    if (n <= -125) return 0.0f;
    const float scale = std::bit_cast<float>(uint32_t(n + 127) << 23);
    return p * scale;
}

inline float gumbel_from_uniform(float u) noexcept { return -det_logf(-det_logf(u)); }
inline float philox_gumbel(uint64_t seed, uint64_t abs_pos, uint32_t vocab_id) noexcept {
    return gumbel_from_uniform(philox_uniform_open01(seed, abs_pos, vocab_id));
}

// ---------------------------------------------------------------- ordering / scoring primitives
struct ScoredTok { float score; uint32_t id; };
struct Cand { float logit; uint32_t id; };
struct RowMax { float max; uint32_t argmax; uint32_t live; };
struct MassCount { uint64_t mass; uint32_t count; uint32_t pad; };

// Exact Gumbel-max tie-break law.
inline bool scored_better(float sa, uint32_t ia, float sb, uint32_t ib) noexcept {
    return (sa > sb) || (sa == sb && ia < ib);
}
inline bool scored_better(const ScoredTok& a, const ScoredTok& b) noexcept {
    return scored_better(a.score, a.id, b.score, b.id);
}

// Non-finite -> -inf (banned / dead); -0 -> +0.
inline float canon_logit(float L) noexcept {
    return finite_f(L) ? L + 0.0f : -std::numeric_limits<float>::infinity();
}
inline bool live_logit(float L) noexcept { return finite_f(L); }

// Ascending key == (L desc, id asc). Only meaningful for live L.
inline uint64_t order_key(float L, uint32_t id) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(L + 0.0f);
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (uint64_t(~asc) << 32) | uint64_t(id);
}
inline float key_logit(uint64_t key) noexcept {
    const uint32_t asc = ~uint32_t(key >> 32);
    const uint32_t u = (asc & 0x80000000u) ? (asc & 0x7FFFFFFFu) : ~asc;
    return std::bit_cast<float>(u);
}

inline float rel_weight(float L, float gmax, float inv_temp) noexcept { return det_expf((L - gmax) * inv_temp); }
inline uint64_t mass_q(float e) noexcept { return uint64_t(e * kMassScale); }

inline bool kept_token(float L, uint32_t id, float gmax, float inv_temp, float min_p, uint64_t cut) noexcept {
    if (!live_logit(L)) return false;
    if (order_key(L, id) > cut) return false;
    if (min_p > 0.0f && !(rel_weight(L, gmax, inv_temp) >= min_p)) return false;
    return true;
}
inline float gumbel_score(float L, uint32_t id, float gmax, float inv_temp, uint64_t seed, uint64_t abs_pos) noexcept {
    return (L - gmax) * inv_temp + philox_gumbel(seed, abs_pos, id);
}

// ---------------------------------------------------------------- repetition penalty + bans (host reference)
// Same semantics as ApplyRepPenaltyAndBanKernel: last_n window of history (last_n < 0 = all),
// plus the per-verify-row ancestor chain; every distinct token penalized exactly once.
// Note (Wave-15M): the window applies to `hist` only and every ancestor is added on top. That equals
// sequential (spec=0) decoding only when last_n < 0 or hist_n + anc_n <= last_n; for a finite window
// pass the concatenation history+ancestors as `hist` with anc_n = 0 (what sample_rows_tp does).
inline float apply_rep(float L, float rep) noexcept { return L > 0.0f ? L / rep : L * rep; }

inline void apply_rep_penalty_and_ban_cpu(float* row, uint32_t local_V, uint32_t vocab_offset,
                                          const int32_t* hist, int32_t hist_n, int32_t last_n,
                                          const int32_t* anc, int32_t anc_n,
                                          const int32_t* banned, int32_t n_banned, float rep) {
    if ((local_V && !row) || hist_n < 0 || anc_n < 0 || n_banned < 0 ||
        (n_banned && !banned) || last_n < -1 || !finite_f(rep) || rep <= 0.0f)
        throw std::invalid_argument("invalid sampler penalty arguments");
    if (rep != 1.0f && last_n != 0) {
        if ((hist_n && !hist) || (anc_n && !anc))
            throw std::invalid_argument("missing sampler penalty inputs");
        const int32_t win = (last_n < 0 || last_n > hist_n) ? hist_n : last_n;
        const int32_t h0 = hist_n - win;
        const size_t total = size_t(win) + size_t(anc_n);
        auto tok_at = [&](size_t j) { return j < size_t(win) ? hist[size_t(h0) + j] : anc[j - size_t(win)]; };
        for (size_t j = 0; j < total; ++j) {
            const int32_t t = tok_at(j);
            if (t < 0) continue;
            bool dup = false;
            for (size_t k = 0; k < j && !dup; ++k) dup = tok_at(k) == t;
            if (dup) continue;
            const int64_t li = int64_t(t) - int64_t(vocab_offset);
            if (li >= 0 && li < int64_t(local_V)) row[li] = apply_rep(row[li], rep);
        }
    }
    for (int32_t j = 0; j < n_banned; ++j) {
        const int64_t li = int64_t(banned[j]) - int64_t(vocab_offset);
        if (banned[j] >= 0 && li >= 0 && li < int64_t(local_V)) row[li] = -std::numeric_limits<float>::infinity();
    }
}

// ---------------------------------------------------------------- allowed-token mask (Wave-15M Phase-1 hook)
// Optional constrained-decoding hook. `mask` is a bitset of 32-bit words: global token id g is allowed iff
// mask_base <= g < mask_base + mask_bits and bit (g - mask_base) is set (outside the range = disallowed).
// A disallowed logit becomes -inf, i.e. exactly a ban, so every path (greedy, Gumbel, min_p, top-k/top-p,
// bisection, TP=1/2/4, spec rows) honours it with no other change and the law stays TP-invariant.
// Apply it before sampling; with no mask nothing is called (zero overhead). TP: give every rank the same
// global bitset with mask_base = 0, or a rank-local one with mask_base = vocab_offset, mask_bits = local_V.
inline bool mask_allows(const uint32_t* mask, uint32_t mask_base, uint32_t mask_bits, uint32_t gid) noexcept {
    if (gid < mask_base) return false;
    const uint32_t b = gid - mask_base;
    return b < mask_bits && ((mask[b >> 5] >> (b & 31u)) & 1u) != 0;
}

// Global, row-major masks. Addressing is shared by the CPU reference and
// ApplyAllowedMaskKernel, including unaligned TP splits and padded heads.
inline void apply_mask_element(float* row, size_t i, uint32_t offset, const uint32_t* mask,
                               uint32_t base, uint32_t bits) noexcept {
    if (!mask_allows(mask, base, bits, offset + uint32_t(i)))
        row[i] = -std::numeric_limits<float>::infinity();
}

struct MaskWordSlice {
    std::span<const uint32_t> words;
    uint32_t base = 0, bits = 0;
};

// Keep boundary words intact. Relative bits still map to original global
// token IDs, even with an unaligned shard or padding beyond mask_bits.
inline MaskWordSlice single_row_mask_slice(std::span<const uint32_t> row, uint32_t mask_bits,
                                          uint32_t vocab_offset, uint32_t local_V) noexcept {
    const auto end = std::min<uint64_t>(mask_bits, uint64_t(vocab_offset) + local_V);
    if (!local_V || end <= vocab_offset) return {};
    const uint32_t base = vocab_offset & ~31u;
    const uint32_t bits = uint32_t(end - base);
    const uint32_t first = base / 32u, count = mask_words(bits);
    if (first > row.size() || count > row.size() - first) return {};
    return {row.subspan(first, count), base, bits};
}

inline void apply_allowed_mask_cpu(float* row, uint32_t local_V, uint32_t vocab_offset,
                                   const uint32_t* mask, uint32_t mask_base, uint32_t mask_bits) {
    if (!mask) return;
    if ((local_V && !row) || uint64_t(vocab_offset) + local_V > kNoToken)
        throw std::invalid_argument("invalid sampler mask arguments");
    for (uint32_t i = 0; i < local_V; ++i)
        apply_mask_element(row, i, vocab_offset, mask, mask_base, mask_bits);
}

// ---------------------------------------------------------------- per-rank (shard) host reference
struct ShardView { const float* logits; uint32_t local_V; uint32_t vocab_offset; };

inline void validate_shard(const ShardView& s) {
    if ((s.local_V && !s.logits) || uint64_t(s.vocab_offset) + s.local_V > kNoToken)
        throw std::invalid_argument("invalid sampler shard or reserved token id");
}

inline RowMax shard_row_max(const ShardView& s) noexcept {
    RowMax r{-std::numeric_limits<float>::infinity(), kNoToken, 0};
    for (uint32_t i = 0; i < s.local_V; ++i) {
        const float L = canon_logit(s.logits[i]);
        if (!live_logit(L)) continue;
        ++r.live;
        const uint32_t gid = s.vocab_offset + i;
        if (L > r.max || (L == r.max && gid < r.argmax)) { r.max = L; r.argmax = gid; }
    }
    return r;
}
inline RowMax merge_row_max(const RowMax& a, const RowMax& b) noexcept {
    RowMax r = a;
    r.live = a.live + b.live;
    if (b.argmax != kNoToken && (a.argmax == kNoToken || b.max > a.max || (b.max == a.max && b.argmax < a.argmax))) {
        r.max = b.max; r.argmax = b.argmax;
    }
    return r;
}

inline MassCount shard_mass_le(const ShardView& s, float gmax, float inv_temp, float min_p, uint64_t cut) noexcept {
    MassCount mc{0, 0, 0};
    for (uint32_t i = 0; i < s.local_V; ++i) {
        const float L = canon_logit(s.logits[i]);
        const uint32_t gid = s.vocab_offset + i;
        if (!kept_token(L, gid, gmax, inv_temp, min_p, cut)) continue;
        mc.mass += mass_q(rel_weight(L, gmax, inv_temp));
        mc.count += 1;
    }
    return mc;
}

inline ScoredTok shard_gumbel_best(const ShardView& s, float gmax, float inv_temp, float min_p, uint64_t cut,
                                   uint64_t seed, uint64_t abs_pos) noexcept {
    ScoredTok best{-std::numeric_limits<float>::infinity(), kNoToken};
    for (uint32_t i = 0; i < s.local_V; ++i) {
        const float L = canon_logit(s.logits[i]);
        const uint32_t gid = s.vocab_offset + i;
        if (!kept_token(L, gid, gmax, inv_temp, min_p, cut)) continue;
        const ScoredTok c{gumbel_score(L, gid, gmax, inv_temp, seed, abs_pos), gid};
        if (best.id == kNoToken || scored_better(c, best)) best = c;
    }
    return best;
}

inline std::vector<Cand> shard_local_topk(const ShardView& s, uint32_t k) {
    std::vector<std::pair<uint64_t, Cand>> v;
    v.reserve(s.local_V);
    for (uint32_t i = 0; i < s.local_V; ++i) {
        const float L = canon_logit(s.logits[i]);
        if (!live_logit(L)) continue;
        const uint32_t gid = s.vocab_offset + i;
        v.push_back({order_key(L, gid), Cand{L, gid}});
    }
    const size_t n = std::min<size_t>(k, v.size());
    std::partial_sort(v.begin(), v.begin() + ptrdiff_t(n), v.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Cand> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = v[i].second;
    return out;
}

// ---------------------------------------------------------------- shared host protocol
// Used verbatim by the CPU reference and (Wave-10B) the ModelGraph TP=1/2/4 callers.
inline void host_trim_candidates(std::vector<Cand>& all, uint32_t k_cand) {
    std::sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) {
        return order_key(a.logit, a.id) < order_key(b.logit, b.id);
    });
    if (all.size() > k_cand) all.resize(k_cand);
}

inline std::vector<Cand> host_merge_tp_candidates(const std::vector<std::vector<Cand>>& per_rank, uint32_t k_cand) {
    std::vector<Cand> all;
    for (const auto& r : per_rank) all.insert(all.end(), r.begin(), r.end());
    host_trim_candidates(all, k_cand);
    return all;
}

inline uint64_t top_p_target(uint64_t total_mass, float top_p) noexcept {
    const uint64_t t = uint64_t(double(total_mass) * double(top_p));
    return t == 0 ? 1 : t;
}

// Resolve the kept prefix from merged global top candidates. Returns false if the cut lies
// beyond the candidates (caller must bisect). On success *kept_n = prefix length (>= 1).
inline bool host_resolve_from_candidates(const std::vector<Cand>& merged, uint32_t n_live, uint64_t total_mass,
                                         float gmax, float inv_temp, const SamplingParams& p, uint32_t* kept_n) {
    if (merged.empty()) {
        *kept_n = 0;
        return false;
    }
    const uint32_t nc = uint32_t(merged.size());
    const bool complete = nc >= n_live;
    uint32_t best = 0xFFFFFFFFu;
    bool any_known = false;
    auto known = [&](uint32_t n) { any_known = true; best = std::min(best, n); };
    if (p.has_top_k()) {
        if (uint32_t(p.top_k) <= nc) known(uint32_t(p.top_k));
        else if (complete) known(nc);
    }
    if (p.has_top_p()) {
        const uint64_t target = top_p_target(total_mass, p.top_p);
        uint64_t cum = 0;
        uint32_t j = 0;
        for (; j < nc; ++j) { cum += mass_q(rel_weight(merged[j].logit, gmax, inv_temp)); if (cum >= target) break; }
        if (j < nc) known(j + 1);
        else if (complete) known(nc);
    }
    if (p.has_min_p()) {
        uint32_t j = 0;
        while (j < nc && rel_weight(merged[j].logit, gmax, inv_temp) >= p.min_p) ++j;
        if (j < nc || complete) known(j);
    }
    if (!p.has_top_k() && !p.has_top_p() && !p.has_min_p()) { if (!complete) return false; known(nc); }
    if (!any_known) return false;
    *kept_n = std::max<uint32_t>(best, 1);
    return true;
}

// Host-only search coordinates. Every valid ID fits below id_bits, so the
// removed zero bits cannot affect ordering. Device predicates still see full
// keys, including the unchanged kNoCut sentinel.
struct BisectionKeySpace {
    explicit BisectionKeySpace(uint32_t max_id = UINT32_MAX) noexcept
        : id_bits(std::bit_width(max_id)) {}
    int top_bit() const noexcept { return 31 + id_bits; }
    uint64_t expand(uint64_t k) const noexcept {
        if (id_bits == 32) return k;
        const uint64_t id_mask = (uint64_t{1} << id_bits) - 1;
        return ((k >> id_bits) << 32) | (k & id_mask);
    }
private:
    int id_bits;
};

// Exact cut by bisection over the composite key. `reduce(cut)` must return the
// cross-rank SUM of shard_mass_le(.., min_p, cut) (integer -> order-independent).
template <class ReduceFn>
inline uint64_t host_bisect_cut(ReduceFn&& reduce, const SamplingParams& p, uint64_t total_mass, uint32_t* iters,
                                BisectionKeySpace key_space = BisectionKeySpace{}) {
    const uint64_t target = top_p_target(total_mass, p.top_p);
    auto pred = [&](uint64_t c) {
        const MassCount mc = reduce(c);
        return (p.has_top_k() && mc.count >= uint32_t(p.top_k)) || (p.has_top_p() && mc.mass >= target);
    };
    uint32_t it = 1;
    if (!pred(kNoCut)) { if (iters) *iters = it; return kNoCut; }
    uint64_t res = 0;
    for (int b = key_space.top_bit(); b >= 0; --b) {
        const uint64_t mid = res | ((1ull << b) - 1ull);
        ++it;
        if (!pred(key_space.expand(mid))) res |= (1ull << b);
    }
    if (iters) *iters = it;
    return key_space.expand(res);
}

enum class SamplePath : uint32_t { Greedy, GumbelAll, MinPOnly, HostCandidates, Bisection, Empty };
struct SampleTrace { SamplePath path = SamplePath::Empty; uint32_t bisect_iters = 0; uint32_t kept_n = 0; };

// Full TP protocol over shards (already penalized/banned). Returns kNoToken if nothing is live.
inline uint32_t sample_tp_reference(const std::vector<ShardView>& shards, const SamplingParams& p, uint64_t abs_pos,
                                    uint32_t k_cand = kMaxCand, SampleTrace* trace = nullptr,
                                    bool force_bisection = false) {
    SampleTrace tr;
    if (const auto reason = validate_sampling_params(p); !reason.empty())
        throw std::invalid_argument(reason);
    uint64_t vocab = 0;
    for (const auto& s : shards) {
        validate_shard(s);
        vocab += s.local_V;
        if (vocab > kNoToken)
            throw std::overflow_error("sampler vocabulary exceeds live-count capacity");
        if (!p.is_greedy() && (p.has_top_p() || p.has_top_k()) && vocab > kMaxMassTokens)
            throw std::overflow_error("sampler vocabulary exceeds exact integer mass capacity");
    }
    RowMax gm{-std::numeric_limits<float>::infinity(), kNoToken, 0};
    for (const auto& s : shards) gm = merge_row_max(gm, shard_row_max(s));     // 4-12 B/rank
    if (gm.argmax == kNoToken) { if (trace) *trace = tr; return kNoToken; }
    if (p.is_greedy()) { tr.path = SamplePath::Greedy; if (trace) *trace = tr; return gm.argmax; }
    const float inv_temp = 1.0f / p.temperature;
    auto best_over = [&](float min_p, uint64_t cut) {
        ScoredTok b{-std::numeric_limits<float>::infinity(), kNoToken};
        for (const auto& s : shards) {                                           // 8 B/rank
            const ScoredTok c = shard_gumbel_best(s, gm.max, inv_temp, min_p, cut, p.seed, abs_pos);
            if (c.id != kNoToken && (b.id == kNoToken || scored_better(c, b))) b = c;
        }
        return b.id;
    };
    if (!p.has_top_k() && !p.has_top_p()) {
        tr.path = p.has_min_p() ? SamplePath::MinPOnly : SamplePath::GumbelAll;
        if (trace) *trace = tr;
        return best_over(p.min_p, kNoCut);
    }
    uint64_t total = 0;
    for (const auto& s : shards) total += shard_mass_le(s, gm.max, inv_temp, 0.0f, kNoCut).mass;
    const uint32_t kc = std::max<uint32_t>(1, std::min<uint32_t>(k_cand, kMaxCand));
    if (!force_bisection) {
        std::vector<std::vector<Cand>> per_rank;
        for (const auto& s : shards) per_rank.push_back(shard_local_topk(s, kc));   // <= 2 KiB/rank
        const std::vector<Cand> merged = host_merge_tp_candidates(per_rank, kc);
        uint32_t kept_n = 0;
        if (host_resolve_from_candidates(merged, gm.live, total, gm.max, inv_temp, p, &kept_n)) {
            ScoredTok b{-std::numeric_limits<float>::infinity(), kNoToken};
            for (uint32_t j = 0; j < kept_n; ++j) {
                const ScoredTok c{gumbel_score(merged[j].logit, merged[j].id, gm.max, inv_temp, p.seed, abs_pos), merged[j].id};
                if (b.id == kNoToken || scored_better(c, b)) b = c;
            }
            tr.path = SamplePath::HostCandidates;
            tr.kept_n = kept_n;
            if (trace) *trace = tr;
            return b.id;
        }
    }
    const float min_p = p.has_min_p() ? p.min_p : 0.0f;
    auto reduce = [&](uint64_t c) {
        MassCount acc{0, 0, 0};
        for (const auto& s : shards) { const MassCount m = shard_mass_le(s, gm.max, inv_temp, min_p, c); acc.mass += m.mass; acc.count += m.count; }
        return acc;
    };
    const uint64_t cut = host_bisect_cut(reduce, p, total, &tr.bisect_iters);
    tr.path = SamplePath::Bisection;
    tr.kept_n = reduce(cut).count;
    if (trace) *trace = tr;
    return best_over(min_p, cut);
}

inline std::vector<ShardView> split_shards(const float* row, uint32_t V, uint32_t tp) {
    if (!tp || (V && !row)) throw std::invalid_argument("invalid sampler shard partition");
    std::vector<ShardView> out;
    const uint32_t per = V / tp + (V % tp != 0);
    for (uint32_t r = 0; r < tp; ++r) {
        const uint32_t b = uint32_t(std::min<uint64_t>(V, uint64_t(r) * per));
        const uint32_t len = std::min(per, V - b);
        out.push_back(ShardView{b ? row + b : row, len, b});
    }
    return out;
}

inline uint32_t sample_cpu_reference(const float* row, uint32_t V, const SamplingParams& p, uint64_t abs_pos,
                                     uint32_t k_cand = kMaxCand, SampleTrace* trace = nullptr) {
    return sample_tp_reference(split_shards(row, V, 1), p, abs_pos, k_cand, trace);
}

// ---------------------------------------------------------------- speculative acceptance
// winners[j] = Gumbel-max target pick for verify row j (row j conditions on draft[0..j)).
// Accept draft j iff draft[j] == winners[j]; the bonus token is winners[n_accepted].
// Output equals spec=0 sampling bit-for-bit; P(accept at a node) = sum_{c in children} p~(c).
struct SpecChainResult { uint32_t n_accepted; uint32_t bonus; };
inline SpecChainResult spec_accept_gumbel_chain(const uint32_t* draft, uint32_t n_draft, const uint32_t* winners) noexcept {
    uint32_t a = 0;
    while (a < n_draft && draft[a] == winners[a]) ++a;
    return SpecChainResult{a, winners[a]};
}

// Tree: node 0 = root row (last committed token); node i>0 has parent[i] < i and token[i].
// winners[i] = pick for node i's verify row. Returns emitted tokens (accepted drafts + bonus)
// and the accepted node path. Among duplicate sibling tokens the lowest node index wins.
struct SpecTreeResult { std::vector<uint32_t> emitted; std::vector<uint32_t> nodes; };
inline SpecTreeResult spec_accept_gumbel_tree(const int32_t* parent, const uint32_t* token, uint32_t n_nodes,
                                              const uint32_t* winners) {
    SpecTreeResult r;
    if (!n_nodes) return r;
    uint32_t cur = 0;
    for (;;) {
        const uint32_t w = winners[cur];
        r.emitted.push_back(w);
        uint32_t next = 0;
        for (uint32_t i = cur + 1; i < n_nodes; ++i)
            if (parent[i] == int32_t(cur) && token[i] == w) { next = i; break; }
        if (next == 0) break;
        r.nodes.push_back(next);
        cur = next;
    }
    return r;
}

// ================================================================= SYCL kernels
#if defined(B70_SAMPLER_HAS_SYCL)
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

inline constexpr uint32_t kSamplerSG = 16;
inline constexpr uint32_t kSamplerWG = 256;

#define B70_SAMPLER_PROPS                                                       \
    auto get(syclex::properties_tag) const {                                    \
        return syclex::properties{intelex::grf_size<128>, syclex::sub_group_size<16>}; \
    }

// One sub-group (16 lanes) per row; in place on logits[M, local_V].
struct ApplyRepPenaltyAndBanKernel {
    float* logits; uint32_t local_V; uint32_t vocab_offset;
    const int32_t* hist; uint32_t hist_stride; const int32_t* hist_n; int32_t last_n;
    const int32_t* anc; uint32_t anc_stride; const int32_t* anc_n;
    const int32_t* banned; int32_t n_banned; float rep;
    B70_SAMPLER_PROPS
    static uint32_t row_count(const int32_t* counts, uint32_t m, uint32_t stride) {
        const uint32_t n = counts ? uint32_t(sycl::max(counts[m], 0)) : 0;
        // Zero stride broadcasts a common buffer, whose length is given by counts.
        return stride ? sycl::min(n, stride) : n;
    }
    int32_t tok_at(uint32_t m, size_t j, uint32_t h0, uint32_t win) const {
        return j < win ? hist[size_t(m) * hist_stride + size_t(h0 + j)] : anc[size_t(m) * anc_stride + size_t(j - win)];
    }
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t m = uint32_t(it.get_group(0));
        const uint32_t lane = uint32_t(it.get_local_id(0));
        float* row = logits + size_t(m) * local_V;
        if (rep != 1.0f && last_n != 0) {
            // Device counts cannot be checked by the host without synchronizing.
            // Bound them to their row's allocation before computing the window.
            const uint32_t hn = row_count(hist_n, m, hist_stride);
            const uint32_t win = last_n < 0 ? hn : sycl::min(hn, uint32_t(last_n));
            const uint32_t h0 = hn - win;
            const uint32_t an = row_count(anc_n, m, anc_stride);
            const size_t total = size_t(win) + an;
            for (size_t j = lane; j < total; j += kSamplerSG) {
                const int32_t t = tok_at(m, j, h0, win);
                if (t < 0) continue;
                bool dup = false;
                for (size_t k = 0; k < j && !dup; ++k) dup = tok_at(m, k, h0, win) == t;
                if (dup) continue;
                const int64_t li = int64_t(t) - int64_t(vocab_offset);
                if (li >= 0 && li < int64_t(local_V)) row[li] = apply_rep(row[li], rep);
            }
        }
        sycl::group_barrier(it.get_group());
        for (uint32_t j = lane; j < uint32_t(n_banned); j += kSamplerSG) {
            const int32_t t = banned[j];
            const int64_t li = int64_t(t) - int64_t(vocab_offset);
            if (li >= 0 && li < int64_t(local_V)) {
                // Duplicate bans have the same value. Atomic stores keep the
                // writes race-free with one pass even when every token is banned.
                sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::global_space> slot(row[li]);
                slot.store(-std::numeric_limits<float>::infinity());
            }
        }
    }
};

// Wave-15M: allowed-token mask, in place on logits[M, local_V]. One work-item per logit; `tiles`
// work-groups per row. mask_stride_words = 0 broadcasts one mask to every row.
struct ApplyAllowedMaskKernel {
    float* logits; uint32_t local_V; uint32_t vocab_offset; uint32_t tiles;
    const uint32_t* mask; uint32_t mask_stride_words; uint32_t mask_base; uint32_t mask_bits;
    B70_SAMPLER_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t block = it.get_group(0);
        const size_t m = block / tiles;
        const size_t i = (block % tiles) * kSamplerWG + it.get_local_id(0);
        if (i >= local_V) return;
        apply_mask_element(logits + m * local_V, i, vocab_offset, mask + m * mask_stride_words, mask_base, mask_bits);
    }
};

// Stage A0: per-row local max / argmax / live count (one WG per row).
struct RowMaxKernel {
    const float* logits; uint32_t local_V; uint32_t vocab_offset; RowMax* out;
    B70_SAMPLER_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t m = uint32_t(it.get_group(0));
        const uint32_t tid = uint32_t(it.get_local_id(0)), nt = uint32_t(it.get_local_range(0));
        const float* row = logits + size_t(m) * local_V;
        float best = -std::numeric_limits<float>::infinity();
        uint32_t bid = kNoToken, cnt = 0;
        for (size_t i = tid; i < local_V; i += nt) {
            const float L = canon_logit(row[i]);
            if (!live_logit(L)) continue;
            ++cnt;
            const uint32_t gid = vocab_offset + i;
            if (bid == kNoToken || L > best || (L == best && gid < bid)) { best = L; bid = gid; }
        }
        const auto g = it.get_group();
        const float gbest = sycl::reduce_over_group(g, best, sycl::maximum<float>());
        const uint32_t cand = (bid != kNoToken && best == gbest) ? bid : kNoToken;
        const uint32_t gid = sycl::reduce_over_group(g, cand, sycl::minimum<uint32_t>());
        const uint32_t gcnt = sycl::reduce_over_group(g, cnt, sycl::plus<uint32_t>());
        if (tid == 0) out[m] = RowMax{gbest, gid, gcnt};
    }
};

// Stage A/B: per-row integer mass + count of kept tokens and (optionally) the Gumbel-max
// winner among them. gmax = GLOBAL row max (after TP allreduce). cut == nullptr -> no cut.
struct SampleStatsAndGumbelKernel {
    const float* logits; uint32_t local_V; uint32_t vocab_offset;
    const float* gmax; float inv_temp; float min_p; const uint64_t* cut;
    uint64_t seed; const uint64_t* abs_pos; uint32_t do_gumbel;
    MassCount* out_mass; ScoredTok* out_best;
    B70_SAMPLER_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t m = uint32_t(it.get_group(0));
        const uint32_t tid = uint32_t(it.get_local_id(0)), nt = uint32_t(it.get_local_range(0));
        const float* row = logits + size_t(m) * local_V;
        const float gm = gmax[m];
        const uint64_t c = cut ? cut[m] : kNoCut;
        const uint64_t pos = do_gumbel ? abs_pos[m] : 0;
        uint64_t mass = 0; uint32_t cnt = 0;
        float bs = -std::numeric_limits<float>::infinity(); uint32_t bid = kNoToken;
        for (uint32_t i = tid; i < local_V; i += nt) {
            const float L = canon_logit(row[i]);
            const uint32_t id = vocab_offset + i;
            if (!kept_token(L, id, gm, inv_temp, min_p, c)) continue;
            mass += mass_q(rel_weight(L, gm, inv_temp));
            ++cnt;
            if (do_gumbel) {
                const float s = gumbel_score(L, id, gm, inv_temp, seed, pos);
                if (bid == kNoToken || scored_better(s, id, bs, bid)) { bs = s; bid = id; }
            }
        }
        const auto g = it.get_group();
        const uint64_t gmass = sycl::reduce_over_group(g, mass, sycl::plus<uint64_t>());
        const uint32_t gcnt = sycl::reduce_over_group(g, cnt, sycl::plus<uint32_t>());
        if (do_gumbel) {
            const float gbs = sycl::reduce_over_group(g, bs, sycl::maximum<float>());
            const uint32_t cand = (bid != kNoToken && bs == gbs) ? bid : kNoToken;
            const uint32_t gid = sycl::reduce_over_group(g, cand, sycl::minimum<uint32_t>());
            if (tid == 0) out_best[m] = ScoredTok{gbs, gid};
        }
        if (tid == 0) out_mass[m] = MassCount{gmass, gcnt, 0};
    }
};

// Stage C: per-row local top-K (K <= 256) by composite key, sorted, as (logit, global_id).
// Each work-group selects up to 256 keys from one tile. Losing keys cannot
// re-enter the top K in a later merge. The composite key includes the global
// token ID, so tiles can be compacted in any order, including for tied logits.
inline constexpr uint32_t kTopKItems = 16;
inline constexpr uint32_t kTopKTile = kSamplerWG * kTopKItems;
using TopKScratch = sycl::accessor<uint64_t, 1, sycl::access_mode::read_write>;

template<bool FromLogits, bool Final>
struct LocalTopKKernel {
    const float* logits;
    uint32_t n, vocab_offset, k, keep, tiles;
    size_t src, dst;
    TopKScratch scratch;
    Cand* out; uint32_t* out_n;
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

    B70_SAMPLER_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto g = it.get_group();
        const uint32_t tid = uint32_t(it.get_local_id(0));
        const size_t block = it.get_group(0);
        const size_t m = block / tiles;
        const size_t start = (block % tiles) * kTopKTile;
        uint64_t keys[kTopKItems];
        uint32_t live = 0;
        for (uint32_t j = 0; j < kTopKItems; ++j) {
            const size_t i = start + tid + j * kSamplerWG;
            uint64_t key = kNoCut;
            if (i < n) {
                if constexpr (FromLogits) {
                    const float value = canon_logit(logits[m * n + i]);
                    if (live_logit(value)) key = order_key(value, vocab_offset + uint32_t(i));
                } else {
                    key = scratch[src + m * n + i];
                }
            }
            keys[j] = key;
            live += key != kNoCut;
        }
        live = sycl::reduce_over_group(g, live, sycl::plus<uint32_t>());
        const uint32_t take = sycl::min(keep, live);
        uint64_t cut = kNoCut;
        if (live > take && take) {
            // A monotone linear binning often confines the final decision to
            // a handful of keys. Check the actual bin size before taking this
            // path. Skewed rows and extreme ranges use the exact radix path.
            float low = std::numeric_limits<float>::infinity();
            float high = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < kTopKItems; ++j) {
                if (keys[j] == kNoCut) continue;
                const float value = key_logit(keys[j]);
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
                for (uint32_t j = 0; j < kTopKItems; ++j)
                    preceding += keys[j] != kNoCut && keys[j] <= pivot;
                if (sycl::reduce_over_group(g, preceding, sycl::plus<uint32_t>()) == take)
                    cut = pivot;
            }
            const float extent = high - low;
            const float scale = extent > 0.0f ? 255.0f / extent : 0.0f;
            if (finite_f(scale) && scale > 0.0f) {
                auto bin = [&](uint64_t key) {
                    return uint32_t(sycl::min(255.0f, (high - key_logit(key)) * scale));
                };
                hist[tid] = 0;
                sycl::group_barrier(g);
                for (uint32_t j = 0; j < kTopKItems; ++j) {
                    if (keys[j] == kNoCut) continue;
                    increment_bin(bin(keys[j]));
                }
                const auto bucket = locate_bucket(g, tid, take);
                if (bucket.count <= kMaxCand) {
                    uint32_t matches = 0;
                    for (uint32_t j = 0; j < kTopKItems; ++j)
                        matches += keys[j] != kNoCut && bin(keys[j]) == bucket.digit;
                    uint32_t slot = sycl::exclusive_scan_over_group(g, matches, sycl::plus<uint32_t>());
                    for (uint32_t j = 0; j < kTopKItems; ++j)
                        if (keys[j] != kNoCut && bin(keys[j]) == bucket.digit) selected[slot++] = keys[j];
                    sycl::group_barrier(g);
                    uint64_t pivot = kNoCut;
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
            if (cut == kNoCut) {
                uint64_t prefix = 0, mask = 0;
                uint32_t rank = take;
                for (int shift = 56; shift >= 0; shift -= 8) {
                    hist[tid] = 0;
                    sycl::group_barrier(g);
                    for (uint32_t j = 0; j < kTopKItems; ++j) {
                        const uint64_t key = keys[j];
                        if (key != kNoCut && (key & mask) == prefix) {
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
        for (uint32_t j = 0; j < kTopKItems; ++j)
            count += keys[j] != kNoCut && keys[j] <= cut;
        uint32_t slot = sycl::exclusive_scan_over_group(g, count, sycl::plus<uint32_t>());
        for (uint32_t j = 0; j < kTopKItems && take; ++j) {
            if (keys[j] != kNoCut && keys[j] <= cut) {
                if constexpr (Final) selected[slot++] = keys[j];
                else scratch[dst + block * keep + slot++] = keys[j];
            }
        }
        if constexpr (Final) {
            if (tid >= take) selected[tid] = kNoCut;
            sycl::group_barrier(g);
            // Shuffle within SIMD16. Only exchanges crossing subgroups use SLM.
            uint64_t key = selected[tid];
            const auto sg = it.get_sub_group();
            for (uint32_t width = 2; width <= kSamplerWG; width *= 2) {
                for (uint32_t stride = width / 2; stride; stride /= 2) {
                    uint64_t other;
                    if (stride < kSamplerSG) {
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
            if (tid < take) out[m * k + tid] = Cand{key_logit(key), uint32_t(key)};
            if (tid == 0) out_n[m] = take;
        } else if (tid >= take && tid < keep) {
            scratch[dst + block * keep + tid] = kNoCut;
        }
    }
};

// Wave-20D (#288): gather up to ARCANE_SPARSE_MASK_MAX allowed FP32 logits per row.
struct SparseMaskGatherKernel {
    const float* logits;
    const uint32_t* flat_idx;
    float* out;
    uint32_t count;
    B70_SAMPLER_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const size_t k = it.get_global_linear_id();
        if (k < count) out[k] = logits[flat_idx[k]];
    }
};
#undef B70_SAMPLER_PROPS

// ---- launchers (all rows in one launch)
inline void validate_sampler_launch(const sycl::queue& q, const float* logits, uint32_t M,
                                    uint32_t local_V, uint32_t vocab_offset) {
    if (!q.is_in_order() || !M || !logits)
        throw std::invalid_argument("sampler requires an in-order queue, positive row count and logits");
    validate_shard({logits, local_V, vocab_offset});
    validate_sampler_extent(M, local_V, sizeof(float));
    validate_sampler_extent(M, kSamplerWG, 1);
}

inline sycl::event launch_apply_rep_penalty_and_ban(sycl::queue& q, float* logits, uint32_t M, uint32_t local_V, uint32_t vocab_offset,
        const int32_t* hist, uint32_t hist_stride, const int32_t* hist_n, int32_t last_n,
        const int32_t* anc, uint32_t anc_stride, const int32_t* anc_n,
        const int32_t* banned, int32_t n_banned, float rep) {
    validate_sampler_launch(q, logits, M, local_V, vocab_offset);
    if (last_n < -1 || !finite_f(rep) || rep <= 0.0f || n_banned < 0 || (n_banned && !banned))
        throw std::invalid_argument("invalid sampler penalty arguments");
    if (rep != 1.0f && last_n != 0) {
        if ((hist_n && !hist) || (anc_n && !anc))
            throw std::invalid_argument("missing sampler penalty inputs");
        validate_sampler_extent(M, hist_stride, sizeof(int32_t));
        validate_sampler_extent(M, anc_stride, sizeof(int32_t));
    }
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(M) * kSamplerSG), sycl::range<1>(kSamplerSG)),
        ApplyRepPenaltyAndBanKernel{logits, local_V, vocab_offset, hist, hist_stride, hist_n, last_n,
                                    anc, anc_stride, anc_n, banned, n_banned, rep});
}
// Wave-15M: device-resident mask (row m uses mask + m * mask_stride_words). Call before sample_rows_tp.
inline sycl::event launch_apply_allowed_mask(sycl::queue& q, float* logits, uint32_t M, uint32_t local_V,
                                             uint32_t vocab_offset, const uint32_t* mask, uint32_t mask_stride_words,
                                             uint32_t mask_base, uint32_t mask_bits) {
    validate_sampler_launch(q, logits, M, local_V, vocab_offset);
    if (!mask || (mask_stride_words && mask_stride_words < mask_words(mask_bits)))
        throw std::invalid_argument("invalid sampler mask arguments");
    validate_sampler_extent(M, mask_stride_words, sizeof(uint32_t));
    const uint32_t tiles = local_V ? 1u + (local_V - 1u) / kSamplerWG : 1u;
    validate_sampler_extent(M, tiles, size_t(kSamplerWG));
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(M) * tiles * kSamplerWG), sycl::range<1>(kSamplerWG)),
        ApplyAllowedMaskKernel{logits, local_V, vocab_offset, tiles, mask, mask_stride_words, mask_base, mask_bits});
}
inline sycl::event launch_row_max(sycl::queue& q, const float* logits, uint32_t M, uint32_t local_V, uint32_t vocab_offset, RowMax* out) {
    validate_sampler_launch(q, logits, M, local_V, vocab_offset);
    if (!out) throw std::invalid_argument("missing sampler row maximum output");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(M) * kSamplerWG), sycl::range<1>(kSamplerWG)),
                          RowMaxKernel{logits, local_V, vocab_offset, out});
}
inline sycl::event launch_sample_stats_gumbel(sycl::queue& q, const float* logits, uint32_t M, uint32_t local_V, uint32_t vocab_offset,
        const float* gmax, float inv_temp, float min_p, const uint64_t* cut, uint64_t seed, const uint64_t* abs_pos,
        bool do_gumbel, MassCount* out_mass, ScoredTok* out_best) {
    validate_sampler_launch(q, logits, M, local_V, vocab_offset);
    if (!gmax || !out_mass || (do_gumbel && (!abs_pos || !out_best)) ||
        !finite_f(inv_temp) || inv_temp <= 0.0f || !finite_f(min_p) || min_p < 0.0f || min_p >= 1.0f)
        throw std::invalid_argument("invalid sampler statistics arguments");
    if (local_V > kMaxMassTokens)
        throw std::overflow_error("sampler shard exceeds exact integer mass capacity");
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(M) * kSamplerWG), sycl::range<1>(kSamplerWG)),
        SampleStatsAndGumbelKernel{logits, local_V, vocab_offset, gmax, inv_temp, min_p, cut, seed, abs_pos,
                                   do_gumbel ? 1u : 0u, out_mass, out_best});
}
inline sycl::event launch_local_topk(sycl::queue& q, const float* logits, uint32_t M, uint32_t local_V, uint32_t vocab_offset,
                                     uint32_t k, Cand* out, uint32_t* out_n) {
    validate_sampler_launch(q, logits, M, local_V, vocab_offset);
    validate_sampler_extent(M, k, sizeof(Cand));
    if (!out_n || (k && !out)) throw std::invalid_argument("missing sampler top-k output");
    const uint32_t keep = std::min(k, kMaxCand);
    auto tile_count = [](uint32_t n) { return n ? 1u + (n - 1) / kTopKTile : 1u; };
    uint32_t n = local_V, tiles = tile_count(n);
    // A range-only buffer is owned by the SYCL command graph until the last
    // dependent command completes. It has no host writeback or shared state.
    validate_sampler_extent(M, tiles * kSamplerWG, 1);
    validate_sampler_extent(M, tiles * keep, 2 * sizeof(uint64_t));
    const size_t block_words = tiles > 1 ? size_t(M) * tiles * keep : 0;
    sycl::buffer<uint64_t, 1> workspace(sycl::range<1>(std::max<size_t>(1, 2 * block_words)));
    size_t src = 0, dst = block_words;
    auto launch = [&]<bool First, bool Final>() {
        return q.submit([&](sycl::handler& h) {
            TopKScratch scratch(workspace, h);
            sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(259), h);
            sycl::local_accessor<uint64_t, 1> selected(sycl::range<1>(kMaxCand), h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(size_t(M) * tiles * kSamplerWG),
                                            sycl::range<1>(kSamplerWG)),
                LocalTopKKernel<First, Final>{logits, n, vocab_offset, k, keep, tiles, src, dst,
                                              scratch, out, out_n, hist, selected});
        });
    };
    if (!keep || tiles == 1) {
        tiles = 1;
        return launch.template operator()<true, true>();
    }
    launch.template operator()<true, false>();
    for (;;) {
        n = tiles * keep;
        tiles = tile_count(n);
        std::swap(src, dst);
        if (tiles == 1) return launch.template operator()<false, true>();
        launch.template operator()<false, false>();
    }
}
// ---- Wave-10B ModelGraph helper: sample M rows of vocab-sharded (TP=1/2/4) logits.
// Each rank's logits are row-major [M][local_V] with local_V contiguous ids from vocab_offset.
// Host traffic per row per rank: RowMax (12 B) + MassCount (16 B) + <= kMaxCand Cand (2 KiB) or
// ScoredTok (8 B); a bisection fallback adds 16 B per probe. Penalty/bans are applied IN PLACE.
// rows_hist[m] = tokens seen by row m in order (history, then that row's draft ancestors); the last
// repetition_last_n of them are penalized, matching the spec=0 window at that row's position.
// out[m] = sampled id, or kNoToken if the row has no live logit.
struct RankLogits { sycl::queue* q; float* logits; uint32_t local_V; uint32_t vocab_offset; };

inline void launch_sparse_mask_gather(sycl::queue& q, const float* logits, const uint32_t* flat_idx,
                                      float* out, uint32_t count) {
#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
    if (!q.is_in_order() || !logits || !flat_idx || !out)
        throw std::invalid_argument("sparse mask gather requires an in-order queue and non-null buffers");
    if (!count) return;
    const size_t global = ((size_t(count) + 63u) / 64u) * 64u;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(64)),
                   SparseMaskGatherKernel{logits, flat_idx, out, count});
#else
    (void)q; (void)logits; (void)flat_idx; (void)out;
    if (count) throw std::logic_error("launch_sparse_mask_gather requires SYCL");
#endif
}

template <class T>
struct SamplerDevBuf {
    sycl::queue* q = nullptr; T* p = nullptr;
    SamplerDevBuf(sycl::queue& qq, size_t n) : q(&qq), p(sycl::malloc_device<T>(std::max<size_t>(1, n), qq)) {
        if (!p) throw std::bad_alloc();
    }
    ~SamplerDevBuf() { if (p) sycl::free(p, *q); }
    SamplerDevBuf(const SamplerDevBuf&) = delete;
    SamplerDevBuf& operator=(const SamplerDevBuf&) = delete;
};

// Wave-10C: grow-only device scratch for sample_rows_tp, one RankScratch per rank queue, so steady-state
// sampled decode does no sycl::malloc_device / sycl::free. A buffer grows (queue drained first, then the old
// block freed) only when a call needs more elements than it holds; buffers are never shrunk. Each RankScratch
// holds a copy of its queue (a reference-counted handle), so its context outlives the buffers whatever order
// the owner's members are destroyed in; teardown drains the queue (exceptions swallowed) before freeing.
template <class T>
struct SamplerGrowBuf {
    T* p = nullptr;
    size_t cap = 0;
    T* get(sycl::queue& q, size_t n) {
        n = std::max<size_t>(1, n);
        if (n <= cap) return p;
        constexpr size_t kMaxElems = std::min<size_t>((std::numeric_limits<size_t>::max() >> 1) + 1u,
                                                      std::numeric_limits<size_t>::max() / sizeof(T));
        if (n > kMaxElems) throw std::bad_alloc();
        const size_t want = std::bit_ceil(n);
        if (want > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
        if (p) {
            q.wait();
            sycl::free(p, q);
            p = nullptr;
            cap = 0;
        }
        p = sycl::malloc_device<T>(want, q);
        if (!p) throw std::bad_alloc();
        cap = want;
        return p;
    }
    void release(sycl::queue& q) noexcept {
        if (p) {
            try { sycl::free(p, q); } catch (...) {}
        }
        p = nullptr;
        cap = 0;
    }
};

struct RankScratch {
    explicit RankScratch(const sycl::queue& qq) : q(qq) {}
    ~RankScratch() {
        try { q.wait(); } catch (...) {}
        hist.release(q); hn.release(q); ban.release(q); rm.release(q); gmax.release(q); cut.release(q);
        pos.release(q); mass.release(q); best.release(q); cand.release(q); cand_n.release(q);
        d_mask.release(q);
        d_sparse_idx.release(q); d_sparse_val.release(q);
    }
    RankScratch(const RankScratch&) = delete;
    RankScratch& operator=(const RankScratch&) = delete;
    size_t device_bytes() const noexcept {
        return hist.cap * sizeof(int32_t) + hn.cap * sizeof(int32_t) + ban.cap * sizeof(int32_t) +
               rm.cap * sizeof(RowMax) + gmax.cap * sizeof(float) + cut.cap * sizeof(uint64_t) +
               pos.cap * sizeof(uint64_t) + mass.cap * sizeof(MassCount) + best.cap * sizeof(ScoredTok) +
               cand.cap * sizeof(Cand) + (cand_n.cap + d_mask.cap + d_sparse_idx.cap) * sizeof(uint32_t) +
               d_sparse_val.cap * sizeof(float);
    }
    sycl::queue q;
    SamplerGrowBuf<int32_t> hist, hn, ban;
    SamplerGrowBuf<RowMax> rm;
    SamplerGrowBuf<float> gmax, d_sparse_val;
    SamplerGrowBuf<uint64_t> cut, pos;
    SamplerGrowBuf<MassCount> mass;
    SamplerGrowBuf<ScoredTok> best;
    SamplerGrowBuf<Cand> cand;
    SamplerGrowBuf<uint32_t> cand_n, d_mask, d_sparse_idx;
};

// Per-owner (e.g. per ModelGraph) scratch: rank i's buffers live on ranks[i]'s queue. sample_rows_tp holds mu
// for the whole call, so concurrent callers sharing one SamplerScratch serialize instead of racing.
struct SamplerScratch {
    // Host staging shares the device pool's lock and drain guards. Resize to
    // the actual row count on each call, reusing storage across decode steps.
    struct Host {
        struct SparseItem {
            uint32_t rank, gid, val_pos;
            float val;
            bool rep_seen;
        };
        std::vector<int32_t> hn, hist;
        std::vector<RowMax> rm, gm;
        std::vector<float> gmax;
        std::vector<ScoredTok> best;
        std::vector<uint64_t> total;
        std::vector<Cand> cand, merged;
        std::vector<uint32_t> cand_n;
        std::vector<MassCount> mc, part;

        // Unresolved batch-bisection buffers (Issue #394).
        std::vector<uint64_t> bisect_cuts, bisect_targets, bisect_res;
        std::vector<MassCount> bisect_acc;
        std::vector<uint8_t> needs_bisect, bisect_active;

        // Sparse constrained-mask staging (Issue #288).
        std::vector<SparseItem> sparse_items;
        std::vector<size_t> sparse_row_end;
        std::vector<std::vector<uint32_t>> sparse_idx;
        std::vector<std::vector<float>> sparse_val;
        std::vector<ShardView> sparse_shards;

        // PromptLookup batches greedy rows, but samples penalized or
        // stochastic rows one at a time (including their accepted ancestors).
        void reserve_lookup(size_t ranks, size_t rows, size_t history) {
            rm.reserve(ranks * rows);
            gm.reserve(rows);
            hn.reserve(1);
            hist.reserve(history);
            gmax.reserve(1);
            best.reserve(ranks);
            total.reserve(1);
            cand.reserve(ranks * kMaxCand);
            merged.reserve(ranks * kMaxCand);
            cand_n.reserve(ranks);
            mc.reserve(ranks);
            part.reserve(ranks);
            needs_bisect.reserve(rows);
        }
    } host;
    std::mutex mu;
    std::vector<std::unique_ptr<RankScratch>> ranks;
    uint32_t mask_words = 0;  // stride of the incoming global mask before any rank-local slicing
    // Caller holds mu. A different queue at index i replaces that rank's scratch (old one drained and freed).
    RankScratch& rank(size_t i, const sycl::queue& q) {
        if (ranks.size() <= i) ranks.resize(i + 1);
        if (!ranks[i] || ranks[i]->q != q) {
            ranks[i].reset();
            ranks[i] = std::make_unique<RankScratch>(q);
        }
        return *ranks[i];
    }
    void release() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        ranks.clear();
        host = {};
        mask_words = 0;
    }
    size_t device_bytes() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        size_t b = 0;
        for (const auto& r : ranks) if (r) b += r->device_bytes();
        return b;
    }
};

// Default-on (Wave-18B / #392 / PR #393, +3.28% verified on 4x Qwen4 k=32 ABBA):
// cap per-shard local candidate extraction/readback at min(top_k, kMaxCand).
inline bool tp_bound_topk_candidates_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_BOUND_TOPK_CANDIDATES");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// Default-on (Wave-18B / #394, 2.61x high-entropy speedup / -62.1% p95):
// batch contiguous unresolved verifier rows in TP exact top-p bisection probes.
inline bool tp_batch_bisect_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_BATCH_BISECT");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// Default-on (Wave-18E / #398 / PR #399): skip unused high token-ID bits in
// exact TP fallback bisection (e.g. 65 -> 51 probe rounds for Qwen4's 151,936 vocab).
inline bool tp_narrow_bisect_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("ARCANE_TP_NARROW_BISECT");
        return !value || !value[0] ||
               (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
    }();
    return on;
}

// Default-on (Wave-20D / #288): exact sparse logit gather for small allowed-token
// bitsets on real LLM vocabularies. Set ARCANE_SPARSE_MASK_MAX=0 to force dense masking.
inline uint32_t sparse_mask_max() noexcept {
    const char* value = std::getenv("ARCANE_SPARSE_MASK_MAX");
    if (!value || !value[0]) return 256u;
    if (std::strcmp(value, "false") == 0 || std::strcmp(value, "off") == 0) return 0u;
    char* end = nullptr;
    const long v = std::strtol(value, &end, 10);
    if (!end || *end != '\0' || v <= 0) return 0u;
    return v > 1024 ? 1024u : uint32_t(v);
}

inline void sample_rows_tp(const std::vector<RankLogits>& ranks, uint32_t M, const SamplingParams& p,
                           const uint64_t* abs_pos, const std::vector<std::vector<int32_t>>& rows_hist,
                           uint32_t* out, SamplerScratch* scratch = nullptr, const AllowedMaskRows* masks = nullptr) {
    if (const auto reason = validate_sampling_params(p); !reason.empty()) throw std::invalid_argument(reason);
    if (ranks.empty() || !M || !out || !abs_pos || rows_hist.size() < M)
        throw std::invalid_argument("sample_rows_tp: bad arguments");
    uint64_t vocab = 0;
    for (const auto& r : ranks) {
        if (!r.q || !r.logits) throw std::invalid_argument("sample_rows_tp: missing rank logits");
        if (!r.q->is_in_order()) throw std::invalid_argument("sample_rows_tp: requires in-order queues");
        validate_shard({r.logits, r.local_V, r.vocab_offset});
        validate_sampler_extent(M, r.local_V, sizeof(float));
        vocab += r.local_V;
    }
    if (vocab > kNoToken) throw std::overflow_error("sampler vocabulary exceeds live-count capacity");
    if (!p.is_greedy() && (p.has_top_p() || p.has_top_k()) && vocab > kMaxMassTokens)
        throw std::overflow_error("sampler vocabulary exceeds exact integer mass capacity");
    const size_t R = ranks.size();
    // Device scratch: the caller's persistent grow-only pool, or a call-local one (freed on return after a drain).
    // Declared before every DrainOnException so the buffers outlive the drains.
    SamplerScratch local_scratch;
    SamplerScratch& pool = scratch ? *scratch : local_scratch;
    std::unique_lock<std::mutex> pool_lock(pool.mu);
    for (size_t i = 0; i < R; ++i) pool.rank(i, *ranks[i].q);
    const auto& sc = pool.ranks;
    auto& host = pool.host;
    // Declare after the buffers used by each submission group so they outlive the drain.
    struct DrainOnException {
        const std::vector<RankLogits>& ranks;
        int initial_exceptions = std::uncaught_exceptions();
        ~DrainOnException() {
            if (std::uncaught_exceptions() > initial_exceptions) {
                for (const auto& rank : ranks) {
                    try { rank.q->wait(); } catch (...) {}
                }
            }
        }
    };

    // The mask upload, penalties and global row max share the same in-order
    // queues and scratch lock. No extra wait, even on the greedy path. Drain
    // pending reads of the borrowed host rows on any exceptional exit.
    const bool has_ban = p.banned_tokens && p.n_banned > 0;
    DrainOnException mask_drain{ranks};
    if (masks) {
        masks->validate(M);
        const uint32_t sp_max = sparse_mask_max();
        if (sp_max > 0 && vocab > std::max<uint64_t>(uint64_t(sp_max) * 16u, 4095u)) {
            bool all_sparse = true;
            for (const auto& r : ranks) {
                if (r.local_V > 0 && uint64_t(M) * r.local_V > UINT32_MAX) { all_sparse = false; break; }
            }
            if (all_sparse) {
                host.sparse_idx.resize(R);
                host.sparse_val.resize(R);
                for (size_t i = 0; i < R; ++i) host.sparse_idx[i].clear();
                host.sparse_items.clear();
                host.sparse_row_end.resize(M);
                const uint32_t active_words = mask_words(masks->bits);
                for (uint32_t m = 0; m < M && all_sparse; ++m) {
                    const auto row_words = masks->words.subspan(size_t(m) * masks->stride, active_words);
                    uint32_t row_allowed = 0;
                    for (size_t i = 0; i < R && all_sparse; ++i) {
                        const auto& r = ranks[i];
                        const uint64_t end64 = std::min<uint64_t>(uint64_t(r.vocab_offset) + r.local_V, masks->bits);
                        if (end64 <= r.vocab_offset) continue;
                        const uint32_t lo = r.vocab_offset, hi = uint32_t(end64);
                        const uint32_t w0 = lo >> 5u, w1 = (hi - 1u) >> 5u;
                        for (uint32_t wi = w0; wi <= w1; ++wi) {
                            uint32_t word = row_words[wi];
                            if (wi == w0) word &= (~0u << (lo & 31u));
                            if (wi == w1) {
                                const uint32_t keep_bits = ((hi - 1u) & 31u) + 1u;
                                if (keep_bits < 32u) word &= ((1u << keep_bits) - 1u);
                            }
                            while (word) {
                                const uint32_t b = uint32_t(std::countr_zero(word));
                                word &= (word - 1u);
                                if (row_allowed >= sp_max) { all_sparse = false; break; }
                                ++row_allowed;
                                const uint32_t gid = (wi << 5u) + b;
                                const uint32_t vpos = uint32_t(host.sparse_idx[i].size());
                                host.sparse_idx[i].push_back(uint32_t(m * uint64_t(r.local_V) + (gid - r.vocab_offset)));
                                host.sparse_items.push_back({uint32_t(i), gid, vpos, 0.0f, false});
                            }
                            if (!all_sparse) break;
                        }
                    }
                    host.sparse_row_end[m] = host.sparse_items.size();
                }
            }
            if (all_sparse) {
                {
                    DrainOnException sparse_drain{ranks};
                    for (size_t i = 0; i < R; ++i) {
                        if (host.sparse_idx[i].empty()) continue;
                        const auto& r = ranks[i];
                        const uint32_t cnt = uint32_t(host.sparse_idx[i].size());
                        host.sparse_val[i].resize(cnt);
                        uint32_t* d_idx = sc[i]->d_sparse_idx.get(*r.q, cnt);
                        float* d_val = sc[i]->d_sparse_val.get(*r.q, cnt);
                        r.q->memcpy(d_idx, host.sparse_idx[i].data(), size_t(cnt) * sizeof(uint32_t));
                        launch_sparse_mask_gather(*r.q, r.logits, d_idx, d_val, cnt);
                        r.q->memcpy(host.sparse_val[i].data(), d_val, size_t(cnt) * sizeof(float));
                    }
                    for (size_t i = 0; i < R; ++i) ranks[i].q->wait_and_throw();
                }
                auto by_gid = [](const SamplerScratch::Host::SparseItem& a, const SamplerScratch::Host::SparseItem& b) {
                    return a.gid < b.gid;
                };
                size_t row_b0 = 0;
                for (uint32_t m = 0; m < M; ++m) {
                    const size_t row_b1 = host.sparse_row_end[m];
                    auto items_begin = host.sparse_items.begin() + ptrdiff_t(row_b0);
                    auto items_end = host.sparse_items.begin() + ptrdiff_t(row_b1);
                    row_b0 = row_b1;
                    for (auto it = items_begin; it != items_end; ++it)
                        it->val = host.sparse_val[it->rank][it->val_pos];
                    if (p.has_rep() || has_ban) std::sort(items_begin, items_end, by_gid);
                    if (p.has_rep() && p.repetition_last_n != 0) {
                        const auto& h = rows_hist[m];
                        const size_t win = p.repetition_last_n < 0 ? h.size() : std::min<size_t>(h.size(), size_t(p.repetition_last_n));
                        const size_t h0 = h.size() - win;
                        for (size_t j = h0; j < h.size(); ++j) {
                            const int32_t t = h[j];
                            if (t < 0) continue;
                            SamplerScratch::Host::SparseItem key{};
                            key.gid = uint32_t(t);
                            auto eq = std::equal_range(items_begin, items_end, key, by_gid);
                            for (auto it = eq.first; it != eq.second; ++it) {
                                if (!it->rep_seen) {
                                    it->rep_seen = true;
                                    it->val = apply_rep(it->val, p.repetition_penalty);
                                }
                            }
                        }
                    }
                    if (has_ban) {
                        for (int32_t j = 0; j < p.n_banned; ++j) {
                            const int32_t t = p.banned_tokens[j];
                            if (t < 0) continue;
                            SamplerScratch::Host::SparseItem key{};
                            key.gid = uint32_t(t);
                            auto eq = std::equal_range(items_begin, items_end, key, by_gid);
                            for (auto it = eq.first; it != eq.second; ++it)
                                it->val = -std::numeric_limits<float>::infinity();
                        }
                    }
                    host.sparse_shards.clear();
                    for (auto it = items_begin; it != items_end; ++it)
                        host.sparse_shards.push_back(ShardView{&it->val, 1, it->gid});
                    const uint32_t tok = host.sparse_shards.empty() ? kNoToken
                                                                    : sample_tp_reference(host.sparse_shards, p, abs_pos[m]);
                    if (m == 0) check_masked_token(tok);
                    out[m] = tok;
                }
                return;
            }
        }
        pool.mask_words = masks->stride;
        const size_t count = size_t(M) * pool.mask_words;
        // Experimental A/B only; leave unmasked, TP1 and multirow paths unchanged.
        static const bool rank_local_mask = [] {
            const char* v = std::getenv("ARCANE_JSON_MASK_RANK_LOCAL");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        const bool try_slice = M == 1 && R > 1 && rank_local_mask;
        for (size_t i = 0; i < R; ++i) {
            const auto& r = ranks[i];
            MaskWordSlice slice;
            if (try_slice)
                slice = single_row_mask_slice(masks->words, masks->bits, r.vocab_offset, r.local_V);
            const auto words = slice.words.empty() ? masks->words.first(count) : slice.words;
            const uint32_t stride = slice.words.empty() ? pool.mask_words : uint32_t(slice.words.size());
            const uint32_t bits = slice.words.empty() ? masks->bits : slice.bits;
            uint32_t* d_mask = sc[i]->d_mask.get(*r.q, words.size());
            r.q->memcpy(d_mask, words.data(), words.size_bytes());
            launch_apply_allowed_mask(*r.q, r.logits, M, r.local_V, r.vocab_offset,
                                      d_mask, stride, slice.base, bits);
        }
    }

    // 1) repetition penalty + bans (in place, every rank).
    if (p.has_rep() || has_ban) {
        uint32_t stride = 1;
        auto& hn = host.hn;
        hn.resize(M);
        for (uint32_t m = 0; m < M; ++m) {
            const size_t sz = rows_hist[m].size();
            const size_t win = p.repetition_last_n < 0 ? sz : std::min<size_t>(sz, size_t(p.repetition_last_n));
            hn[m] = int32_t(win);
            stride = std::max<uint32_t>(stride, uint32_t(win));
        }
        auto& hist = host.hist;
        hist.assign(size_t(M) * stride, -1);
        for (uint32_t m = 0; m < M; ++m) {
            const auto& h = rows_hist[m];
            std::copy(h.end() - hn[m], h.end(), hist.begin() + size_t(m) * stride);
        }
        // Default-on (Wave-18A / #370, +1.03% verified on 4x Qwen4 seeded ABBA):
        // defer rep-penalty/ban queue drains until the row-max wait. Set
        // ARCANE_TP_DEFER_PENALTY_WAIT=0 (or false) to opt out. Host staging stays
        // live under pool_lock; mask_drain covers exceptional exits.
        static const bool defer_penalty_wait = [] {
            const char* value = std::getenv("ARCANE_TP_DEFER_PENALTY_WAIT");
            return !value || !value[0] ||
                   (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0);
        }();
        for (size_t i = 0; i < R; ++i) {
            const auto& r = ranks[i];
            int32_t* d_hist = sc[i]->hist.get(*r.q, hist.size());
            int32_t* d_hn = sc[i]->hn.get(*r.q, M);
            int32_t* d_ban = sc[i]->ban.get(*r.q, has_ban ? size_t(p.n_banned) : 1);
            DrainOnException drain{ranks};
            r.q->memcpy(d_hist, hist.data(), hist.size() * sizeof(int32_t));
            r.q->memcpy(d_hn, hn.data(), hn.size() * sizeof(int32_t));
            if (has_ban) r.q->memcpy(d_ban, p.banned_tokens, size_t(p.n_banned) * sizeof(int32_t));
            launch_apply_rep_penalty_and_ban(*r.q, r.logits, M, r.local_V, r.vocab_offset,
                                             d_hist, stride, d_hn, -1, nullptr, 0, nullptr,
                                             has_ban ? d_ban : nullptr, has_ban ? p.n_banned : 0,
                                             p.repetition_penalty);
            if (R == 1 || !defer_penalty_wait) r.q->wait_and_throw();
        }
    }

    // 2) global row max / argmax / live count.
    auto& rm = host.rm;
    rm.resize(R * M);
    {
        DrainOnException drain{ranks};
        for (size_t i = 0; i < R; ++i) {
            const auto& r = ranks[i];
            RowMax* d = sc[i]->rm.get(*r.q, M);
            launch_row_max(*r.q, r.logits, M, r.local_V, r.vocab_offset, d);
            r.q->memcpy(rm.data() + i * M, d, sizeof(RowMax) * M);
        }
        for (const auto& r : ranks) r.q->wait_and_throw();
    }
    auto& gm = host.gm;
    gm.assign(M, RowMax{-std::numeric_limits<float>::infinity(), kNoToken, 0});
    for (uint32_t m = 0; m < M; ++m)
        for (size_t i = 0; i < R; ++i) gm[m] = merge_row_max(gm[m], rm[i * M + m]);
    // A shard may be completely masked. Row 0 is always committed/evaluated;
    // speculative rows > 0 may be rejected before use, so defer dead-end failure
    // until an accepted row has kNoToken.
    if (masks && M) {
        check_masked_token(gm[0].argmax);
    }
    if (p.is_greedy()) {
        for (uint32_t m = 0; m < M; ++m) out[m] = gm[m].argmax;
        return;
    }
    const float inv_temp = 1.0f / p.temperature;
    auto& gmax = host.gmax;
    gmax.resize(M);
    for (uint32_t m = 0; m < M; ++m) gmax[m] = gm[m].max;

    // Per-rank scratch for the statistics kernels (sized once here; pointers stay fixed for the rest of the call).
    for (size_t i = 0; i < R; ++i) {
        sycl::queue& q = *ranks[i].q;
        sc[i]->gmax.get(q, M); sc[i]->cut.get(q, M); sc[i]->pos.get(q, M);
        sc[i]->mass.get(q, M); sc[i]->best.get(q, M);
    }
    DrainOnException scratch_drain{ranks};
    for (size_t i = 0; i < R; ++i) {
        ranks[i].q->memcpy(sc[i]->gmax.p, gmax.data(), sizeof(float) * M);
        ranks[i].q->memcpy(sc[i]->pos.p, abs_pos, sizeof(uint64_t) * M);
    }
    // Gumbel winner over all rows [m0, m0+rows) with optional per-row cuts.
    auto gumbel_rows = [&](uint32_t m0, uint32_t rows, float min_p, const uint64_t* cuts) {
        auto& bt = host.best;
        bt.resize(R * rows);
        DrainOnException drain{ranks};
        for (size_t i = 0; i < R; ++i) {
            const auto& r = ranks[i];
            if (cuts) r.q->memcpy(sc[i]->cut.p + m0, cuts, sizeof(uint64_t) * rows);
            launch_sample_stats_gumbel(*r.q, r.logits + size_t(m0) * r.local_V, rows, r.local_V, r.vocab_offset,
                                       sc[i]->gmax.p + m0, inv_temp, min_p, cuts ? sc[i]->cut.p + m0 : nullptr,
                                       p.seed, sc[i]->pos.p + m0, true, sc[i]->mass.p + m0, sc[i]->best.p + m0);
            r.q->memcpy(bt.data() + i * rows, sc[i]->best.p + m0, sizeof(ScoredTok) * rows);
        }
        for (const auto& r : ranks) r.q->wait_and_throw();
        for (uint32_t j = 0; j < rows; ++j) {
            ScoredTok b{-std::numeric_limits<float>::infinity(), kNoToken};
            for (size_t i = 0; i < R; ++i) {
                const ScoredTok c = bt[i * rows + j];
                if (c.id != kNoToken && (b.id == kNoToken || scored_better(c, b))) b = c;
            }
            out[m0 + j] = b.id;
        }
    };
    if (!p.has_top_k() && !p.has_top_p()) {
        gumbel_rows(0, M, p.has_min_p() ? p.min_p : 0.0f, nullptr);
        for (uint32_t m = 0; m < M; ++m) if (gm[m].argmax == kNoToken) out[m] = kNoToken;
        return;
    }
    // 3) total mass (no cut, no min_p) + local top-K candidates (<= 2 KiB/row/rank).
    auto& total = host.total;
    total.assign(M, 0);
    // A global top-k entry must be in its shard's top k. Other active
    // cutoffs may shorten that prefix, never extend it. Keep full mass.
    const uint32_t kc = (tp_bound_topk_candidates_enabled() && p.has_top_k())
        ? std::min(uint32_t(p.top_k), kMaxCand) : kMaxCand;
    auto& cand = host.cand;
    auto& cand_n = host.cand_n;
    cand.resize(R * M * kc);
    cand_n.resize(R * M);
    {
        auto& mc = host.mc;
        mc.resize(R * M);
        DrainOnException drain{ranks};
        for (size_t i = 0; i < R; ++i) {
            const auto& r = ranks[i];
            Cand* dc = sc[i]->cand.get(*r.q, size_t(M) * kc);
            uint32_t* dn = sc[i]->cand_n.get(*r.q, M);
            launch_sample_stats_gumbel(*r.q, r.logits, M, r.local_V, r.vocab_offset, sc[i]->gmax.p, inv_temp, 0.0f,
                                       nullptr, p.seed, sc[i]->pos.p, false, sc[i]->mass.p, sc[i]->best.p);
            launch_local_topk(*r.q, r.logits, M, r.local_V, r.vocab_offset, kc, dc, dn);
            r.q->memcpy(mc.data() + i * M, sc[i]->mass.p, sizeof(MassCount) * M);
            r.q->memcpy(cand.data() + i * M * kc, dc, sizeof(Cand) * size_t(M) * kc);
            r.q->memcpy(cand_n.data() + i * M, dn, sizeof(uint32_t) * M);
        }
        for (const auto& r : ranks) r.q->wait_and_throw();
        for (uint32_t m = 0; m < M; ++m)
            for (size_t i = 0; i < R; ++i) total[m] += mc[i * M + m].mass;
    }
    const float min_p = p.has_min_p() ? p.min_p : 0.0f;
    bool any_bisect = false;
    auto& needs_bisect = host.needs_bisect;
    for (uint32_t m = 0; m < M; ++m) {
        if (gm[m].argmax == kNoToken) { out[m] = kNoToken; continue; }
        auto& merged = host.merged;
        merged.clear();
        for (size_t i = 0; i < R; ++i) {
            const size_t row = i * M + m;
            const auto first = cand.begin() + row * kc;
            merged.insert(merged.end(), first, first + std::min(cand_n[row], kc));
        }
        host_trim_candidates(merged, kc);
        uint32_t kept_n = 0;
        if (host_resolve_from_candidates(merged, gm[m].live, total[m], gm[m].max, inv_temp, p, &kept_n)) {
            ScoredTok b{-std::numeric_limits<float>::infinity(), kNoToken};
            for (uint32_t j = 0; j < kept_n; ++j) {
                const ScoredTok c{gumbel_score(merged[j].logit, merged[j].id, gm[m].max, inv_temp, p.seed, abs_pos[m]),
                                  merged[j].id};
                if (b.id == kNoToken || scored_better(c, b)) b = c;
            }
            out[m] = b.id;
            continue;
        }
        if (!any_bisect) {
            needs_bisect.assign(M, 0);
            any_bisect = true;
        }
        needs_bisect[m] = 1;
    }
    if (!any_bisect) return;
    // 4) exact bisection over the composite key (single row, or batched across contiguous unresolved rows).
    const bool batch_bisect = tp_batch_bisect_enabled();
    const bool narrow_cut = tp_narrow_bisect_enabled();
    uint64_t max_id = narrow_cut ? 0 : UINT32_MAX;
    if (narrow_cut) {
        for (const auto& r : ranks)
            if (r.local_V)
                max_id = std::max(max_id, uint64_t(r.vocab_offset) + r.local_V - 1);
    }
    const BisectionKeySpace key_space{uint32_t(std::min<uint64_t>(max_id, UINT32_MAX))};
    for (uint32_t m = 0; m < M;) {
        if (!needs_bisect[m]) { ++m; continue; }
        uint32_t m_end = m + 1;
        if (batch_bisect) {
            while (m_end < M && needs_bisect[m_end]) ++m_end;
        }
        const uint32_t rows = m_end - m;
        if (rows == 1) {
            auto reduce = [&](uint64_t c) {
                MassCount acc{0, 0, 0};
                auto& part = host.part;
                part.resize(R);
                DrainOnException drain{ranks};
                for (size_t i = 0; i < R; ++i) {
                    const auto& r = ranks[i];
                    r.q->memcpy(sc[i]->cut.p + m, &c, sizeof(uint64_t));
                    launch_sample_stats_gumbel(*r.q, r.logits + size_t(m) * r.local_V, 1, r.local_V, r.vocab_offset,
                                               sc[i]->gmax.p + m, inv_temp, min_p, sc[i]->cut.p + m, p.seed,
                                               sc[i]->pos.p + m, false, sc[i]->mass.p + m, sc[i]->best.p + m);
                    r.q->memcpy(&part[i], sc[i]->mass.p + m, sizeof(MassCount));
                }
                for (size_t i = 0; i < R; ++i) {
                    ranks[i].q->wait_and_throw();
                    acc.mass += part[i].mass;
                    acc.count += part[i].count;
                }
                return acc;
            };
            const uint64_t cut = host_bisect_cut(reduce, p, total[m], nullptr, key_space);
            gumbel_rows(m, 1, min_p, &cut);
            m = m_end;
            continue;
        }
        auto& bisect_cuts = host.bisect_cuts;
        auto& bisect_targets = host.bisect_targets;
        auto& bisect_res = host.bisect_res;
        auto& bisect_acc = host.bisect_acc;
        auto& bisect_active = host.bisect_active;
        bisect_cuts.assign(rows, kNoCut);
        bisect_targets.resize(rows);
        for (uint32_t j = 0; j < rows; ++j)
            bisect_targets[j] = p.has_top_p() ? top_p_target(total[m + j], p.top_p) : 0;
        auto probe_rows = [&](const uint64_t* cuts_ptr) {
            auto& part = host.part;
            part.resize(R * rows);
            bisect_acc.assign(rows, MassCount{0, 0, 0});
            DrainOnException drain{ranks};
            for (size_t i = 0; i < R; ++i) {
                const auto& r = ranks[i];
                r.q->memcpy(sc[i]->cut.p + m, cuts_ptr, sizeof(uint64_t) * rows);
                launch_sample_stats_gumbel(*r.q, r.logits + size_t(m) * r.local_V, rows, r.local_V, r.vocab_offset,
                                           sc[i]->gmax.p + m, inv_temp, min_p, sc[i]->cut.p + m, p.seed,
                                           sc[i]->pos.p + m, false, sc[i]->mass.p + m, sc[i]->best.p + m);
                r.q->memcpy(part.data() + i * rows, sc[i]->mass.p + m, sizeof(MassCount) * rows);
            }
            for (size_t i = 0; i < R; ++i) {
                ranks[i].q->wait_and_throw();
                for (uint32_t j = 0; j < rows; ++j) {
                    bisect_acc[j].mass += part[i * rows + j].mass;
                    bisect_acc[j].count += part[i * rows + j].count;
                }
            }
        };
        auto pred_j = [&](uint32_t j, const MassCount& mc) {
            return (p.has_top_k() && mc.count >= uint32_t(p.top_k)) ||
                   (p.has_top_p() && mc.mass >= bisect_targets[j]);
        };
        probe_rows(bisect_cuts.data());
        bisect_active.resize(rows);
        bisect_res.assign(rows, 0);
        bool any_active = false;
        for (uint32_t j = 0; j < rows; ++j) {
            const uint8_t active = pred_j(j, bisect_acc[j]) ? 1 : 0;
            bisect_active[j] = active;
            any_active = any_active || (active != 0);
        }
        if (any_active) {
            for (int b = key_space.top_bit(); b >= 0; --b) {
                for (uint32_t j = 0; j < rows; ++j)
                    bisect_cuts[j] = bisect_active[j] ? key_space.expand(bisect_res[j] | ((1ull << b) - 1ull)) : kNoCut;
                probe_rows(bisect_cuts.data());
                for (uint32_t j = 0; j < rows; ++j)
                    if (bisect_active[j] && !pred_j(j, bisect_acc[j])) bisect_res[j] |= (1ull << b);
            }
        }
        for (uint32_t j = 0; j < rows; ++j)
            bisect_cuts[j] = bisect_active[j] ? key_space.expand(bisect_res[j]) : kNoCut;
        gumbel_rows(m, rows, min_p, bisect_cuts.data());
        m = m_end;
    }
}

inline void apply_mask_and_sample_rows_tp(const std::vector<RankLogits>& ranks, uint32_t M, const SamplingParams& p,
        const uint64_t* abs_pos, const std::vector<std::vector<int32_t>>& rows_hist,
        std::span<const uint32_t> host_masks, uint32_t mask_words, uint32_t mask_bits,
        uint32_t* out, SamplerScratch* scratch = nullptr) {
    const AllowedMaskRows masks{host_masks, mask_words, mask_bits};
    sample_rows_tp(ranks, M, p, abs_pos, rows_hist, out, scratch, &masks);
}

inline void sample_rows_1rank(sycl::queue& q, float* logits, uint32_t M, uint32_t V, const SamplingParams& p,
                              const uint64_t* abs_pos, const std::vector<std::vector<int32_t>>& rows_hist,
                              uint32_t* out, SamplerScratch* scratch = nullptr) {
    if (!q.is_in_order()) throw std::invalid_argument("sample_rows_1rank: requires an in-order queue");
    sample_rows_tp({RankLogits{&q, logits, V, 0}}, M, p, abs_pos, rows_hist, out, scratch);
}
#endif  // B70_SAMPLER_HAS_SYCL

}  // namespace b70::sampler
