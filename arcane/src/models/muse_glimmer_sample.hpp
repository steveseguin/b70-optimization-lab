#pragma once
// Wave-2V: the sampled pick of Muse rows on one card in one host wait. The law is that of xe2_sampler.hpp, and so are the tokens:
// sampler::sample_rows_1rank reads the row maxima back, then the masses and candidates, and scans each row in one work-group.
// Here every row is split into tiles of 4096 logits, and the host only reads the picks:
//   0 (only with a repetition penalty or bans) sampler::ApplyRepPenaltyAndBanKernel, unchanged
//   1 SplitVRowMaxKernel      softcap (if nothing ran before it) + maximum of a tile
//   2 ReduceRowMaxKernel      maximum of a row; the pick itself when greedy
//   3 SplitVMassAndCandKernel integer mass and up to 256 candidates of a tile, or its Gumbel winner
//   4 ResolveAndGumbelKernel  host_resolve_from_candidates() + the Gumbel pick
// A row whose cut lies behind its first 256 tokens comes back as kFallbackBit and goes through sample_rows_1rank alone.
// B70_MUSE_FAST_SAMPLE = 1 (default) | 0. All device memory is borrowed: the caller's workspace and its buffer of picks.
#include "xe2_sampler.hpp"
#include "sampler_plan_config.hpp"
#include "device.hpp"   // prof_emit, for the next one
#include "gemma4_softcap_argmax.hpp"
#include "pinned_host_store.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::muse::fsample {

inline constexpr uint32_t kFallbackBit = 0x80000000u;   // a pick: the row is unresolved
inline constexpr uint32_t kNoTokenEnc = 0x7FFFFFFFu;    // a pick: no live logit
inline constexpr uint32_t kOverflowBit = 0x80000000u;   // a tile count: the tile had more candidates than it kept
inline constexpr uint32_t kMaxRows = 32, kWg = 256, kItems = 16, kTile = kWg * kItems, kMaxTiles = 256;

// MSVC's <bit> uses x86 bit-scan intrinsics even when compiling a SPIR-V device image.
inline int mass_width(uint64_t x) noexcept {
#if defined(_WIN32) && defined(__SYCL_DEVICE_ONLY__)
    return 64 - int(sycl::clz(x));
#else
    return std::bit_width(x);
#endif
}

// sampler::top_p_target() without FP64: uint64_t(double(total) * double(top_p)), at least 1. Both roundings (total to 53 bits, the
// product to 53 bits) are to nearest even. Where that conversion is undefined: NaN and negative products give 1, too large ones 2^64 - 1.
inline uint64_t top_p_target_u64(uint64_t total, float top_p) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(top_p), field = (bits >> 23) & 0xFFu;
    const uint32_t frac = bits & 0x007FFFFFu;
    if (!total || (bits & 0x7FFFFFFFu) == 0 || (bits >> 31) || (field == 0xFFu && frac)) return 1;
    if (field == 0xFFu) return ~uint64_t(0);
    const uint64_t b = field ? (frac | 0x00800000u) : frac;   // top_p = b * 2^exp
    int exp = int(field ? field : 1u) - 150;

    uint64_t a = total;   // <= 2^53 after rounding
    if (const int drop = mass_width(total) - 53; drop > 0) {
        const uint64_t rest = total & ((uint64_t(1) << drop) - 1), half = uint64_t(1) << (drop - 1);
        a = total >> drop;
        a += rest > half || (rest == half && (a & 1));
        exp += drop;
    }
    // a * b < 2^78 in two words.
    const uint64_t low = (a & 0xFFFFFFFFu) * b, high = (a >> 32) * b + (low >> 32);
    uint64_t lo = (high << 32) | (low & 0xFFFFFFFFu);
    const uint64_t hi = high >> 32;
    const int width = hi ? 64 + mass_width(hi) : mass_width(lo);
    if (const int drop = width - 53; drop > 0) {   // <= 25
        const uint64_t rest = lo & ((uint64_t(1) << drop) - 1), half = uint64_t(1) << (drop - 1);
        lo = (lo >> drop) | (hi << (64 - drop));
        lo += rest > half || (rest == half && (lo & 1));
        exp += drop;
    }
    if (exp <= -64) return 1;
    if (exp < 0) lo >>= -exp;
    else if (exp + mass_width(lo) > 64) return ~uint64_t(0);
    else lo <<= exp;
    return lo ? lo : 1;
}

// B70_MUSE_FAST_SAMPLE, read on every call.
inline bool enabled() noexcept {
    const char* v = std::getenv("B70_MUSE_FAST_SAMPLE");
    return !v || (std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0);
}

// Offsets of the tables in the workspace.
struct Layout {
    size_t tiles, tile_rm, rm, tile_mc, tile_best, tile_n, tile_last, tile_keys, bytes;
    Layout(size_t M, size_t V) noexcept {
        tiles = V / kTile + (V % kTile != 0);
        size_t at = 0;
        const auto take = [&](size_t n) { const size_t o = at; at += (n + 63) & ~size_t(63); return o; };
        const size_t n = M * tiles;
        tile_rm = take(n * sizeof(sampler::RowMax));
        rm = take(M * sizeof(sampler::RowMax));
        tile_mc = take(n * sizeof(sampler::MassCount));
        tile_best = take(n * sizeof(sampler::ScoredTok));
        tile_n = take(n * sizeof(uint32_t));
        tile_last = take(n * sizeof(uint64_t));
        tile_keys = take(n * sampler::kMaxCand * sizeof(uint64_t));
        bytes = at;
    }
};
inline bool fast_sample_shape_ok(size_t M, size_t V) noexcept {
    return M >= 1 && M <= kMaxRows && V >= 1 && V <= sampler::kMaxMassTokens && V <= size_t(kMaxTiles) * kTile;
}
// Bytes of the workspace for M rows of V logits. The history and the bans of a penalized call come on top of them.
inline size_t fast_sample_workspace_bytes(size_t M, size_t V) noexcept { return Layout(M, V).bytes; }

} // namespace b70::muse::fsample

#if defined(B70_SAMPLER_HAS_SYCL)
namespace b70 {

// Sampling needs every transformed logit. Greedy folds the same FP32
// expression directly into the Gemma softcap/argmax reduction.
struct MuseSampleLogits {
    float* logits;
    int count;
    float cap, pre_scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i < count) logits[i] = gemma4_softcap_value(logits[i], cap, pre_scale);
    }
};

namespace muse::fsample {

using sampler::MassCount;
using sampler::RowMax;
using sampler::ScoredTok;
using sampler::kMaxCand;
using sampler::kNoCut;
using sampler::kNoToken;

#define B70_MUSE_SAMPLE_PROPS                                                                         \
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {                                 \
        return sycl::ext::oneapi::experimental::properties{                                           \
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>}; \
    }

// Kernel arguments by value: no upload. Every access at a fixed offset, a variable one makes IGC copy the whole functor to scratch.
struct Pos32 {
    uint64_t v[kMaxRows];
    uint64_t at(uint32_t m) const {
        const uint64_t a[4] = {pick<0>(m), pick<8>(m), pick<16>(m), pick<24>(m)};
        const uint64_t lo = (m & 8) ? a[1] : a[0], hi = (m & 8) ? a[3] : a[2];
        return (m & 16) ? hi : lo;
    }
private:
    template <int K>
    uint64_t pick(uint32_t m) const {
        const uint64_t a = (m & 1) ? v[K + 1] : v[K], b = (m & 1) ? v[K + 3] : v[K + 2];
        const uint64_t c = (m & 1) ? v[K + 5] : v[K + 4], d = (m & 1) ? v[K + 7] : v[K + 6];
        const uint64_t e = (m & 2) ? b : a, f = (m & 2) ? d : c;
        return (m & 4) ? f : e;
    }
};

// Best of a work-group under the law of the sampler: larger value, then lower ID. kNoToken marks a lane without one.
inline ScoredTok group_best(const sycl::group<1>& g, float best, uint32_t id) {
    const float top = sycl::reduce_over_group(g, best, sycl::maximum<float>());
    const uint32_t mine = id != kNoToken && best == top ? id : kNoToken;
    return {top, sycl::reduce_over_group(g, mine, sycl::minimum<uint32_t>())};
}

template <bool Softcap>
struct SplitVRowMaxKernel {
    float* logits; uint32_t V, tiles; float cap, pre_scale; RowMax* out;
    B70_MUSE_SAMPLE_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t block = uint32_t(it.get_group(0)), tid = uint32_t(it.get_local_id(0));
        const uint32_t m = block / tiles, first = (block % tiles) * kTile + tid;
        float* const row = logits + size_t(m) * V;
        float best = -std::numeric_limits<float>::infinity();
        uint32_t id = kNoToken, live = 0;
        for (uint32_t j = 0; j < kItems; ++j) {
            const uint32_t i = first + j * kWg;
            if (i >= V) break;
            float x = row[i];
            if constexpr (Softcap) row[i] = x = gemma4_softcap_value(x, cap, pre_scale);
            const float L = sampler::canon_logit(x);
            if (!sampler::live_logit(L)) continue;
            ++live;
            if (id == kNoToken || L > best) { best = L; id = i; }   // i rises: a tie keeps the lower ID
        }
        const auto g = it.get_group();
        const ScoredTok b = group_best(g, best, id);
        const uint32_t n = sycl::reduce_over_group(g, live, sycl::plus<uint32_t>());
        if (tid == 0) out[block] = RowMax{b.score, b.id, n};
    }
};

struct ReduceRowMaxKernel {
    const RowMax* tile_rm; uint32_t tiles; bool greedy; RowMax* rm; uint32_t* picks;
    B70_MUSE_SAMPLE_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t m = uint32_t(it.get_group(0)), tid = uint32_t(it.get_local_id(0));
        RowMax r{-std::numeric_limits<float>::infinity(), kNoToken, 0};
        if (tid < tiles) r = tile_rm[size_t(m) * tiles + tid];
        const auto g = it.get_group();
        const ScoredTok b = group_best(g, r.max, r.argmax);
        const uint32_t live = sycl::reduce_over_group(g, r.live, sycl::plus<uint32_t>());
        if (tid != 0) return;
        rm[m] = RowMax{b.score, b.id, live};
        if (b.id == kNoToken) picks[m] = kNoTokenEnc;
        else if (greedy) picks[m] = b.id;
    }
};

// The key of (one-based) rank `take` among the keys of a work-group, by the method of sampler::LocalTopKKernel: linear bins over the
// logits, and radix digits where one bin holds too many. each(f) calls f on every key of the lane, always the same ones. There must
// be at least `take` >= 1 of them in the group, with logits in [low, high].
struct Select {
    sycl::local_accessor<uint32_t, 1> hist;       // 259
    sycl::local_accessor<uint64_t, 1> selected;   // kMaxCand

    struct Bucket { uint32_t digit, rank, count; };
    void add(uint32_t digit) const {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                         sycl::access::address_space::local_space>(hist[digit]).fetch_add(1);
    }
    Bucket locate(const sycl::group<1>& g, uint32_t tid, uint32_t rank) const {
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
    template <class Each>
    uint64_t cut(const sycl::group<1>& g, uint32_t tid, uint32_t take, float low, float high, const Each& each) const {
        const float extent = high - low, scale = extent > 0.0f ? 255.0f / extent : 0.0f;
        if (sampler::finite_f(scale) && scale > 0.0f) {
            const auto bin = [&](uint64_t key) { return uint32_t(sycl::min(255.0f, (high - sampler::key_logit(key)) * scale)); };
            hist[tid] = 0;
            sycl::group_barrier(g);
            each([&](uint64_t key) { add(bin(key)); });
            const Bucket b = locate(g, tid, take);
            if (b.count <= kMaxCand) {
                uint32_t mine = 0;
                each([&](uint64_t key) { mine += bin(key) == b.digit; });
                uint32_t slot = sycl::exclusive_scan_over_group(g, mine, sycl::plus<uint32_t>());
                each([&](uint64_t key) { if (bin(key) == b.digit) selected[slot++] = key; });
                sycl::group_barrier(g);
                uint64_t pivot = kNoCut;
                if (tid < b.count) {
                    const uint64_t key = selected[tid];
                    uint32_t before = 0;
                    for (uint32_t j = 0; j < b.count; ++j) before += selected[j] < key;
                    if (before + 1 == b.rank) pivot = key;
                }
                pivot = sycl::reduce_over_group(g, pivot, sycl::minimum<uint64_t>());
                sycl::group_barrier(g);
                return pivot;
            }
        }
        uint64_t prefix = 0, mask = 0;
        uint32_t rank = take;
        for (int shift = 56; shift >= 0; shift -= 8) {
            hist[tid] = 0;
            sycl::group_barrier(g);
            each([&](uint64_t key) { if ((key & mask) == prefix) add(uint32_t(key >> shift) & 255u); });
            const Bucket b = locate(g, tid, rank);
            prefix |= uint64_t(b.digit) << shift;
            mask |= uint64_t(255) << shift;
            rank = b.rank;
            sycl::group_barrier(g);
            if (b.count == rank) break;
        }
        return prefix | ~mask;
    }
};

enum class Path : uint32_t {
    TopP,     // A: top_p without top_k. Only tokens with a mass of 1 or more can lie in front of its cut.
    TopK,     // B: top_k, with or without top_p
    Gumbel    // C: neither. Every live token takes part, min_p at most removes some.
};

template <Path P>
struct SplitVMassAndCandKernel {
    const float* logits; uint32_t V, tiles; const RowMax* rm;
    float inv_temp, min_p; uint32_t keep; uint64_t seed;
    MassCount* tile_mc; ScoredTok* tile_best; uint32_t* tile_n; uint64_t *tile_last, *tile_keys;
    Pos32 pos;
    Select sel;
    B70_MUSE_SAMPLE_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto g = it.get_group();
        const uint32_t block = uint32_t(it.get_group(0)), tid = uint32_t(it.get_local_id(0));
        const uint32_t m = block / tiles, first = (block % tiles) * kTile + tid;
        const float* const row = logits + size_t(m) * V;
        const float gmax = rm[m].max;
        if constexpr (P == Path::Gumbel) {
            const uint64_t at = pos.at(m);
            float best = -std::numeric_limits<float>::infinity();
            uint32_t id = kNoToken;
            for (uint32_t j = 0; j < kItems; ++j) {
                const uint32_t i = first + j * kWg;
                if (i >= V) break;
                const float L = sampler::canon_logit(row[i]);
                if (!sampler::kept_token(L, i, gmax, inv_temp, min_p, kNoCut)) continue;
                const float s = sampler::gumbel_score(L, i, gmax, inv_temp, seed, at);
                if (id == kNoToken || sampler::scored_better(s, i, best, id)) { best = s; id = i; }
            }
            const ScoredTok b = group_best(g, best, id);
            if (tid == 0) tile_best[block] = b;
        } else {
            uint64_t keys[kItems], mass = 0;
            uint32_t live = 0, mine = 0;
            for (uint32_t j = 0; j < kItems; ++j) {
                const uint32_t i = first + j * kWg;
                keys[j] = kNoCut;
                if (i >= V) continue;
                const float L = sampler::canon_logit(row[i]);
                if (!sampler::live_logit(L)) continue;
                ++live;
                // Below -29 the mass is 0: e^-29 * 2^40 = 0.28.
                const float x = (L - gmax) * inv_temp, e = x > -29.0f ? sampler::det_expf(x) : 0.0f;
                const uint64_t q = sampler::mass_q(e);
                mass += q;
                if (P == Path::TopP && !q) continue;
                keys[j] = sampler::order_key(L, i);
                ++mine;
            }
            mass = sycl::reduce_over_group(g, mass, sycl::plus<uint64_t>());
            live = sycl::reduce_over_group(g, live, sycl::plus<uint32_t>());
            const uint32_t n = sycl::reduce_over_group(g, mine, sycl::plus<uint32_t>());
            if (tid == 0) {
                tile_mc[block] = MassCount{mass, live, 0};
                tile_n[block] = sycl::min(n, keep) | (n > keep ? kOverflowBit : 0u);
            }
            if (!n) return;
            const auto each = [&](const auto& f) {
                for (uint32_t j = 0; j < kItems; ++j) if (keys[j] != kNoCut) f(keys[j]);
            };
            uint64_t cut = kNoCut - 1, last = 0;
            if (n > keep) {
                float low = std::numeric_limits<float>::infinity(), high = -low;
                each([&](uint64_t key) {
                    const float L = sampler::key_logit(key);
                    low = sycl::min(low, L);
                    high = sycl::max(high, L);
                });
                low = sycl::reduce_over_group(g, low, sycl::minimum<float>());
                high = sycl::reduce_over_group(g, high, sycl::maximum<float>());
                cut = sel.cut(g, tid, keep, low, high, each);
            }
            mine = 0;
            each([&](uint64_t key) { if (key <= cut) { ++mine; last = sycl::max(last, key); } });
            uint32_t slot = sycl::exclusive_scan_over_group(g, mine, sycl::plus<uint32_t>());
            uint64_t* const out = tile_keys + size_t(block) * kMaxCand;
            each([&](uint64_t key) { if (key <= cut) out[slot++] = key; });
            last = sycl::reduce_over_group(g, last, sycl::maximum<uint64_t>());
            if (tid == 0) tile_last[block] = last;
        }
    }
};

template <Path P>
struct ResolveAndGumbelKernel {
    const RowMax* rm; const MassCount* tile_mc; const ScoredTok* tile_best; const uint32_t* tile_n;
    const uint64_t *tile_last, *tile_keys;
    uint32_t tiles, keep; float inv_temp, top_p, min_p; uint32_t top_k; uint64_t seed;
    uint32_t* picks;
    Pos32 pos;
    Select sel;
    B70_MUSE_SAMPLE_PROPS
    void operator()(sycl::nd_item<1> it) const {
        const auto g = it.get_group();
        const uint32_t m = uint32_t(it.get_group(0)), tid = uint32_t(it.get_local_id(0));
        const RowMax gm = rm[m];
        if (gm.argmax == kNoToken) return;   // ReduceRowMaxKernel wrote the pick
        const size_t base = size_t(m) * tiles;
        if constexpr (P == Path::Gumbel) {
            ScoredTok t{-std::numeric_limits<float>::infinity(), kNoToken};
            if (tid < tiles) t = tile_best[base + tid];
            t = group_best(g, t.score, t.id);
            if (tid == 0) picks[m] = t.id;
        } else {
            uint64_t total = 0, last_full = kNoCut - 1, last_any = 0;
            uint32_t n = 0, over = 0;
            if (tid < tiles) {
                total = tile_mc[base + tid].mass;
                const uint32_t c = tile_n[base + tid];
                n = c & ~kOverflowBit;
                over = c >> 31;
                if (n) last_any = tile_last[base + tid];
                if (n == keep) last_full = last_any;
            }
            total = sycl::reduce_over_group(g, total, sycl::plus<uint64_t>());
            n = sycl::reduce_over_group(g, n, sycl::plus<uint32_t>());
            over = sycl::reduce_over_group(g, over, sycl::maximum<uint32_t>());
            // The first `keep` keys of a full tile all lie in front of its last one, and so do those of the row.
            last_full = sycl::reduce_over_group(g, last_full, sycl::minimum<uint64_t>());
            last_any = sycl::reduce_over_group(g, last_any, sycl::maximum<uint64_t>());
            const uint64_t bound = sycl::min(last_full, last_any);

            const uint64_t* const keys = tile_keys + base * kMaxCand;
            const uint32_t* const counts = tile_n + base;
            const auto each = [&](const auto& f) {
                for (uint32_t t = 0; t < tiles; ++t) {
                    if (tid >= (counts[t] & ~kOverflowBit)) continue;
                    const uint64_t key = keys[size_t(t) * kMaxCand + tid];
                    if (key <= bound) f(key);
                }
            };
            const uint32_t nc = sycl::min(n, keep);
            uint64_t cut = bound;
            if (n > keep) cut = sel.cut(g, tid, keep, sampler::key_logit(bound), gm.max, each);
            uint32_t mine = 0;
            each([&](uint64_t key) { mine += key <= cut; });
            uint32_t slot = sycl::exclusive_scan_over_group(g, mine, sycl::plus<uint32_t>());
            if (tid >= nc) sel.selected[tid] = kNoCut;
            each([&](uint64_t key) { if (key <= cut) sel.selected[slot++] = key; });
            sycl::group_barrier(g);

            // Bitonic sort of the nc keys, one per lane, as in sampler::LocalTopKKernel. Lanes from `span` on only hold kNoCut.
            uint64_t key = sel.selected[tid];
            const auto sg = it.get_sub_group();
#if defined(_WIN32) && defined(__SYCL_DEVICE_ONLY__)
            // nc <= kWg. Match bit_ceil(0) and bit_ceil(1) without a full-width shift.
            const uint32_t span = nc <= 1 ? 1u : 1u << (32 - sycl::clz(nc - 1u));
#else
            const uint32_t span = std::bit_ceil(nc);
#endif
            for (uint32_t width = 2; width <= span; width *= 2) {
                for (uint32_t stride = width / 2; stride; stride /= 2) {
                    uint64_t other;
                    if (stride < 16) {
                        other = sycl::permute_group_by_xor(sg, key, stride);
                    } else {
                        sycl::group_barrier(g);
                        sel.selected[tid] = key;
                        sycl::group_barrier(g);
                        other = sel.selected[tid ^ stride];
                    }
                    const bool want_min = ((tid & width) == 0) == ((tid & stride) == 0);
                    key = want_min ? sycl::min(key, other) : sycl::max(key, other);
                }
            }

            // host_resolve_from_candidates(). `complete`: every token that can lie in front of a cut is a candidate. With top_p alone
            // those are the tokens with a mass, and their sum is the total, so top_p is then resolved.
            const bool complete = P == Path::TopP ? !over && n <= keep : nc >= gm.live;
            const bool mine_ok = tid < nc;
            const float L = mine_ok ? sampler::key_logit(key) : gm.max;
            const float e = mine_ok ? sampler::rel_weight(L, gm.max, inv_temp) : 0.0f;
            constexpr uint32_t kUnknown = 0xFFFFFFFFu;
            uint32_t kept = kUnknown;
            if (P == Path::TopK) {
                if (top_k <= nc) kept = top_k;
                else if (complete) kept = nc;
            }
            if (top_p < 1.0f) {
                const uint64_t target = top_p_target_u64(total, top_p);
                const uint64_t cum = sycl::inclusive_scan_over_group(g, mine_ok ? sampler::mass_q(e) : uint64_t(0), sycl::plus<uint64_t>());
                uint32_t j = sycl::reduce_over_group(g, mine_ok && cum >= target ? tid + 1 : kUnknown, sycl::minimum<uint32_t>());
                if (j == kUnknown && complete) j = nc;
                kept = sycl::min(kept, j);
            }
            if (min_p > 0.0f) {
                uint32_t j = sycl::reduce_over_group(g, mine_ok && !(e >= min_p) ? tid : kUnknown, sycl::minimum<uint32_t>());
                if (j == kUnknown && complete) j = nc;
                kept = sycl::min(kept, j);
            }
            if (kept == kUnknown) {
                if (tid == 0) picks[m] = kFallbackBit;
                return;
            }
            kept = sycl::max(kept, 1u);
            ScoredTok b{-std::numeric_limits<float>::infinity(), kNoToken};
            const uint64_t at = pos.at(m);
            if (tid < kept) {
                b.id = uint32_t(key);
                b.score = sampler::gumbel_score(L, b.id, gm.max, inv_temp, seed, at);
            }
            b = group_best(g, b.score, b.id);
            if (tid == 0) picks[m] = b.id;
        }
    }
};
#undef B70_MUSE_SAMPLE_PROPS

// Buffers of the caller. ws: dead device memory, at least fast_sample_workspace_bytes(M, V), overwritten. picks: M values on the
// device; picks_pinned: the same in pinned host memory, or null.
struct Buffers {
    void* ws = nullptr;
    size_t ws_bytes = 0;
    int32_t* picks = nullptr;
    int32_t* picks_pinned = nullptr;
};
struct Softcap { float cap = 0.0f, pre_scale = 1.0f; };
struct Trace { bool fast = false; uint32_t fallback_rows = 0; };

template <Path P>
void launch_mass_and_resolve(sycl::queue& q, const float* logits, uint32_t M, uint32_t V, const sampler::SamplingParams& p,
                             const Pos32& pos, std::byte* ws, const Layout& at, uint32_t* picks) {
    const uint32_t T = uint32_t(at.tiles), keep = p.has_top_k() ? std::min(uint32_t(p.top_k), kMaxCand) : kMaxCand;
    const float inv_temp = 1.0f / p.temperature, min_p = p.has_min_p() ? p.min_p : 0.0f;
    const auto rm = reinterpret_cast<const RowMax*>(ws + at.rm);
    const auto mc = reinterpret_cast<MassCount*>(ws + at.tile_mc);
    const auto best = reinterpret_cast<ScoredTok*>(ws + at.tile_best);
    const auto n = reinterpret_cast<uint32_t*>(ws + at.tile_n);
    const auto last = reinterpret_cast<uint64_t*>(ws + at.tile_last), keys = reinterpret_cast<uint64_t*>(ws + at.tile_keys);
    constexpr size_t kHist = P == Path::Gumbel ? 1 : 259, kSel = P == Path::Gumbel ? 1 : kMaxCand;
    q.submit([&](sycl::handler& h) {
        const Select sel{sycl::local_accessor<uint32_t, 1>(kHist, h), sycl::local_accessor<uint64_t, 1>(kSel, h)};
        h.parallel_for(sycl::nd_range<1>(size_t(M) * T * kWg, kWg),
                       SplitVMassAndCandKernel<P>{logits, V, T, rm, inv_temp, min_p, keep, p.seed, mc, best, n, last, keys, pos, sel});
    });
    q.submit([&](sycl::handler& h) {
        const Select sel{sycl::local_accessor<uint32_t, 1>(kHist, h), sycl::local_accessor<uint64_t, 1>(kSel, h)};
        h.parallel_for(sycl::nd_range<1>(size_t(M) * kWg, kWg),
                       ResolveAndGumbelKernel<P>{rm, mc, best, n, last, keys, T, keep, inv_temp, p.top_p, min_p, uint32_t(std::max(p.top_k, 0)),
                                                 p.seed, picks, pos, sel});
    });
}

// softcap + sampler::sample_rows_1rank(), with the same tokens. `logits` holds the raw head output of M rows of V values. The
// softcapped and penalized logits replace it, as there. out[m] = the token, or sampler::kNoToken. Any call the kernels do not take
// goes to sample_rows_1rank as a whole. trace: how it went, for tests.
inline void sample_rows(sycl::queue& q, float* logits, uint32_t M, uint32_t V, const Softcap& softcap,
                        const sampler::SamplingParams& p, const uint64_t* abs_pos, const std::vector<std::vector<int32_t>>& hist,
                        uint32_t* out, const Buffers& buf, sampler::SamplerScratch* scratch = nullptr, Trace* trace = nullptr) {
    if (trace) *trace = {};
    if (!q.is_in_order()) throw std::invalid_argument("Muse sampler: requires an in-order queue");
    if (const auto reason = sampler::validate_sampling_params(p); !reason.empty()) throw std::invalid_argument(reason);
    if (!logits || !M || !out || !abs_pos || hist.size() < M) throw std::invalid_argument("Muse sampler: bad arguments");

    const bool has_ban = p.banned_tokens && p.n_banned > 0, penalized = p.has_rep() || has_ban;
    const auto softcap_all = [&] {
        const size_t count = size_t(M) * V;
        if (count > size_t(std::numeric_limits<int>::max()) - 255) throw std::overflow_error("Muse sampler: too many logits");
        if (count) q.parallel_for(sycl::nd_range<1>((count + 255) / 256 * 256, 256),
                                  MuseSampleLogits{logits, int(count), softcap.cap, softcap.pre_scale});
    };

    // The window of each history, as sample_rows_tp() cuts it. The uploads go behind the tables.
    uint32_t stride = 1;
    uint32_t got[kMaxRows]{};
    std::vector<int32_t> staged;   // counts, histories, bans. Read by the queue until the wait below
    // No command may outlive `staged`, `got`, or the caller's buffers.
    struct Drain {
        sycl::queue& q;
        int before = std::uncaught_exceptions();
        ~Drain() { if (std::uncaught_exceptions() > before) try { q.wait(); } catch (...) {} }
    } drain{q};
    bool fast = enabled() && fast_sample_shape_ok(M, V) && buf.ws && buf.picks && reinterpret_cast<uintptr_t>(buf.ws) % 64 == 0;
    const Layout at(fast ? M : 0, fast ? V : 0);
    fast = fast && buf.ws_bytes >= at.bytes;
    if (fast && penalized) {
        const auto window = [&](uint32_t m) -> size_t {
            if (!p.has_rep()) return 0;
            const size_t n = hist[m].size();
            return p.repetition_last_n < 0 ? n : std::min(n, size_t(p.repetition_last_n));
        };
        size_t widest = 1;
        for (uint32_t m = 0; m < M; ++m) widest = std::max(widest, window(m));
        const size_t kMaxI32 = size_t(std::numeric_limits<int32_t>::max());
        if (widest > kMaxI32) {
            fast = false;
        } else {
            const size_t room = (buf.ws_bytes - at.bytes) / sizeof(int32_t);
            const size_t ban = has_ban ? size_t(p.n_banned) : 0;
            fast = room >= size_t(M) + ban && widest <= (room - size_t(M) - ban) / size_t(M);
            if (fast) {
                const size_t words = size_t(M) + size_t(M) * widest + ban;
                stride = uint32_t(widest);
                staged.assign(words, -1);
                for (uint32_t m = 0; m < M; ++m) {
                    const size_t n = window(m);
                    staged[m] = int32_t(n);
                    if (n) std::copy(hist[m].end() - ptrdiff_t(n), hist[m].end(), staged.begin() + ptrdiff_t(M + m * widest));
                }
                if (has_ban) std::copy_n(p.banned_tokens, p.n_banned, staged.begin() + ptrdiff_t(M + M * widest));
            }
        }
    }
    if (!fast) {
        softcap_all();
        sampler::sample_rows_1rank(q, logits, M, V, p, abs_pos, hist, out, scratch, ::b70::sampler_plan());
        return;
    }

    std::byte* const ws = static_cast<std::byte*>(buf.ws);
    uint32_t* const picks = reinterpret_cast<uint32_t*>(buf.picks);
    const uint32_t T = uint32_t(at.tiles);
    const auto tile_rm = reinterpret_cast<RowMax*>(ws + at.tile_rm), rm = reinterpret_cast<RowMax*>(ws + at.rm);
    const sycl::nd_range<1> over_tiles(size_t(M) * T * kWg, kWg);
    if (penalized) {
        softcap_all();
        int32_t* const dev = reinterpret_cast<int32_t*>(ws + at.bytes);
        q.memcpy(dev, staged.data(), staged.size() * sizeof(int32_t));
        sampler::launch_apply_rep_penalty_and_ban(q, logits, M, V, 0, dev + M, stride, dev, -1, nullptr, 0, nullptr,
                                                  has_ban ? dev + M + size_t(M) * stride : nullptr, has_ban ? p.n_banned : 0,
                                                  p.repetition_penalty);
        q.parallel_for(over_tiles, SplitVRowMaxKernel<false>{logits, V, T, softcap.cap, softcap.pre_scale, tile_rm});
    } else {
        q.parallel_for(over_tiles, SplitVRowMaxKernel<true>{logits, V, T, softcap.cap, softcap.pre_scale, tile_rm});
    }
    q.parallel_for(sycl::nd_range<1>(size_t(M) * kWg, kWg), ReduceRowMaxKernel{tile_rm, T, p.is_greedy(), rm, picks});
    if (!p.is_greedy()) {
        Pos32 pos{};
        std::copy_n(abs_pos, M, pos.v);
        if (p.has_top_k()) launch_mass_and_resolve<Path::TopK>(q, logits, M, V, p, pos, ws, at, picks);
        else if (p.has_top_p()) launch_mass_and_resolve<Path::TopP>(q, logits, M, V, p, pos, ws, at, picks);
        else launch_mass_and_resolve<Path::Gumbel>(q, logits, M, V, p, pos, ws, at, picks);
    }
    if (buf.picks_pinned) b70::read_via_pinned_host(q, picks, buf.picks_pinned, got, M * sizeof(uint32_t));
    else q.memcpy(got, picks, M * sizeof(uint32_t)).wait_and_throw();
    if (trace) trace->fast = true;

    // The logits are penalized already: the exact sampler must not do it again. Neighbours share its bisection rounds.
    sampler::SamplingParams rest = p;
    rest.repetition_penalty = 1.0f;
    rest.banned_tokens = nullptr;
    rest.n_banned = 0;
    for (uint32_t m = 0; m < M;) {
        if (got[m] != kFallbackBit) {
            out[m] = got[m] == kNoTokenEnc ? kNoToken : got[m];
            ++m;
            continue;
        }
        uint32_t end = m + 1;
        while (end < M && got[end] == kFallbackBit) ++end;
        if (trace) trace->fallback_rows += end - m;
        sampler::sample_rows_1rank(q, logits + size_t(m) * V, end - m, V, rest, abs_pos + m,
                                   std::vector<std::vector<int32_t>>(end - m), out + m, scratch, ::b70::sampler_plan());
        m = end;
    }
}

} // namespace muse::fsample
} // namespace b70
#endif  // B70_SAMPLER_HAS_SYCL
