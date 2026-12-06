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

// Greedy lattice walk over the selector scores (scores[s][pred_k][succ_k], pred 0 = anchor at s = 0).
struct WalkParams {
    int n_draft = 0;        // 1..MAX_DRAFT
    int n_min = 0;          // fewer than n_min accepted -> 0 drafts
    float p_min = 0.0f;     // per-step softmax(argmax) cutoff in [0, 1]; 0 disables
    float temp = 1.0f;      // > 0
    int vocab_limit = 0;    // > 0: reject ids >= vocab_limit
};

struct WalkResult {
    int n_out = 0;
    int32_t draft[MAX_DRAFT] = {};
    float probs[MAX_DRAFT] = {};
    int32_t chosen_k[MAX_DRAFT] = {};
};

inline WalkResult walk_lattice(const int32_t* cand_ids, const float* scores, const WalkParams& p) {
    if (p.n_draft < 1 || p.n_draft > MAX_DRAFT) throw std::invalid_argument("qdf2::walk_lattice: n_draft out of range");
    if (p.n_min < 0 || p.n_min > p.n_draft) throw std::invalid_argument("qdf2::walk_lattice: n_min out of range");
    if (!is_finite_f32(p.p_min) || p.p_min < 0.0f || p.p_min > 1.0f) throw std::invalid_argument("qdf2::walk_lattice: p_min");
    if (!is_finite_f32(p.temp) || p.temp <= 0.0f) throw std::invalid_argument("qdf2::walk_lattice: temp");
    if (!cand_ids || !scores) throw std::invalid_argument("qdf2::walk_lattice: null input");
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
    return res;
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
