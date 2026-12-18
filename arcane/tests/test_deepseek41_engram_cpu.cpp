// arcane/tests/test_deepseek41_engram_cpu.cpp
//
// Wave-17F Track A (Phase 1): standalone CPU oracle + unit test for DeepSeek-V4.1-Flash-1017
// (GGUF arch "deepseek41", 748B-A16B). Host-only, including sampled Q5_K reads.
//
//   g++ -O2 -std=c++20 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror arcane/tests/test_deepseek41_engram_cpu.cpp -o /tmp/test_deepseek41_engram_cpu
//   /tmp/test_deepseek41_engram_cpu
//
// (a) Engram n-gram hash: the rolling XOR polynomial hash of the official engram.py (NgramHashState.forward) and of
//     llama.cpp's llama_model_deepseek41::engram_hash, both mirrored here and cross-checked against each other and
//     against hand-computed values: ple.ngram_size = 4, ple.heads_per_ngram = 8, engram.token_map compression,
//     engram.pad_token_id fill, sequence start (pos - s < 0), dead tokens (embedding / image positions, ids outside
//     the token map) blocking every longer shift, chunked prefill/decode and rollback. Also shows why Arcane's Qwen4
//     PLE hash (xe2_ops.hpp ple_compute_ngram_rows) is not reusable as-is (EOS cut, no token map, no dead tokens).
// (b) 4-stream Hyper-Connections (mHC): mixes = hc_fn . x_flat * rsqrt(mean(x_flat^2) + eps), H_pre = sigmoid + eps,
//     H_post = 2 sigmoid, H_res = Sinkhorn(softmax + eps, 20 iterations) doubly stochastic, collapse (hc_pre) and
//     residual mix (hc_post). Two float formulations (official kernel.py vs llama.cpp's fused ggml-cpu op) against a
//     double oracle.
// (c) Split GGUF header smoke on the local Unsloth UD-IQ2_XXS shards: KV metadata and tensor descriptors only
//     (shard 1 is metadata-only, ~5.8 MB; shards 2-6 are read up to the end of their tensor tables, <= 24 KB each).
//     Missing files print an explicit SKIPPED line and do not fail, so offline CI passes.
//     Override the shard-1 path with DSV41_GGUF_SHARD1=<path>.
//
// (d) Production Engram history, split loader and double-buffered reader on synthetic and real shards.
//
// Mirrored sources (read-only):
//   llama.cpp-dsv41-20261108: src/models/deepseek41.cpp (load_arch_hparams, engram_hash),
//     src/models/deepseek4.cpp (build_hc_mixes, build_hc_sinkhorn, build_hc_pre, build_hc_post),
//     ggml/src/ggml-cpu/ops.cpp (ggml_compute_forward_dsv4_hc_comb_f32), src/llama-kv-cache.cpp (get_prev_tokens).
//   Official reference: experiments/own-xpu-runtime/data/dsv41-reference/{engram.py,model.py,kernel.py}.
// Blueprint: notes/2026-12-12-deepseek41-6xb70-blueprint.md.

#include "../src/models/deepseek41_engram.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static_assert(std::endian::native == std::endian::little, "GGUF is little-endian; this parser reads it in place");

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, ...)                                                                \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);        \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fputc('\n', stderr);                                                   \
        }                                                                               \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }           // [0, 1)
    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
    uint64_t below(uint64_t n) { return next() % n; }
};

bool is_prime(uint64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (uint64_t d = 3; d * d <= n; d += 2)
        if (n % d == 0) return false;
    return true;
}

// EngramLayout.from_args + find_next_prime: per (layer, n-gram size, head) the smallest unused prime above
// engram_vocab_size - 1, handed out in order and never reused, so the sequence is simply the first n primes.
std::vector<uint64_t> engram_primes(uint64_t engram_vocab_size, size_t n) {
    std::vector<uint64_t> out;
    for (uint64_t c = engram_vocab_size; out.size() < n; ++c)
        if (is_prime(c)) out.push_back(c);
    return out;
}

// =====================================================================================================================
// (a) Engram n-gram hash
// =====================================================================================================================
namespace engram {

constexpr int64_t kDead = -1;        // engram.py NgramHashState.DEAD == deepseek41.cpp DSV41_ENGRAM_DEAD
constexpr int32_t kTokenNull = -1;   // LLAMA_TOKEN_NULL: no history cell (before the sequence) or an embedding cell
constexpr uint32_t kMaxNgram = 16;

struct Params {
    uint32_t n_gram = 0;            // deepseek41.ple.ngram_size
    uint32_t heads_per_ngram = 0;   // deepseek41.ple.heads_per_ngram
    std::vector<uint32_t> layers;   // deepseek41.ple.layers (one Engram module per entry)
    std::vector<uint64_t> mult;     // deepseek41.ple.layer_multipliers [n_modules * n_gram]
    std::vector<uint64_t> offsets;  // deepseek41.ple.head_offsets      [n_modules * n_cols]
    std::vector<uint64_t> primes;   // deepseek41.ple.head_vocab_sizes  [n_modules * n_cols]
    std::vector<int32_t> token_map; // deepseek41.engram.token_map      [n_vocab] -> compressed id
    uint32_t pad_token_id = 0;      // deepseek41.engram.pad_token_id (raw id; the hash fills with token_map[pad])

    uint32_t n_modules() const { return static_cast<uint32_t>(layers.size()); }
    uint32_t n_cols() const { return n_gram >= 2 ? (n_gram - 1) * heads_per_ngram : 0; }
    int64_t pad() const { return token_map[pad_token_id]; }
};

// llama_model_deepseek41::load_arch_hparams rules, plus the bound that makes uint64 arithmetic equal to the
// reference's int64 torch arithmetic: every product token * multiplier stays below 2^63 (compute_hash_multipliers
// bounds the multipliers for exactly this), so nothing wraps and the XOR of non-negative values stays non-negative.
std::string validate(const Params& p, uint32_t n_layer) {
    const size_t n_e = p.n_modules(), n_gram = p.n_gram, n_cols = p.n_cols();
    if (n_e == 0) return "no Engram layers";
    if (n_cols == 0 || n_gram > kMaxNgram) return "n-gram geometry";
    if (p.mult.size() != n_e * n_gram || p.primes.size() != n_e * n_cols || p.offsets.size() != n_e * n_cols)
        return "array sizes";
    if (p.pad_token_id >= p.token_map.size()) return "pad id outside the token map";
    for (size_t e = 0; e < n_e; ++e)
        if (p.layers[e] >= n_layer || (e > 0 && p.layers[e] <= p.layers[e - 1])) return "Engram layers out of range/order";
    for (size_t c = 0; c < n_e * n_cols; ++c)
        if (p.primes[c] < 2 || p.offsets[c] + p.primes[c] > static_cast<uint64_t>(INT32_MAX)) return "bucket range";
    int64_t max_cid = 0;
    for (int32_t v : p.token_map) {
        if (v < 0) return "negative compressed id (would alias DEAD)";
        max_cid = std::max<int64_t>(max_cid, v);
    }
    for (uint64_t m : p.mult)
        if (max_cid > 0 && m > static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(max_cid))
            return "token * multiplier can exceed int64";
    return "";
}

// The rolling hash: rolling = t0*m0; for o = 1..n_gram-1: rolling ^= t_o*m_o, then every head of the (o+1)-gram
// takes rolling % prime + offset. Column order of deepseek41.cpp / engram.py: col = (o - 1) * heads_per_ngram + h.
void hash_core(const Params& p, uint32_t e, const uint64_t* toks, int32_t* out) {
    const uint32_t n_cols = p.n_cols();
    const uint64_t* mult = p.mult.data() + static_cast<size_t>(e) * p.n_gram;
    const uint64_t* primes = p.primes.data() + static_cast<size_t>(e) * n_cols;
    const uint64_t* offs = p.offsets.data() + static_cast<size_t>(e) * n_cols;
    uint64_t rolling = toks[0] * mult[0];
    for (uint32_t o = 1; o < p.n_gram; ++o) {
        rolling ^= toks[o] * mult[o];
        for (uint32_t h = 0; h < p.heads_per_ngram; ++h) {
            const uint32_t col = (o - 1) * p.heads_per_ngram + h;
            out[col] = static_cast<int32_t>(rolling % primes[col] + offs[col]);
        }
    }
}

// Mirror of llama_model_deepseek41::engram_hash for one token of a ubatch. `prev` is the get_prev_tokens layout:
// n_gram - 1 entries, oldest first, prev[n_prev - s] = token at pos - s, LLAMA_TOKEN_NULL where there is none.
// is_embd: the token is an embedding (image) input (no token ids or a mixed ubatch's embedding entry).
void hash_token_llama(const Params& p, uint32_t e, int32_t token, bool is_embd, int64_t pos, const int32_t* prev,
                      int32_t* out) {
    const int64_t pad = p.pad();
    const auto cid = [&](int32_t t) -> int64_t {
        return t < 0 || static_cast<size_t>(t) >= p.token_map.size() ? kDead : p.token_map[static_cast<size_t>(t)];
    };
    const uint32_t n_prev = p.n_gram - 1;
    std::array<uint64_t, kMaxNgram> toks{};
    // shift 0 is the token itself; once a shift is blocked (sequence start or dead token) every longer one is too
    int64_t c = is_embd ? kDead : cid(token);
    bool blocked = c == kDead;
    toks[0] = static_cast<uint64_t>(blocked ? pad : c);
    for (uint32_t s = 1; s < p.n_gram; ++s) {
        c = pos - static_cast<int64_t>(s) < 0 ? kDead : cid(prev[n_prev - s]);
        blocked = blocked || c == kDead;
        toks[s] = static_cast<uint64_t>(blocked ? pad : c);
    }
    hash_core(p, e, toks.data(), out);
}

// llama_kv_cache::get_prev_tokens for one position of a single text sequence: history[q] = token at position q,
// kTokenNull at embedding cells.
std::vector<int32_t> prev_tokens(const std::vector<int32_t>& history, int64_t pos, uint32_t n_prev) {
    std::vector<int32_t> prev(n_prev, kTokenNull);
    for (uint32_t j = 0; j < n_prev; ++j) {
        const int64_t q = pos - static_cast<int64_t>(n_prev - j);
        if (q >= 0) prev[j] = history[static_cast<size_t>(q)];
    }
    return prev;
}

// llama-style hash of a whole sequence: out[(pos * n_modules + e) * n_cols + col]. keep[pos] = false marks an
// embedding (image) position; such positions hold LLAMA_TOKEN_NULL in the KV history.
std::vector<int32_t> hash_sequence_llama(const Params& p, const std::vector<int32_t>& ids, const std::vector<bool>& keep) {
    const uint32_t n_e = p.n_modules(), n_cols = p.n_cols();
    std::vector<int32_t> history(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) history[i] = keep[i] ? ids[i] : kTokenNull;
    std::vector<int32_t> out(ids.size() * n_e * n_cols);
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto prev = prev_tokens(history, static_cast<int64_t>(i), p.n_gram - 1);
        for (uint32_t e = 0; e < n_e; ++e)
            hash_token_llama(p, e, ids[i], !keep[i], static_cast<int64_t>(i), prev.data(),
                             &out[(i * n_e + e) * n_cols]);
    }
    return out;
}

// Mirror of engram.py NgramHashState.forward. The cache holds the compressed id of every position (DEAD where the
// token mask is False) across prefill/decode calls; shift s reads cache[max(pos - s, 0)] and is blocked by pos < s or
// a DEAD source; a blocked shift blocks every longer one. Out-of-map ids throw (torch would raise on the gather).
class RefState {
public:
    explicit RefState(const Params& p) : p_(p) {}

    // Positions [start_pos, start_pos + ids.size()); start_pos below the cached length rewinds (speculative rollback),
    // exactly as the reference overwrites cache[start_pos : start_pos + seqlen]. Appends [n][n_modules][n_cols].
    void forward(const int32_t* ids, const bool* keep, size_t n, int64_t start_pos, std::vector<int32_t>& out) {
        if (start_pos < 0 || static_cast<size_t>(start_pos) > cache_.size()) throw std::logic_error("RefState: gap");
        cache_.resize(static_cast<size_t>(start_pos));
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= p_.token_map.size()) throw std::out_of_range("token id");
            cache_.push_back(keep && !keep[i] ? kDead : p_.token_map[static_cast<size_t>(ids[i])]);
        }
        const uint32_t n_e = p_.n_modules(), n_cols = p_.n_cols();
        std::array<uint64_t, kMaxNgram> toks{};
        for (size_t i = 0; i < n; ++i) {
            const int64_t pos = start_pos + static_cast<int64_t>(i);
            bool blocked = false;
            for (uint32_t shift = 0; shift < p_.n_gram; ++shift) {
                const int64_t src = cache_[static_cast<size_t>(std::max<int64_t>(pos - shift, 0))];
                blocked = blocked || pos < static_cast<int64_t>(shift) || src == kDead;
                toks[shift] = static_cast<uint64_t>(blocked ? p_.pad() : src);
            }
            const size_t base = out.size();
            out.resize(base + static_cast<size_t>(n_e) * n_cols);
            for (uint32_t e = 0; e < n_e; ++e) hash_core(p_, e, toks.data(), &out[base + static_cast<size_t>(e) * n_cols]);
        }
    }

private:
    const Params& p_;
    std::vector<int64_t> cache_;
};

// Mirror of Arcane include/kernels/norm_hc/xe2_ops.hpp ple_compute_ngram_rows (Qwen4 / qwen4exp PLE, one module):
// raw token ids, an EOS cuts the window and fills it with the EOS id, no token map, no dead tokens.
void qwen4_ple_rows(const int32_t* history, int pos, int n_gram, int heads, int eos, const uint64_t* mult,
                    const uint64_t* offs, const uint64_t* primes, int32_t* out) {
    std::vector<int64_t> ctx(static_cast<size_t>(n_gram));
    ctx[0] = history[pos];
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int32_t t = (cut || pos < s) ? -1 : history[pos - s];
        cut = cut || (t < 0) || (t == eos);
        ctx[static_cast<size_t>(s)] = cut ? eos : t;
    }
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * mult[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[static_cast<size_t>(j)]) * mult[j];
        for (int g = 0; g < heads; ++g) {
            const int h = (n - 2) * heads + g;
            out[h] = static_cast<int32_t>(mixed % primes[h] + offs[h]);
        }
    }
}

// Synthetic Engram geometry shaped like the real one: n_gram 4, 8 heads, 2 modules, real prime layout above
// vocab_size - 1, cumulative offsets across modules, odd multipliers below the compute_hash_multipliers bound.
Params synthetic_params(SplitMix64& rng, uint32_t raw_vocab, uint32_t compressed_vocab) {
    Params p;
    p.n_gram = 4;
    p.heads_per_ngram = 8;
    p.layers = {1, 14};
    const uint32_t n_cols = p.n_cols();
    p.primes = engram_primes(16000000, static_cast<size_t>(p.n_modules()) * n_cols);
    uint64_t acc = 0;
    for (uint64_t pr : p.primes) { p.offsets.push_back(acc); acc += pr; }
    const uint64_t bound = (static_cast<uint64_t>(INT64_MAX) / compressed_vocab) / 2;
    for (uint32_t i = 0; i < p.n_modules() * p.n_gram; ++i) p.mult.push_back(rng.below(bound) * 2 + 1);
    // surjective compression: the first `compressed_vocab` ids keep their id, the rest collapse onto random ids
    p.token_map.resize(raw_vocab);
    for (uint32_t t = 0; t < raw_vocab; ++t)
        p.token_map[t] = t < compressed_vocab ? static_cast<int32_t>(t) : static_cast<int32_t>(rng.below(compressed_vocab));
    p.pad_token_id = 2;
    return p;
}

void test_golden_small() {
    // Hand-computed: n_gram 3, 2 heads, one module; mult {3,5,7}; primes {11,13,17,19}; offsets {0,11,24,41};
    // token_map = identity on 0..9 except 7 -> 3; pad id 2 -> pad 2.
    Params p;
    p.n_gram = 3;
    p.heads_per_ngram = 2;
    p.layers = {0};
    p.mult = {3, 5, 7};
    p.primes = {11, 13, 17, 19};
    p.offsets = {0, 11, 24, 41};
    p.token_map = {0, 1, 2, 3, 4, 5, 6, 3, 8, 9};
    p.pad_token_id = 2;
    CHECK(validate(p, 1).empty(), "%s", validate(p, 1).c_str());

    // Text [4, 7, 9]:
    //   pos 0: toks [4,2,2]: 12^10=6  -> 6%11=6, 6%13+11=17;   6^14=8  -> 8%17+24=32, 8%19+41=49
    //   pos 1: toks [3,4,2]:  9^20=29 -> 7, 3+11=14;           29^14=19 -> 2+24=26, 0+41=41
    //   pos 2: toks [9,3,4]: 27^15=20 -> 9, 7+11=18;           20^28=8  -> 32, 49
    const std::vector<int32_t> want_text = {6, 17, 32, 49, 7, 14, 26, 41, 9, 18, 32, 49};
    // [4, IMG, 9, 5] (IMG = embedding position, mask False):
    //   pos 1: toks [2,2,2]:  6^10=12 -> 1, 12+11=23;  12^14=2 -> 26, 43
    //   pos 2: toks [9,2,2] (shift 1 dead; shift 2 blocked by the cascade although pos 0 is a live 4):
    //          27^10=17 -> 6, 4+11=15;  17^14=31 -> 14+24=38, 12+41=53
    //   pos 3: toks [5,9,2] (shift 2 reads the dead pos 1): 15^45=34 -> 1, 8+11=19;  34^14=44 -> 10+24=34, 6+41=47
    const std::vector<int32_t> want_img = {6, 17, 32, 49, 1, 23, 26, 43, 6, 15, 38, 53, 1, 19, 34, 47};

    const std::vector<int32_t> text = {4, 7, 9};
    const std::vector<bool> keep3(3, true);
    CHECK(hash_sequence_llama(p, text, keep3) == want_text, "llama-style golden text");
    std::vector<int32_t> got;
    RefState ref(p);
    ref.forward(text.data(), nullptr, text.size(), 0, got);
    CHECK(got == want_text, "reference-style golden text");

    const std::vector<int32_t> img = {4, 0, 9, 5};  // id at the image position is irrelevant (masked)
    const std::vector<bool> keep_img = {true, false, true, true};
    CHECK(hash_sequence_llama(p, img, keep_img) == want_img, "llama-style golden image span");
    got.clear();
    RefState ref2(p);
    const bool mask_img[4] = {true, false, true, true};
    ref2.forward(img.data(), mask_img, img.size(), 0, got);
    CHECK(got == want_img, "reference-style golden image span");

    // token_map collapse: raw 3 and raw 7 share compressed id 3, so [4,3,9] hashes as [4,7,9] everywhere
    CHECK(hash_sequence_llama(p, {4, 3, 9}, keep3) == want_text, "token_map collapse");
    // llama.cpp maps an id outside the token map to DEAD: same as an embedding position
    CHECK(hash_sequence_llama(p, {4, 50, 9, 5}, std::vector<bool>(4, true)) == want_img, "out-of-map id == dead");
    std::printf("PASS (a) golden hand-computed Engram hash (text, image span, cascade, collapse, out-of-map)\n");
}

void test_random_cross_check() {
    SplitMix64 rng{0xD5A41E9A};
    const Params p = synthetic_params(rng, 1000, 700);
    CHECK(validate(p, 40).empty(), "%s", validate(p, 40).c_str());
    const uint32_t n_e = p.n_modules(), n_cols = p.n_cols(), row = n_e * n_cols;
    size_t positions = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const size_t n = 1 + rng.below(300);
        std::vector<int32_t> ids(n);
        std::vector<bool> keep(n, true);
        for (size_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(rng.below(1000));
        // image spans of 1..12 positions in about a third of the trials
        if (trial % 3 == 0)
            for (int sp = 0; sp < 3; ++sp) {
                const size_t a = rng.below(n), len = 1 + rng.below(12);
                for (size_t i = a; i < std::min(n, a + len); ++i) keep[i] = false;
            }
        const auto llama = hash_sequence_llama(p, ids, keep);
        std::unique_ptr<bool[]> mask(new bool[n]);
        for (size_t i = 0; i < n; ++i) mask[i] = keep[i];

        std::vector<int32_t> one_shot;
        RefState r1(p);
        r1.forward(ids.data(), mask.get(), n, 0, one_shot);
        CHECK(one_shot == llama, "trial %d: reference one-shot vs llama-style (n=%zu)", trial, n);

        // chunked prefill + one-token decode steps: same rows (the cache carries the history)
        std::vector<int32_t> chunked;
        RefState r2(p);
        for (size_t s = 0; s < n;) {
            const size_t c = s < n / 2 ? 1 + rng.below(64) : 1;
            const size_t m = std::min(c, n - s);
            r2.forward(ids.data() + s, mask.get() + s, m, static_cast<int64_t>(s), chunked);
            s += m;
        }
        CHECK(chunked == llama, "trial %d: chunked reference vs llama-style", trial);

        // rollback: run a wrong suffix, rewind to q and replay the true suffix; rows from q on must match
        if (n > 8) {
            const size_t q = 1 + rng.below(n - 1);
            std::vector<int32_t> wrong(ids.begin() + static_cast<long>(q), ids.end());
            for (auto& t : wrong) t = static_cast<int32_t>(rng.below(1000));
            std::vector<int32_t> tmp;
            RefState r3(p);
            r3.forward(ids.data(), mask.get(), q, 0, tmp);
            r3.forward(wrong.data(), mask.get() + q, n - q, static_cast<int64_t>(q), tmp);
            std::vector<int32_t> redo;
            r3.forward(ids.data() + q, mask.get() + q, n - q, static_cast<int64_t>(q), redo);
            CHECK(std::equal(redo.begin(), redo.end(), llama.begin() + static_cast<long>(q * row)),
                  "trial %d: rollback replay at %zu", trial, q);
        }

        // locality: changing the token at q changes rows only at q .. q + n_gram - 1
        if (n > 1) {
            const size_t q = rng.below(n);
            auto ids2 = ids;
            ids2[q] = static_cast<int32_t>((ids[q] + 1 + static_cast<int32_t>(rng.below(698))) % 700);
            const auto llama2 = hash_sequence_llama(p, ids2, keep);
            for (size_t i = 0; i < n; ++i) {
                const bool same = std::equal(llama.begin() + static_cast<long>(i * row),
                                             llama.begin() + static_cast<long>((i + 1) * row),
                                             llama2.begin() + static_cast<long>(i * row));
                if (i < q || i >= q + p.n_gram) CHECK(same, "trial %d: row %zu changed by token %zu", trial, i, q);
            }
        }

        // every id inside its head's bucket range
        for (size_t i = 0; i < n; ++i)
            for (uint32_t e = 0; e < n_e; ++e)
                for (uint32_t c = 0; c < n_cols; ++c) {
                    const int64_t v = llama[(i * n_e + e) * n_cols + c];
                    const uint64_t lo = p.offsets[e * n_cols + c], pr = p.primes[e * n_cols + c];
                    CHECK(v >= static_cast<int64_t>(lo) && v < static_cast<int64_t>(lo + pr), "bucket range");
                }
        positions += n;
    }
    std::printf("PASS (a) reference engram.py vs llama.cpp engram_hash: %zu positions, chunked/decode/rollback/locality\n",
                positions);
}

void test_qwen4_ple_not_reusable() {
    // Identity token map, pad == EOS, one module: equal to Qwen4's PLE hash until an EOS appears mid-window.
    SplitMix64 rng{0x0E05};
    Params p = synthetic_params(rng, 500, 500);
    p.layers = {1};
    p.mult.resize(p.n_gram);
    p.primes.resize(p.n_cols());
    p.offsets.resize(p.n_cols());
    for (uint32_t t = 0; t < 500; ++t) p.token_map[t] = static_cast<int32_t>(t);
    const int eos = 1;
    p.pad_token_id = eos;
    CHECK(validate(p, 40).empty(), "%s", validate(p, 40).c_str());
    const uint32_t n_cols = p.n_cols();
    std::vector<int32_t> ids(64);
    for (auto& t : ids) t = static_cast<int32_t>(2 + rng.below(498));  // no EOS
    const std::vector<bool> keep(ids.size(), true);
    auto dsv = hash_sequence_llama(p, ids, keep);
    std::vector<int32_t> q(n_cols);
    bool equal_no_eos = true;
    for (size_t i = 0; i < ids.size(); ++i) {
        qwen4_ple_rows(ids.data(), static_cast<int>(i), static_cast<int>(p.n_gram), static_cast<int>(p.heads_per_ngram),
                       eos, p.mult.data(), p.offsets.data(), p.primes.data(), q.data());
        equal_no_eos = equal_no_eos && std::equal(q.begin(), q.end(), dsv.begin() + static_cast<long>(i * n_cols));
    }
    CHECK(equal_no_eos, "without EOS the Qwen4 PLE hash equals the DSV4.1 hash (identity map, pad == EOS)");
    ids[30] = eos;  // EOS mid-sequence: Qwen4 cuts the window, DeepSeek-V4.1 hashes straight through it
    dsv = hash_sequence_llama(p, ids, keep);
    qwen4_ple_rows(ids.data(), 31, static_cast<int>(p.n_gram), static_cast<int>(p.heads_per_ngram), eos, p.mult.data(),
                   p.offsets.data(), p.primes.data(), q.data());
    CHECK(!std::equal(q.begin(), q.end(), dsv.begin() + 31 * static_cast<long>(n_cols)),
          "an EOS one position back must separate the two hashes");
    std::printf("PASS (a) Arcane Qwen4 PLE hash differs from Engram (EOS cut, no token map, no dead tokens)\n");
}

}  // namespace engram

// =====================================================================================================================
// (b) 4-stream Hyper-Connections with Sinkhorn H_res
// =====================================================================================================================
namespace hc {

constexpr int kHc = 4;
constexpr int kMix = (2 + kHc) * kHc;  // 24: [pre 4 | post 4 | comb 16]

// comb layout: c[src * 4 + dst] (= ggml idx idst + hc*isrc = kernel.py comb_frag[j=src][k=dst]);
// hc_post: out[dst] = post[dst] * f + sum_src comb[src][dst] * residual[src].

// Official formulation (kernel.py hc_split_sinkhorn_kernel): softmax over dst for each src (max-subtracted), / sum
// then + eps; one column pass (over src, per dst) dividing by (sum + eps); then iters - 1 x (row pass, column pass).
// Sums run in index order (the tilelang reduce order is the kernel's choice; an Arcane kernel pins its own and is
// gated against an oracle regenerated with that order).
template <class T>
void sinkhorn_ref(std::array<T, 16>& c, int iters, T eps) {
    for (int s = 0; s < kHc; ++s) {
        T mx = c[s * 4];
        for (int d = 1; d < kHc; ++d) mx = std::max(mx, c[s * 4 + d]);
        T sum = 0;
        for (int d = 0; d < kHc; ++d) { c[s * 4 + d] = std::exp(c[s * 4 + d] - mx); sum += c[s * 4 + d]; }
        for (int d = 0; d < kHc; ++d) c[s * 4 + d] = c[s * 4 + d] / sum + eps;
    }
    const auto norm_cols = [&] {  // over src for each dst
        for (int d = 0; d < kHc; ++d) {
            T sum = 0;
            for (int s = 0; s < kHc; ++s) sum += c[s * 4 + d];
            for (int s = 0; s < kHc; ++s) c[s * 4 + d] = c[s * 4 + d] / (sum + eps);
        }
    };
    const auto norm_rows = [&] {  // over dst for each src
        for (int s = 0; s < kHc; ++s) {
            T sum = 0;
            for (int d = 0; d < kHc; ++d) sum += c[s * 4 + d];
            for (int d = 0; d < kHc; ++d) c[s * 4 + d] = c[s * 4 + d] / (sum + eps);
        }
    };
    norm_cols();
    for (int i = 1; i < iters; ++i) { norm_rows(); norm_cols(); }
}

// llama.cpp's fused CPU op (ggml_compute_forward_dsv4_hc_comb_f32): softmax * (1/sum) + eps, and the norm passes sum
// starting from eps and multiply by the reciprocal. Same algorithm, different float rounding.
void sinkhorn_ggml_cpu(std::array<float, 16>& c, int iters, float eps) {
    for (int s = 0; s < kHc; ++s) {
        float mx = -INFINITY;
        for (int d = 0; d < kHc; ++d) mx = std::max(mx, c[s * 4 + d]);
        float sum = 0.0f;
        for (int d = 0; d < kHc; ++d) { c[s * 4 + d] = std::exp(c[s * 4 + d] - mx); sum += c[s * 4 + d]; }
        const float inv = 1.0f / sum;
        for (int d = 0; d < kHc; ++d) c[s * 4 + d] = c[s * 4 + d] * inv + eps;
    }
    const auto norm_cols = [&] {
        for (int d = 0; d < kHc; ++d) {
            float sum = eps;
            for (int s = 0; s < kHc; ++s) sum += c[s * 4 + d];
            const float inv = 1.0f / sum;
            for (int s = 0; s < kHc; ++s) c[s * 4 + d] *= inv;
        }
    };
    const auto norm_rows = [&] {
        for (int s = 0; s < kHc; ++s) {
            float sum = eps;
            for (int d = 0; d < kHc; ++d) sum += c[s * 4 + d];
            const float inv = 1.0f / sum;
            for (int d = 0; d < kHc; ++d) c[s * 4 + d] *= inv;
        }
    };
    norm_cols();
    for (int i = 1; i < iters; ++i) { norm_rows(); norm_cols(); }
}

template <class T>
T sigmoid(T v) { return T(1) / (T(1) + std::exp(-v)); }

template <class T>
struct Mix {
    std::array<T, kHc> pre{}, post{};
    std::array<T, 16> comb{};
};

// model.py Block.hc_mixes: mixes = (hc_fn . x_flat) * rsqrt(mean(x_flat^2) + norm_eps), then hc_split_sinkhorn.
// fn: [kMix][4*D] row-major (GGUF hc_*_fn is {4*D, 24}: ne0 = 4*D contiguous per mix). Accumulates in T, index order.
template <class T>
std::array<T, kMix> hc_mixes(const std::vector<float>& fn, const std::vector<float>& x, int D, T norm_eps) {
    const size_t K = static_cast<size_t>(kHc) * D;
    T ss = 0;
    for (size_t k = 0; k < K; ++k) ss += T(x[k]) * T(x[k]);
    const T rsqrt = T(1) / std::sqrt(ss / T(K) + norm_eps);
    std::array<T, kMix> m{};
    for (int r = 0; r < kMix; ++r) {
        T acc = 0;
        for (size_t k = 0; k < K; ++k) acc += T(fn[static_cast<size_t>(r) * K + k]) * T(x[k]);
        m[r] = acc * rsqrt;
    }
    return m;
}

template <class T>
Mix<T> hc_split(const std::array<T, kMix>& m, const std::array<float, 3>& scale, const std::array<float, kMix>& base,
                int iters, T hc_eps) {
    Mix<T> out;
    for (int j = 0; j < kHc; ++j) {
        out.pre[j] = sigmoid(m[j] * T(scale[0]) + T(base[j])) + hc_eps;
        out.post[j] = T(2) * sigmoid(m[kHc + j] * T(scale[1]) + T(base[kHc + j]));
    }
    for (int i = 0; i < 16; ++i) out.comb[i] = m[2 * kHc + i] * T(scale[2]) + T(base[2 * kHc + i]);
    sinkhorn_ref(out.comb, iters, hc_eps);
    return out;
}

// hc_pre: y = sum_j pre[j] * x[j]
template <class T>
std::vector<T> hc_pre(const std::vector<float>& x, const std::array<T, kHc>& pre, int D) {
    std::vector<T> y(static_cast<size_t>(D), T(0));
    for (int j = 0; j < kHc; ++j)
        for (int d = 0; d < D; ++d) y[d] += pre[j] * T(x[static_cast<size_t>(j) * D + d]);
    return y;
}

// hc_post: out[dst] = post[dst] * f + sum_src comb[src][dst] * res[src]
template <class T>
std::vector<T> hc_post(const std::vector<float>& f, const std::vector<float>& res, const Mix<T>& mx, int D) {
    std::vector<T> out(static_cast<size_t>(kHc) * D);
    for (int dst = 0; dst < kHc; ++dst)
        for (int d = 0; d < D; ++d) {
            T acc = mx.post[dst] * T(f[d]);
            for (int src = 0; src < kHc; ++src) acc += mx.comb[src * 4 + dst] * T(res[static_cast<size_t>(src) * D + d]);
            out[static_cast<size_t>(dst) * D + d] = acc;
        }
    return out;
}

constexpr int kIters = 20;          // deepseek41.hyper_connection.sinkhorn_iterations
constexpr float kHcEps = 1e-6f;     // deepseek41.hyper_connection.epsilon (9.999999974752427e-07 in the GGUF)
constexpr float kNormEps = 1e-20f;  // deepseek41.attention.layer_norm_rms_epsilon (9.999999682655225e-21)

void test_sinkhorn() {
    // uniform logits: every entry bit-identical, at the eps fixed point (1 - eps) / 4
    for (int variant = 0; variant < 2; ++variant) {
        std::array<float, 16> c;
        c.fill(0.37f);
        if (variant == 0) sinkhorn_ref(c, kIters, kHcEps); else sinkhorn_ggml_cpu(c, kIters, kHcEps);
        bool same = true;
        for (float v : c) same = same && std::memcmp(&v, &c[0], sizeof(float)) == 0;
        CHECK(same, "variant %d: uniform input must give bit-identical entries", variant);
        CHECK(std::fabs(c[0] - 0.25f) <= 1e-6f, "variant %d: uniform entry %.9g", variant, static_cast<double>(c[0]));
    }

    SplitMix64 rng{0x51A4};
    double max_ref_f64 = 0, max_ggml_ref = 0, max_col = 0, max_row20 = 0, max_row_f32_vs_f64 = 0;
    long ggml_bit_diff = 0, entries = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const double amp = trial < 1000 ? 2.0 : 6.0;  // moderate, then large logits
        std::array<float, 16> c32;
        std::array<double, 16> c64;
        for (int i = 0; i < 16; ++i) { c32[i] = static_cast<float>(rng.uniform(-amp, amp)); c64[i] = c32[i]; }
        auto g32 = c32;
        sinkhorn_ref(c32, kIters, kHcEps);
        sinkhorn_ggml_cpu(g32, kIters, kHcEps);
        sinkhorn_ref(c64, kIters, static_cast<double>(kHcEps));
        for (int i = 0; i < 16; ++i) {
            CHECK(std::isfinite(c32[i]) && c32[i] > 0.0f, "trial %d: entry %d not positive finite", trial, i);
            max_ref_f64 = std::max(max_ref_f64, std::fabs(c32[i] - c64[i]));
            max_ggml_ref = std::max(max_ggml_ref, static_cast<double>(std::fabs(g32[i] - c32[i])));
            ggml_bit_diff += std::memcmp(&g32[i], &c32[i], sizeof(float)) != 0;
            ++entries;
        }
        for (int k = 0; k < kHc; ++k) {
            double col = 0, row32 = 0, row64 = 0;
            for (int j = 0; j < kHc; ++j) { col += c32[j * 4 + k]; row32 += c32[k * 4 + j]; row64 += c64[k * 4 + j]; }
            max_col = std::max(max_col, std::fabs(col - 1.0));        // exact after the final column pass
            max_row_f32_vs_f64 = std::max(max_row_f32_vs_f64, std::fabs(row32 - row64));
            if (trial < 1000) max_row20 = std::max(max_row20, std::fabs(row64 - 1.0));
        }
    }
    CHECK(max_ref_f64 <= 2e-6, "f32 official vs f64: %.3g", max_ref_f64);
    CHECK(max_ggml_ref <= 2e-6, "ggml fused vs official f32: %.3g", max_ggml_ref);
    CHECK(max_col <= 4e-6, "column sums (over src per dst) after the final pass: %.3g", max_col);
    CHECK(max_row_f32_vs_f64 <= 4e-6, "f32 row sums track f64: %.3g", max_row_f32_vs_f64);
    CHECK(max_row20 <= 1e-3, "|logits|<=2: row sums (over dst per src) after 20 iterations: %.3g", max_row20);

    // convergence: the eps-regularised iteration tends to a doubly stochastic matrix (both sums -> 1 - O(eps))
    double max_lim = 0;
    for (int trial = 0; trial < 200; ++trial) {
        std::array<double, 16> c64;
        for (auto& v : c64) v = rng.uniform(-6, 6);
        sinkhorn_ref(c64, 2000, 1e-6);
        for (int k = 0; k < kHc; ++k) {
            double col = 0, row = 0;
            for (int j = 0; j < kHc; ++j) { col += c64[j * 4 + k]; row += c64[k * 4 + j]; }
            max_lim = std::max({max_lim, std::fabs(col - 1.0), std::fabs(row - 1.0)});
        }
    }
    CHECK(max_lim <= 1e-5, "2000 iterations: doubly stochastic within %.3g", max_lim);
    std::printf("PASS (b) Sinkhorn 20 it: f32 vs f64 %.2g, ggml-fused vs official %.2g (%ld/%ld entries differ in bits), "
                "col dev %.2g, row dev %.2g (|logit|<=2), limit %.2g\n",
                max_ref_f64, max_ggml_ref, ggml_bit_diff, entries, max_col, max_row20, max_lim);
}

void test_hc_layer() {
    constexpr int D = 5120;  // deepseek41.embedding_length
    const size_t K = static_cast<size_t>(kHc) * D;
    SplitMix64 rng{0x4C0FFEE};
    double max_mix_rel = 0, max_post_rel = 0, max_pre_rel = 0, max_mass = 0;
    for (int trial = 0; trial < 6; ++trial) {
        std::vector<float> fn(static_cast<size_t>(kMix) * K), x(K), f(D);
        const double w = 3.0 / std::sqrt(static_cast<double>(K));
        for (auto& v : fn) v = static_cast<float>(rng.uniform(-w, w));
        for (auto& v : x) v = static_cast<float>(rng.uniform(-1.5, 1.5));
        for (auto& v : f) v = static_cast<float>(rng.uniform(-1, 1));
        const std::array<float, 3> scale = {static_cast<float>(rng.uniform(0.2, 1.5)), static_cast<float>(rng.uniform(0.2, 1.5)),
                                            static_cast<float>(rng.uniform(0.2, 1.5))};
        std::array<float, kMix> base;
        for (auto& v : base) v = static_cast<float>(rng.uniform(-1, 1));

        const auto m64 = hc_mixes<double>(fn, x, D, static_cast<double>(kNormEps));
        const auto m32 = hc_mixes<float>(fn, x, D, kNormEps);
        double mnorm = 0;
        for (int r = 0; r < kMix; ++r) mnorm = std::max(mnorm, std::fabs(m64[r]));
        for (int r = 0; r < kMix; ++r) max_mix_rel = std::max(max_mix_rel, std::fabs(m32[r] - m64[r]) / mnorm);

        // isolate the coefficient path: both precisions from the same (f64) mixes
        std::array<float, kMix> m64_as32;
        for (int r = 0; r < kMix; ++r) m64_as32[r] = static_cast<float>(m64[r]);
        const auto mx64 = hc_split<double>(m64, scale, base, kIters, static_cast<double>(kHcEps));
        const auto mx32 = hc_split<float>(m64_as32, scale, base, kIters, kHcEps);
        for (int j = 0; j < kHc; ++j) {
            CHECK(mx32.pre[j] >= kHcEps && mx32.pre[j] <= 1.0f + kHcEps, "H_pre range %g", static_cast<double>(mx32.pre[j]));
            CHECK(mx32.post[j] >= 0.0f && mx32.post[j] <= 2.0f, "H_post range %g", static_cast<double>(mx32.post[j]));
        }

        // collapse with the H_pre of this mix (V4.1 uses it one sublayer later: see the blueprint's single-pass mHC)
        const auto y64 = hc_pre<double>(x, mx64.pre, D);
        const auto y32 = hc_pre<float>(x, mx32.pre, D);
        for (int d = 0; d < D; ++d) max_pre_rel = std::max(max_pre_rel, std::fabs(y32[d] - y64[d]) / (std::fabs(y64[d]) + 1.0));

        const auto o64 = hc_post<double>(f, x, mx64, D);
        const auto o32 = hc_post<float>(f, x, mx32, D);
        for (size_t i = 0; i < K; ++i) max_post_rel = std::max(max_post_rel, std::fabs(o32[i] - o64[i]) / (std::fabs(o64[i]) + 1.0));

        // mass: four identical residual streams r and f = 0 give out[dst] = r * colsum(dst) = r (1 - O(eps))
        std::vector<float> same(K), zero(D, 0.0f);
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < kHc; ++j) same[static_cast<size_t>(j) * D + d] = x[d];
        const auto ms = hc_post<float>(zero, same, mx32, D);
        for (int dst = 0; dst < kHc; ++dst)
            for (int d = 0; d < D; ++d)
                max_mass = std::max(max_mass, std::fabs(static_cast<double>(ms[static_cast<size_t>(dst) * D + d]) - x[d]) /
                                                  (std::fabs(x[d]) + 1e-3));
    }
    CHECK(max_mix_rel <= 1e-4, "f32 mixes vs f64 (rel to max |mix|): %.3g", max_mix_rel);
    CHECK(max_pre_rel <= 1e-5, "hc_pre f32 vs f64: %.3g", max_pre_rel);
    CHECK(max_post_rel <= 1e-5, "hc_post f32 vs f64: %.3g", max_post_rel);
    CHECK(max_mass <= 8e-6, "identical streams keep their value through H_res: %.3g", max_mass);

    // identity pre-mix (model.py make_identity_pre_mix: one-hot copy 0) equals llama.cpp's copy-0 view, bit for bit
    std::vector<float> x(K);
    for (auto& v : x) v = static_cast<float>(rng.uniform(-3, 3));
    const auto y = hc_pre<float>(x, std::array<float, kHc>{1.0f, 0.0f, 0.0f, 0.0f}, D);
    CHECK(std::memcmp(y.data(), x.data(), sizeof(float) * D) == 0, "identity pre-mix must equal copy 0 bitwise");
    std::printf("PASS (b) HC layer D=5120: mixes f32/f64 %.2g, hc_pre %.2g, hc_post %.2g, identical-stream mass %.2g, "
                "identity pre-mix == copy 0\n", max_mix_rel, max_pre_rel, max_post_rel, max_mass);
}

}  // namespace hc

// =====================================================================================================================
// (c) Split GGUF header parser (metadata + tensor descriptors only)
// =====================================================================================================================
namespace gguf {

enum : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };

struct Value {
    uint32_t type = 0, arr_type = 0;
    uint64_t arr_len = 0;
    std::vector<uint64_t> u;   // integer scalars/arrays; signed values sign-extended
    std::vector<double> f;     // float scalars/arrays
    std::string s;             // string scalar
    std::vector<std::string> strs;  // string arrays up to kKeepStrings entries (tokenizer tables are counted only)
    bool is_signed = false;

    uint64_t as_u64(size_t i = 0) const { return u.at(i); }
    int64_t as_i64(size_t i = 0) const { return static_cast<int64_t>(u.at(i)); }
    double as_f64(size_t i = 0) const { return f.at(i); }
    size_t len() const { return type == ARR ? static_cast<size_t>(arr_len) : 1; }
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct File {
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0, header_end = 0, alignment = 32, data_start = 0, file_size = 0, max_end = 0;
    std::map<std::string, Value> kv;
    std::vector<TensorInfo> tensors;

    const Value& at(const std::string& k) const {
        const auto it = kv.find(k);
        if (it == kv.end()) throw std::runtime_error("missing GGUF key " + k);
        return it->second;
    }
    bool has(const std::string& k) const { return kv.count(k) != 0; }
};

struct TypeSize { uint32_t type, blck, bytes; const char* name; };
constexpr TypeSize kTypes[] = {
    {0, 1, 4, "F32"},       {1, 1, 2, "F16"},       {2, 32, 18, "Q4_0"},    {3, 32, 20, "Q4_1"},
    {6, 32, 22, "Q5_0"},    {7, 32, 24, "Q5_1"},    {8, 32, 34, "Q8_0"},    {9, 32, 36, "Q8_1"},
    {10, 256, 84, "Q2_K"},  {11, 256, 110, "Q3_K"}, {12, 256, 144, "Q4_K"}, {13, 256, 176, "Q5_K"},
    {14, 256, 210, "Q6_K"}, {15, 256, 292, "Q8_K"}, {16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"},
    {18, 256, 98, "IQ3_XXS"}, {19, 256, 50, "IQ1_S"}, {20, 32, 18, "IQ4_NL"}, {21, 256, 110, "IQ3_S"},
    {22, 256, 82, "IQ2_S"}, {23, 256, 136, "IQ4_XS"}, {24, 1, 1, "I8"},     {25, 1, 2, "I16"},
    {26, 1, 4, "I32"},      {27, 1, 8, "I64"},      {28, 1, 8, "F64"},      {29, 256, 56, "IQ1_M"},
    {30, 1, 2, "BF16"},     {39, 32, 17, "MXFP4"},
};
const TypeSize& type_size(uint32_t t) {
    for (const auto& ts : kTypes)
        if (ts.type == t) return ts;
    throw std::runtime_error("unknown ggml type " + std::to_string(t));
}

class Reader {
public:
    explicit Reader(const std::filesystem::path& p) : in_(p, std::ios::binary) {
        if (!in_) throw std::runtime_error("cannot open " + p.string());
    }
    template <class T> T get() {
        T v{};
        in_.read(reinterpret_cast<char*>(&v), sizeof(T));
        if (!in_) throw std::runtime_error("truncated GGUF header");
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t{1} << 26)) throw std::runtime_error("GGUF string too long");
        std::string s(static_cast<size_t>(n), '\0');
        in_.read(s.data(), static_cast<std::streamsize>(n));
        if (!in_) throw std::runtime_error("truncated GGUF string");
        pos_ += n;
        return s;
    }
    uint64_t pos() const { return pos_; }

private:
    std::ifstream in_;
    uint64_t pos_ = 0;
};

constexpr size_t kKeepStrings = 64;

void read_scalar(Reader& r, uint32_t t, Value& v) {
    switch (t) {
        case U8: v.u.push_back(r.get<uint8_t>()); break;
        case I8: v.u.push_back(static_cast<uint64_t>(static_cast<int64_t>(r.get<int8_t>()))); v.is_signed = true; break;
        case U16: v.u.push_back(r.get<uint16_t>()); break;
        case I16: v.u.push_back(static_cast<uint64_t>(static_cast<int64_t>(r.get<int16_t>()))); v.is_signed = true; break;
        case U32: v.u.push_back(r.get<uint32_t>()); break;
        case I32: v.u.push_back(static_cast<uint64_t>(static_cast<int64_t>(r.get<int32_t>()))); v.is_signed = true; break;
        case F32: v.f.push_back(r.get<float>()); break;
        case BOOL: v.u.push_back(r.get<uint8_t>() != 0); break;
        case U64: v.u.push_back(r.get<uint64_t>()); break;
        case I64: v.u.push_back(static_cast<uint64_t>(r.get<int64_t>())); v.is_signed = true; break;
        case F64: v.f.push_back(r.get<double>()); break;
        default: throw std::runtime_error("bad GGUF scalar type " + std::to_string(t));
    }
}

// Reads the KV block and the tensor descriptor table only; tensor payloads are never touched.
File parse_header(const std::filesystem::path& path) {
    File f;
    f.file_size = std::filesystem::file_size(path);
    Reader r(path);
    if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("bad GGUF magic in " + path.string());  // "GGUF"
    f.version = r.get<uint32_t>();
    f.n_tensors = r.get<uint64_t>();
    f.n_kv = r.get<uint64_t>();
    if (f.n_kv > 100000 || f.n_tensors > 1000000) throw std::runtime_error("implausible GGUF counts");
    for (uint64_t i = 0; i < f.n_kv; ++i) {
        std::string key = r.str();
        Value v;
        v.type = r.get<uint32_t>();
        if (v.type == STR) {
            v.s = r.str();
        } else if (v.type == ARR) {
            v.arr_type = r.get<uint32_t>();
            v.arr_len = r.get<uint64_t>();
            if (v.arr_len > (uint64_t{1} << 28)) throw std::runtime_error("GGUF array too long: " + key);
            for (uint64_t k = 0; k < v.arr_len; ++k) {
                if (v.arr_type == STR) {
                    std::string s = r.str();
                    if (v.strs.size() < kKeepStrings) v.strs.push_back(std::move(s));
                } else if (v.arr_type == ARR) {
                    throw std::runtime_error("nested GGUF arrays are not used by this model");
                } else {
                    read_scalar(r, v.arr_type, v);
                }
            }
        } else {
            read_scalar(r, v.type, v);
        }
        f.kv.emplace(std::move(key), std::move(v));
    }
    if (f.has("general.alignment")) f.alignment = f.at("general.alignment").as_u64();
    for (uint64_t i = 0; i < f.n_tensors; ++i) {
        TensorInfo t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        if (nd == 0 || nd > 4) throw std::runtime_error("bad tensor rank for " + t.name);
        uint64_t n = 1;
        for (uint32_t d = 0; d < nd; ++d) { t.ne.push_back(r.get<uint64_t>()); n *= t.ne.back(); }
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        const TypeSize& ts = type_size(t.type);
        if (t.ne[0] % ts.blck) throw std::runtime_error("row not a whole number of blocks: " + t.name);
        t.nbytes = n / ts.blck * ts.bytes;
        f.max_end = std::max(f.max_end, t.offset + t.nbytes);
        f.tensors.push_back(std::move(t));
    }
    f.header_end = r.pos();
    f.data_start = (f.header_end + f.alignment - 1) / f.alignment * f.alignment;
    return f;
}

}  // namespace gguf

namespace ondisk {

const char* kDefaultShard1 =
    "/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1017-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf";

std::vector<uint64_t> u64s(const gguf::Value& v) { return v.u; }

engram::Params engram_from_gguf(const gguf::File& f) {
    engram::Params p;
    p.n_gram = static_cast<uint32_t>(f.at("deepseek41.ple.ngram_size").as_u64());
    p.heads_per_ngram = static_cast<uint32_t>(f.at("deepseek41.ple.heads_per_ngram").as_u64());
    for (uint64_t l : f.at("deepseek41.ple.layers").u) p.layers.push_back(static_cast<uint32_t>(l));
    p.mult = u64s(f.at("deepseek41.ple.layer_multipliers"));
    p.offsets = u64s(f.at("deepseek41.ple.head_offsets"));
    p.primes = u64s(f.at("deepseek41.ple.head_vocab_sizes"));
    for (uint64_t t : f.at("deepseek41.engram.token_map").u) p.token_map.push_back(static_cast<int32_t>(static_cast<int64_t>(t)));
    p.pad_token_id = static_cast<uint32_t>(f.at("deepseek41.engram.pad_token_id").as_u64());
    return p;
}

const std::vector<int32_t> fixture = {0, 2, 100, 5000, 128000, 7, 7, 7, 1, 42, 129279, 99091};

void check_shard1(const gguf::File& f, uint64_t& total_rows_out) {
    const auto u = [&](const char* k) { return f.at(k).as_u64(); };
    const auto arr = [&](const char* k) { return f.at(k).u; };
    CHECK(f.version == 3, "GGUF version %u", f.version);
    CHECK(f.n_tensors == 0, "shard 1 is metadata-only, has %" PRIu64 " tensors", f.n_tensors);
    CHECK(f.at("general.architecture").s == "deepseek41", "arch %s", f.at("general.architecture").s.c_str());
    CHECK(u("split.no") == 0 && u("split.count") == 6 && u("split.tensors.count") == 1043, "split keys");
    CHECK(u("deepseek41.block_count") == 40 && u("deepseek41.embedding_length") == 5120, "trunk geometry");
    CHECK(u("deepseek41.attention.head_count") == 64 && u("deepseek41.attention.head_count_kv") == 1, "heads");
    CHECK(u("deepseek41.attention.key_length") == 512 && u("deepseek41.attention.value_length") == 512 &&
              u("deepseek41.rope.dimension_count") == 64 && u("deepseek41.attention.q_lora_rank") == 1280,
          "MLA geometry");
    CHECK(u("deepseek41.attention.output_group_count") == 8 && u("deepseek41.attention.output_lora_rank") == 1024,
          "grouped output LoRA");
    CHECK(u("deepseek41.expert_count") == 384 && u("deepseek41.expert_used_count") == 6 &&
              u("deepseek41.expert_feed_forward_length") == 2304 && u("deepseek41.expert_shared_count") == 1 &&
              u("deepseek41.expert_gating_func") == 4,
          "MoE geometry (gating 4 = sqrt(softplus))");
    CHECK(f.at("deepseek41.expert_weights_scale").as_f64() == 1.5 && u("deepseek41.expert_weights_norm") == 1, "route scale");
    CHECK(u("deepseek41.hyper_connection.count") == 4 && u("deepseek41.hyper_connection.sinkhorn_iterations") == 20 &&
              static_cast<float>(f.at("deepseek41.hyper_connection.epsilon").as_f64()) == hc::kHcEps,
          "HC keys");
    CHECK(static_cast<float>(f.at("deepseek41.attention.layer_norm_rms_epsilon").as_f64()) == hc::kNormEps, "rms eps");
    CHECK(u("deepseek41.attention.sliding_window") == 128 && u("deepseek41.attention.indexer.top_k") == 512 &&
              u("deepseek41.attention.indexer.head_count") == 32 && u("deepseek41.attention.indexer.key_length") == 128,
          "window / indexer");
    for (const char* k : {"deepseek41.swiglu_clamp_exp", "deepseek41.swiglu_clamp_shexp"}) {
        const auto& v = f.at(k);
        bool ok = v.len() == 40;
        for (double x : v.f) ok = ok && x == 10.0;
        CHECK(ok, "%s must be 40 x 10.0", k);
    }

    // kv / top-k source derivation of llama_model_deepseek41::load_arch_hparams
    const auto ratios = arr("deepseek41.attention.compress_ratios");
    const auto kv_src_l = arr("deepseek41.attention.kv_source_layers");
    const auto idx_src_l = arr("deepseek41.attention.indexer.source_layers");
    CHECK(ratios.size() == 43, "compress_ratios has %zu entries (40 trunk + 3 DSpark)", ratios.size());
    std::vector<int> kv_src(40, -1), topk_src(40, -1);
    int last_kv = -1, last_idx = -1;
    bool ok = true;
    for (int il = 0; il < 40; ++il) {
        const bool is_kv = std::count(kv_src_l.begin(), kv_src_l.end(), static_cast<uint64_t>(il)) > 0;
        const bool is_idx = std::count(idx_src_l.begin(), idx_src_l.end(), static_cast<uint64_t>(il)) > 0;
        ok = ok && !((is_kv || is_idx) && ratios[il] == 0);
        last_kv = is_kv ? il : last_kv;
        last_idx = is_idx ? il : last_idx;
        if (ratios[il] == 0) continue;
        ok = ok && ratios[il] <= 2 && last_kv >= 0 && last_idx >= last_kv && ratios[last_kv] == ratios[il] &&
             ratios[last_idx] == ratios[il];
        kv_src[il] = last_kv;
        topk_src[il] = last_idx;
    }
    CHECK(ok, "kv/index source rules");
    bool map_ok = kv_src[0] == -1 && kv_src[1] == -1;
    for (int il = 2; il < 40; ++il) {
        const int want_kv = il < 8 ? 2 : il < 14 ? 8 : il < 20 ? 14 : 20;
        const int want_idx = il < 20 ? want_kv : 20 + (il - 20) / 4 * 4;
        map_ok = map_ok && kv_src[il] == want_kv && topk_src[il] == want_idx &&
                 ratios[il] == (il < 20 ? 2u : 1u);
    }
    CHECK(map_ok, "layer -> (kv source, top-k source) map: 2..7->2, 8..13->8, 14..19->14, 20..39->20; top-k 20/24/28/32/36");
    const int cand = static_cast<int>(u("deepseek41.attention.indexer.candidate_source_layer"));
    CHECK(cand == 20 && topk_src[cand] == cand && u("deepseek41.attention.indexer.candidate_top_k_blocks") == 2048 &&
              u("deepseek41.attention.indexer.candidate_block_size") == 8,
          "candidate source (layer 20, 2048 blocks of 8)");

    // Engram constants
    const engram::Params p = engram_from_gguf(f);
    const std::string verr = engram::validate(p, 40);
    CHECK(verr.empty(), "Engram metadata: %s", verr.c_str());
    if (!verr.empty()) return;
    CHECK(p.n_gram == 4 && p.heads_per_ngram == 8 && p.layers == std::vector<uint32_t>({1, 14}), "ple geometry");
    CHECK(u("deepseek41.embedding_length_per_layer_input") == 256, "Engram head dim");
    const uint64_t evocab = u("deepseek41.engram.vocab_size"), cvocab = u("deepseek41.engram.compressed_vocab_size");
    CHECK(p.primes == engram_primes(evocab, p.primes.size()), "head_vocab_sizes = first 48 primes > engram.vocab_size-1");
    uint64_t acc = 0;
    bool cum = true;
    std::array<uint64_t, 2> module_rows{};
    for (size_t c = 0; c < p.primes.size(); ++c) {
        cum = cum && p.offsets[c] == acc;
        acc += p.primes[c];
        module_rows[c / p.n_cols()] += p.primes[c];
    }
    CHECK(cum, "head_offsets are cumulative across both modules (one shared table)");
    // official config.json engram_num_embeddings
    CHECK(module_rows[0] == 384006168 && module_rows[1] == 384016682, "rows per Engram module");
    CHECK(acc == 768022850, "Engram table rows %" PRIu64, acc);
    total_rows_out = acc;
    const uint64_t bound = (static_cast<uint64_t>(INT64_MAX) / cvocab) / 2;  // compute_hash_multipliers
    bool mult_ok = true;
    for (uint64_t m : p.mult) mult_ok = mult_ok && (m & 1) && m <= 2 * bound - 1;
    CHECK(mult_ok, "multipliers odd and within the int64 bound of compute_hash_multipliers");
    const auto& tokens = f.at("tokenizer.ggml.tokens");
    std::vector<bool> seen(static_cast<size_t>(cvocab), false);
    bool tm_ok = p.token_map.size() == tokens.arr_len;
    for (int32_t v : p.token_map) {
        tm_ok = tm_ok && v >= 0 && static_cast<uint64_t>(v) < cvocab;
        if (tm_ok) seen[static_cast<size_t>(v)] = true;
    }
    CHECK(tm_ok && std::all_of(seen.begin(), seen.end(), [](bool b) { return b; }),
          "token_map: %zu ids onto all %" PRIu64 " compressed ids", p.token_map.size(), cvocab);
    CHECK(p.pad() == 2, "pad = token_map[2] = %" PRId64, p.pad());

    // real-constant hash smoke (no table rows read): both mirrors agree, every id inside its bucket range
    const auto& ids = fixture;
    std::vector<bool> keep(ids.size(), true);
    keep[6] = false;  // one image position
    const auto llama = engram::hash_sequence_llama(p, ids, keep);
    std::vector<int32_t> ref;
    engram::RefState rs(p);
    std::unique_ptr<bool[]> mask(new bool[ids.size()]);
    for (size_t i = 0; i < ids.size(); ++i) mask[i] = keep[i];
    rs.forward(ids.data(), mask.get(), ids.size(), 0, ref);
    CHECK(llama == ref, "real constants: engram.py mirror vs llama.cpp mirror");
    uint64_t fnv = 0xcbf29ce484222325ull;
    bool range_ok = true;
    const uint32_t n_cols = p.n_cols();
    for (size_t i = 0; i < llama.size(); ++i) {
        const size_t c = (i / n_cols % p.n_modules()) * n_cols + i % n_cols;
        range_ok = range_ok && static_cast<uint64_t>(llama[i]) >= p.offsets[c] &&
                   static_cast<uint64_t>(llama[i]) < p.offsets[c] + p.primes[c];
        fnv = (fnv ^ static_cast<uint32_t>(llama[i])) * 0x100000001b3ull;
    }
    CHECK(range_ok, "real constants: ids inside bucket ranges");
    std::printf("PASS (c) shard 1: %" PRIu64 " KVs, deepseek41 geometry, kv/top-k source map, Engram constants "
                "(48 primes, cumulative offsets, %" PRIu64 " rows, odd bounded multipliers, surjective token map), "
                "real-constant hash fnv1a=%016" PRIx64 " (pos 0 module 0: %d %d ... %d)\n",
                f.n_kv, acc, fnv, llama[0], llama[1], llama[n_cols - 1]);
}

void test_split_gguf() {
    const char* env = std::getenv("DSV41_GGUF_SHARD1");
    const std::filesystem::path p1 = env && *env ? env : kDefaultShard1;
    if (!std::filesystem::exists(p1)) {
        std::printf("SKIPPED (c) split GGUF header smoke: %s not present (offline CI)\n", p1.string().c_str());
        return;
    }
    gguf::File f1;
    try {
        f1 = gguf::parse_header(p1);
    } catch (const std::exception& e) {
        CHECK(false, "parse %s: %s", p1.string().c_str(), e.what());
        return;
    }
    uint64_t engram_rows = 0;
    check_shard1(f1, engram_rows);

    const uint64_t n_split = f1.at("split.count").as_u64();
    const uint64_t n_total = f1.at("split.tensors.count").as_u64();
    const std::string name = p1.filename().string();
    const std::string tag = "-00001-of-";
    const size_t at = name.find(tag);
    if (at == std::string::npos) {
        std::printf("SKIPPED (c) shards 2..%" PRIu64 ": %s does not follow -NNNNN-of-MMMMM naming\n", n_split, name.c_str());
        return;
    }
    std::vector<gguf::TensorInfo> all;
    std::map<std::string, int> shard_of;
    bool complete = true;
    for (uint64_t k = 2; k <= n_split; ++k) {
        char num[32];
        std::snprintf(num, sizeof num, "-%05" PRIu64 "-of-", k);
        const auto pk = p1.parent_path() / (name.substr(0, at) + num + name.substr(at + tag.size()));
        if (!std::filesystem::exists(pk)) {
            std::printf("SKIPPED (c) shard %" PRIu64 " header: %s not present\n", k, pk.string().c_str());
            complete = false;
            continue;
        }
        gguf::File fk;
        try {
            fk = gguf::parse_header(pk);
        } catch (const std::exception& e) {
            CHECK(false, "parse %s: %s", pk.string().c_str(), e.what());
            complete = false;
            continue;
        }
        CHECK(fk.at("split.no").as_u64() == k - 1 && fk.at("split.count").as_u64() == n_split &&
                  fk.at("split.tensors.count").as_u64() == n_total,
              "shard %" PRIu64 " split keys", k);
        // header-only integrity: the descriptors account for the file byte for byte (up to final alignment)
        const uint64_t used = fk.data_start + fk.max_end;
        CHECK(fk.file_size >= used && fk.file_size - used < fk.alignment,
              "shard %" PRIu64 ": data_start %" PRIu64 " + payload %" PRIu64 " vs file %" PRIu64, k, fk.data_start,
              fk.max_end, fk.file_size);
        for (auto& t : fk.tensors) {
            shard_of[t.name] = static_cast<int>(k);
            all.push_back(std::move(t));
        }
    }
    if (!complete) return;
    CHECK(all.size() == n_total && shard_of.size() == n_total, "%zu tensors (%zu unique) vs split.tensors.count %" PRIu64,
          all.size(), shard_of.size(), n_total);

    uint64_t total = 0, experts = 0, mla = 0, ple_bytes = 0;
    std::map<std::string, uint64_t> by_type;
    bool ple_ok = false, ekv_ok = true, exp_ok = true;
    for (const auto& t : all) {
        total += t.nbytes;
        by_type[gguf::type_size(t.type).name] += t.nbytes;
        if (t.name.find("_exps.weight") != std::string::npos) {
            experts += t.nbytes;
            exp_ok = exp_ok && t.ne.size() == 3 && t.ne[2] == 384 &&
                     ((t.ne[0] == 5120 && t.ne[1] == 2304) || (t.ne[0] == 2304 && t.ne[1] == 5120));
        }
        for (const char* m : {".attn_q_a.", ".attn_q_b.", ".attn_kv.", ".attn_output_a.", ".attn_output_b."})
            if (t.name.find(m) != std::string::npos) mla += t.nbytes;
        if (t.name == "per_layer_token_embd.weight") {
            ple_bytes = t.nbytes;
            ple_ok = t.ne.size() == 2 && t.ne[0] == 256 && t.ne[1] == engram_rows && t.type == 13 &&
                     shard_of[t.name] == 6 && gguf::type_size(t.type).blck == t.ne[0];
        }
        if (t.name.find(".engram_kv.") != std::string::npos)
            ekv_ok = ekv_ok && t.ne.size() == 2 && t.ne[0] == 24 * 256 && t.ne[1] == 5120 * 5;
    }
    CHECK(ple_ok, "per_layer_token_embd.weight: [256, %" PRIu64 "] Q5_K in shard 6, one 176-byte super-block per row",
          engram_rows);
    CHECK(ekv_ok && exp_ok, "engram_kv [6144, 25600] and expert [*, *, 384] shapes");
    // exact header-derived byte totals (2026-12-12 census of the local Unsloth files)
    CHECK(total == 300469616416ull && ple_bytes == 135172021600ull && experts == 156881387520ull && mla == 5066405888ull,
          "byte totals: all %" PRIu64 ", Engram %" PRIu64 ", experts %" PRIu64 ", MLA %" PRIu64, total, ple_bytes, experts, mla);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("PASS (c) shards 1-6 headers: %zu tensors, %.3f GiB total = backbone %.3f GiB (experts %.3f, MLA %.3f) + "
                "Engram Q5_K %.3f GiB on NVMe; by type:",
                all.size(), total / gib, (total - ple_bytes) / gib, experts / gib, mla / gib, ple_bytes / gib);
    for (const auto& [k, v] : by_type) std::printf(" %s %.2f", k.c_str(), v / gib);
    std::printf("\n");
}

}  // namespace ondisk

// (d) Production split reader and speculative history
namespace reader {
namespace ds = b70::dsv41_engram;
namespace fs = std::filesystem;
using Block = std::array<uint8_t, 176>;
using Rows = std::vector<int32_t>;

template<class F> void must_reject(F call, const char* label) {
    bool rejected = false;
    try { call(); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected, "accepted %s", label);
}

void test_history(const ds::EngramMetadata& metadata, const engram::Params& p) {
    ds::EngramHistoryState state(metadata);
    // A restored cache keeps all mapped prefix cells, including DEAD cells,
    // but has no consumer for the prefix's row IDs. Check continuation and rewind.
    ds::EngramHistoryState replay(metadata), restored(metadata);
    Rows prefix(8193), discarded, got_tail, want_tail;
    for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = int32_t(i * 8191 % ds::kRaw);
    for (size_t i : {0u, 127u, 2047u, 4095u, 8191u}) prefix[i] = -1;
    prefix[4096] = ds::kRaw;
    const Rows tail{5, 7, 129279, 2, -1, 1};
    for (size_t n : {0u, 1u, 3u, 4u, 127u, 128u, 2047u, 2048u, 4095u, 4096u, 4097u, 8193u}) {
        replay.reset();
        for (size_t off = 0; off < n; off += 4096)
            replay.push_batch(prefix.data() + off, nullptr, std::min<size_t>(4096, n - off), discarded);
        restored.restore_text_prefix(prefix.data(), n);
        CHECK(restored.commit_pos() == n, "restore prefix length %zu", n);
        bool validity = true;
        for (size_t i = 0; i < n; ++i) validity = validity && restored.valid(i) == replay.valid(i);
        CHECK(validity, "restore prefix validity %zu", n);
        restored.push_batch(tail.data(), nullptr, tail.size(), got_tail);
        replay.push_batch(tail.data(), nullptr, tail.size(), want_tail);
        CHECK(got_tail == want_tail, "restore continuation rows %zu", n);
        const size_t rewind = n > 128 ? n - 127 : n / 2;
        replay.rewind_to(rewind);
        restored.rewind_to(rewind);
        const uint8_t mask[]{1, 0, 1, 1, 1, 1};
        restored.push_batch(tail.data(), mask, tail.size(), got_tail);
        replay.push_batch(tail.data(), mask, tail.size(), want_tail);
        CHECK(got_tail == want_tail && restored.commit_pos() == replay.commit_pos(),
              "restore then rewind from %zu to %zu", n, rewind);
    }
    must_reject([&] { restored.restore_text_prefix(nullptr, 1); }, "null restore prefix");
    restored.restore_text_prefix(nullptr, 0);
    CHECK(restored.commit_pos() == 0, "empty restore resets history");
    std::printf("PASS (d) history-only prefix restore: 12 lengths, validity, continuation and rewind\n");

    engram::RefState ref(p);
    Rows ids;
    std::vector<bool> keep;
    auto append = [&](Rows batch, std::vector<uint8_t> text = {}) {
        const auto start = state.commit_pos();
        Rows got, want, safe = batch;
        std::array<bool, 8> mask{};
        if (batch.size() > mask.size()) throw std::logic_error("oversized test chunk");
        state.push_batch(batch.data(), text.empty() ? nullptr : text.data(), batch.size(), got);
        for (size_t i = 0; i < batch.size(); ++i) {
            ids.push_back(batch[i]);
            keep.push_back(text.empty() || text[i]);
            // The Python gather rejects invalid IDs. Represent those DEAD cells
            // as masked positions there and feed the originals to the llama oracle.
            mask[i] = keep.back() && uint32_t(batch[i]) < p.token_map.size();
            if (!mask[i]) safe[i] = 0;
            CHECK(state.valid(start + i) == mask[i], "mask at %zu", start + i);
        }
        ref.forward(safe.data(), mask.data(), safe.size(), start, want);
        CHECK(got == want && state.commit_pos() == ids.size(), "RefState at %zu", start);
        auto llama = engram::hash_sequence_llama(p, ids, keep);
        CHECK(std::equal(got.begin(), got.end(), llama.begin() + start * 48, llama.end()), "llama at %zu", start);
    };
    append({12, 1, 810, 129279, 15}, {1, 1, 1, 1, 0});
    append({31, 45, 28, 29, 129280}, {0, 0, 1, 1, 1});
    append({1, 9, -7, 42});
    append({1234});
    const auto commit = state.commit_pos();
    append({2, 7, 15});
    append({8, 9, 21});
    state.rewind_to(commit);
    ids.resize(commit);
    keep.resize(commit);
    append({12345});
    append({42, 5, 9, 6});
    must_reject([&] { state.rewind_to(state.commit_pos() + 1); }, "history gap");
    state.reset();
    ids.clear();
    keep.clear();
    append({3, 1, 5, 10});
}

// Independent GGML reference. Decode two groups per packed byte, using
// arithmetic binary16 conversion and separate scale and minimum tables.
std::array<float, 256> dequantize_q5_K(const Block& b) {
    auto half = [&](int i) {
        const unsigned h = b[i] + 256u * b[i+1], e = (h >> 10) & 31, f = h & 1023;
        if (e == 31) throw std::runtime_error("nonfinite Q5_K block scale");
        const float v = std::ldexp(float(f + (e ? 1024 : 0)), e ? int(e) - 25 : -24);
        return h & 32768 ? -v : v;
    };
    const float d = half(0), dm = half(2);
    int scale[8], minimum[8];
    for (int i = 0; i < 4; ++i) {
        scale[i] = b[4+i] % 64;
        minimum[i] = b[8+i] % 64;
        scale[4+i] = b[12+i] % 16 + 16 * (b[4+i] / 64);
        minimum[4+i] = b[12+i] / 16 + 16 * (b[8+i] / 64);
    }
    std::array<float, 256> out;
    for (int j = 0; j < 128; ++j) {
        const int g = 2 * (j / 32), lane = j % 32;
        const int hi = b[16 + lane] >> g;
        const int lo = b[48 + j];
        out[g*32 + lane] = (d * scale[g]) * (lo % 16 + (hi & 1 ? 16 : 0)) - dm * minimum[g];
        out[(g+1)*32 + lane] = (d * scale[g+1]) * (lo / 16 + (hi & 2 ? 16 : 0)) - dm * minimum[g+1];
    }
    return out;
}

struct IndependentFile {
    int fd;
    uint64_t base;
    explicit IndependentFile(const fs::path& path) : fd(-1) {
        const auto header = gguf::parse_header(path);
        base = header.data_start + header.tensors.at(0).offset;
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("reference open");
    }
    ~IndependentFile() { ::close(fd); }
    void check(const Rows& rows, const std::vector<float>& got) const {
        CHECK(got.size() == rows.size() * 256, "expanded width");
        for (size_t i = 0; i < rows.size(); ++i) {
            Block b;
            const off_t off = base + uint64_t(rows[i]) * 176;
            size_t n = 0;
            while (n < b.size()) {
                const auto r = ::pread(fd, b.data() + n, b.size() - n, off + n);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) throw std::runtime_error("reference pread");
                n += size_t(r);
            }
            const auto want = dequantize_q5_K(b);
            CHECK(std::memcmp(want.data(), got.data() + i * 256, 256 * sizeof(float)) == 0,
                  "Q5_K mismatch at position %zu column %zu row %d", i / 24, i % 24, rows[i]);
            std::array<float, ds::kWidth> direct;
            ds::q5_k_dequant_row(b.data(), direct.data());
            CHECK(std::memcmp(direct.data(), got.data() + i * ds::kWidth, sizeof(direct)) == 0,
                  "expanded row differs from per-row Q5_K at index %zu", i);
        }
    }
};

void consume(ds::DeepSeek41EngramReader& reader, const IndependentFile& file,
             uint64_t gen, int module, const Rows& rows) {
    std::vector<float> out(rows.size() * 256, NAN);
    uint64_t wait = UINT64_MAX;
    reader.consume_or_read(gen, module, rows.data(), rows.size() / 24, out.data(), &wait);
    CHECK(wait != UINT64_MAX, "wait time missing");
    const auto counts = reader.read_counts(module);
    const std::set<int32_t> unique(rows.begin(), rows.end());
    CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == unique.size(), "pread dedup");
    if (unique.size() >= counts.size())
        CHECK(*std::min_element(counts.begin(), counts.end()) > 0, "all reader threads participated");
    file.check(rows, out);
}

void test_expansion(ds::DeepSeek41EngramReader& reader, const IndependentFile& ref) {
    constexpr size_t m = 6;
    Rows unique(m * ds::kCols), repeated(unique.size());
    for (size_t i = 0; i < unique.size(); ++i) {
        unique[i] = int32_t((i * 17) % unique.size());
        // Interleave first occurrences and repeats so first_dst[u] != u.
        repeated[i] = int32_t((i / 2) % ds::kCols);
    }
    consume(reader, ref, reader.start_prefetch(0, unique.data(), m), 0, unique);
    consume(reader, ref, reader.start_prefetch(0, repeated.data(), m), 0, repeated);
    const auto stale = reader.start_prefetch(0, unique.data(), m);
    reader.invalidate_pending();
    std::rotate(repeated.begin(), repeated.begin() + 7, repeated.end());
    consume(reader, ref, stale, 0, repeated);

    // The first destination of row 1 falls just outside the uint16_t range.
    // Consume twice with the same ticket to exercise index reconstruction.
    constexpr size_t late = size_t(UINT16_MAX) + 1;
    Rows wide((late / ds::kCols + 1) * ds::kCols, 0);
    wide[late] = wide[late + 1] = 1;
    const auto gen = reader.start_prefetch(1, wide.data(), wide.size() / ds::kCols);
    for (int pass = 0; pass < 2; ++pass)
        consume(reader, ref, gen, 1, wide);
}

// Time only FP32 expansion from a resident slab, excluding pread and dedup setup.
void benchmark_duplicate_expansion() {
    constexpr size_t count = 6 * ds::kCols;
    std::array<uint8_t, ds::kCols * ds::kRowBytes> slab;
    SplitMix64 rng{0x352};
    for (auto& byte : slab) byte = uint8_t(rng.next());
    for (size_t i = 0; i < ds::kCols; ++i) {
        slab[i * ds::kRowBytes + 1] = 0x29;
        slab[i * ds::kRowBytes + 3] = 0x34;
    }
    std::array<size_t, count> indices;
    for (size_t i = 0; i < count; ++i) indices[i] = i % ds::kCols;
    std::array<uint16_t, count> first_dst;
    std::vector<float> direct(count * ds::kWidth), dedup(direct.size());
    auto per_row = [&] {
        for (size_t i = 0; i < count; ++i)
            ds::q5_k_dequant_row(slab.data() + indices[i] * ds::kRowBytes, direct.data() + i * ds::kWidth);
    };
    auto once = [&] {
        ds::detail::expand_duplicate_q5_k_rows(slab.data(), indices.data(), count, dedup.data(), first_dst.data());
    };
    auto time_us = [](auto expand) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        expand();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    std::array<double, 31> before, after;
    for (size_t i = 0; i < before.size(); ++i) {
        if (i % 2 == 0) before[i] = time_us(per_row);
        after[i] = time_us(once);
        if (i % 2 != 0) before[i] = time_us(per_row);
        CHECK(std::memcmp(direct.data(), dedup.data(), direct.size() * sizeof(float)) == 0,
              "Q5_K duplicate microbenchmark mismatch");
    }
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    const auto mid = before.size() / 2;
    std::printf("Q5_K expansion only M=6 (%zu/%zu unique), median per-row %.2f us, dedup %.2f us, %.2fx\n",
                ds::kCols, count, before[mid], after[mid], before[mid] / after[mid]);
}

// Synthetic split uses full logical geometry but allocates only written
// filesystem blocks. Exercise non-default alignment and a nonzero tensor offset.
struct TempDir {
    fs::path dir;
    TempDir() {
        auto path = (fs::temp_directory_path() / "dsv41-XXXXXX").string();
        if (!::mkdtemp(path.data())) throw std::runtime_error("mkdtemp");
        dir = path;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

struct Writer {
    std::ofstream f;
    uint32_t table_type_;
    template<class T> void put(T v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
    void str(std::string_view s) {
        put<uint64_t>(s.size());
        f.write(s.data(), s.size());
    }
    void scalar(std::string_view key, uint32_t n) {
        str(key);
        put<uint32_t>(gguf::U32);
        put(n);
    }
    template<class T> void array(std::string_view key, uint32_t type, const std::vector<T>& a) {
        str(key);
        put<uint32_t>(gguf::ARR);
        put(type);
        put<uint64_t>(a.size());
        f.write(reinterpret_cast<const char*>(a.data()), a.size() * sizeof(T));
    }
    Writer(const fs::path& path, bool first, uint32_t table_type = 13, uint64_t split_count = 6,
           uint64_t split_no = 5) : f(path, std::ios::binary), table_type_(table_type) {
        f.exceptions(std::ios::badbit | std::ios::failbit);
        put<uint32_t>(0x46554747);
        put<uint32_t>(3);
        put<uint64_t>(first ? 0 : 1);
        put<uint64_t>(first ? 16 : 4);
        scalar("split.no", first ? 0 : split_no);
        scalar("split.count", split_count);
        scalar("split.tensors.count", 1043);
    }
    void metadata(const engram::Params& p) {
        str("general.architecture");
        put<uint32_t>(gguf::STR);
        str("deepseek41");
        scalar("deepseek41.block_count", 40);
        scalar("deepseek41.embedding_length_per_layer_input", 256);
        scalar("deepseek41.engram.vocab_size", 16000000);
        scalar("deepseek41.engram.compressed_vocab_size", 99092);
        scalar("deepseek41.engram.pad_token_id", p.pad_token_id);
        scalar("deepseek41.ple.ngram_size", p.n_gram);
        scalar("deepseek41.ple.heads_per_ngram", p.heads_per_ngram);
        array("deepseek41.ple.layers", gguf::U32, p.layers);
        array("deepseek41.ple.layer_multipliers", gguf::U64, p.mult);
        array("deepseek41.ple.head_vocab_sizes", gguf::U64, p.primes);
        array("deepseek41.ple.head_offsets", gguf::U64, p.offsets);
        array("deepseek41.engram.token_map", gguf::I32, p.token_map);
    }
    uint64_t table(uint64_t offset) {
        scalar("general.alignment", 128);
        str("per_layer_token_embd.weight");
        put<uint32_t>(2);
        put<uint64_t>(256);
        put<uint64_t>(768022850);
        put<uint32_t>(table_type_);
        put(offset);
        return (uint64_t(f.tellp()) + 127) / 128 * 128;
    }
};

using Q8Row = std::array<uint8_t, ds::kRowBytesQ8_0>;
constexpr std::array<uint16_t, 8> q8_scales{
    0x3c00, 0xbc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x3555, 0x7bff
};

Q8Row make_q8_0_row(int32_t row) {
    Q8Row raw{};
    for (size_t b = 0; b < 8; ++b) {
        const uint16_t h = q8_scales[(b + size_t(uint32_t(row))) % q8_scales.size()];
        raw[34 * b] = uint8_t(h);
        raw[34 * b + 1] = uint8_t(h >> 8);
        for (size_t j = 0; j < 32; ++j)
            raw[34 * b + 2 + j] = uint8_t(uint32_t(row) + uint32_t(b * 32 + j));
    }
    return raw;
}

// Independent GGML Q8_0 reference: arithmetic binary16 conversion and explicit signed-byte recovery.
std::array<float, 256> dequantize_q8_0(const Q8Row& raw) {
    std::array<float, 256> out{};
    for (size_t b = 0; b < 8; ++b) {
        const uint16_t h = uint16_t(raw[34 * b]) | (uint16_t(raw[34 * b + 1]) << 8);
        const unsigned e = (h >> 10) & 31, f = h & 1023;
        if (e == 31) throw std::runtime_error("nonfinite Q8_0 test scale");
        const float v = std::ldexp(float(f + (e ? 1024 : 0)), e ? int(e) - 25 : -24);
        const float d = h & 0x8000 ? -v : v;
        for (size_t j = 0; j < 32; ++j) {
            const unsigned u = raw[34 * b + 2 + j];
            const int q = u < 128 ? int(u) : int(u) - 256;
            out[b * 32 + j] = d * float(q);
        }
    }
    return out;
}

void test_q8_0() {
    CHECK(ds::kTypeQ8_0 == 8 && ds::kRowBytesQ8_0 == 272 && ds::engram_row_bytes(8) == 272,
          "Q8_0 GGUF row layout");
    const std::array<int32_t, 3> fixture_rows{0, 1, int32_t(ds::kRows - 1)};
    std::map<int32_t, Q8Row> raw_rows;
    for (int32_t row : fixture_rows) raw_rows.emplace(row, make_q8_0_row(row));
    const auto expected = dequantize_q8_0(raw_rows.at(0));
    std::array<float, 256> direct{}, dispatched{};
    ds::q8_0_dequant_row(raw_rows.at(0).data(), direct.data());
    ds::engram_dequant_row(ds::kTypeQ8_0, raw_rows.at(0).data(), dispatched.data());
    CHECK(std::memcmp(direct.data(), expected.data(), sizeof(direct)) == 0, "Q8_0 direct 0-ULP decode");
    CHECK(std::memcmp(dispatched.data(), expected.data(), sizeof(dispatched)) == 0, "Q8_0 dispatched 0-ULP decode");

    TempDir tmp;
    SplitMix64 rng{0x80a3c41};
    const auto p = engram::synthetic_params(rng, 129280, 99092);
    const auto first = tmp.dir / "UD-Q3_K_XL-00001-of-00008.gguf";
    Writer(first, true, 13, 8).metadata(p);
    const uint64_t extent = ds::kRows * uint64_t(ds::kRowBytesQ8_0);
    auto write_table = [&](const fs::path& path, uint64_t split_count, uint64_t split_no) {
        Writer w(path, false, ds::kTypeQ8_0, split_count, split_no);
        const uint64_t base = w.table(128) + 128;
        for (int32_t row : fixture_rows) {
            const auto& raw = raw_rows.at(row);
            w.f.seekp(base + uint64_t(row) * ds::kRowBytesQ8_0);
            w.f.write(reinterpret_cast<const char*>(raw.data()), raw.size());
        }
        w.f.close();
        CHECK(fs::file_size(path) == base + extent, "sparse Q8_0 table extent");
        return base;
    };

    Rows rows(3 * ds::kCols);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = fixture_rows[i % fixture_rows.size()];
    auto consume_q8 = [&](ds::DeepSeek41EngramReader& reader, uint64_t gen) {
        std::vector<float> out(rows.size() * ds::kWidth, NAN);
        reader.consume_or_read(gen, 0, rows.data(), rows.size() / ds::kCols, out.data());
        const auto counts = reader.read_counts(0);
        CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == fixture_rows.size(),
              "Q8_0 deduplicated logical reads");
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto want = dequantize_q8_0(raw_rows.at(rows[i]));
            CHECK(std::memcmp(out.data() + i * ds::kWidth, want.data(), ds::kWidth * sizeof(float)) == 0,
                  "Q8_0 gathered row %zu (row %d)", i, rows[i]);
        }
        return out;
    };

    const auto embedded_path = tmp.dir / "UD-Q3_K_XL-00008-of-00008.gguf";
    const auto embedded_base = write_table(embedded_path, 8, 7);
    auto embedded = ds::EngramModel::open(first);
    CHECK(embedded.table.tensor_type == ds::kTypeQ8_0 && embedded.table.row_bytes == ds::kRowBytesQ8_0 &&
          embedded.table.table_base_off == embedded_base, "8-shard UD-Q3_K_XL Q8_0 descriptor");

    const char* prior_cache = std::getenv("B70_DSV41_ENGRAM_CACHE_MIB");
    const bool had_cache = prior_cache != nullptr;
    const std::string prior_cache_value = had_cache ? prior_cache : "";
    CHECK(::setenv("B70_DSV41_ENGRAM_CACHE_MIB", "1", 1) == 0, "set Q8_0 cache budget");
    ds::DeepSeek41EngramReader fast(embedded.table, 1, 2);
    CHECK(fast.cache_stats().capacity_rows >= fixture_rows.size(), "Q8_0 RowCache capacity");
    const auto fast_first = consume_q8(fast, fast.start_prefetch(0, rows.data(), rows.size() / ds::kCols));
    const auto miss_stats = fast.cache_stats();
    CHECK(miss_stats.misses == fixture_rows.size() && miss_stats.hits == 0, "Q8_0 RowCache cold misses");
    const auto fast_second = consume_q8(fast, 0);
    const auto hit_stats = fast.cache_stats();
    CHECK(hit_stats.misses == fixture_rows.size() && hit_stats.hits == fixture_rows.size(),
          "Q8_0 RowCache warm hits");
    CHECK(std::memcmp(fast_first.data(), fast_second.data(), fast_first.size() * sizeof(float)) == 0,
          "Q8_0 RowCache hit/miss memcmp");

    ds::DeepSeek41EngramReader legacy(embedded.table, 0, 2);
    const auto legacy_out = consume_q8(legacy, legacy.start_prefetch(0, rows.data(), rows.size() / ds::kCols));
    CHECK(std::memcmp(fast_first.data(), legacy_out.data(), fast_first.size() * sizeof(float)) == 0,
          "Q8_0 fast/legacy memcmp");

    const auto sidecar_path = tmp.dir / "engram-Q8_0.gguf_file";
    const auto sidecar_base = write_table(sidecar_path, 1, 0);
    auto sidecar = ds::EngramModel::open(first, sidecar_path);
    CHECK(sidecar.table.tensor_type == ds::kTypeQ8_0 && sidecar.table.row_bytes == ds::kRowBytesQ8_0 &&
          sidecar.table.table_base_off == sidecar_base, "standalone --ple Q8_0 sidecar descriptor");
    ds::DeepSeek41EngramReader sidecar_reader(sidecar.table, 1, 1);
    const auto sidecar_out = consume_q8(sidecar_reader,
                                       sidecar_reader.start_prefetch(0, rows.data(), rows.size() / ds::kCols));
    CHECK(std::memcmp(fast_first.data(), sidecar_out.data(), fast_first.size() * sizeof(float)) == 0,
          "Q8_0 sidecar/embedded memcmp");
    if (had_cache) CHECK(::setenv("B70_DSV41_ENGRAM_CACHE_MIB", prior_cache_value.c_str(), 1) == 0,
                         "restore cache budget");
    else CHECK(::unsetenv("B70_DSV41_ENGRAM_CACHE_MIB") == 0, "clear Q8_0 cache budget");
    std::puts("PASS (d) Q8_0 0-ULP scales/int8, 8-shard embedded table, --ple sidecar, fast/legacy and RowCache");
}

void test_synthetic() {
    TempDir tmp;
    const auto first = tmp.dir / "metadata.gguf", last = tmp.dir / "table.gguf";
    SplitMix64 rng{0x51a7cafe};
    auto p = engram::synthetic_params(rng, 129280, 99092);
    p.mult[0] ^= 1;
    Writer(first, true).metadata(p);
    must_reject([&] { ds::load_metadata(first); }, "even multiplier");
    p.mult[0] ^= 1;
    Writer(first, true).metadata(p);

    Writer(last, false).table(UINT64_MAX - 127);
    must_reject([&] { ds::EngramTable::open(last); }, "overflowing tensor offset");
    Rows a(72), b(72);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = (i * 17) % 31;
        b[i] = 768022849 - (i * 3) % 29;
    }
    uint64_t base;
    {
        Writer w(last, false);
        base = w.table(128) + 128;
        Rows low(6 * ds::kCols);
        std::iota(low.begin(), low.end(), 0);
        for (const auto* rows : {&low, &b}) {
            for (int32_t row : std::set<int32_t>(rows->begin(), rows->end())) {
                Block block;
                for (auto& byte : block) byte = uint8_t(rng.next());
                block[1] = row == 0 ? 0 : 0x29;
                block[3] = row == 1 ? 0x80 : 0x34;
                auto expected = dequantize_q5_K(block);
                std::array<float, 256> direct{};
                ds::q5_k_dequant_row(block.data(), direct.data());
                CHECK(std::memcmp(direct.data(), expected.data(), sizeof(direct)) == 0, "direct row %d", row);
                w.f.seekp(base + uint64_t(row) * 176);
                w.f.write(reinterpret_cast<const char*>(block.data()), block.size());
            }
        }
    }
    const auto size = base + 135172021600ULL;
    CHECK(fs::file_size(last) == size, "sparse table extent");
    IndependentFile ref(last);
    auto load = [&] {
        auto model = ds::EngramModel::open(first, last);
        test_history(model.metadata, p);
        CHECK(model.table.table_base_off == base && ref.base == base, "aligned table offset");
        return ds::DeepSeek41EngramReader(model.table);
    };
    auto reader = load();  // model and its mapping owner have gone out of scope
    test_expansion(reader, ref);
    benchmark_duplicate_expansion();
    const auto g0 = reader.start_prefetch(0, a.data(), 3);
    const auto g1 = reader.start_prefetch(1, b.data(), 3);
    CHECK(g1 > g0 && g0 != 0, "distinct prefetch generations");
    consume(reader, ref, g1, 1, b);
    consume(reader, ref, g0, 0, a);
    const auto mismatch = reader.start_prefetch(0, a.data(), 3);
    std::reverse(a.begin(), a.end());
    consume(reader, ref, mismatch, 0, a);

    // Cancel both busy slabs and immediately reuse their storage. Consume
    // with the stale ticket and changed rows, then check a fresh hit.
    Rows abandoned(24 * 256);
    std::iota(abandoned.begin(), abandoned.end(), 10000);
    for (int trial = 0; trial < 8; ++trial) {
        const auto stale = reader.start_prefetch(0, abandoned.data(), 256);
        reader.start_prefetch(1, abandoned.data(), 256);
        reader.invalidate_pending();
        const auto fresh = reader.start_prefetch(1, b.data(), 3);
        CHECK(fresh > stale, "generation after rollback");
        consume(reader, ref, stale, 0, a);
        consume(reader, ref, fresh, 1, b);
        std::rotate(b.begin(), b.begin() + 1, b.end());
    }
    // With identical IDs, invalidate a completed request and change a row
    // underneath it. A stale hit would return the old value.
    const auto old = reader.start_prefetch(0, a.data(), 3);
    reader.invalidate_pending();
    {
        std::fstream edit(last, std::ios::in | std::ios::out | std::ios::binary);
        edit.exceptions(std::ios::badbit | std::ios::failbit);
        edit.seekp(base);
        Block zeros{};
        edit.write(reinterpret_cast<const char*>(zeros.data()), zeros.size());
    }
    consume(reader, ref, old, 0, a);
    must_reject([&] { reader.start_prefetch(0, a.data(), SIZE_MAX); }, "oversized batch");
    must_reject([&] { reader.start_prefetch(2, a.data(), 1); }, "unknown module");
    for (int bad : {-1, 768022850}) {
        a[0] = bad;
        must_reject([&] { reader.start_prefetch(0, a.data(), 1); }, "out-of-range row");
    }
    fs::resize_file(last, size - 1);
    must_reject([&] { ds::EngramModel::open(first, last); }, "short table");
    std::vector<float> out(b.size() * 256);
    must_reject([&] { reader.consume_or_read(0, 1, b.data(), 3, out.data()); }, "worker EOF");
    fs::resize_file(last, size);
    consume(reader, ref, 0, 1, b);
    std::puts("PASS (d) synthetic split, DEAD/rollback, Q5_K, parallel dedup, double-buffer cancellation and EOF");
}

void test_real() {
    const char* env = std::getenv("DSV41_GGUF_SHARD1");
    const fs::path first = env && *env ? env : ondisk::kDefaultShard1;
    if (!fs::exists(first)) {
        std::puts("SKIPPED (d) real Engram rows: no local checkpoint (offline CI)");
        return;
    }
    auto model = ds::EngramModel::open(first);
    auto name = first.filename().string();
    name.replace(name.rfind("-00001-of-"), 10, "-00006-of-");
    IndependentFile ref(first.parent_path() / name);
    CHECK(model.table.table_base_off == ref.base, "real table base");
    const auto params = ondisk::engram_from_gguf(gguf::parse_header(first));
    test_history(model.metadata, params);
    ds::EngramHistoryState state(model.metadata);
    const auto& ids = ondisk::fixture;
    std::vector<uint8_t> text(ids.size(), 1);
    text[6] = 0;
    Rows rows;
    state.push_batch(ids.data(), text.data(), ids.size(), rows);
    CHECK(rows == engram::hash_sequence_llama(params, ids, std::vector<bool>(text.begin(), text.end())),
          "real fixture rows");
    uint64_t fnv = 0xcbf29ce484222325ULL;
    for (int32_t r : rows) fnv = (fnv ^ uint32_t(r)) * 0x100000001b3ULL;
    CHECK(fnv == 0x0ce23ef711e441beULL, "fixture fnv1a=%016" PRIx64, fnv);
    ds::DeepSeek41EngramReader reader(model.table);
    std::array<Rows, 2> modules;
    uint64_t tickets[2];
    for (int e = 0; e < 2; ++e) {
        // Include even the all-pad masked position for this raw row oracle.
        for (size_t i = 0; i < ids.size(); ++i) {
            auto start = rows.begin() + i * 48 + e * 24;
            modules[e].insert(modules[e].end(), start, start + 24);
        }
        tickets[e] = reader.start_prefetch(e, modules[e].data(), ids.size());
    }
    for (int e = 0; e < 2; ++e) {
        consume(reader, ref, tickets[e], e, modules[e]);
        consume(reader, ref, 0, e, Rows(24, e ? 768022849 : 0));
    }
    std::printf("PASS (d) real shard 6: rows 0, 768022849 and %zu fixture rows bit-exact, fnv1a=%016" PRIx64 "\n",
                rows.size(), fnv);
}
} // namespace reader


}  // namespace

int main() {
    try {
        engram::test_golden_small();
        engram::test_random_cross_check();
        engram::test_qwen4_ple_not_reusable();
        hc::test_sinkhorn();
        hc::test_hc_layer();
        ondisk::test_split_gguf();
        reader::test_synthetic();
        reader::test_q8_0();
        reader::test_real();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 2;
    }
    if (g_failures) {
        std::printf("FAILED: %d of %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL PASS: %d checks\n", g_checks);
    return 0;
}
