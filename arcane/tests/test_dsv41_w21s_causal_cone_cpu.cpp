// arcane/tests/test_dsv41_w21s_causal_cone_cpu.cpp
//
// Wave-21S Track A: DeepSeek-V4.1-Flash causal-cone prefill (B70_DSV41_CAUSAL_CONE_PREFILL), host CPU only.
// Run through test_dsv41_w21s_causal_cone_cpu.py: it extracts the W21S-CONE region of deepseek41_graph.hpp verbatim
// into a file named by -DW21S_CONE_REGION="<path>", checks the graph constants and kernel window rules this oracle
// models, and builds -O2 and ASan+UBSan.
//
// (a) causal_cone_blocks against an independent brute-force latest-start schedule (exact chunk starts, window
//     lookback 127, X(F) = first chunk whose start is >= start(F) + 127) for every width 1..600 and many lengths, plus
//     the guard facts cone_blocks relies on (tap or head rows => 40 blocks) and int32-range inputs.
// (b) A 40-block reference oracle on 64-bit hashes (any changed input changes a value): per-block 128-slot window
//     rings with the kernels' exact staging (prev = min(pos0, 127) ring rows, row window [p - 127, p], last
//     min(M, 128) rows written back), KV sources 2/8/14/20 (all rows kept), top-k sources 2..36 rebuilt per pass with
//     k_sel reset per pass, block 20's candidates for the level-two selectors, DSpark tap rings at 37..39, the head
//     row. Two FFN models: row-independent, and batch-coupled (every row mixes a whole-chunk term, standing in for
//     routed-hit-count dependent MoE kernels). Per-pass buffers start with different junk on each side.
//     Policies vs all 40 blocks every chunk, end state compared word by word (rings, sources, taps, head):
//       cone      = production rule: exact in both FFN models, every length and width;
//       overrun   = cone plus random extra blocks: exact (running more blocks never hurts);
//       row_cone  = row-level cone (block b keeps positions >= L - 128 - 127 * (39 - b)): exact only with the
//                   row-independent FFN, breaks with the coupled FFN (so it needs a guard);
//       row_cone+1 and cone-1 (one step too aggressive): must break (the constants are tight).
//     Also multi-turn: prefill, 5 decode steps, a second prefill at pos > 0, and a HostPrefixCache-style restore into
//     a fresh state with scrambled per-pass buffers, then a different continuation.
// (c) Skipped block-row work at 2K..1M prompts, widths 512 / 256 / 128 (work share, not a speed claim).

#include "../include/runtime/deepseek41_speed_cone.hpp"
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef W21S_CONE_REGION
#error "build through test_dsv41_w21s_causal_cone_cpu.py (it extracts the W21S-CONE region of deepseek41_graph.hpp)"
#endif

namespace b70::dsv41_graph_detail {
inline constexpr int kLayers = 40, kSwa = 128, kCandSource = 20;  // the runner checks these against the graph
#include W21S_CONE_REGION
}  // namespace b70::dsv41_graph_detail

namespace {

using u64 = uint64_t;
using b70::dsv41_graph_detail::causal_cone_blocks;
using b70::dsv41_graph_detail::row_cone_blocks;
constexpr int kL = 40, kSwa = 128, kCand = 20, kTap0 = 37, kMaxW = 1024;

int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr u64 mix(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
template <class... T>
constexpr u64 H(u64 seed, T... v) {
    u64 x = mix(seed);
    ((x = mix(x ^ mix(u64(v)))), ...);
    return x;
}

constexpr bool kv_source(int b) { return b == 2 || b == 8 || b == 14 || b == 20; }
constexpr bool topk_source(int b) { return kv_source(b) || b == 24 || b == 28 || b == 32 || b == 36; }
constexpr int latest(int b, bool (*pred)(int)) {
    for (int i = b; i >= 0; --i)
        if (pred(i)) return i;
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// (a) brute-force schedule
// ---------------------------------------------------------------------------------------------------------------
// First block-b start chunk F_b (b = 21..39) for a call of n tokens in chunks of width (last one the remainder).
// Block b is fully exact from chunk X(F_b): F_b itself when it is the call's first chunk (the ring holds the exact
// pre-call state), else the first chunk starting >= start(F_b) + 127. Latest starts: X(F_39) <= K - 1 (the head
// chunk), X(F_{b-1}) <= F_b.
std::array<int64_t, kL> brute_starts(int64_t n, int64_t width) {
    const int64_t K = (n + width - 1) / width;
    auto X = [&](int64_t F) -> int64_t {
        if (F == 0) return 0;
        const int64_t need = F * width + (kSwa - 1);
        return (need + width - 1) / width;  // first chunk index whose start >= need (may be >= K)
    };
    std::array<int64_t, kL> F{};
    int64_t need = K - 1;
    for (int b = kL - 1; b > kCand; --b) {
        int64_t best = 0;
        for (int64_t f = need; f > 0; --f)
            if (X(f) <= need) {
                best = f;
                break;
            }
        F[size_t(b)] = best;
        need = best;
    }
    for (int b = kCand + 2; b < kL; ++b)
        if (F[size_t(b)] < F[size_t(b - 1)]) throw std::logic_error("brute-force starts must not decrease");
    return F;
}

void test_schedule() {
    int cases = 0;
    std::vector<int64_t> lengths;
    for (int64_t n = 1; n <= 700; ++n) lengths.push_back(n);
    for (int64_t n : {1023, 1024, 1025, 2413, 2414, 2415, 2540, 2541, 2542, 3000, 8191, 8192, 8193, 10240, 10241,
                      10752, 12000, 32768, 65536, 131071, 1048576})
        lengths.push_back(n);
    for (int64_t width = 1; width <= 600; ++width) {
        for (int64_t n : lengths) {
            if (n / width > 4096) continue;  // keep the brute force bounded; large K is covered by width >= 256
            const auto F = brute_starts(n, width);
            const int64_t K = (n + width - 1) / width;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t chunk = std::min(width, n - k * width), rem = n - k * width - chunk;
                int want = kCand + 1;
                for (int b = kCand + 1; b < kL; ++b)
                    if (F[size_t(b)] <= k) want = b + 1;
                const int got = causal_cone_blocks(rem, width);
                if (got != want) {
                    check(false, "schedule n=" + std::to_string(n) + " width=" + std::to_string(width) +
                                     " chunk=" + std::to_string(k) + " got=" + std::to_string(got) +
                                     " want=" + std::to_string(want));
                    return;
                }
                // cone_blocks' guards are redundant: tap rows (rem < 128) or the head chunk (rem == 0) => 40.
                if (rem < kSwa) check(got == kL, "tap/head chunk runs every block");
                ++cases;
            }
        }
    }
    check(true, "schedule");
    // Domain edges: int32 inputs never overflow, degenerate inputs run everything.
    check(causal_cone_blocks(std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max()) == 40, "big w");
    check(causal_cone_blocks(std::numeric_limits<int32_t>::max(), 1) == 21, "big rem");
    check(causal_cone_blocks(-5, 512) == 40 && causal_cone_blocks(100, -1) == 40, "degenerate");
    check(causal_cone_blocks(127, 1) == 40 && causal_cone_blocks(128, 1) == 39, "width 1 step");
    std::printf("SCHEDULE brute-force chunk cases=%d (widths 1..600) match\n", cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (b) oracle
// ---------------------------------------------------------------------------------------------------------------
struct State {
    std::array<std::array<u64, kSwa>, kL> ring{};       // RawWindowCache::reset zeroes the rings
    std::array<std::vector<u64>, kL> src;                // KV sources: compressed row per position (ratio 1 model)
    std::array<std::vector<u64>, kL> src_pre;            // prefix sums of mix(src) (all visible compressed rows)
    std::array<std::array<u64, kSwa>, 3> taps{};         // DSpark rings, slot pos % 128
    // Per-pass buffers (top-k rows, candidates); their content between passes is junk by contract.
    std::array<std::array<u64, kMaxW>, kL> topk{};
    std::array<u64, kMaxW> cand{};
    u64 head = 0;
    int pos = 0;

    void scramble(u64 seed) {
        for (int b = 0; b < kL; ++b)
            for (int m = 0; m < kMaxW; ++m) topk[size_t(b)][size_t(m)] = H(seed, 1, b, m);
        for (int m = 0; m < kMaxW; ++m) cand[size_t(m)] = H(seed, 2, m);
    }
};

enum class Ffn { independent, coupled };

// One pass of n_blocks blocks over tokens [0, M) at state.pos (mirrors run_forward / run_block / attention).
void pass(State& s, const int32_t* tokens, int M, int head_rows, int tap_first, int n_blocks, Ffn ffn) {
    const int pos0 = s.pos, tap_rows = M - tap_first;
    std::array<int, kL> ksel{};  // k_sel.fill(0)
    bool cand_ok = false;        // last_k_blk = 0
    std::vector<u64> S(static_cast<size_t>(M)), kv(static_cast<size_t>(M)), att(static_cast<size_t>(M)), scratch, pre;
    for (int m = 0; m < M; ++m) S[size_t(m)] = H(0xE0, tokens[m]);  // embedding: token only
    for (int b = 0; b < n_blocks; ++b) {
        if (tap_rows > 0 && b >= kTap0 && b < kTap0 + 3)
            for (int m = tap_first; m < M; ++m) s.taps[size_t(b - kTap0)][size_t((pos0 + m) % kSwa)] = S[size_t(m)];
        for (int m = 0; m < M; ++m) kv[size_t(m)] = H(b, 1, S[size_t(m)], pos0 + m);  // KV after norm + RoPE
        if (kv_source(b)) {
            auto& src = s.src[size_t(b)];
            auto& sp = s.src_pre[size_t(b)];
            src.resize(size_t(pos0 + M));
            sp.resize(size_t(pos0 + M));
            for (int m = 0; m < M; ++m) {
                const int p = pos0 + m;
                src[size_t(p)] = H(b, 2, S[size_t(m)], p);
                sp[size_t(p)] = (p ? sp[size_t(p - 1)] : 0) + mix(src[size_t(p)]);
            }
        }
        if (topk_source(b)) {
            const bool use = b > kCand && cand_ok;  // level two inside source 20's candidate blocks
            for (int m = 0; m < M; ++m)
                s.topk[size_t(b)][size_t(m)] = H(b, 3, S[size_t(m)], use ? s.cand[size_t(m)] : 0);
            ksel[size_t(b)] = 1;
            if (b == kCand) {
                for (int m = 0; m < M; ++m) s.cand[size_t(m)] = H(b, 4, S[size_t(m)]);
                cand_ok = true;
            }
        }
        // Window: stage prev ring rows then the M new rows; row m reads [prev + m + 1 - len, prev + m].
        const int prev = std::min(pos0, kSwa - 1);
        scratch.assign(size_t(prev + M), 0);
        for (int t = 0; t < prev; ++t) scratch[size_t(t)] = s.ring[size_t(b)][size_t((pos0 - prev + t) % kSwa)];
        for (int m = 0; m < M; ++m) scratch[size_t(prev + m)] = kv[size_t(m)];
        pre.assign(size_t(prev + M) + 1, 0);
        for (size_t i = 0; i < scratch.size(); ++i) pre[i + 1] = pre[i] + mix(scratch[i]);
        const int ksrc = latest(b, kv_source), tsrc = latest(b, topk_source);
        for (int m = 0; m < M; ++m) {
            const int p = pos0 + m, len = std::min(kSwa, p + 1);
            const u64 w = pre[size_t(prev + m + 1)] - pre[size_t(prev + m + 1 - len)];
            u64 comp = 0;
            if (ksrc >= 0 && tsrc >= 0 && ksel[size_t(tsrc)]) {
                const u64 sel = s.topk[size_t(tsrc)][size_t(m)];
                const auto& src = s.src[size_t(ksrc)];
                comp = H(7, sel, src[size_t(sel % u64(p + 1))], s.src_pre[size_t(ksrc)][size_t(p)]);
            }
            att[size_t(m)] = H(b, 5, S[size_t(m)], w, comp);
        }
        const int retained = std::min(M, kSwa);
        for (int m = M - retained; m < M; ++m)
            s.ring[size_t(b)][size_t((pos0 + m) % kSwa)] = scratch[size_t(prev + m)];
        u64 chunk_term = 0;
        if (ffn == Ffn::coupled)
            for (int m = 0; m < M; ++m) chunk_term += mix(att[size_t(m)]);
        for (int m = 0; m < M; ++m) S[size_t(m)] = H(b, 6, att[size_t(m)], chunk_term);
    }
    if (head_rows) s.head = H(0x4EAD, S[size_t(M - 1)]);
    s.pos += M;
}

enum class Policy { full, cone, overrun, row_cone, row_cone_tight, cone_minus };
const char* name(Policy p) {
    switch (p) {
        case Policy::full: return "full";
        case Policy::cone: return "cone";
        case Policy::overrun: return "overrun";
        case Policy::row_cone: return "row_cone";
        case Policy::row_cone_tight: return "row_cone+1";
        case Policy::cone_minus: return "cone-1";
    }
    return "?";
}

struct Work {
    uint64_t block_rows = 0, skipped_rows = 0;
};

// dsv41_prefill: chunks of width (the last one the remainder); cone_blocks' guards; per-policy block count.
void prefill(State& s, const int32_t* tokens, int n, int width, Policy policy, Ffn ffn, std::mt19937_64& rng,
             Work* work = nullptr) {
    const int c0 = s.pos, Lend = c0 + n;
    for (int off = 0; off < n;) {
        const int M = std::min(width, n - off), rem = n - off - M;
        const int64_t tail = std::max<int64_t>(0, int64_t(M) + rem - kSwa);
        const int tap_first = int(std::min<int64_t>(tail, M));
        const int head_rows = rem == 0 ? 1 : 0;
        const bool guarded = head_rows || tap_first < M || M != width;
        const int cone = guarded ? kL : causal_cone_blocks(rem, width);
        int nb = kL;
        switch (policy) {
            case Policy::full: break;
            case Policy::cone: nb = cone; break;
            case Policy::overrun: nb = cone + int(rng() % u64(kL - cone + 1)); break;
            case Policy::cone_minus: nb = guarded ? kL : std::max(kCand + 1, cone - 1); break;
            case Policy::row_cone:
            case Policy::row_cone_tight: {
                // Block b (>= 21) runs the chunk iff it holds a position >= L - 128 - 127 * (39 - b) (+1 if tight).
                const int last = s.pos + M - 1;
                nb = kCand + 1;
                for (int b = kCand + 1; b < kL; ++b) {
                    const int start = Lend - kSwa - (kSwa - 1) * (kL - 1 - b) + (policy == Policy::row_cone_tight);
                    if (last >= start) nb = b + 1;
                }
                if (policy == Policy::row_cone && nb != row_cone_blocks(rem))
                    throw std::logic_error("Row bound differs from independent schedule");
                if (head_rows || tap_first < M) nb = kL;
                break;
            }
        }
        if (work) {
            work->block_rows += uint64_t(kL) * uint64_t(M);
            work->skipped_rows += uint64_t(kL - nb) * uint64_t(M);
        }
        pass(s, tokens + off, M, head_rows, tap_first, nb, ffn);
        off += M;
    }
}

// HostPrefixCache-visible state plus the head row; per-pass buffers are excluded on purpose.
bool same(const State& a, const State& b, std::string& why) {
    const auto differ = [&why](std::string what) {
        why = std::move(what);
        return false;
    };
    if (a.pos != b.pos) return differ("pos");
    if (a.head != b.head) return differ("head");
    for (int l = 0; l < kL; ++l) {
        if (a.ring[size_t(l)] != b.ring[size_t(l)]) return differ("ring " + std::to_string(l));
        if (a.src[size_t(l)] != b.src[size_t(l)]) return differ("source " + std::to_string(l));
    }
    if (a.taps != b.taps) return differ("taps");
    return true;
}

struct Outcome {
    int cases = 0, mismatches = 0;
};

void decode(State& s, int32_t tok, Ffn ffn) { pass(s, &tok, 1, 1, 0, kL, ffn); }

bool tag(std::string& why, const char* step) {
    why = step + why;
    return false;
}

// One scenario: prefill(n) -> 5 decodes -> second prefill(n2) at pos > 0 -> restore the turn-1 snapshot into fresh
// states (scrambled per-pass buffers) -> a different continuation. Compares after every step.
bool scenario(int n, int width, Policy policy, Ffn ffn, u64 seed, std::string& why) {
    std::mt19937_64 rng(seed), prng(seed ^ 0x5A5A);
    std::vector<int32_t> tokens(static_cast<size_t>(n) + 2048);
    for (auto& t : tokens) t = int32_t(rng() % 97);  // small vocabulary: many repeated tokens
    State ref, cand;
    ref.scramble(seed + 1);
    cand.scramble(seed + 2);
    prefill(ref, tokens.data(), n, width, Policy::full, ffn, prng);
    prefill(cand, tokens.data(), n, width, policy, ffn, prng);
    if (!same(ref, cand, why)) return tag(why, "turn1 ");
    const State snap_ref = ref, snap_cand = cand;
    for (int d = 0; d < 5; ++d) {
        decode(ref, tokens[size_t(n + d)], ffn);
        decode(cand, tokens[size_t(n + d)], ffn);
        if (!same(ref, cand, why)) return tag(why, "decode ");
    }
    const int n2 = 300 + int(rng() % 1500);
    prefill(ref, tokens.data() + n + 5, n2, width, Policy::full, ffn, prng);
    prefill(cand, tokens.data() + n + 5, n2, width, policy, ffn, prng);
    if (!same(ref, cand, why)) return tag(why, "turn2 ");
    State r2 = snap_ref, c2 = snap_cand;
    r2.scramble(seed + 3);
    c2.scramble(seed + 4);
    std::vector<int32_t> other(static_cast<size_t>(n2));
    for (auto& t : other) t = int32_t(rng() % 97);
    prefill(r2, other.data(), n2, width, Policy::full, ffn, prng);
    prefill(c2, other.data(), n2, width, policy, ffn, prng);
    if (!same(r2, c2, why)) return tag(why, "restore ");
    return true;
}

void test_mixed_row_schedule() {
    using b70::dsv41_speed_cone::build_causal_cone_chunks;
    check(row_cone_blocks(0) == 40 && row_cone_blocks(127) == 40 && row_cone_blocks(128) == 39,
          "first window boundary");
    check(row_cone_blocks(2413) == 22 && row_cone_blocks(2414) == 21 &&
          row_cone_blocks(std::numeric_limits<int64_t>::max()) == 21, "last suffix boundary");
    std::mt19937_64 rng(41);
    for (int n : {639, 640, 2925, 2926, 3053, 4096, 8192, 8203}) {
        const auto chunks = build_causal_cone_chunks(n, 512, true);
        std::vector<int32_t> tokens(size_t(n) + 256);
        for (auto& t : tokens) t = int32_t(rng() % 97);
        for (int prefix : {0, 193}) {
            State ref;
            ref.scramble(rng());
            if (prefix) pass(ref, tokens.data(), prefix, 1, prefix - kSwa, kL, Ffn::independent);
            State cand = ref;
            cand.scramble(rng());
            int old_work = 0, new_work = 0;
            for (auto [start, end, blocks] : chunks) {
                const int m = end - start, rem = n - end;
                const int taps = std::clamp(m + rem - kSwa, 0, m);
                const int nb = rem < kSwa ? kL : row_cone_blocks(rem);
                const auto* t = tokens.data() + prefix + start;
                pass(ref, t, m, int(rem == 0), taps, kL, Ffn::independent);
                pass(cand, t, m, int(rem == 0), taps, nb, Ffn::independent);
                old_work += blocks * m;
                new_work += nb * m;
            }
            if (n == 4096) check(old_work == 139264 && new_work == 111616, "P4096 work");
            std::string why;
            check(same(ref, cand, why), "mixed prefill state");
            for (int i = 0; i < 5; ++i) {
                const int32_t t = tokens[size_t(n + prefix + i)];
                decode(ref, t, Ffn::independent);
                decode(cand, t, Ffn::independent);
                check(same(ref, cand, why), "mixed prefill continuation");
            }
        }
    }
}

void test_oracle() {
    const std::vector<int> lengths = {100, 129, 640, 1023, 1024, 1025, 2540, 2541, 2542, 3000, 8192, 10241, 12000};
    const std::vector<int> widths = {1024, 1023, 513, 512, 257, 128, 127, 64, 17};
    const Policy policies[] = {Policy::cone, Policy::overrun, Policy::row_cone, Policy::row_cone_tight,
                               Policy::cone_minus};
    std::array<std::array<Outcome, 2>, 6> out{};
    u64 seed = 1;
    auto run = [&](int n, int width) {
        for (Ffn ffn : {Ffn::independent, Ffn::coupled})
            for (Policy p : policies) {
                std::string why;
                const bool ok = scenario(n, width, p, ffn, ++seed, why);
                auto& o = out[size_t(p)][size_t(ffn)];
                ++o.cases;
                if (!ok) ++o.mismatches;
                const bool must_hold = p == Policy::cone || p == Policy::overrun ||
                                       (p == Policy::row_cone && ffn == Ffn::independent);
                if (must_hold)
                    check(ok, std::string(name(p)) + (ffn == Ffn::coupled ? "/coupled" : "/independent") +
                                  " n=" + std::to_string(n) + " width=" + std::to_string(width) + ": " + why);
            }
    };
    for (int n : lengths)
        for (int width : widths) run(n, width);
    for (int n : {300, 600}) run(n, 1);  // width 1: every position is its own chunk
    for (Policy p : policies)
        for (Ffn ffn : {Ffn::independent, Ffn::coupled}) {
            const auto& o = out[size_t(p)][size_t(ffn)];
            std::printf("ORACLE policy=%-10s ffn=%-11s scenarios=%d mismatches=%d\n", name(p),
                        ffn == Ffn::coupled ? "coupled" : "independent", o.cases, o.mismatches);
        }
    // The negative controls must fail somewhere, or the oracle could not see a too-short cone.
    check(out[size_t(Policy::row_cone)][size_t(Ffn::coupled)].mismatches > 0, "row_cone breaks with coupled FFN");
    check(out[size_t(Policy::row_cone_tight)][size_t(Ffn::independent)].mismatches > 0, "row_cone+1 breaks");
    check(out[size_t(Policy::cone_minus)][size_t(Ffn::coupled)].mismatches > 0, "cone-1 breaks");
}

// ---------------------------------------------------------------------------------------------------------------
// (c) skipped work (block rows, closed form over the dsv41_prefill layout)
// ---------------------------------------------------------------------------------------------------------------
void report_work() {
    for (int width : {512, 256, 128}) {
        for (int64_t n : {2048, 4096, 8192, 16384, 32768, 65536, 131072, 1048576}) {
            uint64_t total = 0, cone = 0, row = 0;
            for (int64_t off = 0; off < n; off += width) {
                const int64_t M = std::min<int64_t>(width, n - off), rem = n - off - M;
                total += uint64_t(kL) * uint64_t(M);
                const int nb = rem < kSwa ? kL : causal_cone_blocks(rem, width);
                cone += uint64_t(kL - nb) * uint64_t(M);
                int rb = kCand + 1;
                for (int b = kCand + 1; b < kL; ++b)
                    if (off + M - 1 >= n - kSwa - (kSwa - 1) * (kL - 1 - b)) rb = b + 1;
                if (rem < kSwa) rb = kL;
                row += uint64_t(kL - rb) * uint64_t(M);
            }
            std::printf("WORK width=%d n=%" PRId64 " cone_skipped=%.2f%% row_cone_skipped=%.2f%% (block rows of 40)\n",
                        width, n, 100.0 * double(cone) / double(total), 100.0 * double(row) / double(total));
        }
    }
}

void test_post_only_gate() {
    using b70::dsv41_graph_detail::cone_post_only_candidate;
    int cases = 0;
    for (bool enabled : {false, true})
        for (bool resident_lossless_row_cone : {false, true})
            for (int M : {1, 255, 256, 512})
                for (int blocks : {0, 21, 28, 39, 40})
                    for (int heads : {0, 1})
                        for (int taps : {0, 1})
                            for (bool verify : {false, true}) {
                                const bool expected = enabled && resident_lossless_row_cone &&
                                    (M == 256 || M == 512) && (blocks == 21 || blocks == 28 || blocks == 39) &&
                                    !heads && !taps && !verify;
                                check(cone_post_only_candidate(enabled, resident_lossless_row_cone, M, blocks,
                                                               heads, taps, verify) == expected,
                                      "post-only dispatch gate");
                                ++cases;
                            }
    std::printf("ROW_CONE_POST_ONLY_GATE checks=%d\n", cases);
}

}  // namespace

int main() {
    test_schedule();
    test_post_only_gate();
    test_oracle();
    test_mixed_row_schedule();
    report_work();
    std::printf("CPU checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures) return 1;
    std::printf("ALL PASS\n");
    return 0;
}
