// arcane/tests/test_dsv41_w25b_lcp_split_cpu.cpp
//
// Wave-25B Track B: DeepSeek41Graph online LCP shared-prefix checkpoints, host CPU only (no SYCL, no GPU).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror arcane/tests/test_dsv41_w25b_lcp_split_cpu.cpp -o /tmp/w25b && /tmp/w25b
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -Wall -Wextra -Werror
//       arcane/tests/test_dsv41_w25b_lcp_split_cpu.cpp -o /tmp/w25b_asan && /tmp/w25b_asan
//
// (a) Source contract: the dsv41_prefill / run_prefill_span / dsv41_save_snapshot lines this oracle models.
// (b) Two-phase causal-cone schedule on a 40-block exactness oracle: per-block 128-slot window rings (slot = pos % 128,
//     a ring row is the block's KV of its INPUT row), row p of block b reads ring rows [p - 127, p], blocks 0..20 always
//     run, DSpark tap rings fed from the inputs of blocks 37 / 38 / 39 for rows within 128 of the span end. Two FFN
//     models: row-independent and batch-coupled (a row's output depends on every row of its chunk). The graph's
//     cone_blocks policy: head or tap rows -> 40, row cone -> row_cone_blocks(rem), else the planned chunk blocks.
//     For 2K / 4K / 8K / 12K prompts, restored 0 / 100 / 512 / 1000, many lcp_target values, widths 512 / 256 / 128,
//     ramp256 on/off, DSpark on/off:
//       - Phase 1 = run_prefill_span(restored, lcp, width, false): every chunk touching [lcp - 128, lcp) runs all 40
//         blocks, every block's ring holds exact rows [lcp - 128, lcp), the DSpark rings are exact, no head ran,
//         the Engram lookahead never leaves the span;
//       - the Phase-1 state equals a standalone tokens[0, lcp) prefill (the end-of-prompt snapshot of that prompt);
//       - restore(snapshot) + Phase 2 == continuing Phase 2 in place, word for word, and the final rings / taps / head
//         at n are exact;
//       - negative control: the old single span (rem relative to n) leaves stale upper-block rings at a mid-prompt
//         chunk boundary far from n, so a checkpoint must use span-relative rem.
// (c) HostPrefixCache protected_prefix_len eviction immunity (prepare_slot + insert), skip accounting, key guard.
// (d) PrefixLcpTracker plan/record rules and the B70_HOST_CACHE_LCP=0 toggle (child process, the flag is cached).
// (e) A code-swarm simulation of dsv41_prefill's host-cache control flow: shared-prefix hit rate with LCP on vs off.

#define B70_SHARED_HOST_ONLY 1
#include "../include/runtime/deepseek41_speed_cone.hpp"
#include "../include/runtime/prefix_lcp_tracker.hpp"
#include "../include/runtime/xe2_host_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kL = 40, kSwa = 128, kCand = 20, kTap0 = 37;

int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 40) std::printf("FAIL %s\n", what.c_str());
    }
}

// Copies of the graph's W21S-CONE selectors (the source contract below pins the graph text they mirror).
constexpr int row_cone_blocks(int64_t rem) noexcept {
    if (rem <= 0) return kL;
    const int64_t steps = 1 + (rem - 1) / (kSwa - 1);
    return int(std::clamp<int64_t>(int64_t(kL) + 1 - steps, int64_t(kCand) + 1, kL));
}

// ---------------------------------------------------------------------------------------------------------------
// (a) source contract
// ---------------------------------------------------------------------------------------------------------------
std::string read_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

size_t count_of(const std::string& hay, const std::string& needle) {
    size_t n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) ++n;
    return n;
}

void test_source_contract(const std::string& graph_path) {
    const std::string g = read_file(graph_path);
    check(!g.empty(), "read " + graph_path);
    if (g.empty()) return;
    const char* must[] = {
        "#include \"prefix_lcp_tracker.hpp\"",
        "b70::PrefixLcpTracker prefix_lcp_;",
        "size_t last_lcp_snapshot_len_ = 0;",
        "const size_t prot = last_lcp_snapshot_len_ ? last_lcp_snapshot_len_ : hc.last_prompt_snapshot_len;",
        "if (dsv41_save_snapshot(-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;",
        "int32_t run_prefill_span(const int32_t* tokens, size_t span_begin, size_t span_end, size_t width,",
        "int(span_end - span_begin), int(width), causal_cone_prefill_ && use_cone_ramp256());",
        "const size_t off = span_begin + size_t(c.start);",
        "const size_t rem = span_end - (off + chunk);",
        "cone_planned_blocks_ = causal_cone_prefill_ ? c.blocks : dsv41_graph_detail::kLayers;",
        "set_prefill_future_tokens(int(rem));",
        "next_prefill_tokens_ = (idx + 1 < chunks.size()) ? (tokens + span_begin + chunks[idx + 1].start) : nullptr;",
        "last_tok = forward_chunk(tokens + off, int(chunk), compute_final_logits && rem == 0);",
        "const bool cur_pos_was_zero = (cur_pos == 0);",
        "if (cur_pos_was_zero) last_lcp_snapshot_len_ = 0;",
        "if (cached_speed_delta_ && *cached_speed_delta_ != speed_delta_) {\n                last_lcp_snapshot_len_ = 0;\n                hc.invalidate();\n                hc.cache.clear();\n            }",
        "const bool lcp_on = b70::host_cache_lcp_enabled();",
        "if (lcp_on && restored > 0) last_lcp_snapshot_len_ = restored;",
        "prefix_lcp_.plan_checkpoint(tokens, n, restored, hc.cache.min_tokens(), true)",
        "if (lcp_on && hc.active(1) && cur_pos_was_zero) prefix_lcp_.record(tokens, n);",
        "if (lcp_on && saved_lcp) last_lcp_snapshot_len_ = saved_lcp;",
        "(void)run_prefill_span(tokens, restored, lcp_target, width, false);",
        "if (dsv41_save_snapshot(-1, 0)) {",
        "next_tok = run_prefill_span(tokens, lcp_target, n, width, true);",
        "next_tok = run_prefill_span(tokens, restored, n, width, true);",
        "const bool saved = dsv41_save_snapshot(sampling ? -1 : next_tok, last_lcp_snapshot_len_, &already_present);",
        "bool dsv41_save_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {",
        "if (!hc.cache.prepare_slot(entry.key, history.data(), history.size(), total, next_tok,\n                                       protected_prefix_len))",
        "protected_prefix_len)) return false;",
        "if (!hc.cache.insert(std::move(entry), protected_prefix_len)) return false;",
        // FutureGuard and the cone selector the oracle models.
        "g.set_prefill_future_tokens(0);",
        "g.cone_planned_blocks_ = 0;",
        "g.next_prefill_tokens_ = nullptr;",
        "g.next_prefill_M_ = 0;",
        "if (verify || head_rows || tap_rows_ || !causal_cone_prefill_ || cone_width_ <= 0 || M != cone_width_)",
        "if (use_row_cone()) return row_cone_blocks(prefill_future_tokens_);",
        "if (cone_planned_blocks_ > 0) return std::clamp(cone_planned_blocks_, kCandSource + 1, kLayers);",
        "const int64_t tail = verify ? 0 : std::max<int64_t>(0, int64_t(M) + prefill_future_tokens_ - kSwa);",
        "const int64_t steps = 1 + (rem - 1) / (kSwa - 1);",
        "return compute_logits ? select_token(cur_pos - 1) : -1;",
        "if (head_rows) head(M, head_rows);",
    };
    for (const char* s : must) check(g.find(s) != std::string::npos, std::string("source contract: ") + s);
    check(count_of(g, "cone_width_ = int(width);") == 1, "source contract: one cone_width_ = int(width)");
    check(count_of(g, "hc.last.keep_ms = ") == 0, "source contract: keep_ms accumulates (+=) only");
    check(count_of(g, "const size_t rem = n - (off + chunk);") == 0, "source contract: no n-relative rem left");
}

// ---------------------------------------------------------------------------------------------------------------
// (b) 40-block exactness oracle
// ---------------------------------------------------------------------------------------------------------------
struct Slot {
    int64_t pos = -1;
    bool exact = false;
    bool operator==(const Slot&) const = default;
};

struct Policy {
    bool row_cone = false;  // ep6 Lossless row cone (row-independent FFN only)
    bool coupled = false;   // batch-coupled FFN
    bool dspark = false;
    bool ramp256 = true;
    bool causal_cone = true;
};

struct OracleState {
    std::array<std::array<Slot, kSwa>, kL> ring{};
    std::array<Slot, kSwa> dspark{};
    int64_t pos = 0;
    bool operator==(const OracleState&) const = default;
};

struct SpanReport {
    int heads = 0;
    bool head_exact = false;
    bool lookahead_in_span = true;
    bool coverage_ok = true;
    bool tail_rows_full_depth = true;  // every chunk touching [span_end - 128, span_end) ran 40 blocks
    int64_t chunks = 0;
};

class Oracle {
public:
    OracleState s;

    // One forward_chunk: rows [p0, p0 + M) with n_blocks run, tap rows [tap_first, M), head on the last row.
    void forward(int64_t M, int n_blocks, int64_t tap_first, bool head, bool coupled, bool* head_exact) {
        const int64_t p0 = s.pos;
        const int64_t prev = std::min<int64_t>(p0, kSwa - 1);
        std::vector<char> in(size_t(M), 1);  // the embedding is always exact
        std::vector<char> tap_ok(size_t(M), 1);
        std::vector<int> bad_prefix(size_t(prev + M) + 1);
        for (int b = 0; b < kL; ++b) {
            if (b >= kTap0 && b < kTap0 + 3)
                for (int64_t m = tap_first; m < M; ++m) tap_ok[size_t(m)] &= in[size_t(m)];
            if (b >= n_blocks) continue;  // skipped: the ring keeps stale rows, the next block does not run either
            auto& ring = s.ring[size_t(b)];
            // avail[i] for positions p0 - prev + i: earlier rows from the ring, this chunk's rows from its inputs.
            bad_prefix[0] = 0;
            for (int64_t i = 0; i < prev + M; ++i) {
                const int64_t q = p0 - prev + i;
                bool ok;
                if (q < p0) {
                    const Slot& sl = ring[size_t(q % kSwa)];
                    ok = sl.pos == q && sl.exact;
                } else {
                    ok = in[size_t(q - p0)];
                }
                bad_prefix[size_t(i) + 1] = bad_prefix[size_t(i)] + (ok ? 0 : 1);
            }
            std::vector<char> out(static_cast<size_t>(M));
            bool all_ok = true;
            for (int64_t m = 0; m < M; ++m) {
                const int64_t p = p0 + m;
                const int64_t lo = std::max<int64_t>(0, p - (kSwa - 1)) - (p0 - prev), hi = prev + m + 1;
                const bool ok = in[size_t(m)] && bad_prefix[size_t(hi)] - bad_prefix[size_t(lo)] == 0;
                out[size_t(m)] = ok;
                all_ok = all_ok && ok;
            }
            if (coupled)
                for (auto& o : out) o = all_ok;
            for (int64_t m = 0; m < M; ++m) ring[size_t((p0 + m) % kSwa)] = {p0 + m, bool(in[size_t(m)])};
            in.swap(out);
        }
        if (head && head_exact) *head_exact = n_blocks == kL && in[size_t(M - 1)];
        for (int64_t m = std::max<int64_t>(tap_first, M - kSwa); m < M; ++m)
            s.dspark[size_t((p0 + m) % kSwa)] = {p0 + m, bool(tap_ok[size_t(m)])};
        s.pos += M;
    }

    // Mirrors DeepSeek41Graph::run_prefill_span + cone_blocks + run_forward's tap selection.
    SpanReport run_span(int64_t span_begin, int64_t span_end, int width, bool compute_final_logits,
                        const Policy& pol, int64_t old_n = -1, int64_t stop_at = -1) {
        SpanReport rep;
        if (s.pos != span_begin) {
            rep.coverage_ok = false;
            return rep;
        }
        const auto chunks = b70::dsv41_speed_cone::build_causal_cone_chunks(
            int(span_end - span_begin), width, pol.causal_cone && pol.ramp256);
        int64_t expect = span_begin;
        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            const auto& c = chunks[idx];
            const int64_t off = span_begin + c.start, M = c.end - c.start;
            // old_n >= 0 models the pre-Wave-25B rem (relative to the whole prompt) for the negative control.
            const int64_t rem = (old_n >= 0 ? old_n : span_end) - (off + M);
            if (off != expect || M <= 0 || M > width) rep.coverage_ok = false;
            expect = off + M;
            if (idx + 1 < chunks.size()) {
                const int64_t nb = span_begin + chunks[idx + 1].start, nm = chunks[idx + 1].end - chunks[idx + 1].start;
                if (nb < span_begin || nb + nm > span_end) rep.lookahead_in_span = false;
            }
            const bool head = compute_final_logits && rem == 0;
            int64_t tap_first = M;
            if (pol.dspark) tap_first = std::min<int64_t>(std::max<int64_t>(0, M + rem - kSwa), M);
            const bool taps = tap_first < M;
            int n_blocks;
            if (head || taps || !pol.causal_cone) n_blocks = kL;
            else if (pol.row_cone) n_blocks = row_cone_blocks(rem);
            else n_blocks = std::clamp(c.blocks, kCand + 1, kL);
            if (off + M > span_end - kSwa && n_blocks != kL) rep.tail_rows_full_depth = false;
            bool he = false;
            forward(M, n_blocks, tap_first, head, pol.coupled, &he);
            if (head) {
                ++rep.heads;
                rep.head_exact = he;
            }
            ++rep.chunks;
            if (stop_at >= 0 && s.pos >= stop_at) break;
        }
        if (stop_at < 0 && expect != span_end) rep.coverage_ok = false;
        return rep;
    }

    // Every block's ring holds exact rows [pos - 128, pos); DSpark rings too when attached.
    bool rings_exact(bool dspark, int* bad_block = nullptr) const {
        const int64_t lo = std::max<int64_t>(0, s.pos - kSwa);
        for (int b = 0; b < kL; ++b)
            for (int64_t q = lo; q < s.pos; ++q) {
                const Slot& sl = s.ring[size_t(b)][size_t(q % kSwa)];
                if (sl.pos != q || !sl.exact) {
                    if (bad_block) *bad_block = b;
                    return false;
                }
            }
        if (dspark)
            for (int64_t q = lo; q < s.pos; ++q) {
                const Slot& sl = s.dspark[size_t(q % kSwa)];
                if (sl.pos != q || !sl.exact) {
                    if (bad_block) *bad_block = 100;
                    return false;
                }
            }
        return true;
    }
};

std::string tag(int64_t n, int64_t restored, int64_t lcp, int width, const Policy& p) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "n=%lld restored=%lld lcp=%lld width=%d row_cone=%d coupled=%d dspark=%d ramp=%d",
                  (long long)n, (long long)restored, (long long)lcp, width, int(p.row_cone), int(p.coupled),
                  int(p.dspark), int(p.ramp256));
    return buf;
}

int g_split_cases = 0, g_negative_breaks = 0, g_negative_cases = 0;

void run_split_case(int64_t n, int64_t restored, int64_t lcp, int width, const Policy& pol) {
    const std::string t = tag(n, restored, lcp, width, pol);
    // Restored prefix: the exact end-of-prompt state of a standalone tokens[0, restored) prefill.
    Oracle base;
    if (restored > 0) {
        const auto r0 = base.run_span(0, restored, width, true, pol);
        check(r0.coverage_ok && r0.heads == 1 && r0.head_exact && base.rings_exact(pol.dspark), "restore base " + t);
    }
    // Phase 1.
    Oracle live = base;
    const auto p1 = live.run_span(restored, lcp, width, false, pol);
    int bad = -1;
    const bool p1_exact = live.rings_exact(pol.dspark, &bad);
    check(p1.coverage_ok && live.s.pos == lcp, "phase1 coverage " + t);
    check(p1.heads == 0, "phase1 runs no head " + t);
    check(p1.lookahead_in_span, "phase1 Engram lookahead stays inside phase 1 " + t);
    check(p1.tail_rows_full_depth, "phase1 last 128 rows run all 40 blocks " + t);
    check(p1_exact, "phase1 rings exact at lcp (bad block " + std::to_string(bad) + ") " + t);
    // A standalone tokens[0, lcp) prefill (with head) leaves the same state: the lcp snapshot is that prompt's.
    Oracle standalone = base;
    const auto sp = standalone.run_span(restored, lcp, width, true, pol);
    check(sp.heads == 1 && sp.head_exact && standalone.s == live.s, "phase1 == standalone prefix prefill " + t);
    const OracleState snapshot = live.s;
    // Phase 2 in place.
    const auto p2 = live.run_span(lcp, n, width, true, pol);
    check(p2.coverage_ok && live.s.pos == n && p2.lookahead_in_span, "phase2 coverage " + t);
    check(p2.heads == 1 && p2.head_exact, "phase2 head exact " + t);
    check(p2.tail_rows_full_depth && live.rings_exact(pol.dspark, &bad),
          "phase2 final rings exact (bad block " + std::to_string(bad) + ") " + t);
    // Restore the lcp snapshot into a fresh state, then the same Phase 2.
    Oracle restored_run;
    restored_run.s = snapshot;
    const auto p2r = restored_run.run_span(lcp, n, width, true, pol);
    check(p2r.heads == 1 && p2r.head_exact && restored_run.s == live.s, "restore(lcp) + phase2 == in place " + t);
    ++g_split_cases;
}

// Old single-span schedule (rem relative to n): inspect the state at the first chunk boundary >= lcp.
void run_negative_control(int64_t n, int64_t lcp, int width, const Policy& pol) {
    Oracle o;
    (void)o.run_span(0, n, width, true, pol, /*old_n=*/n, /*stop_at=*/lcp);
    ++g_negative_cases;
    if (!o.rings_exact(pol.dspark)) ++g_negative_breaks;
}

void test_split_schedule() {
    std::vector<Policy> policies;
    for (bool ramp : {true, false})
        for (bool dspark : {false, true}) {
            policies.push_back({false, false, dspark, ramp, true});  // planned cone, row-independent FFN
            policies.push_back({false, true, dspark, ramp, true});   // planned cone, batch-coupled FFN
            policies.push_back({true, false, dspark, ramp, true});   // ep6 row cone, row-independent FFN
        }
    policies.push_back({false, true, true, true, false});            // causal cone off
    const std::vector<int64_t> prompts = {2048, 4096, 8192, 12288};
    const std::vector<int64_t> restoreds = {0, 100, 512, 1000};
    for (int64_t n : prompts) {
        std::vector<int64_t> lcps = {64, 127, 128, 129, 200, 255, 256, 257, 511, 512, 513, 1000, 1024, 1500, 2000,
                                     2047, 2541, 2542, 3000, 3500, 4000, 5000, 6000, 7000, 8000, 10000, 12000,
                                     n / 2, n - 16, n - 17, n - 127, n - 128, n - 129, n - 200, n - 1000, n - 2541};
        std::sort(lcps.begin(), lcps.end());
        lcps.erase(std::unique(lcps.begin(), lcps.end()), lcps.end());
        for (int width : {512, 256, 128}) {
            for (const Policy& pol : policies) {
                if (!pol.ramp256 && width != 512) continue;  // ramp256 only changes 512-wide schedules
                for (int64_t restored : restoreds)
                    for (int64_t lcp : lcps) {
                        // PrefixLcpTracker::plan_checkpoint bounds: >= 64, >= restored + 64, tail >= 16.
                        if (lcp < 64 || lcp < restored + 64 || lcp + 16 > n) continue;
                        if (n >= 8192 && width == 128 && restored != 0) continue;  // bound the run time
                        run_split_case(n, restored, lcp, width, pol);
                    }
                if (pol.causal_cone && !pol.coupled && width == 512)
                    for (int64_t lcp : lcps)
                        if (n - lcp > 2600 && lcp >= 64) run_negative_control(n, lcp, width, pol);
            }
        }
    }
    check(g_split_cases > 2000, "split case count " + std::to_string(g_split_cases));
    check(g_negative_cases > 0 && g_negative_breaks == g_negative_cases,
          "negative control: the n-relative cone is stale at a mid-prompt boundary far from n (" +
              std::to_string(g_negative_breaks) + "/" + std::to_string(g_negative_cases) + ")");
    std::printf("SPLIT_SCHEDULE cases=%d negative_controls=%d/%d broke\n", g_split_cases, g_negative_breaks,
                g_negative_cases);
}

// ---------------------------------------------------------------------------------------------------------------
// (c) HostPrefixCache protected_prefix_len
// ---------------------------------------------------------------------------------------------------------------
using b70::HostCacheEntry;
using b70::HostCacheKey;
using b70::HostPrefixCache;

std::vector<int32_t> make_tokens(size_t n, int32_t seed, size_t shared = 0, int32_t shared_seed = 7) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = int32_t(((i < shared ? shared_seed : seed) * 1315423911u + i * 2654435761u) % 129280u);
    return t;
}

bool put(HostPrefixCache& c, const HostCacheKey& key, const std::vector<int32_t>& toks, size_t bytes,
         int32_t next_tok, size_t protected_len) {
    if (!c.prepare_slot(key, toks.data(), toks.size(), bytes, next_tok, protected_len)) return false;
    HostCacheEntry e;
    e.key = key;
    e.tokens = toks;
    e.next_tok = next_tok;
    e.rank_blobs.resize(1);
    e.rank_blobs[0].resize(bytes);
    return c.insert(std::move(e), protected_len);
}

bool has(HostPrefixCache& c, const HostCacheKey& key, const std::vector<int32_t>& toks, size_t len) {
    const HostCacheEntry* hit = c.find_longest_prefix(key, toks.data(), toks.size(), false, true);
    return hit && hit->tokens.size() == len;
}

void test_protected_prefix() {
    const HostCacheKey key{};
    HostCacheKey other{};
    other.quality_mode = 1;
    const size_t P = 1000;
    const auto prefix = make_tokens(P, 1, P);
    const auto a = make_tokens(P + 300, 2, P), b = make_tokens(P + 300, 3, P), c3 = make_tokens(P + 300, 4, P);
    const std::vector<int32_t> pa(a.begin(), a.begin() + P);
    check(pa == prefix, "shared prefix construction");

    for (bool protect : {false, true}) {
        // Budget fits the prefix + exactly one full prompt.
        HostPrefixCache c(true, 1000, 16);
        check(put(c, key, prefix, 400, -1, 0), "insert prefix");
        check(put(c, key, a, 500, 11, protect ? P : 0), "insert A");
        check(c.entry_count() == 2 && c.used_bytes() == 900, "prefix + A fit");
        check(put(c, key, b, 500, 12, protect ? P : 0), "insert B");
        check(c.used_bytes() <= c.max_bytes(), "budget respected");
        check(has(c, key, c3, P) == protect, std::string("prefix survives B only when protected, protect=") +
                                                  std::to_string(int(protect)));
        check(has(c, key, b, b.size()), "B resident");
    }
    {
        // The protected prefix sits at the LRU tail behind older unrelated entries: they go first.
        HostPrefixCache c(true, 1600, 16);
        check(put(c, key, prefix, 400, -1, 0), "prefix");
        const auto u1 = make_tokens(500, 90), u2 = make_tokens(500, 91);
        check(put(c, key, u1, 500, 1, 0) && put(c, key, u2, 500, 2, 0), "unrelated entries");
        check(c.used_bytes() == 1400, "1400 used");
        check(put(c, key, a, 500, 11, P), "A with protection");
        check(has(c, key, c3, P), "prefix kept over older unrelated entries");
        check(!has(c, key, u1, u1.size()) && has(c, key, u2, u2.size()), "oldest unrelated entry evicted first");
        check(c.evictions() == 1, "one eviction");
    }
    {
        // A save that cannot fit beside the protected prefix is skipped, and the prefix stays.
        HostPrefixCache c(true, 1000, 16);
        check(put(c, key, prefix, 400, -1, 0), "prefix");
        check(!c.prepare_slot(key, a.data(), a.size(), 700, 5, P), "prepare_slot refuses an entry that would evict it");
        check(c.skips_protected() == 1 && has(c, key, c3, P), "prepare_slot skip counted, prefix kept");
        HostCacheEntry e;
        e.key = key;
        e.tokens = a;
        e.next_tok = 5;
        e.rank_blobs.resize(1);
        e.rank_blobs[0].resize(700);
        check(!c.insert(std::move(e), P), "insert refuses it too");
        check(c.skips_protected() == 2 && has(c, key, c3, P), "insert skip counted, prefix kept");
        // Unprotected, the same save evicts the prefix.
        check(put(c, key, a, 700, 5, 0) && !has(c, key, c3, P), "unprotected save evicts the prefix");
    }
    {
        // Protection names an entry of exactly that length under the same key; anything else protects nothing.
        HostPrefixCache c(true, 1000, 16);
        check(put(c, other, prefix, 400, -1, 0), "prefix under another key");
        check(put(c, key, a, 700, 5, P), "save proceeds: no same-key prefix to protect");
        check(!has(c, other, c3, P), "other-key prefix evicted");
        HostPrefixCache d(true, 1000, 16);
        check(put(d, key, prefix, 400, -1, 0), "prefix");
        check(put(d, key, a, 700, 5, P + 1) && !has(d, key, c3, P), "wrong protected length protects nothing");
        HostPrefixCache e2(true, 1000, 16);
        check(put(e2, key, prefix, 400, -1, 0), "prefix");
        check(put(e2, key, a, 700, 5, a.size()) && !has(e2, key, c3, P), "protected length >= n protects nothing");
    }
    {
        // The lcp entry (next_tok -1) is never an exact greedy hit; a longer prompt restores it.
        HostPrefixCache c(true, 1 << 20, 16);
        check(put(c, key, prefix, 400, -1, 0), "prefix");
        check(c.find_longest_prefix(key, prefix.data(), prefix.size(), false, false) == nullptr,
              "exact greedy lookup skips a next_tok -1 entry");
        const auto* hit = c.find_longest_prefix(key, b.data(), b.size(), false, false);
        check(hit && hit->tokens.size() == P, "longer prompt restores the lcp entry");
    }
    std::printf("PROTECTED_PREFIX ok\n");
}

// ---------------------------------------------------------------------------------------------------------------
// (d) PrefixLcpTracker
// ---------------------------------------------------------------------------------------------------------------
void test_tracker() {
    using T = b70::PrefixLcpTracker;
    T t;
    const auto a = make_tokens(3000, 1, 2000), b = make_tokens(3500, 2, 2000);
    check(t.plan_checkpoint(b.data(), b.size(), 0, 16) == 0, "empty tracker plans nothing");
    t.record(a.data(), a.size());
    check(t.plan_checkpoint(b.data(), b.size(), 0, 16) == 2000, "shared prefix planned");
    check(t.plan_checkpoint(b.data(), b.size(), 0, 16, false) == 0, "disabled plans nothing");
    check(t.plan_checkpoint(b.data(), b.size(), 1937, 16) == 0, "gain < 64 over restored: nothing");
    check(t.plan_checkpoint(b.data(), b.size(), 1936, 16) == 2000, "gain == 64 over restored: planned");
    check(t.plan_checkpoint(b.data(), b.size(), 0, 2001) == 0, "below min_tokens: nothing");
    check(t.plan_checkpoint(b.data(), 2015, 0, 16) == 0, "tail < 16: nothing");
    check(t.plan_checkpoint(b.data(), 2016, 0, 16) == 2000, "tail == 16: planned");
    check(t.plan_checkpoint(a.data(), a.size(), 0, 16) == 0, "the same prompt again: nothing (end save covers it)");
    check(t.plan_checkpoint(a.data(), 2500, 0, 16) == 0, "a strict prefix of a recorded prompt: nothing");
    check(t.plan_checkpoint(b.data(), b.size(), b.size(), 16) == 0, "fully restored: nothing");
    const auto short_shared = make_tokens(500, 3, 63, 9), short_other = make_tokens(500, 4, 63, 9);
    T u;
    u.record(short_shared.data(), short_shared.size());
    check(u.plan_checkpoint(short_other.data(), short_other.size(), 0, 16) == 0, "lcp 63 < 64 floor: nothing");
    u.record(short_shared.data(), short_shared.size());
    check(u.size() == 1, "duplicate record kept once");
    T v;
    for (int i = 0; i < 70; ++i) {
        const auto x = make_tokens(100, 1000 + i);
        v.record(x.data(), x.size());
    }
    check(v.size() == T::kMaxEntries, "ring bounded at kMaxEntries");
    const auto tiny = make_tokens(T::kMinPrefixTokens - 1, 5);
    v.record(tiny.data(), tiny.size());
    check(v.size() == T::kMaxEntries, "short prompts are not recorded");
    // LCP-64K: entries retain up to 64K tokens and cap checkpoints at kMaxTokensPerEntry (65536).
    check(T::kMaxTokensPerEntry == 65536, "kMaxTokensPerEntry is 64K (65536)");
    T w;
    const auto big1 = make_tokens(70000, 6, 66000, 5), big2 = make_tokens(70000, 7, 66000, 5);
    w.record(big1.data(), big1.size());
    check(w.plan_checkpoint(big2.data(), big2.size(), 0, 16) == T::kMaxTokensPerEntry,
          "70K pair diverging at 66K caps checkpoint at 64K entry cap");
    check(w.plan_checkpoint(big2.data(), big2.size(), 65536, 16) == 0,
          "already restored to the 64K checkpoint plans nothing");
    check(w.plan_checkpoint(big2.data(), big2.size(), 65536 - 63, 16) == 0,
          "gain 63 < 64 below 64K checkpoint plans nothing");
    check(w.plan_checkpoint(big2.data(), big2.size(), 65536 - 64, 16) == T::kMaxTokensPerEntry,
          "restored 64K-64 with gain >= 64 still plans the 64K checkpoint");
    T w50;
    const auto mid1 = make_tokens(70000, 8, 50000, 5), mid2 = make_tokens(70000, 9, 50000, 5);
    w50.record(mid1.data(), mid1.size());
    check(w50.plan_checkpoint(mid2.data(), mid2.size(), 0, 16) == 50000,
          "50K shared prefix below 64K cap is fully planned (beyond old 16K cap)");
    const auto prev16k = make_tokens(20000, 10, 18000, 5), prev16k_b = make_tokens(20000, 11, 18000, 5);
    T w20;
    w20.record(prev16k.data(), prev16k.size());
    check(w20.plan_checkpoint(prev16k_b.data(), prev16k_b.size(), 0, 16) == 18000,
          "18K shared prefix no longer truncated at 16K");
    std::printf("TRACKER ok\n");
}

void test_env_toggle(const char* self) {
    for (const char* v : {"0", "off", "false", "no", "OFF"}) {
        const std::string cmd = std::string("B70_HOST_CACHE_LCP=") + v + " '" + self + "' --env-probe";
        check(std::system(cmd.c_str()) == 0, std::string("child probe B70_HOST_CACHE_LCP=") + v);
    }
    for (const char* v : {"1", "on", "", "auto"}) {
        const std::string cmd = std::string("B70_HOST_CACHE_LCP=") + v + " '" + self + "' --env-probe-on";
        check(std::system(cmd.c_str()) == 0, std::string("child probe on B70_HOST_CACHE_LCP=") + v);
    }
    std::printf("LCP_ENV_TOGGLE ok\n");
}

// ---------------------------------------------------------------------------------------------------------------
// (e) code-swarm simulation of dsv41_prefill's host-cache control flow
// ---------------------------------------------------------------------------------------------------------------
struct SwarmGraph {
    HostPrefixCache cache;
    b70::PrefixLcpTracker prefix_lcp_;
    size_t last_lcp_snapshot_len_ = 0;
    std::vector<int32_t> hist;
    bool lcp_on = true;
    size_t bytes_per_token = 1000;
    size_t evaluated = 0, restored_total = 0;

    bool save(int32_t next_tok, size_t protected_len) {
        return put(cache, HostCacheKey{}, hist, hist.size() * bytes_per_token, next_tok, protected_len);
    }
    // Same order as DeepSeek41Graph::dsv41_prefill at cur_pos == 0, greedy.
    size_t prefill(const std::vector<int32_t>& tokens) {
        const size_t n = tokens.size();
        last_lcp_snapshot_len_ = 0;
        size_t restored = 0;
        hist.clear();
        if (const auto* hit = cache.find_longest_prefix(HostCacheKey{}, tokens.data(), n, true, false)) {
            restored = hit->tokens.size();
            hist = hit->tokens;
        }
        const size_t lcp = prefix_lcp_.plan_checkpoint(tokens.data(), n, restored, cache.min_tokens(), lcp_on);
        prefix_lcp_.record(tokens.data(), n);
        size_t saved_lcp = 0;
        if (restored < n) {
            if (lcp > restored && lcp < n) {
                hist.assign(tokens.begin(), tokens.begin() + lcp);
                if (save(-1, 0)) saved_lcp = lcp;
            }
            hist = tokens;
            if (saved_lcp || restored > 0) last_lcp_snapshot_len_ = saved_lcp ? saved_lcp : restored;
            (void)save(1, last_lcp_snapshot_len_);
        }
        evaluated += n - restored;
        restored_total += restored;
        return restored;
    }
    void finish(size_t generated) {
        for (size_t i = 0; i < generated; ++i) hist.push_back(int32_t(5 + i));
        (void)save(-1, last_lcp_snapshot_len_);
    }
};

void test_swarm() {
    const size_t shared = 6000, tail = 800, agents = 10;
    for (bool lcp_on : {false, true}) {
        SwarmGraph g;
        g.lcp_on = lcp_on;
        // Budget: the shared prefix + one full prompt + its generation, not two full conversations.
        g.cache.configure(true, (shared + (shared + tail + 200)) * g.bytes_per_token + 1000, 16);
        size_t hits = 0;
        for (size_t i = 0; i < agents; ++i) {
            const auto p = make_tokens(shared + tail, int32_t(200 + i), shared, 31);
            const size_t restored = g.prefill(p);
            if (restored >= shared) ++hits;
            g.finish(200);
        }
        const double rate = double(hits) / double(agents);
        std::printf("SWARM lcp=%d shared_prefix_hits=%zu/%zu (%.0f%%) evaluated=%zu restored=%zu\n", int(lcp_on),
                    hits, agents, rate * 100.0, g.evaluated, g.restored_total);
        if (lcp_on) check(rate >= 0.7, "LCP on: >= 70% shared-prefix hits");
        else check(hits == 0, "LCP off: distinct tails never hit the shared prefix");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--env-probe") return b70::host_cache_lcp_enabled() ? 1 : 0;
    if (argc > 1 && std::string(argv[1]) == "--env-probe-on") return b70::host_cache_lcp_enabled() ? 0 : 1;
    const std::string self_src = __FILE__;
    const size_t slash = self_src.find_last_of('/');
    std::string graph = (slash == std::string::npos ? std::string(".") : self_src.substr(0, slash)) +
                        "/../src/models/deepseek41_graph.hpp";
    if (argc > 1) graph = argv[1];  // explicit graph path
    test_source_contract(graph);
    test_split_schedule();
    test_protected_prefix();
    test_tracker();
    test_env_toggle(argv[0]);
    test_swarm();
    std::printf("CPU checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("ALL PASS\n");
    return g_failures == 0 ? 0 : 1;
}
