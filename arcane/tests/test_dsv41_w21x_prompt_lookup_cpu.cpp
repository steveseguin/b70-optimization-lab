// Host fixture for the graph methods extracted by test_dsv41_w21x_prompt_lookup_cpu.py.
// Replace device work with a deterministic target, one window, one ratio-2 source and three tap rings.
#include "xe2_dsv41_tree_attn.hpp"
#include "deepseek41_engram.hpp"
#include "deepseek41_verify_width.hpp"
#include "prompt_lookup.hpp"
#include "xe2_sampler.hpp"
#include <cassert>
#include <cerrno>
#include <cstdio>

namespace sycl { using half = uint16_t; }
namespace b70 {
namespace dsv41_graph_detail {
constexpr int kHeadDim = 1, kSwa = 128, kLinearVerifyMax = 6, kVerifyMax = 8, kVocab = 32;
constexpr int kEngramCols = int(dsv41_engram::kCols);
}
namespace dsv41_ep { constexpr int kHeadOwnerRank = 0; }
namespace dsv41_dspark {
inline constexpr float kTreeMinConfDefault = 0.0f;
inline constexpr float kTreeMaxConfDefault = 0.70f;
inline constexpr float kTreeMinAltProbDefault = 0.20f;
struct DsparkTreeProposal {
    int M = 0, n_spine = 0;
    int32_t tok[dsv41_attn::kMaxTreeM]{};
    int8_t parent_idx[dsv41_attn::kMaxTreeM]{};
    bool is_chain() const noexcept { return true; }
    dsv41_attn::Dsv41TreeMask mask() const { return {}; }
};
template<class Pick, class Stop>
inline int walk_dspark_tree(const DsparkTreeProposal&, Pick&&, Stop&&, int*, int32_t*) { return 1; }
}
using namespace dsv41_graph_detail;
using Tokens = std::vector<int32_t>;

static dsv41_engram::EngramMetadata metadata() {
    using namespace dsv41_engram;
    EngramMetadata m;
    m.layers = {1, 14};
    m.pad_token_id = 2;
    for (uint32_t i = 0; i < kRaw; ++i) m.token_map.push_back(i % kCompressed);
    std::swap(m.token_map[3], m.token_map[7]); // lookup must use raw IDs
    m.mult.fill(17);
    auto is_prime = [](uint64_t n) {
        for (uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    };
    uint64_t prime = dsv41_engram::kVocab + 1, offset = 0;
    for (size_t i = 0; i < m.primes.size(); ++i) {
        while (!is_prime(prime)) prime += 2;
        m.primes[i] = prime;
        m.offsets[i] = offset;
        offset += prime;
        prime += 2;
    }
    return m;
}

struct Drafter {
    std::array<std::array<float, kSwa>, 3> ring{};
    int position = 0, calls = 0, observations = 0;
    void inject_taps(const float* a, const float* b, const float* c, int pos, int n) {
        assert(position == pos && n > 0);
        const float* tap[] = {a, b, c};
        for (int stage = 0; stage < 3; ++stage)
            for (int i = 0; i < n; ++i) ring[stage][(pos + i) % kSwa] = tap[stage][i];
        position += n;
    }
    int draft_block(int32_t anchor, int cap, int pos, int32_t* out) {
        assert(pos == position && cap > 0 && cap < kLinearVerifyMax);
        ++calls;
        for (int i = 0; i < cap; ++i) out[i] = (anchor + i + 1) % kVocab;
        return cap;
    }
    int draft_tree(int32_t, int, int, int, int, dsv41_dspark::DsparkTreeProposal&, int32_t* = nullptr, int* = nullptr,
                   float = dsv41_dspark::kTreeMaxConfDefault, float = dsv41_dspark::kTreeMinConfDefault,
                   float = dsv41_dspark::kTreeMinAltProbDefault) {
        assert(false);
        return 0;
    }
    void observe_accepted(int, int) { ++observations; assert(observations == calls); }
};

struct Graph {
    std::string dspark_path_;
    bool serial_trace_ = false;
    int dspark_k_ = 5, dspark_verify_cap_ = 5, lookup_draft_k_ = 0;
    bool dspark_verify_cap_set_ = false;
    bool copy_first_ = false;
    int copy_ngram_ = 3;
    bool copy_bigram_ = true;
    bool ddtree_ = false;
    int ddtree_branch_ = 2;
    float ddtree_max_conf_ = dsv41_dspark::kTreeMaxConfDefault;
    float ddtree_min_conf_ = dsv41_dspark::kTreeMinConfDefault;
    float ddtree_min_alt_prob_ = dsv41_dspark::kTreeMinAltProbDefault;
    uint64_t ddtree_trees_ = 0, ddtree_branched_ = 0, ddtree_branch_wins_ = 0;
    bool verify_tree_active_ = false;
    dsv41_dspark::DsparkTreeProposal verify_tree_proposal_{};
    dsv41_attn::Dsv41TreeMask verify_tree_mask_{};
    bool engram_draft_overlap_ = false;
    std::vector<int32_t> draft_overlap_engram_rows_;
    std::array<std::vector<int32_t>, 2> draft_overlap_module_rows_{};
    std::unique_ptr<Drafter> dspark;
    RuntimePromptLookup lookup_;
    Tokens lookup_hist_, sampling_history;
    sampler::SamplingParams sampling_;
    int max_ctx = 384, max_chunk = 6, cur_pos = 0, mismatch = -1, dead_end = -1;
    int prefill_future_tokens_ = 0;
    int forward_capacity() const noexcept { return max_chunk; }
    bool dense_layout_valid_ = true, moe_layout_valid_ = true, f32_shadows_valid_ = true, state_valid = true;
    bool trace = false, block_profile_ = false, hc_profile_ = false;
    int n_chunks = 0, n_tokens = 0, spec_empty = 0, spec_steps = 0, spec_drafted = 0;
    int spec_accepted = 0, spec_tokens = 0, engram_gen = 0, engram_wait_ns[2]{};
    double forward_s = 0, spec_verify_s = 0;
    struct { int chunks; } bp_{};
    void print_block_profile() {}
    struct Queue {
        int drains = 0;
        void memcpy(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
        void wait() {}
        void wait_and_throw() { ++drains; }
    };
    struct { Queue q; } devs[1];
    struct { Queue* bcs_q = nullptr; } offload_[1];
    struct { int32_t argmax[kVerifyMax]; } ranks[1]{};
    struct Comm { void reset_gpu_route_state() {} } *ep_comm = nullptr;
    // B70_PROF=1 step spans, off here.
    struct DevSpanStats {} dev_draft_;
    struct DevSpanStep {
        DevSpanStep(Graph&, DevSpanStats&) {}
        void submit_end() {}
        void stop() {}
        void commit() {}
    };
    const bool dev_prof_ = false;
    struct Block { int il = 0, owner = 0, ratio = 2; bool kv_source = true; } blocks[1];
    struct { sycl::half ring_f16[kSwa]; } windows[1]{};
    sycl::half saved[kLinearVerifyMax - 1]{};
    sycl::half* win_save[1] = {saved};
    struct { mutable float pending_kv[1], pending_gate[1]; } sources[1]{};
    float comp_save_kv[1][kVerifyMax]{}, comp_save_gate[1][kVerifyMax]{}, taps[3][kVerifyMax]{};
    struct Reader {
        void invalidate_pending() {}
        uint64_t start_prefetch(int, const int32_t*, size_t) { return 0; }
    } reader, *engram_reader = &reader;
    std::unique_ptr<dsv41_engram::EngramHistoryState> engram_hist =
        std::make_unique<dsv41_engram::EngramHistoryState>(metadata());
    struct {
        Tokens hist;
        void on_tokens(int, const int32_t* p, int n) { hist.insert(hist.end(), p, p+n); }
        void on_reset() { hist.clear(); }
        void invalidate() { hist.clear(); }
    } hc;
    const int32_t* restore_tokens_ptr_ = nullptr;
    size_t restore_tokens_n_ = 0;
    size_t hc_prof_copied_bytes_ = 0, hc_prof_cleared_bytes_ = 0;
    double hc_prof_reset_ms_ = 0, hc_prof_copy_end_ = 0, hc_prof_copy_t0_ = 0;
    int hc_restore_conc_ = 0, hc_prof_restore_timings_ = 0;
    bool fast_restore_reset_ = true;
    struct Totals { size_t bytes; double enq_ms, wait_ms; };
    Totals hc_totals(int) { return {}; }
    void hc_log_batches(int, int) {}
    struct Json { bool stopped() { return false; } } *json_engine_ = nullptr;
    struct JsonVerifyPlan { int n = 0; int rows() const { return n; } };
    bool json_active() const { return dead_end >= 0; }
    JsonVerifyPlan json_verify_plan(const int32_t*, int n) { return {n}; }
    bool logits_selection_active() const { return json_active() || !sampling_.is_greedy(); }
    void fail_closed(size_t) { assert(false); }
    void commit_verified_tree(const dsv41_dspark::DsparkTreeProposal&, const dsv41_attn::Dsv41TreeMask&,
                              int, size_t, const int*, int, double) { assert(false); }

    Graph(bool attached, int verify_cap = 5) : dspark_verify_cap_(verify_cap) {
        if (attached) {
            dspark_path_ = "fixture";
            dspark = std::make_unique<Drafter>();
        }
        init_prompt_lookup();
    }

    void clear_next_qkv_i8() noexcept {}
    void clear_all_caches() {
        begin_reset();
        windows[0] = {};
        sources[0] = {};
        if (dspark) *dspark = {};
    }

    // Stand in for the device kernels. Save before overwriting, including across the slot-127 boundary.
    void run_forward(const int32_t* ids, int n, int heads, bool verify) {
        assert((verify ? heads == n : heads <= 1) && n <= kVerifyMax);
        Tokens hashes;
        engram_hist->push_batch(ids, nullptr, n, hashes);
        if (verify && n > 1) copy_window_rows(blocks[0], cur_pos, 1, n, true);
        for (int i = 0; i < n; ++i) {
            const int pos = cur_pos + i;
            const int value = 1 + pos * kVocab + ids[i];
            windows[0].ring_f16[pos % kSwa] = sycl::half(value);
            for (int j = 0; j < 3; ++j) taps[j][i] = float(3 * value + j);
            sources[0].pending_kv[0] = comp_save_kv[0][i] = float(value);
            sources[0].pending_gate[0] = comp_save_gate[0][i] = float(-value);
            ranks[0].argmax[i] = (ids[i] + (pos == mismatch ? 9 : 1)) % kVocab;
        }
        if (!verify && dspark) dspark->inject_taps(taps[0], taps[1], taps[2], cur_pos, n);
    }

    int32_t sample_row(int row, int pos, const JsonVerifyPlan*) {
        if (pos == dead_end) throw sampler::JsonDeadEnd();
        if (sampling_.has_rep()) assert(int(sampling_history.size()) == pos + 1);
        float logits[kVocab]{};
        logits[ranks[0].argmax[row]] = 4.0f;
        sampler::apply_rep_penalty_and_ban_cpu(logits, kVocab, 0, sampling_history.data(), int(sampling_history.size()),
            sampling_.repetition_last_n, nullptr, 0, nullptr, 0, sampling_.repetition_penalty);
        return int32_t(sampler::sample_cpu_reference(logits, kVocab, sampling_, pos));
    }
    int32_t select_token(int pos) {
        return logits_selection_active() ? sample_row(0, pos, nullptr) : ranks[0].argmax[0];
    }
    void read_tokens(int hr, int32_t* dst, const int32_t* src, int M) {
        assert(hr >= 0 && M >= 1 && M <= kVerifyMax);
        std::copy_n(src, M, dst);
    }

#include "graph_methods.inc"

    void ingest(const Tokens& prompt, bool restore) {
        reset();
        sampling_history = prompt;
        for (size_t i = 0; i < prompt.size(); i += max_chunk)
            forward_chunk(prompt.data() + i, std::min(max_chunk, int(prompt.size() - i)), false);
        if (restore) {
            // As in fast HostCache restore, retain the device rings and replay the raw prefix.
            begin_reset();
            restore_tokens_ptr_ = prompt.data();
            restore_tokens_n_ = prompt.size();
            hc_after_restore(int(prompt.size()));
            hc.hist = prompt;
            restore_tokens_ptr_ = nullptr;
        }
    }
};

static void same_state(const Graph& g, const Graph& ref) {
    assert(g.cur_pos == ref.cur_pos && g.hc.hist == ref.hc.hist && g.sampling_history == ref.sampling_history);
    if (!g.dspark || g.copy_first_) assert(g.lookup_hist_ == ref.hc.hist);
    assert(g.engram_hist->commit_pos() == size_t(ref.cur_pos));
    Tokens actual, expected;
    int32_t probe = 17;
    g.engram_hist->peek_batch(&probe, nullptr, 1, actual);
    ref.engram_hist->peek_batch(&probe, nullptr, 1, expected);
    assert(actual == expected);
    assert(std::memcmp(g.windows, ref.windows, sizeof(g.windows)) == 0);
    if (g.cur_pos % 2) assert(std::memcmp(g.sources, ref.sources, sizeof(g.sources)) == 0);
    if (g.dspark) {
        assert(g.dspark->position == ref.cur_pos);
        assert(g.dspark->ring == ref.dspark->ring);
    }
}

static int steps = 0;
static int step(Graph& g, Graph& ref, int32_t& anchor, int limit, int expected = -1, int stop = -1) {
    Tokens out{99}, stops{stop};
    int drafted = -1, accepted = -1;
    const int room = std::min(g.max_ctx - g.cur_pos, limit);
    if (room > 0) g.sampling_history.push_back(anchor);
    g.decode_step_mtp(anchor, limit, out, &drafted, &accepted, &stops);
    if (room <= 0) {
        assert(out.empty() && !drafted && !accepted);
    } else {
        assert(drafted >= accepted && accepted >= 0 && drafted <= g.mtp_draft_count());
        assert(drafted < std::min(room, g.max_chunk) && int(out.size()) == accepted + 1);
        if (expected >= 0) assert(accepted == expected);
        g.sampling_history.insert(g.sampling_history.end(), out.begin(), out.end() - 1);
        for (int32_t token : out) {
            assert(anchor != stop);
            ref.sampling_history.push_back(anchor);
            anchor = ref.forward_chunk(&anchor, 1, true);
            assert(token == anchor);
        }
    }
    same_state(g, ref);
    ++steps;
    return drafted;
}

static Tokens prompt(int n) {
    Tokens p(n, 25);
    for (int i = 0; i < 8; ++i) p[i] = i + 1;
    p[n-2] = 1;
    p[n-1] = 2;
    return p;
}

static void exercise(bool hybrid) {
    unsetenv("B70_PROMPT_LOOKUP");
    unsetenv("B70_DSV41_COPY_FIRST");
    unsetenv("B70_DSV41_COPY_NGRAM");
    unsetenv("B70_DSV41_COPY_BIGRAM");
    Graph ref(hybrid);
    assert(!ref.copy_first_ && ref.mtp_draft_count() == (hybrid ? 5 : 0));
    setenv("B70_DSV41_COPY_FIRST", "1", 1);
    Graph g(hybrid);
    assert(g.copy_first_ == hybrid && g.supports_prompt_lookup() == !hybrid);
    assert(!g.set_runtime_option("lookup", -1) && !g.set_runtime_option("prompt_lookup", 6));
    assert(!g.set_runtime_option("other", 3));
    g.serial_trace_ = true;
    assert(!g.supports_prompt_lookup() && !g.set_runtime_option("lookup", 5));
    assert(g.set_runtime_option("prompt_lookup", 0));
    g.serial_trace_ = false;
    assert(g.set_runtime_option("lookup", 5) == !hybrid);
    assert(std::string(g.spec_kind()) == (hybrid ? "dspark" : "lookup"));

    // Equal-length sessions with different n-grams must replace the index, including after a prefix hit.
    for (int shift : {0, 10, 0}) {
        auto fresh = prompt(30);
        for (auto& id : fresh) if (id != 25) id += shift;
        ref.ingest(fresh, false);
        g.ingest(fresh, shift != 0);
        int32_t anchor = 3 + shift;
        assert(step(g, ref, anchor, 6, 5) == 5);
        if (hybrid) assert(g.dspark->calls == 0);
    }

    for (int n : {12, 125, 126, 127, 128, 129, 254}) {
        for (int agree = 0; agree <= 5; ++agree) {
            auto p = prompt(n);
            ref.ingest(p, false);
            g.ingest(p, agree % 2);
            ref.mismatch = g.mismatch = n + agree;
            int32_t cur = 3;
            assert(step(g, ref, cur, 6, agree) == 5);
            if (hybrid) assert(!g.dspark->calls && !g.dspark->observations);
            // A forced mismatch or the bonus after a full copy has no history match.
            assert(step(g, ref, cur, 6) == (hybrid ? 5 : 0));
            if (hybrid) assert(g.dspark->calls == 1 && g.dspark->observations == 1);
        }
    }
    ref.mismatch = g.mismatch = -1;
    auto p = prompt(126);
    ref.ingest(p, false);
    g.ingest(p, true);
    int32_t cur = 3;
    assert(step(g, ref, cur, 6, 2, 6) == 5 && cur == 6);

    for (int room = 0; room <= 7; ++room) {
        for (int limit = 0; limit <= 7; ++limit) {
            ref.max_ctx = g.max_ctx = int(p.size()) + room;
            ref.ingest(p, false);
            g.ingest(p, false);
            cur = 3;
            int cap = std::clamp(std::min(room, limit) - 1, 0, 5);
            assert(step(g, ref, cur, limit, cap) == cap);
        }
    }
    ref.max_ctx = g.max_ctx = 384;
    for (int seed = 0; seed < 4; ++seed) {
        g.sampling_.temperature = 0.8f;
        g.sampling_.seed = seed;
        g.sampling_.repetition_penalty = 1.3f;
        g.sampling_.repetition_last_n = 7;
        ref.sampling_ = g.sampling_;
        g.ingest(p, true);
        ref.ingest(p, false);
        cur = 3;
        for (int i = 0; g.cur_pos < g.max_ctx; ++i) {
            if (!hybrid) {
                int k = (5 + i) % 6;
                assert(g.set_runtime_option(i % 2 ? "prompt_lookup" : "lookup", k));
                assert(g.mtp_draft_count() == k);
            }
            step(g, ref, cur, 6);
        }
    }

    // A masked dead end commits the already evaluated row, but no rejected suffix.
    g.ingest(p, true);
    g.sampling_ = {};
    assert(g.set_runtime_option("lookup", hybrid ? 0 : 5));
    g.dead_end = g.cur_pos + 2;
    g.sampling_history.push_back(3);
    Tokens out;
    try {
        g.decode_step_mtp(3, 6, out, nullptr, nullptr, nullptr);
        assert(false);
    } catch (const sampler::JsonDeadEnd&) {
        p.insert(p.end(), {3, 4, 5});
        assert(g.hc.hist == p && g.lookup_hist_ == p && g.engram_hist->commit_pos() == p.size());
        if (hybrid) assert(g.dspark->position == int(p.size()));
    }
}

static void generated_history() {
    setenv("B70_PROMPT_LOOKUP", "5", 1);
    Graph g(false), ref(false);
    assert(g.mtp_draft_count() == 5 && !g.copy_first_);
    assert(ref.set_runtime_option("lookup", 0));
    assert(g.set_runtime_option("prompt_lookup", 0));
    assert(std::string(g.spec_kind()) == "none");
    int32_t cur = 1;
    for (int i = 0; i < kVocab + 2; ++i) assert(step(g, ref, cur, 6) == 0);
    assert(g.set_runtime_option("lookup", 5));
    assert(!g.set_runtime_option("lookup", 6) && g.mtp_draft_count() == 5);
    assert(step(g, ref, cur, 6, 5) == 5);
    g.max_chunk = 3;
    assert(step(g, ref, cur, 6, 2) == 2);
}

static void compare_hybrid() {
    setenv("B70_DSV41_COPY_FIRST", "0", 1);
    Graph baseline(true, 2);
    setenv("B70_DSV41_COPY_FIRST", "1", 1);
    Graph hybrid(true, 2);
    for (Graph* g : {&baseline, &hybrid}) {
        g->ingest(prompt(127), true);
        g->mismatch = 128;
        int32_t cur = 3;
        while (g->cur_pos < g->max_ctx) {
            Tokens out;
            int nd;
            g->decode_step_mtp(cur, 6, out, &nd, nullptr, nullptr);
            assert(!out.empty() && nd <= 2);
            cur = out.back();
        }
    }
    same_state(hybrid, baseline);
    assert(hybrid.dspark->calls > 0 && hybrid.dspark->calls < baseline.dspark->calls);
}

static void reset_drains_staging_queue() {
    Graph g(false);
    Graph::Queue staging;
    g.clear_all_caches();
    assert(g.devs[0].q.drains == 1 && staging.drains == 0);
    g.offload_[0].bcs_q = &staging;
    g.clear_all_caches();
    assert(g.devs[0].q.drains == 2 && staging.drains == 1);
}

static void prompt_lookup_bigram_fallback_modes() {
    const size_t ctx = 4096;
    for (int n : {4, 5, 6}) {
        for (int max_ctx : {int(ctx), 0}) {  // dense bounded tables and sparse map mode
            RuntimePromptLookup on, off;
            on.configure(5, n, max_ctx, true);
            off.configure(5, n, max_ctx, false);
            if (max_ctx > 0) {
                assert(on.followers_capacity_bytes() == 16 * size_t(max_ctx));
                assert(off.followers_capacity_bytes() == 8 * size_t(max_ctx));
                assert(off.followers_capacity_bytes() * 2 == on.followers_capacity_bytes());
            } else {
                assert(on.followers_capacity_bytes() == 0 && off.followers_capacity_bytes() == 0);
            }

            // Plant `plant` (n tokens) followed by followers {50, 60, 70} at index 40; fill rest with 7.
            Tokens hist(200, 7);
            for (int i = 0; i < n; ++i) hist[40 + i] = 10 + i;
            hist[40 + n] = 50; hist[41 + n] = 60; hist[42 + n] = 70;
            const int len = int(hist.size());

            // Exact n-gram match: suffix = first n-1 tokens of plant, cur_tok = last token of plant.
            Tokens exact_h = hist;
            for (int i = 0; i < n - 1; ++i) exact_h[len - (n - 1) + i] = 10 + i;
            const int32_t exact_cur = 10 + n - 1;
            for (RuntimePromptLookup* pl : {&on, &off}) {
                int32_t out[8]{};
                const int got = pl->propose(exact_h.data(), len, exact_cur, 3, out);
                assert(got == 3 && out[0] == 50 && out[1] == 60 && out[2] == 70);
            }

            // 2-gram-only match: suffix ends with {999, plant[n-2]} so match(n_) misses, match(2) hits.
            Tokens bi_h = hist;
            bi_h[len - 2] = 999;
            bi_h[len - 1] = 10 + n - 2;
            int32_t out_on[8]{}, out_off[8]{};
            const int got_on = on.propose(bi_h.data(), len, exact_cur, 3, out_on);
            const int got_off = off.propose(bi_h.data(), len, exact_cur, 3, out_off);
            assert(got_on == 3 && out_on[0] == 50 && out_on[1] == 60 && out_on[2] == 70);
            assert(got_off == 0);
        }

        // Reconfiguring true -> false -> true on one instance rebuilds cleanly and restores/halves RAM.
        RuntimePromptLookup pl;
        Tokens hist(200, 7);
        for (int i = 0; i < n; ++i) hist[40 + i] = 10 + i;
        hist[40 + n] = 50; hist[41 + n] = 60; hist[42 + n] = 70;
        const int len = int(hist.size());
        Tokens bi_h = hist;
        bi_h[len - 2] = 999;
        bi_h[len - 1] = 10 + n - 2;
        int32_t out[8]{};
        pl.configure(5, n, int(ctx), true);
        assert(pl.followers_capacity_bytes() == 16 * ctx);
        assert(pl.propose(bi_h.data(), len, 10 + n - 1, 3, out) == 3);
        pl.configure(5, n, int(ctx), false);
        assert(pl.followers_capacity_bytes() == 8 * ctx);
        assert(pl.propose(bi_h.data(), len, 10 + n - 1, 3, out) == 0);
        // Exact n-gram still matches after the fallback was turned off.
        Tokens exact_h = hist;
        for (int i = 0; i < n - 1; ++i) exact_h[len - (n - 1) + i] = 10 + i;
        assert(pl.propose(exact_h.data(), len, 10 + n - 1, 3, out) == 3 && out[0] == 50);
        pl.configure(5, n, int(ctx), true);
        assert(pl.followers_capacity_bytes() == 16 * ctx);
        assert(pl.propose(bi_h.data(), len, 10 + n - 1, 3, out) == 3 && out[0] == 50);
    }

    // n = 2: primary IS 2-gram, so use_bigram_ (fallback) is false and one table is allocated either way.
    for (bool allow : {false, true}) {
        for (int max_ctx : {1024, 0}) {
            RuntimePromptLookup pl;
            pl.configure(4, 2, max_ctx, allow);
            if (max_ctx > 0) assert(pl.followers_capacity_bytes() == 8 * size_t(max_ctx));
            else assert(pl.followers_capacity_bytes() == 0);
            Tokens hist(100, 7);
            hist[20] = 31; hist[21] = 41;
            hist[22] = 51; hist[23] = 61;
            int32_t out[8]{};
            // hist ends in 7 -> set suffix last token to 31 so query is [31] + cur_tok=41.
            hist.back() = 31;
            const int got = pl.propose(hist.data(), int(hist.size()), 41, 3, out);
            assert(got == 3 && out[0] == 51 && out[1] == 61);
        }
    }

    // Single-table dense capacity validation: len == max_ctx fits, len == max_ctx + 1 throws length_error.
    {
        RuntimePromptLookup pl;
        pl.configure(4, 5, 64, false);
        Tokens h(65, 3);
        for (int i = 0; i < 64; ++i) h[i] = 100 + i;  // distinct tokens -> unique 5-grams
        int32_t out[8]{};
        (void)pl.propose(h.data(), 64, 200, 3, out);   // must NOT throw at full 64-token capacity
        bool threw = false;
        try {
            (void)pl.propose(h.data(), 65, 200, 3, out);
        } catch (const std::length_error&) {
            threw = true;
        }
        assert(threw);
        pl.clear();
        assert(pl.followers_capacity_bytes() == 2 * 64 * sizeof(int32_t));
    }
}

static void poisoned_f32_shadows_stay_invalid() {
    Graph g(false);
    g.f32_shadows_valid_ = false;
    g.reset();
    assert(!g.state_valid);
    const int32_t tok = 1;
    bool threw = false;
    try {
        g.forward_chunk(&tok, 1, true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw && g.cur_pos == 0 && g.hc.hist.empty());
    g.reset();
    assert(!g.state_valid);
    // Healthy control stays valid.
    Graph ok(false);
    ok.prefill_future_tokens_ = 37;
    ok.reset();
    assert(ok.state_valid && ok.prefill_future_tokens_ == 0);
}
} // namespace b70

int main() {
    b70::prompt_lookup_bigram_fallback_modes();
    b70::reset_drains_staging_queue();
    b70::poisoned_f32_shadows_stay_invalid();
    b70::exercise(false);
    b70::exercise(true);
    b70::generated_history();
    b70::compare_hybrid();
    std::printf("DSV41_PROMPT_LOOKUP_CPU_OK steps=%d (greedy, Gumbel, rollback, toggles, copy-first)\n", b70::steps);
}
