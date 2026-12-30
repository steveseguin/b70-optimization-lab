// Issue #650: Strictly request-local default-OFF copy-first Muse DFlash-2 speculative policy
// & assistant-KV sync host gate (arcane/include/runtime/muse_copy_spec_policy.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero global corpus, zero disk I/O.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_muse_copy_spec_policy_650_cpu.cpp -o /tmp/wave_cf_650/test_muse_copy_spec_policy_650_cpu
//   /tmp/wave_cf_650/test_muse_copy_spec_policy_650_cpu

#include "runtime/muse_copy_spec_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace b70::muse_copy_spec;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

#define CHECK(expr)                                                           \
    do {                                                                      \
        g_checks.fetch_add(1, std::memory_order_relaxed);                     \
        if (!(expr)) {                                                        \
            g_failures.fetch_add(1, std::memory_order_relaxed);               \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
        }                                                                     \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

MuseCopySpecEnvStrings read_process_env_strings() {
    MuseCopySpecEnvStrings s{};
    s.flag = std::getenv("B70_MUSE_COPY_SPEC");
    s.min_match = std::getenv("B70_MUSE_COPY_MIN_MATCH");
    s.ngram = std::getenv("B70_MUSE_COPY_NGRAM");
    s.max_draft = std::getenv("B70_MUSE_COPY_MAX_DRAFT");
    s.max_history = std::getenv("B70_MUSE_COPY_MAX_HISTORY");
    return s;
}

MuseCopySpecConfig enabled_cfg(size_t ngram = 4, size_t min_match = 3, size_t max_draft = 8) {
    MuseCopySpecConfig cfg{};
    cfg.enabled = true;
    cfg.vocab_size = 202048;
    cfg.ngram_len = ngram;
    cfg.min_match = min_match;
    cfg.max_draft_len = max_draft;
    cfg.max_history_tokens = 1024;
    cfg.depth_lo = 1;
    cfg.depth_hi = 15;
    cfg.initial_neural_depth = 6;
    return cfg;
}

void test_default_off_opt_in_and_env_contract() {
    MuseCopySpecSession def_sess;
    CHECK(!def_sess.enabled());
    const std::vector<int32_t> p = {10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40};
    def_sess.reset_with_prefix(p);
    const auto dec = def_sess.select_copy_candidate({32, 1024, 15});
    CHECK(dec.status == CopySelectStatus::Disabled);
    CHECK(!dec.bypass_neural_propose);
    CHECK(dec.tokens.empty());
    CHECK(!dec.ticket.valid());

    // Direct pure struct parsing (zero OS env dependency)
    CHECK(!parse_muse_copy_spec_env({}).config.enabled);

    set_env_var("B70_MUSE_COPY_SPEC", nullptr);
    set_env_var("B70_MUSE_COPY_MIN_MATCH", nullptr);
    set_env_var("B70_MUSE_COPY_NGRAM", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_HISTORY", nullptr);
    CHECK(!parse_muse_copy_spec_env(read_process_env_strings()).config.enabled);

    set_env_var("B70_MUSE_COPY_SPEC", "0");
    CHECK(!parse_muse_copy_spec_env(read_process_env_strings()).config.enabled);

    set_env_var("B70_MUSE_COPY_SPEC", "invalid");
    const auto bad_f = parse_muse_copy_spec_env(read_process_env_strings());
    CHECK(!bad_f.config.enabled && bad_f.invalid_flag);

    set_env_var("B70_MUSE_COPY_SPEC", "1");
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", "99");
    const auto bad_p = parse_muse_copy_spec_env(read_process_env_strings());
    CHECK(!bad_p.config.enabled && bad_p.invalid_param);

    set_env_var("B70_MUSE_COPY_MIN_MATCH", "4");
    set_env_var("B70_MUSE_COPY_NGRAM", "5");
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", "12");
    const auto ok = parse_muse_copy_spec_env(read_process_env_strings());
    CHECK(ok.config.enabled);
    CHECK(ok.config.min_match == 4);
    CHECK(ok.config.ngram_len == 5);
    CHECK(ok.config.max_draft_len == 12);

    set_env_var("B70_MUSE_COPY_SPEC", nullptr);
    set_env_var("B70_MUSE_COPY_MIN_MATCH", nullptr);
    set_env_var("B70_MUSE_COPY_NGRAM", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_HISTORY", nullptr);
}

// Covers duplicate spans (most recent wins), overlapping periodic spans, short/zero room,
// stop/EOS boundary truncation, and min_match fallback to neural propose!
void test_duplicate_overlapping_room_and_stop_tokens() {
    const std::vector<int32_t> stops = {200001, 200002};
    MuseCopySpecSession sess(enabled_cfg(/*ngram=*/4, /*min_match=*/3, /*max_draft=*/8), stops);

    // 1. Duplicate spans: anchor [1,2,3,4] appears twice with different continuations; MOST RECENT wins!
    const std::vector<int32_t> dup = {
        1, 2, 3, 4, 100, 101, 102, 103, 999,
        1, 2, 3, 4, 200, 201, 202, 203, 204, 888,
        1, 2, 3, 4
    };
    sess.reset_with_prefix(dup);
    const auto d1 = sess.select_copy_candidate({32, 512, 15});
    CHECK(d1.status == CopySelectStatus::CopyCandidate);
    CHECK(d1.bypass_neural_propose);
    CHECK(d1.ticket.valid());
    CHECK(d1.tokens.size() == 8);
    CHECK(d1.tokens[0] == 200 && d1.tokens[1] == 201 && d1.tokens[2] == 202 && d1.tokens[3] == 203);

    // 2. Short / zero budget caps: remaining_output / remaining_context / verifier_budget cap candidate length!
    CHECK(sess.select_copy_candidate({0, 512, 15}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({32, 0, 15}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({32, 512, 0}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({2, 512, 15}).status == CopySelectStatus::FallbackNeuralNoRoom);

    const auto d_cap = sess.select_copy_candidate({4, 512, 15});
    CHECK(d_cap.status == CopySelectStatus::CopyCandidate && d_cap.tokens.size() == 4);

    const auto d_ctx = sess.select_copy_candidate({32, 5, 15});
    CHECK(d_ctx.status == CopySelectStatus::CopyCandidate && d_ctx.tokens.size() == 5);

    const auto d_ver = sess.select_copy_candidate({32, 512, 3});
    CHECK(d_ver.status == CopySelectStatus::CopyCandidate && d_ver.tokens.size() == 3);

    // 3. Overlapping periodic span: matches most recent overlapping anchor!
    const std::vector<int32_t> periodic = {11, 12, 13, 14, 11, 12, 13, 14, 11, 12, 13, 14};
    sess.reset_with_prefix(periodic);
    const auto d_ov = sess.select_copy_candidate({32, 512, 8});
    CHECK(d_ov.status == CopySelectStatus::CopyCandidate);
    CHECK(d_ov.tokens == std::vector<int32_t>({11, 12, 13, 14}));

    // 4. Stop/EOS boundary: stops extending candidate BEFORE stop/EOS token 200001!
    const std::vector<int32_t> with_stop = {
        50, 51, 52, 53, 60, 61, 62, 200001, 70, 71, 72,
        50, 51, 52, 53
    };
    sess.reset_with_prefix(with_stop);
    const auto d_stop = sess.select_copy_candidate({32, 512, 8});
    CHECK(d_stop.status == CopySelectStatus::CopyCandidate);
    CHECK(d_stop.tokens == std::vector<int32_t>({60, 61, 62}));

    // If only 2 tokens precede EOS (< min_match=3), falls back to neural propose!
    const std::vector<int32_t> short_stop = {
        50, 51, 52, 53, 60, 61, 200001, 70, 71, 72,
        50, 51, 52, 53
    };
    sess.reset_with_prefix(short_stop);
    const auto d_short = sess.select_copy_candidate({32, 512, 8});
    CHECK(d_short.status == CopySelectStatus::FallbackNeuralShortMatch);
    CHECK(!d_short.bypass_neural_propose);
}

// Excludes picture sentinel tokens ([1<<29, 1<<30)) AND out-of-vocab IDs (<0 or >=vocab_size)
// strictly from lookup history, suffix matching, and copy candidates!
void test_picture_sentinel_and_oob_exclusion() {
    MuseCopySpecSession sess(enabled_cfg(4, 3, 8));
    const int32_t pic0 = kPictureTokenId0 + 5;
    const int32_t pic1 = kPictureTokenId0 + 6;
    const int32_t oob_hi = 202048;
    const int32_t oob_lo = -7;

    const std::vector<int32_t> pic_suffix = {
        10, 20, pic0, 30, 40, 41, 42, 43,
        10, 20, pic0, 30
    };
    sess.reset_with_prefix(pic_suffix);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::FallbackNeuralInvalidSuffix);

    const std::vector<int32_t> pic_cont = {
        10, 20, 30, 40, 50, 51, 52, pic1, 53, 54,
        10, 20, 30, 40
    };
    sess.reset_with_prefix(pic_cont);
    const auto d_pic = sess.select_copy_candidate({32, 512, 8});
    CHECK(d_pic.status == CopySelectStatus::CopyCandidate);
    CHECK(d_pic.tokens == std::vector<int32_t>({50, 51, 52}));

    const std::vector<int32_t> oob_cont = {
        10, 20, 30, 40, 50, 51, oob_hi, 52, 53,
        10, 20, 30, 40
    };
    sess.reset_with_prefix(oob_cont);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::FallbackNeuralShortMatch);

    const std::vector<int32_t> oob_suf = {
        10, 20, oob_lo, 40, 50, 51, 52, 53,
        10, 20, oob_lo, 40
    };
    sess.reset_with_prefix(oob_suf);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::FallbackNeuralInvalidSuffix);
}

// Verifies:
//   - partial accept, zero accept, rejected suffixes (never re-proposes rejected candidate at same pos)
//   - neural adaptive depth & neural stats strictly untouched by copy rounds
//   - assistant sync invariants:
//       * NEVER promote assistant_kv_pos_ = target_pos_ when pending is empty & positions differ
//       * reject append_tokens(..., assistant_also_synced=true) while pending is non-empty
//       * contiguous [start, start+count) spanning [assistant_kv_pos_, target_pos_)
//   - reset / rewind / prefix-cache restore continuity
void test_rejected_suffix_neural_independence_sync_invariants_and_rewind() {
    MuseCopySpecSession sess(enabled_cfg(4, 3, 8));
    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    CHECK(sess.assistant_synced());
    CHECK(!sess.assistant_poisoned());
    CHECK(sess.target_pos() == prompt.size());

    const NeuralAdaptiveState neural_before = sess.neural_state();

    // 1. Copy candidate proposed, ZERO accepted (pure rejection with no bonus advance):
    const auto c1 = sess.select_copy_candidate({32, 512, 8});
    CHECK(c1.status == CopySelectStatus::CopyCandidate);
    CHECK(c1.ticket.valid());
    CHECK(sess.record_copy_verification(c1.ticket, c1.tokens, /*accepted=*/0, /*bonus=*/std::nullopt));
    CHECK(sess.neural_state() == neural_before);
    CHECK(sess.copy_stats().copy_zero_accept_rounds == 1);

    // Reusing consumed ticket c1.ticket MUST fail closed!
    CHECK(!sess.record_copy_verification(c1.ticket, c1.tokens, /*accepted=*/2, /*bonus=*/777));
    CHECK(sess.target_pos() == prompt.size());
    CHECK(sess.copy_stats().stale_completion_rejections == 1);

    // Rejected suffix remembered at current target_pos -> second select falls back to neural!
    const auto c1_retry = sess.select_copy_candidate({32, 512, 8});
    CHECK(c1_retry.status == CopySelectStatus::FallbackNeuralRejectedSuffix);
    CHECK(!c1_retry.bypass_neural_propose);

    // 2. Fresh prefix for partial accept (2 of 6 accepted + bonus token 777):
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    const auto c2 = sess.select_copy_candidate({32, 512, 8});
    CHECK(c2.status == CopySelectStatus::CopyCandidate);
    CHECK(sess.record_copy_verification(c2.ticket, c2.tokens, /*accepted=*/2, /*bonus=*/777));
    CHECK(sess.neural_state() == neural_before);
    CHECK(sess.copy_stats().copy_partial_accept_rounds == 1);
    CHECK(sess.target_pos() == prompt.size() + 3);
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(!sess.assistant_synced());
    CHECK(sess.pending_assistant_sync().start_pos == prompt.size());
    CHECK(sess.pending_assistant_sync().tokens == std::vector<int32_t>({10, 11, 777}));

    // Invariant (a): Reject append_tokens(..., assistant_also_synced=true) while pending is non-empty!
    const size_t pos_before_bad_append = sess.target_pos();
    const size_t kv_before_bad_append = sess.assistant_kv_pos();
    const size_t hist_before_bad_append = sess.history_size();
    const auto pending_before_bad_append = sess.pending_assistant_sync().tokens;
    const std::vector<int32_t> bad_sync_append = {301, 302};
    CHECK(!sess.append_tokens(bad_sync_append, /*assistant_also_synced=*/true));
    CHECK(sess.target_pos() == pos_before_bad_append);
    CHECK(sess.assistant_kv_pos() == kv_before_bad_append);
    CHECK(sess.history_size() == hist_before_bad_append);
    CHECK(sess.pending_assistant_sync().tokens == pending_before_bad_append);
    CHECK(sess.copy_stats().assistant_sync_invariant_rejects == 1);

    // Unsynced append (assistant_also_synced=false) extends pending contiguously!
    const std::vector<int32_t> unsync_ext = {303};
    CHECK(sess.append_tokens(unsync_ext, /*assistant_also_synced=*/false));
    CHECK(sess.target_pos() == prompt.size() + 4);
    CHECK(sess.pending_assistant_sync().start_pos == prompt.size());
    CHECK(sess.pending_assistant_sync().tokens == std::vector<int32_t>({10, 11, 777, 303}));

    // Copy hit -> miss transition: prepare_neural_proposal MUST REFUSE while assistant KV is desynced!
    const auto desync_plan = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(desync_plan.status == NeuralPrepareStatus::AssistantDesynced);
    CHECK(sess.copy_stats().assistant_desync_blocks == 1);

    // Capture precommit checkpoint before attempting sync, test failed sync -> POISONED -> checkpoint restore -> clean sync!
    const auto ckpt = sess.capture_assistant_checkpoint();
    CHECK(ckpt.valid && ckpt.assistant_kv_pos == prompt.size() && ckpt.target_pos == prompt.size() + 4);

    // Failed sync poisons assistant state (fail-closed!)
    CHECK(!sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return false; }));
    CHECK(sess.assistant_poisoned());
    CHECK(!sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantPoisoned);

    // Further sync while poisoned MUST be refused without invoking callback!
    bool cb_invoked_while_poisoned = false;
    CHECK(!sess.sync_assistant_kv([&](size_t, std::span<const int32_t>) {
        cb_invoked_while_poisoned = true;
        return true;
    }));
    CHECK(!cb_invoked_while_poisoned);

    // Explicit precommit checkpoint restore clears poison cleanly!
    size_t restored_pos = 0;
    CHECK(sess.restore_assistant_checkpoint(ckpt, [&](size_t pos) {
        restored_pos = pos;
        return true;
    }));
    CHECK(restored_pos == prompt.size());
    CHECK(!sess.assistant_poisoned());
    CHECK(!sess.assistant_synced()); // pending [14, 18) still needs to be synced!

    // Now successful sync commits exact contiguous span [14, 18) = {10, 11, 777, 303}!
    size_t synced_start = 0;
    std::vector<int32_t> synced_toks;
    CHECK(sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        synced_start = st;
        synced_toks.assign(toks.begin(), toks.end());
        return true;
    }));
    CHECK(synced_start == prompt.size());
    CHECK(synced_toks == std::vector<int32_t>({10, 11, 777, 303}));
    CHECK(sess.assistant_synced());
    CHECK(sess.assistant_kv_pos() == sess.target_pos());

    // Now neural proposal prepares cleanly with untouched neural depth (6) and valid ticket!
    const auto ready_plan1 = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(ready_plan1.status == NeuralPrepareStatus::Ready);
    CHECK(ready_plan1.depth == 6);
    CHECK(ready_plan1.ticket.valid());

    // Record 2 full-accept neural rounds -> adaptive depth grows 6 -> 7, while copy_stats stays UNTOUCHED!
    const auto copy_stats_before_neural = sess.copy_stats();
    const std::vector<int32_t> nd1 = {501, 502, 503, 504, 505, 506};
    const std::vector<int32_t> nd2 = {601, 602, 603, 604, 605, 606};
    ProposalTicket ready_t1 = ready_plan1.ticket;
    CHECK(sess.bind_neural_proposal_candidate(ready_t1, nd1));
    CHECK(sess.record_neural_verification(ready_t1, nd1, 6, 507));
    const auto ready_plan2 = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(ready_plan2.status == NeuralPrepareStatus::Ready && ready_plan2.ticket.valid());
    ProposalTicket ready_t2 = ready_plan2.ticket;
    CHECK(sess.bind_neural_proposal_candidate(ready_t2, nd2));
    CHECK(sess.record_neural_verification(ready_t2, nd2, 6, 607));
    CHECK(sess.neural_state().depth == 7);
    CHECK(sess.neural_state().neural_rounds == 2);
    CHECK(sess.neural_state().neural_accepted == 12);
    CHECK(sess.copy_stats().copy_rounds == copy_stats_before_neural.copy_rounds);
    CHECK(sess.copy_stats().copy_proposed == copy_stats_before_neural.copy_proposed);
    CHECK(sess.copy_stats().copy_accepted == copy_stats_before_neural.copy_accepted);

    // 3. Invariant (a): NEVER promote assistant_kv_pos_ = target_pos_ when pending is empty & positions differ!
    // Create unbridged desync via rewind with assistant_kv_rewound=false (assistant_kv_pos_ > target_pos_, pending empty):
    const size_t kv_ahead = sess.assistant_kv_pos();
    sess.rewind(prompt.size(), /*assistant_kv_rewound=*/false);
    CHECK(sess.target_pos() == prompt.size());
    CHECK(sess.assistant_kv_pos() == kv_ahead && kv_ahead > prompt.size());
    CHECK(sess.pending_assistant_sync().empty());
    CHECK(!sess.assistant_synced());
    // sync_assistant_kv MUST FAIL CLOSED and NOT promote assistant_kv_pos_ to target_pos_!
    bool sync_cb_called = false;
    CHECK(!sess.sync_assistant_kv([&](size_t, std::span<const int32_t>) {
        sync_cb_called = true;
        return true;
    }));
    CHECK(!sync_cb_called);
    CHECK(sess.assistant_kv_pos() == kv_ahead);
    CHECK(!sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantDesynced);
    CHECK(!sess.append_tokens(std::vector<int32_t>{42}, /*assistant_also_synced=*/true));

    // Also test the opposite direction: assistant_kv_pos_ < target_pos_ while pending_sync_ is empty!
    std::vector<int32_t> push_past(kv_ahead - prompt.size() + 3, 77);
    CHECK(sess.append_tokens(push_past, /*assistant_also_synced=*/false));
    CHECK(sess.target_pos() == kv_ahead + 3);
    CHECK(sess.assistant_kv_pos() == kv_ahead);
    CHECK(sess.pending_assistant_sync().empty());
    CHECK(!sess.sync_assistant_kv([&](size_t, std::span<const int32_t>) {
        sync_cb_called = true;
        return true;
    }));
    CHECK(!sync_cb_called);
    CHECK(sess.assistant_kv_pos() == kv_ahead); // STILL not promoted!

    // Explicit full reconstruction resolves unbridged desync cleanly!
    size_t recon_pos = 0;
    CHECK(sess.reconstruct_assistant_state([&](size_t tpos) {
        recon_pos = tpos;
        return true;
    }));
    CHECK(recon_pos == kv_ahead + 3);
    CHECK(sess.assistant_synced());
    CHECK(sess.assistant_kv_pos() == sess.target_pos());

    // 4. Synchronized rewind & HostPrefixCache restore:
    const size_t pos_before_rewind = sess.target_pos();
    sess.rewind(prompt.size(), /*assistant_kv_rewound=*/true);
    CHECK(sess.target_pos() == prompt.size() && pos_before_rewind > prompt.size());
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(sess.assistant_synced());
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::CopyCandidate);

    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/false);
    CHECK(!sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantDesynced);
    CHECK(sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));
    CHECK(sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::Ready);

    sess.reset();
    CHECK(sess.history_size() == 0 && sess.target_pos() == 0 && sess.assistant_kv_pos() == 0);
}

// -----------------------------------------------------------------------------
// Stateful Host Fixture modeling real assistant tap / KV ring / logit arrays
// -----------------------------------------------------------------------------
struct HostAssistantSnapshot {
    size_t kv_pos = 0;
    std::vector<float> tap_features;
    std::vector<float> kv_ring;
    std::vector<size_t> ring_pos_tags;
    std::vector<float> draft_logits;
};

struct StatefulAssistantHostFixture {
    static constexpr size_t kTapDim = 4;
    static constexpr size_t kKvDim = 4;
    static constexpr size_t kRingCap = 16;
    static constexpr size_t kLogitDim = 8;
    static constexpr size_t kMaxSeq = 256;
    static constexpr float kCorruptSentinel = -9999.0f;

    size_t kv_pos = 0;
    std::vector<float> tap_features = std::vector<float>(kMaxSeq * kTapDim, 0.0f);
    std::vector<float> kv_ring = std::vector<float>(kRingCap * kKvDim, 0.0f);
    std::vector<size_t> ring_pos_tags = std::vector<size_t>(kRingCap, std::numeric_limits<size_t>::max());
    std::vector<float> draft_logits = std::vector<float>(kLogitDim, 0.0f);

    static float expected_tap(size_t pos, int32_t tok, size_t d) noexcept {
        return static_cast<float>((pos + 1) * 13 + static_cast<size_t>(tok & 0x3FF) * 3 + d) * 0.25f;
    }

    static float expected_kv(size_t pos, int32_t tok, size_t d) noexcept {
        return static_cast<float>((pos + 1) * 7 + static_cast<size_t>(tok & 0x3FF) * 5 + d * 11) * 0.125f;
    }

    static float expected_logit(size_t last_pos, int32_t last_tok, size_t d) noexcept {
        return expected_tap(last_pos, last_tok, d % kTapDim) * 0.5f +
               expected_kv(last_pos, last_tok, d % kKvDim) * 0.25f +
               static_cast<float>(d) * 0.0625f;
    }

    void reset() {
        kv_pos = 0;
        std::fill(tap_features.begin(), tap_features.end(), 0.0f);
        std::fill(kv_ring.begin(), kv_ring.end(), 0.0f);
        std::fill(ring_pos_tags.begin(), ring_pos_tags.end(), std::numeric_limits<size_t>::max());
        std::fill(draft_logits.begin(), draft_logits.end(), 0.0f);
    }

    bool commit_span(size_t start_pos,
                     std::span<const int32_t> tokens,
                     size_t fail_after_idx = std::numeric_limits<size_t>::max(),
                     bool throw_on_fail = false) {
        if (start_pos != kv_pos) return false;
        if (start_pos + tokens.size() > kMaxSeq) return false;

        for (size_t i = 0; i < tokens.size(); ++i) {
            const size_t pos = start_pos + i;
            const int32_t tok = tokens[i];
            const size_t slot = pos % kRingCap;

            for (size_t d = 0; d < kTapDim; ++d) {
                tap_features[pos * kTapDim + d] = expected_tap(pos, tok, d);
            }
            for (size_t d = 0; d < kKvDim; ++d) {
                kv_ring[slot * kKvDim + d] = expected_kv(pos, tok, d);
            }
            ring_pos_tags[slot] = pos;
            for (size_t d = 0; d < kLogitDim; ++d) {
                draft_logits[d] = expected_logit(pos, tok, d);
            }
            kv_pos = pos + 1;

            if (i == fail_after_idx) {
                // Deliberately corrupt tap, ring, AND logit arrays mid-sync!
                const size_t bad_pos = std::min(pos + 1, kMaxSeq - 1);
                const size_t bad_slot = bad_pos % kRingCap;
                tap_features[bad_pos * kTapDim] = kCorruptSentinel;
                kv_ring[bad_slot * kKvDim] = kCorruptSentinel;
                ring_pos_tags[bad_slot] = std::numeric_limits<size_t>::max() - 1;
                draft_logits[0] = kCorruptSentinel;
                if (throw_on_fail) {
                    throw std::runtime_error("simulated mid-sync assistant tap/ring/logit corruption");
                }
                return false;
            }
        }
        return true;
    }

    bool rebuild_from_history(std::span<const int32_t> full_tokens) {
        reset();
        return commit_span(0, full_tokens);
    }

    HostAssistantSnapshot snapshot() const {
        return HostAssistantSnapshot{kv_pos, tap_features, kv_ring, ring_pos_tags, draft_logits};
    }

    bool restore(const HostAssistantSnapshot& snap, size_t expected_pos) {
        if (snap.kv_pos != expected_pos) return false;
        kv_pos = snap.kv_pos;
        tap_features = snap.tap_features;
        kv_ring = snap.kv_ring;
        ring_pos_tags = snap.ring_pos_tags;
        draft_logits = snap.draft_logits;
        return true;
    }

    bool has_corruption() const noexcept {
        for (float v : tap_features) {
            if (v == kCorruptSentinel) return true;
        }
        for (float v : kv_ring) {
            if (v == kCorruptSentinel) return true;
        }
        for (float v : draft_logits) {
            if (v == kCorruptSentinel) return true;
        }
        return false;
    }

    bool verify_arrays_match_history(std::span<const int32_t> full_tokens) const noexcept {
        if (has_corruption()) return false;
        if (kv_pos != full_tokens.size()) return false;
        for (size_t pos = 0; pos < full_tokens.size(); ++pos) {
            for (size_t d = 0; d < kTapDim; ++d) {
                if (std::fabs(tap_features[pos * kTapDim + d] - expected_tap(pos, full_tokens[pos], d)) > 1e-6f) {
                    return false;
                }
            }
        }
        const size_t ring_begin = full_tokens.size() > kRingCap ? (full_tokens.size() - kRingCap) : 0;
        for (size_t pos = ring_begin; pos < full_tokens.size(); ++pos) {
            const size_t slot = pos % kRingCap;
            if (ring_pos_tags[slot] != pos) return false;
            for (size_t d = 0; d < kKvDim; ++d) {
                if (std::fabs(kv_ring[slot * kKvDim + d] - expected_kv(pos, full_tokens[pos], d)) > 1e-6f) {
                    return false;
                }
            }
        }
        if (!full_tokens.empty()) {
            const size_t last = full_tokens.size() - 1;
            for (size_t d = 0; d < kLogitDim; ++d) {
                if (std::fabs(draft_logits[d] - expected_logit(last, full_tokens[last], d)) > 1e-6f) {
                    return false;
                }
            }
        }
        return true;
    }

    // Produces a deterministic neural draft strictly from clean tap/ring/logit arrays.
    std::vector<int32_t> propose_neural_draft(int32_t depth, std::span<const int32_t> full_tokens) const {
        CHECK(verify_arrays_match_history(full_tokens));
        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(depth));
        for (int32_t i = 0; i < depth; ++i) {
            const float l = draft_logits[static_cast<size_t>(i) % kLogitDim];
            const int32_t tok = 1000 + (static_cast<int32_t>(std::fabs(l) * 16.0f) + i * 31) % 5000;
            out.push_back(tok);
        }
        return out;
    }
};

// End-to-end stateful host replay test:
//   copy hit -> partial accept -> failed/partially-mutating sync callback (return false AND throw)
//   -> verify assistant is poisoned & refuses proposals/syncs -> explicit precommit checkpoint restore
//   (restoring real tap/ring/logit arrays + clearing poison) -> clean sync -> next neural step succeeds
//   -> plus stale (request_generation, target_pos, proposal_ticket) completion rejection after reset/rewind!
void test_stateful_host_replay_poison_checkpoint_and_stale_tickets() {
    StatefulAssistantHostFixture host;
    MuseCopySpecSession sess(enabled_cfg(/*ngram=*/4, /*min_match=*/3, /*max_draft=*/8));

    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    std::vector<int32_t> full_seq = prompt;

    // -------------------------------------------------------------------------
    // Replay A: Return-false partially-mutating sync callback -> poison ->
    //           precommit checkpoint restore -> clean sync -> clean neural step
    // -------------------------------------------------------------------------
    host.reset();
    CHECK(host.commit_span(0, prompt));
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    CHECK(host.verify_arrays_match_history(full_seq));

    // Step 1: Copy hit
    const auto copy_dec1 = sess.select_copy_candidate({32, 512, 8});
    CHECK(copy_dec1.status == CopySelectStatus::CopyCandidate);
    CHECK(copy_dec1.ticket.valid());
    CHECK(copy_dec1.tokens == std::vector<int32_t>({10, 11, 12, 13, 14, 99, 1, 2}));

    // Step 2: Partial accept (2 accepted + bonus 777) -> commits {10, 11, 777}
    CHECK(sess.record_copy_verification(copy_dec1.ticket, copy_dec1.tokens, /*accepted=*/2, /*bonus=*/777));
    full_seq.insert(full_seq.end(), {10, 11, 777});
    CHECK(sess.target_pos() == full_seq.size());
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(!sess.assistant_synced());

    // Step 3: Capture precommit checkpoint + real host tap/ring/logit snapshot BEFORE sync
    const auto pre_ckpt1 = sess.capture_assistant_checkpoint();
    const auto host_snap1 = host.snapshot();
    CHECK(pre_ckpt1.valid && pre_ckpt1.assistant_kv_pos == prompt.size());

    // Step 4: Partially-mutating sync callback corrupts tap/ring/logits mid-sync and returns false!
    const bool sync_fail1 = sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        return host.commit_span(st, toks, /*fail_after_idx=*/1, /*throw_on_fail=*/false);
    });
    CHECK(!sync_fail1);
    CHECK(host.has_corruption());                // Real arrays physically corrupted!
    CHECK(host.kv_pos == prompt.size() + 2);     // Partially mutated past precommit pos!
    CHECK(sess.assistant_poisoned());
    CHECK(!sess.assistant_synced());
    CHECK(!sess.capture_assistant_checkpoint().valid); // Cannot launder poisoned state into a checkpoint!

    // Step 5: Verify poisoned state refuses neural proposals, copy proposals, syncs, and synced appends!
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantPoisoned);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::AssistantPoisoned);
    CHECK(!sess.prepare_assistant_sync().valid());
    bool refused_cb = false;
    CHECK(!sess.sync_assistant_kv([&](size_t, std::span<const int32_t>) {
        refused_cb = true;
        return true;
    }));
    CHECK(!refused_cb);
    CHECK(!sess.append_tokens(std::vector<int32_t>{555}, /*assistant_also_synced=*/true));

    // Step 6: Explicit precommit checkpoint restore (restores real tap/ring/logit arrays + clears poison!)
    CHECK(sess.restore_assistant_checkpoint(pre_ckpt1, [&](size_t restore_pos) {
        return host.restore(host_snap1, restore_pos);
    }));
    CHECK(!sess.assistant_poisoned());
    CHECK(!host.has_corruption());
    CHECK(host.kv_pos == prompt.size());
    CHECK(host.verify_arrays_match_history(prompt));
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(sess.target_pos() == full_seq.size());
    CHECK(sess.pending_assistant_sync().tokens == std::vector<int32_t>({10, 11, 777}));

    // Step 7: Ticket-bound clean sync succeeds & brings tap/ring/logit arrays bit-exact with full_seq!
    const auto sync_t1 = sess.prepare_assistant_sync();
    CHECK(sync_t1.valid() && sync_t1.kind == ProposalKind::AssistantSync);
    CHECK(sess.sync_assistant_kv(sync_t1, [&](size_t st, std::span<const int32_t> toks) {
        return host.commit_span(st, toks);
    }));
    CHECK(sess.assistant_synced());
    CHECK(host.verify_arrays_match_history(full_seq));

    // Step 8: Next neural step succeeds cleanly!
    const auto neural_plan1 = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(neural_plan1.status == NeuralPrepareStatus::Ready);
    CHECK(neural_plan1.depth == 6);
    CHECK(neural_plan1.ticket.valid());
    const auto neural_draft1 = host.propose_neural_draft(neural_plan1.depth, full_seq);
    CHECK(neural_draft1.size() == 6);
    ProposalTicket neural_t1 = neural_plan1.ticket;
    CHECK(sess.bind_neural_proposal_candidate(neural_t1, neural_draft1));
    const std::vector<int32_t> neural_commit1 = {
        neural_draft1[0], neural_draft1[1], neural_draft1[2], neural_draft1[3], 888
    };
    CHECK(host.commit_span(full_seq.size(), neural_commit1));
    CHECK(sess.record_neural_verification(neural_t1, neural_draft1, /*accepted=*/4, /*bonus=*/888));
    full_seq.insert(full_seq.end(), neural_commit1.begin(), neural_commit1.end());
    CHECK(sess.assistant_synced());
    CHECK(host.verify_arrays_match_history(full_seq));

    // -------------------------------------------------------------------------
    // Replay B: Throwing partially-mutating sync callback -> poison ->
    //           failing restore stays poisoned -> real checkpoint restore ->
    //           clean sync -> next neural step succeeds
    // -------------------------------------------------------------------------
    // Append re-anchor to trigger another copy hit
    const std::vector<int32_t> re_anchor = {1, 2, 3, 4};
    CHECK(host.commit_span(full_seq.size(), re_anchor));
    CHECK(sess.append_tokens(re_anchor, /*assistant_also_synced=*/true));
    full_seq.insert(full_seq.end(), re_anchor.begin(), re_anchor.end());
    CHECK(host.verify_arrays_match_history(full_seq));

    const auto copy_dec2 = sess.select_copy_candidate({32, 512, 8});
    CHECK(copy_dec2.status == CopySelectStatus::CopyCandidate);
    CHECK(sess.record_copy_verification(copy_dec2.ticket, copy_dec2.tokens, /*accepted=*/2, /*bonus=*/901));
    const size_t kv_before_throw = full_seq.size();
    full_seq.insert(full_seq.end(), {copy_dec2.tokens[0], copy_dec2.tokens[1], 901});

    const auto pre_ckpt2 = sess.capture_assistant_checkpoint();
    const auto host_snap2 = host.snapshot();
    CHECK(pre_ckpt2.valid && pre_ckpt2.assistant_kv_pos == kv_before_throw);

    bool caught_throw = false;
    try {
        (void)sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
            return host.commit_span(st, toks, /*fail_after_idx=*/0, /*throw_on_fail=*/true);
        });
    } catch (const std::runtime_error&) {
        caught_throw = true;
    }
    CHECK(caught_throw);
    CHECK(host.has_corruption());
    CHECK(sess.assistant_poisoned());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantPoisoned);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::AssistantPoisoned);

    // Failing restore callback (return false or throw) MUST keep assistant poisoned!
    CHECK(!sess.restore_assistant_checkpoint(pre_ckpt2, [](size_t) { return false; }));
    CHECK(sess.assistant_poisoned());
    bool caught_restore_throw = false;
    try {
        (void)sess.restore_assistant_checkpoint(pre_ckpt2, [](size_t) -> bool {
            throw std::runtime_error("restore failed");
        });
    } catch (const std::runtime_error&) {
        caught_restore_throw = true;
    }
    CHECK(caught_restore_throw);
    CHECK(sess.assistant_poisoned());

    // Real precommit checkpoint restore clears poison and restores arrays!
    CHECK(sess.restore_assistant_checkpoint(pre_ckpt2, [&](size_t pos) {
        return host.restore(host_snap2, pos);
    }));
    CHECK(!sess.assistant_poisoned());
    CHECK(!host.has_corruption());

    CHECK(sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        return host.commit_span(st, toks);
    }));
    CHECK(sess.assistant_synced());
    CHECK(host.verify_arrays_match_history(full_seq));

    const auto neural_plan2 = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(neural_plan2.status == NeuralPrepareStatus::Ready);
    const auto neural_draft2 = host.propose_neural_draft(neural_plan2.depth, full_seq);
    ProposalTicket neural_t2 = neural_plan2.ticket;
    CHECK(sess.bind_neural_proposal_candidate(neural_t2, neural_draft2));
    const std::vector<int32_t> neural_commit2 = {neural_draft2[0], neural_draft2[1], 902};
    CHECK(host.commit_span(full_seq.size(), neural_commit2));
    CHECK(sess.record_neural_verification(neural_t2, neural_draft2, /*accepted=*/2, /*bonus=*/902));
    full_seq.insert(full_seq.end(), neural_commit2.begin(), neural_commit2.end());
    CHECK(host.verify_arrays_match_history(full_seq));

    // -------------------------------------------------------------------------
    // Replay C: rewind() does NOT clear poison; full reconstruction DOES!
    // -------------------------------------------------------------------------
    CHECK(host.commit_span(full_seq.size(), re_anchor));
    CHECK(sess.append_tokens(re_anchor, /*assistant_also_synced=*/true));
    full_seq.insert(full_seq.end(), re_anchor.begin(), re_anchor.end());
    const auto copy_dec3 = sess.select_copy_candidate({32, 512, 8});
    CHECK(copy_dec3.status == CopySelectStatus::CopyCandidate);
    CHECK(sess.record_copy_verification(copy_dec3.ticket, copy_dec3.tokens, /*accepted=*/2, /*bonus=*/903));
    full_seq.insert(full_seq.end(), {copy_dec3.tokens[0], copy_dec3.tokens[1], 903});
    const auto ckpt_before_rewind = sess.capture_assistant_checkpoint();
    CHECK(ckpt_before_rewind.valid);

    CHECK(!sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        return host.commit_span(st, toks, /*fail_after_idx=*/0, /*throw_on_fail=*/false);
    }));
    CHECK(sess.assistant_poisoned());

    // Rewind must NOT clear poison, AND invalidates pre-rewind checkpoint generation!
    sess.rewind(prompt.size(), /*assistant_kv_rewound=*/true);
    full_seq.resize(prompt.size());
    CHECK(sess.assistant_poisoned());
    CHECK(!sess.restore_assistant_checkpoint(ckpt_before_rewind, [](size_t) { return true; }));
    CHECK(sess.assistant_poisoned());

    // Full reconstruction rebuilds real tap/ring/logit arrays from full_seq & clears poison!
    CHECK(sess.reconstruct_assistant_state([&](size_t tpos) {
        CHECK(tpos == full_seq.size());
        return host.rebuild_from_history(full_seq);
    }));
    CHECK(!sess.assistant_poisoned());
    CHECK(sess.assistant_synced());
    CHECK(host.verify_arrays_match_history(full_seq));

    // -------------------------------------------------------------------------
    // Replay D: Stale (request_generation, target_pos, proposal_ticket) rejections
    //           after reset, rewind, superseding proposal, append, and forgery!
    // -------------------------------------------------------------------------
    // D1. Superseding proposal at SAME request_generation & SAME target_pos:
    const auto stale_copy_superseded = sess.select_copy_candidate({32, 512, 8});
    CHECK(stale_copy_superseded.status == CopySelectStatus::CopyCandidate);
    const auto newer_copy = sess.select_copy_candidate({32, 512, 8});
    CHECK(newer_copy.status == CopySelectStatus::CopyCandidate);
    CHECK(newer_copy.ticket.request_generation == stale_copy_superseded.ticket.request_generation);
    CHECK(newer_copy.ticket.target_pos == stale_copy_superseded.ticket.target_pos);
    CHECK(newer_copy.ticket.proposal_ticket != stale_copy_superseded.ticket.proposal_ticket);

    // Old ticket MUST be rejected with zero state mutation!
    const size_t rounds_before = sess.copy_stats().copy_rounds;
    CHECK(!sess.record_copy_verification(stale_copy_superseded.ticket, stale_copy_superseded.tokens, 2, 700));
    CHECK(sess.copy_stats().copy_rounds == rounds_before);
    CHECK(sess.target_pos() == full_seq.size());

    // Cross-kind misuse: passing Copy ticket to record_neural_verification MUST fail!
    CHECK(!sess.record_neural_verification(newer_copy.ticket, newer_copy.tokens, 2, 700));
    // Forged target_pos or request_generation MUST fail!
    ProposalTicket forged_pos = newer_copy.ticket;
    forged_pos.target_pos += 1;
    CHECK(!sess.record_copy_verification(forged_pos, newer_copy.tokens, 2, 700));
    ProposalTicket forged_gen = newer_copy.ticket;
    forged_gen.request_generation += 1;
    CHECK(!sess.record_copy_verification(forged_gen, newer_copy.tokens, 2, 700));

    // Newer valid ticket succeeds!
    CHECK(sess.record_copy_verification(newer_copy.ticket, newer_copy.tokens, 2, 701));
    full_seq.insert(full_seq.end(), {newer_copy.tokens[0], newer_copy.tokens[1], 701});

    // D2. Stale sync ticket rejected after rewind:
    const auto stale_sync_ticket = sess.prepare_assistant_sync();
    CHECK(stale_sync_ticket.valid());
    sess.rewind(prompt.size(), /*assistant_kv_rewound=*/true);
    full_seq.resize(prompt.size());
    bool stale_sync_cb_ran = false;
    CHECK(!sess.sync_assistant_kv(stale_sync_ticket, [&](size_t, std::span<const int32_t>) {
        stale_sync_cb_ran = true;
        return true;
    }));
    CHECK(!stale_sync_cb_ran);

    // D3. Stale copy ticket rejected after rewind:
    const auto copy_before_rewind = sess.select_copy_candidate({32, 512, 8});
    CHECK(copy_before_rewind.status == CopySelectStatus::CopyCandidate);
    sess.rewind(prompt.size() - 2, /*assistant_kv_rewound=*/true);
    CHECK(!sess.record_copy_verification(copy_before_rewind.ticket, copy_before_rewind.tokens, 2, 702));
    CHECK(sess.target_pos() == prompt.size() - 2);

    // D4. Stale bound neural ticket rejected after reset:
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    const auto neural_before_reset = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(neural_before_reset.status == NeuralPrepareStatus::Ready);
    const std::vector<int32_t> reset_draft = {1, 2, 3};
    ProposalTicket bound_before_reset = neural_before_reset.ticket;
    CHECK(sess.bind_neural_proposal_candidate(bound_before_reset, reset_draft));
    const uint64_t gen_before_reset = sess.request_generation();
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    CHECK(sess.request_generation() > gen_before_reset);
    const uint64_t neural_rounds_before = sess.neural_state().neural_rounds;
    CHECK(!sess.record_neural_verification(bound_before_reset, reset_draft, 2, 703));
    CHECK(sess.neural_state().neural_rounds == neural_rounds_before);
    CHECK(sess.target_pos() == prompt.size());

    // D5. Stale bound neural ticket rejected after append_tokens advances target_pos:
    const auto neural_before_append = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(neural_before_append.status == NeuralPrepareStatus::Ready);
    ProposalTicket bound_before_append = neural_before_append.ticket;
    CHECK(sess.bind_neural_proposal_candidate(bound_before_append, reset_draft));
    CHECK(sess.append_tokens(std::vector<int32_t>{444}, /*assistant_also_synced=*/true));
    CHECK(!sess.record_neural_verification(bound_before_append, reset_draft, 2, 704));
    CHECK(sess.neural_state().neural_rounds == neural_rounds_before);
}

// Cross-session A/B isolation: two independent sessions with identical
// (request_generation, target_pos, proposal_ticket, checkpoint_id) MUST reject each other's
// tickets and checkpoints fail-closed with zero state mutation via unique session_instance_id!
void test_cross_session_ticket_and_checkpoint_isolation() {
    MuseCopySpecSession sess_a(enabled_cfg(4, 3, 8));
    MuseCopySpecSession sess_b(enabled_cfg(4, 3, 8));
    CHECK(sess_a.session_instance_id() != 0);
    CHECK(sess_b.session_instance_id() != 0);
    CHECK(sess_a.session_instance_id() < sess_b.session_instance_id());

    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    sess_a.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    sess_b.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    CHECK(sess_a.request_generation() == sess_b.request_generation());
    CHECK(sess_a.target_pos() == sess_b.target_pos());

    // 1. Cross-session Copy tickets (identical gen/pos/ticket/digest, differing ONLY in session_instance_id):
    const auto ca = sess_a.select_copy_candidate({32, 512, 8});
    const auto cb = sess_b.select_copy_candidate({32, 512, 8});
    CHECK(ca.status == CopySelectStatus::CopyCandidate && cb.status == CopySelectStatus::CopyCandidate);
    CHECK(ca.ticket.request_generation == cb.ticket.request_generation);
    CHECK(ca.ticket.target_pos == cb.ticket.target_pos);
    CHECK(ca.ticket.proposal_ticket == cb.ticket.proposal_ticket);
    CHECK(ca.ticket.candidate_digest == cb.ticket.candidate_digest);
    CHECK(ca.ticket.session_instance_id != cb.ticket.session_instance_id);

    CHECK(!sess_b.record_copy_verification(ca.ticket, ca.tokens, /*accepted=*/2, /*bonus=*/777));
    CHECK(sess_b.copy_stats().foreign_session_rejections == 1);
    CHECK(sess_b.copy_stats().copy_rounds == 0);
    CHECK(sess_b.target_pos() == prompt.size());
    // Session B's own ticket was untouched and succeeds cleanly!
    CHECK(sess_a.record_copy_verification(ca.ticket, ca.tokens, /*accepted=*/2, /*bonus=*/777));
    CHECK(sess_b.record_copy_verification(cb.ticket, cb.tokens, /*accepted=*/2, /*bonus=*/777));

    // 2. Cross-session AssistantSync tickets:
    const auto sync_a = sess_a.prepare_assistant_sync();
    const auto sync_b = sess_b.prepare_assistant_sync();
    CHECK(sync_a.valid() && sync_b.valid());
    CHECK(sync_a.request_generation == sync_b.request_generation);
    CHECK(sync_a.target_pos == sync_b.target_pos);
    CHECK(sync_a.proposal_ticket == sync_b.proposal_ticket);
    CHECK(sync_a.session_instance_id != sync_b.session_instance_id);

    bool cross_sync_cb_called = false;
    CHECK(!sess_b.sync_assistant_kv(sync_a, [&](size_t, std::span<const int32_t>) {
        cross_sync_cb_called = true;
        return true;
    }));
    CHECK(!cross_sync_cb_called);
    CHECK(sess_b.copy_stats().foreign_session_rejections == 2);
    CHECK(!sess_b.assistant_synced());
    CHECK(!sess_b.assistant_poisoned());

    // 3. Cross-session AssistantPrecommitCheckpoint (identical checkpoint_id/gen/kv_pos/target_pos):
    const auto ckpt_a = sess_a.capture_assistant_checkpoint();
    const auto ckpt_b = sess_b.capture_assistant_checkpoint();
    CHECK(ckpt_a.valid && ckpt_b.valid);
    CHECK(ckpt_a.checkpoint_id == ckpt_b.checkpoint_id);
    CHECK(ckpt_a.request_generation == ckpt_b.request_generation);
    CHECK(ckpt_a.assistant_kv_pos == ckpt_b.assistant_kv_pos);
    CHECK(ckpt_a.target_pos == ckpt_b.target_pos);
    CHECK(ckpt_a.session_instance_id != ckpt_b.session_instance_id);

    // Poison session B via failing sync:
    CHECK(!sess_b.sync_assistant_kv(sync_b, [](size_t, std::span<const int32_t>) { return false; }));
    CHECK(sess_b.assistant_poisoned());

    // Foreign checkpoint from session A MUST be rejected without invoking restore_fn!
    bool cross_restore_cb_called = false;
    CHECK(!sess_b.restore_assistant_checkpoint(ckpt_a, [&](size_t) {
        cross_restore_cb_called = true;
        return true;
    }));
    CHECK(!cross_restore_cb_called);
    CHECK(sess_b.assistant_poisoned());
    CHECK(sess_b.copy_stats().foreign_session_rejections == 3);

    // Forged checkpoint with session B's instance ID but unretained checkpoint_id MUST also be rejected!
    AssistantPrecommitCheckpoint forged_ckpt = ckpt_b;
    forged_ckpt.checkpoint_id += 99;
    CHECK(!sess_b.restore_assistant_checkpoint(forged_ckpt, [&](size_t) {
        cross_restore_cb_called = true;
        return true;
    }));
    CHECK(!cross_restore_cb_called);
    CHECK(sess_b.assistant_poisoned());

    // Session B's own retained checkpoint clears poison cleanly!
    CHECK(sess_b.restore_assistant_checkpoint(ckpt_b, [](size_t) { return true; }));
    CHECK(!sess_b.assistant_poisoned());

    // Sync both sessions cleanly, then test cross-session Neural tickets:
    CHECK(sess_a.sync_assistant_kv(sync_a, [](size_t, std::span<const int32_t>) { return true; }));
    CHECK(sess_b.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));

    const auto na = sess_a.prepare_neural_proposal({32, 512, 8});
    const auto nb = sess_b.prepare_neural_proposal({32, 512, 8});
    CHECK(na.status == NeuralPrepareStatus::Ready && nb.status == NeuralPrepareStatus::Ready);
    CHECK(na.ticket.request_generation == nb.ticket.request_generation);
    CHECK(na.ticket.target_pos == nb.ticket.target_pos);
    CHECK(na.ticket.proposal_ticket == nb.ticket.proposal_ticket);
    CHECK(na.ticket.session_instance_id != nb.ticket.session_instance_id);

    const std::vector<int32_t> draft = {501, 502, 503, 504, 505, 506};
    ProposalTicket na_copy = na.ticket;
    CHECK(!sess_b.bind_neural_proposal_candidate(na_copy, draft));
    ProposalTicket na_bound = na.ticket;
    CHECK(sess_a.bind_neural_proposal_candidate(na_bound, draft));
    CHECK(!sess_b.record_neural_verification(na_bound, draft, 4, 507));
    CHECK(sess_b.neural_state().neural_rounds == 0);
    CHECK(sess_b.copy_stats().foreign_session_rejections == 5);
    // Session B's own neural ticket still succeeds!
    ProposalTicket nb_bound = nb.ticket;
    CHECK(sess_b.bind_neural_proposal_candidate(nb_bound, draft));
    CHECK(sess_b.record_neural_verification(nb_bound, draft, 4, 507));
    CHECK(sess_b.neural_state().neural_rounds == 1);
}

// Verifies issued candidate payload/digest binding, max_verified_rows, reserved output/context budget,
// and explicit stop/EOS bonus semantics in BOTH Copy and Neural verification — ZERO silent clamping
// and ZERO state mutation on rejection!
void test_payload_digest_budget_max_rows_and_eos_bonus_enforcement() {
    constexpr int32_t kEos = 200001;
    const std::vector<int32_t> stops = {kEos};
    MuseCopySpecSession sess(enabled_cfg(/*ngram=*/4, /*min_match=*/3, /*max_draft=*/8), stops);

    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);

    // 1. Copy verification: reserved_output_budget = 4 -> max_verified_rows = 4
    const auto c = sess.select_copy_candidate({/*remaining_output=*/4, /*remaining_context=*/512, /*verifier_budget=*/8});
    CHECK(c.status == CopySelectStatus::CopyCandidate);
    CHECK(c.tokens == std::vector<int32_t>({10, 11, 12, 13}));
    CHECK(c.ticket.max_verified_rows == 4);
    CHECK(c.ticket.reserved_output_budget == 4);
    CHECK(c.ticket.reserved_context_budget == 512);
    CHECK(c.ticket.expected_candidate_len == 4);
    CHECK(c.ticket.candidate_digest == compute_token_span_digest(c.tokens));

    auto verify_copy_state_unchanged = [&] {
        CHECK(sess.target_pos() == prompt.size());
        CHECK(sess.assistant_kv_pos() == prompt.size());
        CHECK(sess.copy_stats().copy_rounds == 0);
        CHECK(sess.pending_assistant_sync().empty());
        CHECK(sess.active_proposal() == c.ticket);
    };

    // Wrong candidate token ID (1 token flipped) -> rejected BEFORE state mutation!
    const std::vector<int32_t> wrong_tok = {10, 11, 999, 13};
    CHECK(!sess.record_copy_verification(c.ticket, wrong_tok, 2, 777));
    verify_copy_state_unchanged();

    // Truncated / extended candidate spans -> rejected BEFORE state mutation!
    const std::vector<int32_t> short_cand = {10, 11, 12};
    const std::vector<int32_t> long_cand = {10, 11, 12, 13, 14};
    CHECK(!sess.record_copy_verification(c.ticket, short_cand, 2, 777));
    verify_copy_state_unchanged();
    CHECK(!sess.record_copy_verification(c.ticket, long_cand, 2, 777));
    verify_copy_state_unchanged();

    // accepted_count > max_verified_rows (NO silent clamping!) -> rejected BEFORE state mutation!
    CHECK(!sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/5, std::nullopt));
    verify_copy_state_unchanged();

    // Bonus token exceeding reserved_output_budget (4 accepted + 1 bonus = 5 > 4) -> rejected!
    CHECK(!sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/4, /*bonus=*/777));
    verify_copy_state_unchanged();
    // Even an EOS bonus exceeding reserved_output_budget -> rejected!
    CHECK(!sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/4, /*bonus=*/kEos));
    verify_copy_state_unchanged();

    // Invalid picture sentinel / OOB bonus token -> rejected!
    CHECK(!sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/2, /*bonus=*/kPictureTokenId0 + 2));
    verify_copy_state_unchanged();
    CHECK(!sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/2, /*bonus=*/-5));
    verify_copy_state_unchanged();

    // Tampered candidate_digest on ticket -> rejected!
    ProposalTicket bad_digest = c.ticket;
    bad_digest.candidate_digest ^= 0x1ULL;
    CHECK(!sess.record_copy_verification(bad_digest, c.tokens, /*accepted=*/2, /*bonus=*/777));
    verify_copy_state_unchanged();

    CHECK(sess.copy_stats().verification_payload_rejections == 8);

    // Valid copy completion within reserved_output_budget (4 accepted, no bonus -> 4 <= 4) succeeds!
    CHECK(sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/4, std::nullopt));
    CHECK(sess.target_pos() == prompt.size() + 4);
    CHECK(sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));

    // 2. Context budget enforcement (remaining_context = 4):
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    const auto c_ctx = sess.select_copy_candidate({/*remaining_output=*/32, /*remaining_context=*/4, /*verifier_budget=*/8});
    CHECK(c_ctx.status == CopySelectStatus::CopyCandidate && c_ctx.ticket.reserved_context_budget == 4);
    CHECK(!sess.record_copy_verification(c_ctx.ticket, c_ctx.tokens, /*accepted=*/4, /*bonus=*/777));
    CHECK(sess.target_pos() == prompt.size());
    CHECK(sess.record_copy_verification(c_ctx.ticket, c_ctx.tokens, /*accepted=*/3, /*bonus=*/777));
    CHECK(sess.target_pos() == prompt.size() + 4);
    CHECK(sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));

    // 3. Neural verification: candidate binding, wrong payload, accepted_count > planned,
    //    EOS bonus semantics, and reserved budget enforcement (zero state mutation on rejection!):
    const size_t pos_before_neural = sess.target_pos();
    const auto nplan = sess.prepare_neural_proposal({/*remaining_output=*/4, /*remaining_context=*/512, /*verifier_budget=*/8});
    CHECK(nplan.status == NeuralPrepareStatus::Ready);
    CHECK(nplan.depth == 4 && nplan.ticket.max_verified_rows == 4 && nplan.ticket.reserved_output_budget == 4);

    // Oversized neural draft (5 > max_verified_rows=4) rejected in bind AND verify!
    ProposalTicket oversized_t = nplan.ticket;
    const std::vector<int32_t> oversized_draft = {100, 101, 102, 103, 104};
    CHECK(!sess.bind_neural_proposal_candidate(oversized_t, oversized_draft));
    CHECK(!sess.record_neural_verification(nplan.ticket, oversized_draft, 4, std::nullopt));
    CHECK(sess.neural_state().neural_rounds == 0 && sess.target_pos() == pos_before_neural);

    // Bind exact neural draft containing EOS at index 2:
    const std::vector<int32_t> draft_with_eos = {100, 101, kEos, 103};
    ProposalTicket bound_nt = nplan.ticket;
    CHECK(sess.bind_neural_proposal_candidate(bound_nt, draft_with_eos));
    CHECK(bound_nt.candidate_digest == compute_token_span_digest(draft_with_eos));
    // Re-binding an already-bound ticket is rejected!
    CHECK(!sess.bind_neural_proposal_candidate(bound_nt, draft_with_eos));
    // Stale unbound copy of ticket is rejected!
    CHECK(!sess.record_neural_verification(nplan.ticket, draft_with_eos, 2, 500));

    auto verify_neural_unchanged = [&] {
        CHECK(sess.neural_state().neural_rounds == 0);
        CHECK(sess.target_pos() == pos_before_neural);
        CHECK(sess.assistant_kv_pos() == pos_before_neural);
        CHECK(sess.active_proposal() == bound_nt);
    };

    // Mismatched neural payload -> rejected BEFORE state mutation!
    const std::vector<int32_t> mutated_draft = {100, 101, kEos, 999};
    CHECK(!sess.record_neural_verification(bound_nt, mutated_draft, 2, 500));
    verify_neural_unchanged();

    // accepted_count > max_verified_rows -> rejected (NO silent clamping)!
    CHECK(!sess.record_neural_verification(bound_nt, draft_with_eos, /*accepted=*/5, std::nullopt));
    verify_neural_unchanged();

    // Accepting tokens PAST EOS (index 2 is kEos, accepted=4 includes index 3) -> rejected!
    CHECK(!sess.record_neural_verification(bound_nt, draft_with_eos, /*accepted=*/4, std::nullopt));
    verify_neural_unchanged();

    // Emitting a +1 bonus token AFTER accepted EOS (accepted=3 ends on kEos) -> rejected!
    CHECK(!sess.record_neural_verification(bound_nt, draft_with_eos, /*accepted=*/3, /*bonus=*/555));
    verify_neural_unchanged();

    // Clean stop at EOS (accepted=3, bonus=nullopt) succeeds!
    CHECK(sess.record_neural_verification(bound_nt, draft_with_eos, /*accepted=*/3, std::nullopt));
    CHECK(sess.neural_state().neural_rounds == 1);
    CHECK(sess.target_pos() == pos_before_neural + 3);
    CHECK(sess.assistant_synced());

    // Non-EOS neural draft hitting reserved_output_budget = 4: +1 bonus exceeds 4 -> rejected, 4+nullopt succeeds!
    const size_t pos_before_n2 = sess.target_pos();
    const auto nplan2 = sess.prepare_neural_proposal({/*remaining_output=*/4, /*remaining_context=*/512, /*verifier_budget=*/8});
    CHECK(nplan2.status == NeuralPrepareStatus::Ready);
    const std::vector<int32_t> clean_draft = {200, 201, 202, 203};
    ProposalTicket bound_nt2 = nplan2.ticket;
    CHECK(sess.bind_neural_proposal_candidate(bound_nt2, clean_draft));
    CHECK(!sess.record_neural_verification(bound_nt2, clean_draft, /*accepted=*/4, /*bonus=*/888));
    CHECK(sess.neural_state().neural_rounds == 1 && sess.target_pos() == pos_before_n2);
    CHECK(sess.record_neural_verification(bound_nt2, clean_draft, /*accepted=*/4, std::nullopt));
    CHECK(sess.neural_state().neural_rounds == 2 && sess.target_pos() == pos_before_n2 + 4);
}

// Reentrancy & immutable-snapshot ASan/UBSan test:
// Attempts reentrant append_tokens (with large reallocation payload), rewind, reset, sync, and proposal
// calls INSIDE sync/restore/reconstruct callbacks, then reads every element of the original span
// passed to the callback -> ZERO UAF / heap-buffer-overflow, fail-closed poison, clean recovery!
void test_reentrant_callback_immutable_snapshot_and_guard() {
    StatefulAssistantHostFixture host;
    MuseCopySpecSession sess(enabled_cfg(4, 3, 8));
    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    std::vector<int32_t> full_seq = prompt;
    host.reset();
    CHECK(host.commit_span(0, prompt));
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);

    const auto c = sess.select_copy_candidate({32, 512, 8});
    CHECK(c.status == CopySelectStatus::CopyCandidate);
    CHECK(sess.record_copy_verification(c.ticket, c.tokens, /*accepted=*/2, /*bonus=*/777));
    full_seq.insert(full_seq.end(), {10, 11, 777});

    const auto ckpt = sess.capture_assistant_checkpoint();
    const auto host_snap = host.snapshot();
    CHECK(ckpt.valid);

    // 1. Reentrant append_tokens + reading old span inside sync_assistant_kv callback under ASan+UBSan:
    const std::vector<int32_t> big_reentrant_append(2048, 42);
    const bool sync_ok = sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        CHECK(sess.in_callback());
        CHECK(st == prompt.size());
        CHECK(toks.size() == 3 && toks[0] == 10 && toks[1] == 11 && toks[2] == 777);

        // Attempt reentrant mutations that would reallocate/clear pending_sync_.tokens if unguarded!
        CHECK(!sess.append_tokens(big_reentrant_append, /*assistant_also_synced=*/false));
        CHECK(!sess.append_tokens(big_reentrant_append, /*assistant_also_synced=*/true));
        sess.rewind(0);
        sess.reset();
        CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::AssistantPoisoned);
        CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantPoisoned);
        CHECK(!sess.prepare_assistant_sync().valid());
        CHECK(!sess.capture_assistant_checkpoint().valid);
        CHECK(!sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));

        // Read every element of `toks` AFTER all attempted reentrant mutations: must be live & intact!
        int32_t sum = 0;
        for (int32_t v : toks) sum += v;
        CHECK(sum == 10 + 11 + 777);
        CHECK(toks[0] == 10 && toks[1] == 11 && toks[2] == 777);
        return true;
    });
    CHECK(!sync_ok); // Fail-closed on reentrancy violation!
    CHECK(!sess.in_callback());
    CHECK(sess.assistant_poisoned());
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(sess.target_pos() == full_seq.size());
    CHECK(sess.pending_assistant_sync().tokens == std::vector<int32_t>({10, 11, 777}));
    CHECK(sess.copy_stats().reentrant_call_rejections >= 8);

    // 2. Reentrant append_tokens inside restore_assistant_checkpoint callback fails closed & stays poisoned!
    CHECK(!sess.restore_assistant_checkpoint(ckpt, [&](size_t) {
        CHECK(sess.in_callback());
        CHECK(!sess.append_tokens(std::vector<int32_t>{1, 2, 3}, /*assistant_also_synced=*/false));
        return true;
    }));
    CHECK(!sess.in_callback());
    CHECK(sess.assistant_poisoned());

    // 3. Reentrant append_tokens inside reconstruct_assistant_state callback fails closed & stays poisoned!
    CHECK(!sess.reconstruct_assistant_state([&](size_t) {
        CHECK(sess.in_callback());
        CHECK(!sess.append_tokens(std::vector<int32_t>{1, 2, 3}, /*assistant_also_synced=*/false));
        return true;
    }));
    CHECK(!sess.in_callback());
    CHECK(sess.assistant_poisoned());

    // 4. Clean precommit checkpoint restore + clean sync recovers completely!
    CHECK(sess.restore_assistant_checkpoint(ckpt, [&](size_t pos) {
        return host.restore(host_snap, pos);
    }));
    CHECK(!sess.assistant_poisoned());
    CHECK(sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        return host.commit_span(st, toks);
    }));
    CHECK(sess.assistant_synced());
    CHECK(host.verify_arrays_match_history(full_seq));
}

// Mandatory neural candidate binding negative fixture:
// Verifies that an unbound valid-ID neural completion (valid ProposalTicket issued by
// prepare_neural_proposal, record_neural_verification called WITHOUT prior bind_neural_proposal_candidate)
// is REJECTED fail-closed with zero state mutation, and exact element-by-element token-vector
// verification + valid bound completion succeed cleanly.
void test_unbound_neural_ticket_rejected_fail_closed() {
    MuseCopySpecSession sess(enabled_cfg(/*ngram=*/4, /*min_match=*/3, /*max_draft=*/8));
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);

    const auto plan = sess.prepare_neural_proposal({/*remaining_output=*/16, /*remaining_context=*/512, /*verifier_budget=*/8});
    CHECK(plan.status == NeuralPrepareStatus::Ready);
    CHECK(plan.ticket.valid());
    CHECK(plan.ticket.candidate_digest == 0);
    CHECK(plan.ticket.expected_candidate_len == 0);

    const std::vector<int32_t> valid_draft = {101, 102, 103, 104};
    const uint64_t payload_rej_before = sess.copy_stats().verification_payload_rejections;

    // 1. Unbound valid-ID completion MUST fail closed with ZERO state mutation!
    CHECK(!sess.record_neural_verification(plan.ticket, valid_draft, /*accepted=*/3, /*bonus=*/105));
    CHECK(sess.copy_stats().verification_payload_rejections == payload_rej_before + 1);
    CHECK(sess.neural_state().neural_rounds == 0);
    CHECK(sess.target_pos() == prompt.size());
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(sess.active_proposal() == plan.ticket);

    // 2. Forging a non-zero digest on an unbound ticket (while session has no bound token vector) MUST fail closed!
    ProposalTicket forged_bound = plan.ticket;
    forged_bound.expected_candidate_len = valid_draft.size();
    forged_bound.candidate_digest = compute_token_span_digest(valid_draft);
    CHECK(!sess.record_neural_verification(forged_bound, valid_draft, /*accepted=*/3, /*bonus=*/105));
    CHECK(sess.neural_state().neural_rounds == 0);
    CHECK(sess.target_pos() == prompt.size());
    CHECK(sess.active_proposal() == plan.ticket);

    // 3. Explicit binding succeeds; exact token-vector mismatch rejected; exact bound completion succeeds!
    ProposalTicket bound_ticket = plan.ticket;
    CHECK(sess.bind_neural_proposal_candidate(bound_ticket, valid_draft));
    CHECK(bound_ticket.candidate_digest == compute_token_span_digest(valid_draft));
    CHECK(bound_ticket.expected_candidate_len == valid_draft.size());

    // Old unbound ticket still rejected after binding:
    CHECK(!sess.record_neural_verification(plan.ticket, valid_draft, /*accepted=*/3, /*bonus=*/105));
    // Mutated token vector (same length, valid IDs, single element changed) rejected:
    const std::vector<int32_t> wrong_draft = {101, 102, 999, 104};
    CHECK(!sess.record_neural_verification(bound_ticket, wrong_draft, /*accepted=*/3, /*bonus=*/105));
    CHECK(sess.neural_state().neural_rounds == 0);
    CHECK(sess.target_pos() == prompt.size());

    // Exact bound ticket + exact token vector commits cleanly:
    CHECK(sess.record_neural_verification(bound_ticket, valid_draft, /*accepted=*/3, /*bonus=*/105));
    CHECK(sess.neural_state().neural_rounds == 1);
    CHECK(sess.neural_state().neural_accepted == 3);
    CHECK(sess.target_pos() == prompt.size() + 4);
    CHECK(sess.assistant_synced());
}

// Multi-thread TSan isolation test: 6 concurrent independent request-local sessions prove ZERO
// shared global state or cross-request corpus leakage, including concurrent poison/checkpoint restore!
void test_request_local_multi_thread_isolation() {
    constexpr size_t kThreads = 6;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([t] {
            MuseCopySpecSession sess(enabled_cfg(4, 3, 6));
            const int32_t base = static_cast<int32_t>((t + 1) * 1000);
            const std::vector<int32_t> p = {
                100, 101, 102, 103, base + 10, base + 11, base + 12, base + 13, base + 14, base + 15, 999,
                100, 101, 102, 103
            };
            sess.reset_with_prefix(p);
            for (int iter = 0; iter < 16; ++iter) {
                const auto d = sess.select_copy_candidate({32, 512, 6});
                CHECK(d.status == CopySelectStatus::CopyCandidate);
                CHECK(d.ticket.valid());
                CHECK(d.tokens.size() == 6 && d.tokens[0] == base + 10);
                CHECK(sess.record_copy_verification(d.ticket, d.tokens, 3, base + 50 + iter));
                CHECK(!sess.assistant_synced());

                if (iter == 5) {
                    const auto ckpt = sess.capture_assistant_checkpoint();
                    CHECK(ckpt.valid);
                    CHECK(!sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return false; }));
                    CHECK(sess.assistant_poisoned());
                    CHECK(sess.restore_assistant_checkpoint(ckpt, [](size_t) { return true; }));
                    CHECK(!sess.assistant_poisoned());
                }

                const auto st = sess.prepare_assistant_sync();
                CHECK(st.valid());
                CHECK(sess.sync_assistant_kv(st, [](size_t, std::span<const int32_t>) { return true; }));
                CHECK(sess.assistant_synced());
                const std::vector<int32_t> re_anchor = {100, 101, 102, 103};
                CHECK(sess.append_tokens(re_anchor, /*assistant_also_synced=*/true));
            }
            CHECK(sess.copy_stats().copy_rounds == 16);
            CHECK(sess.copy_stats().assistant_poison_events == 1);
            CHECK(sess.copy_stats().assistant_checkpoint_restores == 1);
            CHECK(sess.neural_state().neural_rounds == 0);
        });
    }
    for (auto& th : workers) th.join();
}

} // namespace

int main() {
    test_default_off_opt_in_and_env_contract();
    test_duplicate_overlapping_room_and_stop_tokens();
    test_picture_sentinel_and_oob_exclusion();
    test_rejected_suffix_neural_independence_sync_invariants_and_rewind();
    test_stateful_host_replay_poison_checkpoint_and_stale_tickets();
    test_cross_session_ticket_and_checkpoint_isolation();
    test_payload_digest_budget_max_rows_and_eos_bonus_enforcement();
    test_unbound_neural_ticket_rejected_fail_closed();
    test_reentrant_callback_immutable_snapshot_and_guard();
    test_request_local_multi_thread_isolation();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("MUSE_COPY_SPEC_POLICY_650_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
