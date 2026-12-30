// Issue #650: Strictly request-local default-OFF copy-first Muse DFlash-2 speculative policy
// & assistant-KV sync host gate (arcane/include/runtime/muse_copy_spec_policy.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero global corpus, zero disk I/O.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_muse_copy_spec_policy_650_cpu.cpp -o /tmp/test_muse_copy_spec_policy_650_cpu
//   /tmp/test_muse_copy_spec_policy_650_cpu

#include "runtime/muse_copy_spec_policy.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

    set_env_var("B70_MUSE_COPY_SPEC", nullptr);
    set_env_var("B70_MUSE_COPY_MIN_MATCH", nullptr);
    set_env_var("B70_MUSE_COPY_NGRAM", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", nullptr);
    CHECK(!parse_muse_copy_spec_env().config.enabled);

    set_env_var("B70_MUSE_COPY_SPEC", "0");
    CHECK(!parse_muse_copy_spec_env().config.enabled);

    set_env_var("B70_MUSE_COPY_SPEC", "invalid");
    const auto bad_f = parse_muse_copy_spec_env();
    CHECK(!bad_f.config.enabled && bad_f.invalid_flag);

    set_env_var("B70_MUSE_COPY_SPEC", "1");
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", "99");
    const auto bad_p = parse_muse_copy_spec_env();
    CHECK(!bad_p.config.enabled && bad_p.invalid_param);

    set_env_var("B70_MUSE_COPY_MIN_MATCH", "4");
    set_env_var("B70_MUSE_COPY_NGRAM", "5");
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", "12");
    const auto ok = parse_muse_copy_spec_env();
    CHECK(ok.config.enabled);
    CHECK(ok.config.min_match == 4);
    CHECK(ok.config.ngram_len == 5);
    CHECK(ok.config.max_draft_len == 12);

    set_env_var("B70_MUSE_COPY_SPEC", nullptr);
    set_env_var("B70_MUSE_COPY_MIN_MATCH", nullptr);
    set_env_var("B70_MUSE_COPY_NGRAM", nullptr);
    set_env_var("B70_MUSE_COPY_MAX_DRAFT", nullptr);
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
    CHECK(d1.tokens.size() == 8);
    CHECK(d1.tokens[0] == 200 && d1.tokens[1] == 201 && d1.tokens[2] == 202 && d1.tokens[3] == 203);

    // 2. Short / zero budget caps: remaining_output / remaining_context / verifier_budget cap candidate length!
    CHECK(sess.select_copy_candidate({0, 512, 15}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({32, 0, 15}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({32, 512, 0}).status == CopySelectStatus::FallbackNeuralNoRoom);
    CHECK(sess.select_copy_candidate({2, 512, 15}).status == CopySelectStatus::FallbackNeuralNoRoom); // 2 < min_match(3)

    const auto d_cap = sess.select_copy_candidate({4, 512, 15});
    CHECK(d_cap.status == CopySelectStatus::CopyCandidate && d_cap.tokens.size() == 4);

    const auto d_ctx = sess.select_copy_candidate({32, 5, 15});
    CHECK(d_ctx.status == CopySelectStatus::CopyCandidate && d_ctx.tokens.size() == 5);

    const auto d_ver = sess.select_copy_candidate({32, 512, 3});
    CHECK(d_ver.status == CopySelectStatus::CopyCandidate && d_ver.tokens.size() == 3);

    // 3. Overlapping periodic span (e.g. "A B C D A B C D A B C D"): matches most recent overlapping anchor!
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
    CHECK(d_stop.tokens == std::vector<int32_t>({60, 61, 62})); // stopped cleanly BEFORE 200001!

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
    const int32_t oob_hi = 202048; // == vocab_size -> invalid!
    const int32_t oob_lo = -7;

    // 1. Suffix containing a picture sentinel -> FallbackNeuralInvalidSuffix (0 copy!).
    const std::vector<int32_t> pic_suffix = {
        10, 20, pic0, 30, 40, 41, 42, 43,
        10, 20, pic0, 30
    };
    sess.reset_with_prefix(pic_suffix);
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::FallbackNeuralInvalidSuffix);

    // 2. Continuation containing a picture sentinel truncates BEFORE picture sentinel (or falls back if < min_match).
    const std::vector<int32_t> pic_cont = {
        10, 20, 30, 40, 50, 51, 52, pic1, 53, 54,
        10, 20, 30, 40
    };
    sess.reset_with_prefix(pic_cont);
    const auto d_pic = sess.select_copy_candidate({32, 512, 8});
    CHECK(d_pic.status == CopySelectStatus::CopyCandidate);
    CHECK(d_pic.tokens == std::vector<int32_t>({50, 51, 52})); // never copies pic1!

    // 3. OOB tokens (<0 or >=vocab_size) blocked in BOTH suffix and continuation!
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
//   - target-feature tap / assistant KV sync invariant enforced on copy hit -> miss -> neural transition
//   - reset / rewind / prefix-cache restore continuity
void test_rejected_suffix_neural_independence_sync_and_rewind() {
    MuseCopySpecSession sess(enabled_cfg(4, 3, 8));
    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 10, 11, 12, 13, 14, 99,
        1, 2, 3, 4
    };
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/true);
    CHECK(sess.assistant_synced());
    CHECK(sess.target_pos() == prompt.size());

    const NeuralAdaptiveState neural_before = sess.neural_state();

    // 1. Copy candidate proposed, ZERO accepted (pure rejection with no bonus advance):
    //    rejected suffix remembered at current target_pos -> second select falls back to neural!
    const auto c1 = sess.select_copy_candidate({32, 512, 8});
    CHECK(c1.status == CopySelectStatus::CopyCandidate);
    sess.record_copy_verification(c1.tokens, /*accepted=*/0, /*bonus=*/std::nullopt);
    CHECK(sess.neural_state() == neural_before); // neural adaptive state UNTOUCHED!
    CHECK(sess.copy_stats().copy_zero_accept_rounds == 1);

    const auto c1_retry = sess.select_copy_candidate({32, 512, 8});
    CHECK(c1_retry.status == CopySelectStatus::FallbackNeuralRejectedSuffix);
    CHECK(!c1_retry.bypass_neural_propose);

    // 2. Now simulate partial accept (2 of 5 accepted + bonus token 777) -> advances target_pos by 3,
    //    creates pending assistant KV sync for exact committed span [14, 17) = {10, 11, 777}!
    sess.record_copy_verification(c1.tokens, /*accepted=*/2, /*bonus=*/777);
    CHECK(sess.neural_state() == neural_before); // STILL bit-for-bit untouched!
    CHECK(sess.copy_stats().copy_partial_accept_rounds == 1);
    CHECK(sess.target_pos() == prompt.size() + 3);
    CHECK(sess.assistant_kv_pos() == prompt.size());
    CHECK(!sess.assistant_synced());
    CHECK(sess.pending_assistant_sync().start_pos == prompt.size());
    CHECK(sess.pending_assistant_sync().tokens == std::vector<int32_t>({10, 11, 777}));

    // Copy hit -> miss transition: prepare_neural_proposal MUST REFUSE while assistant KV is desynced!
    const auto desync_plan = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(desync_plan.status == NeuralPrepareStatus::AssistantDesynced);
    CHECK(sess.copy_stats().assistant_desync_blocks == 1);

    // Failed sync keeps assistant desynced (fail-closed!).
    CHECK(!sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return false; }));
    CHECK(!sess.assistant_synced());

    // Successful sync commits exact span [14, 17) = {10, 11, 777} into assistant KV!
    size_t synced_start = 0;
    std::vector<int32_t> synced_toks;
    CHECK(sess.sync_assistant_kv([&](size_t st, std::span<const int32_t> toks) {
        synced_start = st;
        synced_toks.assign(toks.begin(), toks.end());
        return true;
    }));
    CHECK(synced_start == prompt.size());
    CHECK(synced_toks == std::vector<int32_t>({10, 11, 777}));
    CHECK(sess.assistant_synced());
    CHECK(sess.assistant_kv_pos() == sess.target_pos());

    // Now neural proposal prepares cleanly with original untouched neural depth (6)!
    const auto ready_plan = sess.prepare_neural_proposal({32, 512, 8});
    CHECK(ready_plan.status == NeuralPrepareStatus::Ready);
    CHECK(ready_plan.depth == 6);

    // Record 2 full-accept neural rounds -> adaptive depth grows 6 -> 7, while copy_stats stays UNTOUCHED!
    const auto copy_stats_before_neural = sess.copy_stats();
    const std::vector<int32_t> nd1 = {501, 502, 503, 504, 505, 506};
    const std::vector<int32_t> nd2 = {601, 602, 603, 604, 605, 606};
    sess.record_neural_verification(nd1, 6, 507);
    sess.record_neural_verification(nd2, 6, 607);
    CHECK(sess.neural_state().depth == 7);
    CHECK(sess.neural_state().neural_rounds == 2);
    CHECK(sess.neural_state().neural_accepted == 12);
    CHECK(sess.copy_stats().copy_rounds == copy_stats_before_neural.copy_rounds);
    CHECK(sess.copy_stats().copy_proposed == copy_stats_before_neural.copy_proposed);
    CHECK(sess.copy_stats().copy_accepted == copy_stats_before_neural.copy_accepted);

    // 3. Rewind & HostPrefixCache restore (including unsynced prefix restore requiring assistant sync!).
    const size_t pos_before_rewind = sess.target_pos();
    sess.rewind(prompt.size());
    CHECK(sess.target_pos() == prompt.size() && pos_before_rewind > prompt.size());
    CHECK(sess.assistant_kv_pos() == prompt.size());
    // Rewind cleared rejected_at_pos_, so original copy candidate is selectable again!
    CHECK(sess.select_copy_candidate({32, 512, 8}).status == CopySelectStatus::CopyCandidate);

    // Prefix-cache restore with assistant_kv_restored=false forces sync before neural propose!
    sess.reset_with_prefix(prompt, /*assistant_kv_restored=*/false);
    CHECK(!sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::AssistantDesynced);
    CHECK(sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));
    CHECK(sess.assistant_synced());
    CHECK(sess.prepare_neural_proposal({32, 512, 8}).status == NeuralPrepareStatus::Ready);

    // Full reset empties history and zeroes positions.
    sess.reset();
    CHECK(sess.history_size() == 0 && sess.target_pos() == 0 && sess.assistant_kv_pos() == 0);
}

// Multi-thread TSan isolation test: 6 concurrent independent request-local sessions prove ZERO
// shared global state or cross-request corpus leakage!
void test_request_local_multi_thread_isolation() {
    constexpr size_t kThreads = 6;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (size_t t = 0; t < kThreads; ++t) {
        workers.emplace_back([t] {
            MuseCopySpecSession sess(enabled_cfg(4, 3, 6));
            const int32_t base = static_cast<int32_t>((t + 1) * 1000);
            // Only THIS thread's unique continuation (base + 10..15) exists in THIS request's history!
            const std::vector<int32_t> p = {
                100, 101, 102, 103, base + 10, base + 11, base + 12, base + 13, base + 14, base + 15, 999,
                100, 101, 102, 103
            };
            sess.reset_with_prefix(p);
            for (int iter = 0; iter < 16; ++iter) {
                const auto d = sess.select_copy_candidate({32, 512, 6});
                CHECK(d.status == CopySelectStatus::CopyCandidate);
                CHECK(d.tokens.size() == 6 && d.tokens[0] == base + 10);
                sess.record_copy_verification(d.tokens, 3, base + 50 + iter);
                CHECK(!sess.assistant_synced());
                CHECK(sess.sync_assistant_kv([](size_t, std::span<const int32_t>) { return true; }));
                CHECK(sess.assistant_synced());
                // Append anchor again to trigger another copy hit on next iteration.
                const std::vector<int32_t> re_anchor = {100, 101, 102, 103};
                sess.append_tokens(re_anchor, /*assistant_also_synced=*/true);
            }
            CHECK(sess.copy_stats().copy_rounds == 16);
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
    test_rejected_suffix_neural_independence_sync_and_rewind();
    test_request_local_multi_thread_isolation();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("MUSE_COPY_SPEC_POLICY_650_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
