// Issue #590 (Wave-AK): Host-only C++20 ASan+UBSan verification for opt-in
// B70_MUSE_DFLASH_FULL_FORWARD=0|1 full trained 16-row DFlash-2 forward geometry
// with shorter verify prefix (3/5/7) on Muse Glimmer 1.5.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DB70_SHARED_HOST_ONLY -DB70_MUSE_DDTREE_STANDALONE
//       -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/src/models
//       arcane/tests/test_muse_dflash_full_fwd_590_cpu.cpp -o /tmp/test_muse_dflash_full_fwd_590_cpu
//   /tmp/test_muse_dflash_full_fwd_590_cpu

#include "muse_glimmer_dflash.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

namespace df2 = b70::muse::df2;

constexpr int32_t kEosTok = 200001;
constexpr int32_t kEotTok = 200008;

// 1. Env parser, default-OFF contract, and zero hot-loop getenv wiring check.
void test_env_and_wiring() {
    check(!df2::parse_df2_full_forward_env(nullptr), "env null -> false (default OFF)");
    check(!df2::parse_df2_full_forward_env(""), "env empty -> false");
    check(!df2::parse_df2_full_forward_env("0"), "env '0' -> false");
    check(!df2::parse_df2_full_forward_env("false"), "env 'false' -> false");
    check(!df2::parse_df2_full_forward_env("OFF"), "env 'OFF' -> false");
    check(!df2::parse_df2_full_forward_env("no"), "env 'no' -> false");
    check(!df2::parse_df2_full_forward_env("2"), "env '2' -> false");
    check(df2::parse_df2_full_forward_env("1"), "env '1' -> true");
    check(df2::parse_df2_full_forward_env("true"), "env 'true' -> true");
    check(df2::parse_df2_full_forward_env("ON"), "env 'ON' -> true");
    check(df2::parse_df2_full_forward_env("Yes"), "env 'Yes' -> true");

    // Exercise the exact production expression `parse_df2_full_forward_env(std::getenv("B70_MUSE_DFLASH_FULL_FORWARD"))`.
    auto set_flag = [](const char* val) {
#ifdef _WIN32
        _putenv_s("B70_MUSE_DFLASH_FULL_FORWARD", val ? val : "");
#else
        if (val) ::setenv("B70_MUSE_DFLASH_FULL_FORWARD", val, 1);
        else ::unsetenv("B70_MUSE_DFLASH_FULL_FORWARD");
#endif
    };
    const std::string saved = std::getenv("B70_MUSE_DFLASH_FULL_FORWARD")
        ? std::string(std::getenv("B70_MUSE_DFLASH_FULL_FORWARD")) : std::string();
    const bool had_saved = std::getenv("B70_MUSE_DFLASH_FULL_FORWARD") != nullptr;
    for (const auto& [val, want] : std::vector<std::pair<const char*, bool>>{
             {nullptr, false}, {"", false}, {"0", false}, {"false", false}, {"OFF", false},
             {"no", false}, {"2", false}, {"1", true}, {"true", true}, {"ON", true}, {"Yes", true}}) {
        set_flag(val);
        check(df2::parse_df2_full_forward_env(std::getenv("B70_MUSE_DFLASH_FULL_FORWARD")) == want,
              std::string("live env B70_MUSE_DFLASH_FULL_FORWARD=") + (val ? val : "<unset>"));
    }
    set_flag(had_saved ? saved.c_str() : nullptr);

    // Verify muse_glimmer_graph.hpp reads B70_MUSE_DFLASH_FULL_FORWARD once through the unified parser.
    std::ifstream f("arcane/src/models/muse_glimmer_graph.hpp");
    check(f.good(), "opened arcane/src/models/muse_glimmer_graph.hpp for wiring verification");
    if (f.good()) {
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        check(src.find("static const bool on = muse::df2::parse_df2_full_forward_env(std::getenv(\"B70_MUSE_DFLASH_FULL_FORWARD\"));") != std::string::npos,
              "graph reads B70_MUSE_DFLASH_FULL_FORWARD once via unified parse_df2_full_forward_env");
        check(src.find("env_flag(\"B70_MUSE_DFLASH_FULL_FORWARD\"") == std::string::npos,
              "graph does not bypass unified parser with legacy env_flag");
        check(src.find("plan_dflash_forward_geometry") != std::string::npos,
              "graph routes DFlash-2 through plan_dflash_forward_geometry");
    }
}

// 2. Full-forward vs truncated-verify geometry & context / max_tokens / buffer clamping.
void test_geometry_and_clamping() {
    // 2a. Flag=0 (legacy exact parity) across verify_cap in {0,1,3,5,7,15,16,20}.
    for (int want : {0, 1, 3, 5, 7, 15, 16, 20}) {
        const auto g = df2::plan_dflash_forward_geometry(/*full_forward=*/false, want, 128, 65536);
        const int exp_v = std::clamp(want, 0, df2::proposals);
        check(g.verify_cap == exp_v, "flag=0 verify_cap want=" + std::to_string(want));
        check(g.forward_rows == (exp_v > 0 ? exp_v + 1 : 0), "flag=0 forward_rows == verify_cap+1 want=" + std::to_string(want));
        check(g.unused_tail == 0 && !g.full_forward_active, "flag=0 unused_tail==0 want=" + std::to_string(want));
    }

    // 2b. Flag=1 full 16-row trained forward with shorter verify prefix {1,3,5,7,15,16}.
    for (int want : {1, 3, 5, 7, 15, 16}) {
        const auto g = df2::plan_dflash_forward_geometry(/*full_forward=*/true, want, 128, 65536);
        const int exp_v = std::min(want, df2::proposals);
        check(g.verify_cap == exp_v, "flag=1 verify_cap want=" + std::to_string(want));
        check(g.forward_rows == df2::max_rows, "flag=1 forward_rows==16 want=" + std::to_string(want));
        check(g.unused_tail == df2::max_rows - (exp_v + 1), "flag=1 unused_tail want=" + std::to_string(want));
        check(g.full_forward_active == (exp_v < df2::proposals), "flag=1 full_forward_active want=" + std::to_string(want));
    }

    // 2c. remaining_ctx < 16 clamping.
    for (int rem_ctx : {0, 1, 2, 4, 6, 8, 10, 15, 16, 32}) {
        for (int want : {1, 3, 5, 7, 15, 16}) {
            const auto g = df2::plan_dflash_forward_geometry(true, want, 128, rem_ctx);
            if (rem_ctx < 2) {
                check(g.verify_cap == 0 && g.forward_rows == 0 && g.unused_tail == 0,
                      "rem_ctx<2 disables draft rem=" + std::to_string(rem_ctx));
            } else {
                const int exp_rows = std::min(df2::max_rows, rem_ctx);
                const int exp_v = std::min({want, exp_rows - 1, df2::proposals});
                check(g.verify_cap == exp_v && g.forward_rows == exp_rows &&
                      g.forward_rows >= g.verify_cap + 1 && g.forward_rows <= rem_ctx,
                      "rem_ctx clamp rem=" + std::to_string(rem_ctx) + " want=" + std::to_string(want));
            }
        }
    }

    // 2d. max_tokens (max_new) cap clamping.
    for (int max_new : {0, 1, 2, 4, 6, 8, 12, 16, 64}) {
        const auto g = df2::plan_dflash_forward_geometry(true, 5, max_new, 65536);
        if (max_new < 2) {
            check(g.verify_cap == 0 && g.forward_rows == 0, "max_new<2 disables draft max_new=" + std::to_string(max_new));
        } else {
            const int exp_rows = std::min(df2::max_rows, max_new);
            const int exp_v = std::min(5, exp_rows - 1);
            check(g.verify_cap == exp_v && g.forward_rows == exp_rows && g.unused_tail == exp_rows - (exp_v + 1),
                  "max_new clamp max_new=" + std::to_string(max_new));
        }
    }

    // 2e. Draft buffer capacity clamp & resolve_dflash_forward_rows fail-closed bounds.
    {
        const auto g8 = df2::plan_dflash_forward_geometry(true, 3, 128, 65536, /*buf_max_rows=*/8);
        check(g8.verify_cap == 3 && g8.forward_rows == 8 && g8.unused_tail == 4, "buf_max_rows=8 clamps forward_rows");
        const auto g1 = df2::plan_dflash_forward_geometry(true, 3, 128, 65536, /*buf_max_rows=*/1);
        check(g1.verify_cap == 0 && g1.forward_rows == 0, "buf_max_rows=1 disables draft");

        check(df2::resolve_dflash_forward_rows(0, 16) == 0, "resolve refuses verify_cap=0");
        check(df2::resolve_dflash_forward_rows(-1, 16) == 0, "resolve refuses verify_cap<0");
        check(df2::resolve_dflash_forward_rows(16, 16) == 0, "resolve refuses verify_cap>proposals");
        check(df2::resolve_dflash_forward_rows(5, 0) == 6, "resolve default 0 -> verify_cap+1");
        check(df2::resolve_dflash_forward_rows(5, 2) == 6, "resolve under-request clamps up to verify_cap+1");
        check(df2::resolve_dflash_forward_rows(5, 16) == 16, "resolve full 16 accepted");
        check(df2::resolve_dflash_forward_rows(5, 32) == 16, "resolve over-request clamps to max_rows");
        check(df2::resolve_dflash_forward_rows(7, 16, 6) == 0, "resolve refuses buf_max_rows < verify_cap+1");
    }
}

// 3. Unused tail rows containing EOS / EOT / poison tokens NEVER leak into proposals, target KV, or commit length.
void test_unused_tail_eos_and_poison_isolation() {
    for (int verify_cap : {1, 3, 5, 7}) {
        const auto geom = df2::plan_dflash_forward_geometry(true, verify_cap, 64, 4096);
        check(geom.verify_cap == verify_cap && geom.forward_rows == 16 && geom.unused_tail == 16 - (verify_cap + 1),
              "tail isolation geom verify_cap=" + std::to_string(verify_cap));

        // Full 15-proposal drafter output with valid tokens in [0..verify_cap-1] and EOS/EOT/poison in [verify_cap..14].
        std::array<int32_t, df2::proposals> full_props{};
        for (int i = 0; i < verify_cap; ++i) full_props[size_t(i)] = 1000 + i;
        for (int i = verify_cap; i < df2::proposals; ++i) {
            if (i == verify_cap)          full_props[size_t(i)] = kEosTok;  // immediate tail EOS
            else if (i == verify_cap + 1) full_props[size_t(i)] = kEotTok;  // tail EOT
            else if (i % 2 == 0)          full_props[size_t(i)] = -9999;    // negative poison
            else                          full_props[size_t(i)] = 999999;   // out-of-vocab poison
        }

        // Guarded inputs array: [anchor, proposals[0..verify_cap-1], SENTINEL...]
        constexpr int32_t kSent = -0x5A5A5A;
        std::array<int32_t, df2::max_rows + 4> inputs{};
        inputs.fill(kSent);
        inputs[0] = 500;
        const int n = df2::truncate_dflash_proposals(full_props.data(), df2::proposals, geom.verify_cap, inputs.data() + 1);
        check(n == verify_cap, "truncate copies strictly verify_cap=" + std::to_string(verify_cap));

        // Guard slots past inputs[verify_cap] MUST remain completely untouched!
        bool guard_ok = true;
        for (int i = verify_cap + 1; i < int(inputs.size()); ++i) {
            if (inputs[size_t(i)] != kSent) guard_ok = false;
        }
        check(guard_ok, "tail slots untouched in inputs verify_cap=" + std::to_string(verify_cap));

        // Target verifier predicts matching tokens for all n verified positions + valid next token (NO EOS!).
        // Even if predictions array had EOS in unused tail positions [n+1..15], accepted_prefix MUST ignore them!
        std::array<int32_t, df2::max_rows> preds{};
        preds.fill(kEosTok);  // poison unused tail of predictions with EOS!
        for (int i = 0; i < n; ++i) preds[size_t(i)] = inputs[size_t(i + 1)];
        preds[size_t(n)] = 2000 + verify_cap;  // next anchor (not EOS)

        const std::vector<int32_t> stops = {kEosTok, kEotTok};
        const int keep = b70::muse::accepted_prefix(inputs.data(), preds.data(), n, &stops);
        std::vector<int32_t> emitted(preds.begin(), preds.begin() + keep + 1);
        check(keep == verify_cap, "tail EOS does not truncate accepted_prefix verify_cap=" + std::to_string(verify_cap));
        check(int(emitted.size()) == verify_cap + 1 && emitted.back() == 2000 + verify_cap,
              "emitted tokens never contain tail EOS/poison verify_cap=" + std::to_string(verify_cap));

        // Contrast: EOS INSIDE committed prefix at index e < verify_cap stops strictly at boundary e!
        if (verify_cap >= 3) {
            auto inputs_eos = inputs;
            auto preds_eos = preds;
            inputs_eos[2] = kEosTok;  // draft index 1 == EOS
            preds_eos[1] = kEosTok;   // target confirms EOS at boundary 1
            const int keep_eos = b70::muse::accepted_prefix(inputs_eos.data(), preds_eos.data(), n, &stops);
            check(keep_eos == 1, "committed boundary EOS stops cleanly at keep=1 (emits [pred0, EOS])");
        }

        // DDTree path: build tree strictly over n_draft=verify_cap (tail rows [verify_cap..14] never enter lattice).
        std::vector<int32_t> cand_ids(size_t(verify_cap) * df2::topk, 0);
        std::vector<float> scores(size_t(verify_cap) * df2::topk * df2::topk, -10.f);
        for (int d = 0; d < verify_cap; ++d) {
            cand_ids[size_t(d) * df2::topk + 0] = full_props[size_t(d)];
            scores[(size_t(d) * df2::topk + 0) * df2::topk + 0] = 5.0f;
            for (int k = 1; k < df2::topk; ++k) cand_ids[size_t(d) * df2::topk + k] = 3000 + d * 32 + k;
        }
        const auto plan = df2::build_ddtree_from_lattice(500, verify_cap, cand_ids.data(), scores.data(), verify_cap);
        check(plan.n == verify_cap + 1, "DDTree size bounded by verify_cap=" + std::to_string(verify_cap));
        int32_t tree_out[df2::kVerifyTreeMaxRows]{};
        int path_rows[df2::kVerifyTreeMaxRows]{};
        const int tree_keep = df2::accept_ddtree(plan, preds.data(), &stops, tree_out, path_rows);
        check(tree_keep == verify_cap && tree_out[tree_keep] == 2000 + verify_cap,
              "DDTree never sees unused tail EOS verify_cap=" + std::to_string(verify_cap));
    }
}

// 4. Target-only greedy parity & seeded Gumbel compatibility across full-forward vs legacy vs serial.
void test_greedy_parity_and_seeded_gumbel() {
    // Deterministic target oracle: next_token(pos, prev_token) depends ONLY on committed prefix.
    auto target_oracle = [](int pos, int32_t prev) -> int32_t {
        if (pos == 23) return kEosTok;
        return 100 + ((pos * 37 + prev * 13) % 900);
    };
    const std::vector<int32_t> stops = {kEosTok, kEotTok};

    // (a) Serial target-only decode (spec=0).
    auto run_serial = [&](int start_pos, int32_t anchor, int max_new, int ctx) {
        std::vector<int32_t> kv_committed(size_t(start_pos), 7);
        std::vector<int32_t> emitted;
        int pos = start_pos;
        int32_t cur = anchor;
        while (int(emitted.size()) < max_new && pos < ctx) {
            const int32_t nxt = target_oracle(pos, cur);
            kv_committed.push_back(cur);
            ++pos;
            emitted.push_back(nxt);
            cur = nxt;
            if (nxt == kEosTok) break;
        }
        return std::pair{emitted, kv_committed};
    };

    // (b) Speculative decode with configurable full_forward flag & verify_cap.
    auto run_spec = [&](bool full_forward, int want_draft, int start_pos, int32_t anchor, int max_new, int ctx) {
        std::vector<int32_t> kv_committed(size_t(start_pos), 7);
        df2::History hist;
        hist.align(start_pos);
        std::vector<int32_t> emitted;
        int pos = start_pos;
        int32_t cur = anchor;
        int full_fwd_steps = 0;

        while (int(emitted.size()) < max_new && pos < ctx) {
            const int rem_new = max_new - int(emitted.size());
            const auto geom = df2::plan_dflash_forward_geometry(full_forward, want_draft, rem_new, ctx - pos);
            if (geom.full_forward_active) ++full_fwd_steps;

            // Simulated 16-row DFlash-2 drafter: full_forward=true has higher match rate (matches 3 instead of 1)
            // and puts EOS/poison in tail [verify_cap..forward_rows-2] to stress isolation.
            std::array<int32_t, df2::max_rows> inputs{};
            inputs[0] = cur;
            int n = geom.verify_cap;
            if (n > 0) {
                std::array<int32_t, df2::proposals> raw_draft{};
                int32_t sim_prev = cur;
                const int match_budget = (geom.forward_rows == 16) ? 3 : 1;
                for (int i = 0; i < geom.forward_rows - 1; ++i) {
                    if (i < n) {
                        const int32_t truth = target_oracle(pos + i, sim_prev);
                        raw_draft[size_t(i)] = (i < match_budget) ? truth : ((truth + 77) % 1000);
                        sim_prev = raw_draft[size_t(i)];
                    } else {
                        raw_draft[size_t(i)] = (i % 2 == 0) ? kEosTok : -777;
                    }
                }
                df2::truncate_dflash_proposals(raw_draft.data(), geom.forward_rows - 1, n, inputs.data() + 1);
            }

            // Target verifies strictly inputs[0..n].
            std::array<int32_t, df2::max_rows> preds{};
            for (int m = 0; m <= n; ++m) preds[size_t(m)] = target_oracle(pos + m, inputs[size_t(m)]);
            const int keep = b70::muse::accepted_prefix(inputs.data(), preds.data(), n, &stops);

            // Commit strictly keep + 1 input rows to target KV and DFlash-2 History!
            for (int j = 0; j < keep + 1; ++j) kv_committed.push_back(inputs[size_t(j)]);
            hist.align(pos);
            hist.appended(keep + 1);
            pos += keep + 1;
            check(hist.committed() == pos, "DFlash History committed == target pos");

            bool hit_stop = false;
            for (int j = 0; j < keep + 1; ++j) {
                emitted.push_back(preds[size_t(j)]);
                if (preds[size_t(j)] == kEosTok) { hit_stop = true; break; }
            }
            cur = emitted.back();
            if (hit_stop) break;
        }
        return std::tuple{emitted, kv_committed, full_fwd_steps};
    };

    const auto [ref_toks, ref_kv] = run_serial(/*start_pos=*/8, /*anchor=*/42, /*max_new=*/32, /*ctx=*/64);
    for (int want : {1, 3, 5, 7, 15}) {
        const auto [off_toks, off_kv, off_ff] = run_spec(false, want, 8, 42, 32, 64);
        const auto [on_toks, on_kv, on_ff] = run_spec(true, want, 8, 42, 32, 64);
        check(off_toks == ref_toks && off_kv == ref_kv && off_ff == 0,
              "greedy parity flag=0 want=" + std::to_string(want));
        check(on_toks == ref_toks && on_kv == ref_kv,
              "greedy parity flag=1 want=" + std::to_string(want));
        if (want < 15) check(on_ff > 0, "flag=1 exercised full 16-row forward want=" + std::to_string(want));
    }

    // Seeded Gumbel sampling compatibility: abs_pos for slots [0..verify_cap-1] is invariant to forward_rows.
    {
        const auto g = df2::make_df2_gumbel_params(true, 0.8f, 0.95f, 40, 0.05f, 0x123456789ABCDEF0ull,
                                                   /*base_pos=*/4096, /*greedy=*/false, false, 0);
        check(g.active, "seeded Gumbel params active");
        struct Cand { float logit; uint32_t id; };
        std::vector<Cand> pool(32);
        for (int i = 0; i < 32; ++i) pool[size_t(i)] = {10.0f - 0.25f * float(i), uint32_t(200 + i)};
        auto exp_fn = [](float x) { return std::exp(x); };
        auto gumbel_fn = [](uint64_t seed, uint64_t abs_pos, uint32_t id) -> float {
            uint64_t h = seed ^ (abs_pos * 0x9E3779B97F4A7C15ull) ^ (uint64_t(id) * 0xBF58476D1CE4E5B9ull);
            h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27;
            const double u = std::clamp(double(h >> 11) * (1.0 / double(1ull << 53)), 1e-7, 1.0 - 1e-7);
            return float(-std::log(-std::log(u)));
        };
        for (int verify_cap : {3, 5, 7}) {
            std::vector<Cand> out_a(df2::topk), out_b(df2::topk);
            for (int s = 0; s < verify_cap; ++s) {
                const uint64_t ap = df2::df2_gumbel_slot_abs_pos(g, s);
                check(ap == 4096ull + uint64_t(s), "Gumbel slot abs_pos exact");
                const int na = df2::df2_gumbel_select_pool(pool.data(), 32, g, ap, out_a.data(), df2::topk, exp_fn, gumbel_fn);
                const int nb = df2::df2_gumbel_select_pool(pool.data(), 32, g, ap, out_b.data(), df2::topk, exp_fn, gumbel_fn);
                bool same = (na == nb && na > 0);
                for (int k = 0; k < na && same; ++k) same = (out_a[size_t(k)].id == out_b[size_t(k)].id);
                check(same, "Gumbel pool deterministic at slot s=" + std::to_string(s));
            }
        }
    }
}

// 5. Mixed-slot rollback / reset isolation (host-cache save/restore & slot reset never leak tail state).
void test_mixed_slot_rollback_and_reset_isolation() {
    struct SlotState {
        int pos = 0;
        df2::History hist;
        std::vector<int32_t> kv;
        std::vector<uint8_t> df2_ring;  // 1 byte per ring position for tamper detection

        SlotState() : df2_ring(size_t(df2::ring), uint8_t{0xAA}) {}
        void commit_tokens(const int32_t* toks, int count, uint8_t tag) {
            hist.align(pos);
            for (int i = 0; i < count; ++i) {
                kv.push_back(toks[i]);
                df2_ring[size_t(df2::History::slot(pos + i))] = tag;
            }
            hist.appended(count);
            pos += count;
        }
        void reset() {
            pos = 0;
            hist.reset();
            kv.clear();
            std::fill(df2_ring.begin(), df2_ring.end(), uint8_t{0xAA});
        }
    };

    SlotState slot_a, slot_b;
    // Prefill slot A (pos=24) and slot B (pos=12).
    std::vector<int32_t> pref_a(24, 111), pref_b(12, 222);
    slot_a.commit_tokens(pref_a.data(), 24, 0x11);
    slot_b.commit_tokens(pref_b.data(), 12, 0x22);

    // Save snapshot of slot A before speculative full-forward step.
    const int snap_pos = slot_a.pos;
    const int snap_vf = slot_a.hist.valid_from();
    const auto snap_plan = b70::muse::hc_plan::plan_df2_slice(snap_pos, snap_vf, df2::window, df2::ring);
    const size_t snap_bytes = b70::muse::hc_plan::df2_snapshot_bytes(snap_plan.rows);
    const auto snap_kv = slot_a.kv;
    const auto snap_ring = slot_a.df2_ring;
    check(snap_plan.rows == 24 && snap_bytes > 0, "snapshot slice matches committed pos=24");

    // Run full-forward step on slot A (forward_rows=16, verify_cap=5) with partial acceptance (keep=2 -> commit 3).
    const auto geom_a = df2::plan_dflash_forward_geometry(true, 5, 64, 4096 - slot_a.pos);
    check(geom_a.verify_cap == 5 && geom_a.forward_rows == 16 && geom_a.unused_tail == 10, "slot A full-forward geom");
    const int32_t committed_a[3] = {301, 302, 303};
    slot_a.commit_tokens(committed_a, 3, 0x33);
    check(slot_a.pos == 27 && slot_a.hist.committed() == 27 && int(slot_a.kv.size()) == 27,
          "slot A committed strictly keep+1=3 (unused tail never committed)");
    // Verify ring positions [27 .. 24+16-1] were NEVER written!
    bool tail_ring_untouched = true;
    for (int p = 27; p < 24 + 16; ++p) {
        if (slot_a.df2_ring[size_t(df2::History::slot(p))] != 0xAA) tail_ring_untouched = false;
    }
    check(tail_ring_untouched, "slot A unused tail ring slots untouched");
    // Verify slot B is 100% isolated from slot A's full-forward step.
    check(slot_b.pos == 12 && slot_b.hist.committed() == 12 && slot_b.kv == pref_b,
          "slot B unaffected by slot A full-forward step");

    // Roll back slot A to snapshot (simulating host-cache restore / branch rollback).
    slot_a.pos = snap_pos;
    slot_a.hist.restore_history(snap_pos, snap_vf);
    slot_a.kv = snap_kv;
    slot_a.df2_ring = snap_ring;
    check(slot_a.pos == 24 && slot_a.hist.committed() == 24 && slot_a.hist.valid_from() == 0,
          "slot A rollback restores exact pre-step history");
    check(b70::muse::hc_plan::plan_df2_slice(slot_a.pos, slot_a.hist.valid_from(), df2::window, df2::ring).rows == 24,
          "slot A rollback ring slice exact");

    // Reset slot A completely and verify slot B remains untouched while slot A can restart cleanly.
    slot_a.reset();
    check(slot_a.pos == 0 && slot_a.hist.committed() == 0 && slot_a.kv.empty(), "slot A reset clean");
    check(slot_b.pos == 12 && slot_b.hist.committed() == 12 && slot_b.kv == pref_b, "slot B untouched after slot A reset");
}

}  // namespace

int main() {
    test_env_and_wiring();
    test_geometry_and_clamping();
    test_unused_tail_eos_and_poison_isolation();
    test_greedy_parity_and_seeded_gumbel();
    test_mixed_slot_rollback_and_reset_isolation();
    std::printf("MUSE_DFLASH_FULL_FWD_590_CPU %s checks=%d failures=%d\n",
                g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
