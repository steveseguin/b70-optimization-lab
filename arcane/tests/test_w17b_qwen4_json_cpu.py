#!/usr/bin/env python3
"""Exercise Qwen4's host verification, TP abort and cache decisions without SYCL."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
from test_p2p_mailbox_and_host_cache import harness as cache_harness
from test_wave15i_ple_fuse_mrope_mtp import block, method


ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"


def run_cpu(source):
    includes = [MODELS, ARCANE / "include/runtime", ARCANE / "include/kernels/sampling"]
    flags = ["-std=c++20", "-pipe", "-DB70_SHARED_HOST_ONLY", "-ffp-contract=off",
             "-pthread", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas"]
    fd = os.memfd_create("qwen4-json-cpu")
    try:
        exe = f"/proc/self/fd/{fd}"
        subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), *flags,
                        *(f"-I{p}" for p in includes), "-x", "c++", "-", "-o", exe],
                       input=source, text=True, check=True, pass_fds=(fd,))
        subprocess.run([exe], check=True, timeout=15, pass_fds=(fd,))
    finally:
        os.close(fd)


DRIVER = r"""
#include "model_graph.hpp"
#include "sampler_plan_config.hpp"
#include "xe2_sampler.hpp"
#include "dispatch_m.hpp"
#include "tp_allreduce.hpp"
#include "qwen4_dflash2_host.hpp"
#include <cassert>
using namespace b70;
@tree_ops@

// Replace only device sampling with the CPU reference on each vocabulary shard.
namespace b70::sampler {
struct RankLogits { int* q; float* logits; uint32_t local_V, vocab_offset; };
struct SamplerScratch {};
void sample_rows_tp(const std::vector<RankLogits>& ranks, uint32_t M, const SamplingParams& p,
                    const uint64_t* pos, const std::vector<std::vector<int32_t>>& hist, uint32_t* out,
                    SamplerScratch*, const AllowedMaskRows* masks = nullptr,
                    const SamplerPlan& = SamplerPlan{}) {
    assert(hist.size() == M);
    if (masks) masks->validate(M);
    for (unsigned m = 0; m < M; ++m) {
        std::vector<ShardView> shards;
        for (auto r : ranks) {
            float* row = r.logits + m * r.local_V;
            if (masks) apply_allowed_mask_cpu(row, r.local_V, r.vocab_offset,
                                               masks->words.data() + m * masks->stride, 0, masks->bits);
            shards.push_back({row, r.local_V, r.vocab_offset});
        }
        // Deliberately pass the sentinel through to the graph's final check.
        out[m] = sample_tp_reference(shards, p, pos[m]);
    }
}
@mask_sampler@
}

struct Graph : ModelGraphBase {
    static constexpr int MV_MAX = 8, V = 257;
    int tp;
    TPWorkerPool pool;
    struct { TPSyncBarrier barrier; } allreduce;
    struct { int q; } devs[4]{};
    struct { int v_start, v_count; float d_logits[V * MV_MAX]; } ranks[4]{};
    sampler::SamplerScratch sampler_scratch_;
    int32_t sample_picks_[MV_MAX]{};
    int current_pos() const override { return 0; }
    size_t total_vram_bytes() const override { return 0; }
    void reset() override {}
    int32_t forward_chunk(const int32_t*, int, bool) override { std::abort(); }
    @methods@

    Graph(int n, float temp) : tp(n) {
        allreduce.barrier.init(tp);
        if (tp > 1) pool.init(tp - 1, false);
        std::vector<std::string> pieces;
        for (int i = 0; i < 256; ++i) pieces.emplace_back(1, char(i));
        pieces.emplace_back("<stop>");
        set_json_mode(std::make_unique<json_schema::Engine>(
            json_schema::Vocabulary(std::move(pieces), 256), json_schema::Schema::json_object()), V);
        sampling_.temperature = temp;
        sampling_.seed = 42;
        sampling_.top_k = 4;
    }

    void check(const std::vector<int32_t>& toks, int expected_rows, int expected_k, int dead = -1) {
        const bool is_tree = toks.size() == MV_MAX;
        std::optional<JsonVerifyPlan> json_plan;
        for (int r = 0; r < tp; ++r) {
            auto& rank = ranks[r];
            rank.v_start = V * r / tp;
            rank.v_count = V * (r+1) / tp - rank.v_start;
            for (int m = 0; m < MV_MAX; ++m) for (int i = 0; i < rank.v_count; ++i) {
                int t = rank.v_start + i;
                rank.d_logits[m * rank.v_count + i] = m == dead ? -INFINITY :
                    t == 'x' ? 120 : t == 256 ? 90 : t == '}' ? 60 : t == '{' ? 30 : 0;
            }
        }
        pool.run_all(tp, [&](int r) {
            auto* ver_toks = toks.data();
            qdf2::DdTreeMeta tmeta{true, {-1,0,1,0,3,4,3,0}};
            DdTreePlan tplan{};
            if (is_tree) {
                qdf2::finalize_ddtree_meta(tmeta, MV_MAX);
                tplan = ddtree_pack(tmeta.parent, tmeta.depth, tmeta.anc_mask, tmeta.gdn_save_slot,
                                    tmeta.gdn_restore_slot, MV_MAX, qdf2::ddtree_first_leaf(tmeta, MV_MAX));
            }
            int nd = int(toks.size()) - 1;
            if (nd && json_active())
                nd = prepare_json_verify_rank(r, json_plan, ver_toks, nd, is_tree ? &tmeta : nullptr);
            const int M = nd + 1;
            assert(M == expected_rows);
            TargetSampleReq req;
            fill_verify_sample_req(req, r, 71, ver_toks, M, json_plan, is_tree ? &tplan : nullptr);
            if (is_tree) {
                assert((json_plan->valid == std::vector<uint8_t>{1,1,1,1,0,0,1,0}));
                assert(req.abs_pos[1] == 72 && req.abs_pos[3] == 72 && req.abs_pos[6] == 73);
            }
            int32_t pred[MV_MAX]{};
            try { sample_target_rows_rank(r, false, M, req, pred); }
            catch (const sampler::JsonDeadEnd&) {
                assert(!r && (tp == 1 || allreduce.barrier.aborted.load()));
                throw;
            }
            if (!nd && !json_plan) {
                assert(pred[0] == (json_active() ? '{' : 'x'));
                return;
            }
            const int max_new = MV_MAX;
            const bool prompt_had_picture_ = false;
            const float speed_delta = 100.0f;
            float best_vals[MV_MAX]{}, draft_vals[MV_MAX]{};
            auto is_stop_tok = [](int32_t id) { return id == 256; };
            @delta@
            @accept@
            assert(k == expected_k && !n_relaxed && emit[0] == '}');
            if (k == 2) assert(emit[1] == 256);
            if (is_tree) assert(path[1] == 3 && pred[1] == (dead == 1 ? -1 : 'x') && pred[3] == 256);
        }, &allreduce.barrier);
    }
};

int main() {
    for (int tp : {1, 2, 4}) for (float temp : {0.f, .7f}) {
        Graph g(tp, temp);
        try { g.check({11}, 1, 1, 0); assert(false); } catch (const sampler::JsonDeadEnd&) {}
        g.check({11}, 1, 1);
        g.json_commit('{');
        g.check({'{','x','}'}, 1, 1);       // illegal first draft leaves the correction row
        g.check({'{','"','x'}, 3, 1);       // legal drafts rejected by the target
        g.check({'{','"','x'}, 3, 1, 2);    // dead speculative row rejected by row 0 must not fail
        g.check({'{','}',256,'{'}, 2, 2);   // no row after the legal stop
        g.check({'{','"','x','}',256,'{',' ','x'}, 8, 2);
        try { g.check({'{','"','x','}',256,'{',' ','x'}, 8, 2, 3); assert(false); } catch (const sampler::JsonDeadEnd&) {}
        g.check({'{','"','x','}',256,'{',' ','x'}, 8, 2, 1);  // unaccepted tree branch dead end must not fail
        assert(!g.json_complete());
        g.json_commit('}');
        g.json_commit(256);
        assert(g.json_complete());
        g.json_reset();
        g.check({11}, 1, 1);
        g.set_json_mode(nullptr);
        assert(g.logits_selection_active() == (temp > 0));
        g.check({11}, 1, 1);
    }
}
"""


class Qwen4Json(unittest.TestCase):
    def test_verify_and_tp_abort(self):
        graph = (MODELS / "qwen4_graph.hpp").read_text()
        base = (MODELS / "model_sampling.hpp").read_text()
        ops = (ARCANE / "include/kernels/norm_hc/xe2_ops.hpp").read_text()
        sampler = (ARCANE / "include/kernels/sampling/xe2_sampler.hpp").read_text()
        methods = [block(graph, "struct TargetSampleReq {"), method(base, "void sample_target_rows_tp(")]
        methods += [method(graph, name) for name in ("bool supports_json_schema(", "int prepare_json_verify_rank(",
                                                     "void fill_verify_sample_req(", "void sample_target_rows_rank(")]
        df = method(graph, "void decode_step_dflash(")
        mask_sig = sampler.index("inline void apply_mask_and_sample_rows_tp(")
        run_cpu(DRIVER.replace("@methods@", "\n".join(methods))
                .replace("@tree_ops@", ops[ops.index("inline constexpr int kDdTreeRows"):ops.index("inline uint32_t ddtree_pack_path")])
                .replace("@mask_sampler@", block(sampler, "inline void apply_mask_and_sample_rows_tp(",
                                                 sampler.index(") {", mask_sig) + 2))
                .replace("@delta@", df[df.index("const bool use_sampler"):df.index("std::optional<JsonVerifyPlan>")])
                .replace("@accept@", df[df.index("int32_t emit[MV_MAX]"):df.index("// 4. Commit / roll back")]))

    def test_cache_reset(self):
        code = cache_harness().replace("struct Qwen4Graph {", """struct Qwen4Graph {
            bool constrained = false;
            bool logits_selection_active() const { return constrained || sampling_active(); }""")
        run_cpu(code.replace("    exercise_prompt(\"0\", false);", r"""
    exercise_prompt("0", false);
    {
        Qwen4Graph h;
        h.init_host_cache();
        int32_t prompt[] = {1, 2, 3, 4};
        h.prefill_tokens(prompt, 2, 2);
        h.reset();
        h.prefill_tokens(prompt, 3, 2);
        h.reset();
        h.constrained = true;
        h.prefill_tokens(prompt, 3, 2);
        assert(h.last_prefill.restored == 2 && h.last_prefill.evaluated == 1);
        h.forward_chunk(prompt + 3, 1, true);
        h.finish_request();
        assert(h.host_cache.entry_count() == 2);
        h.reset();
        h.constrained = false;
        h.prefill_tokens(prompt, 3, 2);
        assert(h.last_prefill.restored == 3 && h.last_prefill.evaluated == 0);
    }
"""))


if __name__ == "__main__":
    unittest.main()
