#!/usr/bin/env python3
"""MiniCPM-o 5.5 Stage 2 Track A, host only (g++): output.weight check, hidden/logits tap, dump flags, profiler spans.

The production code is cut out of qwen35_graph.hpp, qwen35_mtp.hpp and b70_engine.cpp and compiled against doubles:
a queue whose copies land only at a wait, and a queue with a clock that gives every kernel a duration. No SYCL, no GPU.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags
from test_b70_engine_cli_flags import host_source

MODELS = ARCANE / "src/models"
TAP = MODELS / "qwen35_tap.hpp"
GRAPH = (MODELS / "qwen35_graph.hpp").read_text(encoding="utf-8")
MTP = (MODELS / "qwen35_mtp.hpp").read_text(encoding="utf-8")
ENGINE = (ARCANE / "tools/b70_engine.cpp").read_text(encoding="utf-8")
CXX = os.environ.get("CXX_HOST", "g++")
STRICT = ["-std=c++20", "-Wall", "-Wextra", "-Werror"]


def section(text, start, end):
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


def method(signature):
    """One Qwen35Graph member function, signature to closing brace."""
    return section(GRAPH, signature, "\n    }\n") + "\n    }\n"


def first_statement(signature):
    return method(signature).split("\n")[1].strip()


CHECK = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
"""

# ---- A1: the real check from the constructor ---------------------------------------------------------------------
SHAPE = CHECK + r"""
struct TensorInfo { uint32_t n_dims; uint64_t ne[4]; };
inline bool q35_match_dims(const TensorInfo& t, uint32_t want) noexcept {
    if (t.n_dims < want || t.n_dims > 4) return false;
    for (uint32_t d = want; d < t.n_dims; ++d)
        if (t.ne[d] != 1) return false;
    return true;
}
struct { int n_embd = 1024, vocab_size = 151748; } cfg;
void check(const TensorInfo* out_w_ti) {
@CHECK@
}
std::string error(TensorInfo t) {
    try { check(&t); } catch (const std::runtime_error& e) { return e.what(); }
    return {};
}
int main() {
    check(nullptr);   // tied head: token_embd.weight is used instead
    CHECK(error({2, {1024, 151748, 1, 1}}).empty());
    CHECK(error({3, {1024, 151748, 1, 1}}).empty());                  // trailing singleton allowed (Ajax-9B)
    CHECK(error({4, {1024, 151748, 1, 1}}).empty());                  // trailing singletons allowed (Ajax-9B)
    const auto swapped = error({2, {151748, 1024, 1, 1}});
    for (const char* part : {"output.weight", "n_dims=2", "ne=[151748, 1024]", "n_embd=1024", "vocab_size=151748"})
        CHECK(swapped.find(part) != swapped.npos);
    CHECK(!error({2, {1024, 151936, 1, 1}}).empty());                 // padded vocabulary
    CHECK(!error({2, {1024, 151747, 1, 1}}).empty());                 // short vocabulary: an out-of-bounds read
    CHECK(!error({2, {2048, 151748, 1, 1}}).empty());
    CHECK(!error({3, {1024, 151748, 2, 1}}).empty());                 // non-singleton trailing dim rejected
    CHECK(!error({4, {1024, 151748, 1, 2}}).empty());                 // non-singleton trailing dim rejected
    CHECK(!error({1, {1024, 1, 1, 1}}).empty());
    CHECK(!error({2, {1024 + (uint64_t{1} << 32), 151748, 1, 1}}).empty());   // no truncation to int
}
"""

# ---- A2: the real tap methods and forward_chunk ------------------------------------------------------------------
TAP_MAIN = CHECK + r"""
#include "qwen35_tap.hpp"
namespace sycl {
struct queue {
    struct Copy { void* dst; const void* src; size_t bytes; };
    std::vector<Copy> copies;
    bool dirty = false, fail = false;
    int tap_copies = 0;
    void memcpy(void* dst, const void* src, size_t bytes) {
        if (bytes > sizeof(int32_t)) { CHECK(!dirty); ++tap_copies; }   // everything but the picked token is a tap copy
        copies.push_back({dst, src, bytes});
        dirty = true;
    }
    void wait() {
        for (const auto& c : copies) std::memcpy(c.dst, c.src, c.bytes);
        copies.clear();
        dirty = false;
    }
    void wait_and_throw() {
        wait();
        if (std::exchange(fail, false)) throw std::runtime_error("device");
    }
};
}
namespace b70 {
struct Json { bool done = false; bool stopped() const { return done; } };
struct ProfStep { ProfStep(void*, int, int) {} };
struct Qwen35ProfSpan { Qwen35ProfSpan(sycl::queue&, int, const char*) {} };
struct Mtp {
    void resync(sycl::queue&, int, const int32_t*, const float*, int, int, const int32_t*) {}
};
struct Head { int base = 0; };
struct Rank {
    int tok_embd = 0, output_norm = 0;
    Head lm_head;
    std::vector<float> x, norm, logits;
    int32_t argmax = 0;
    float *d_x = nullptr, *d_norm = nullptr, *d_logits = nullptr;
    int32_t* d_argmax = nullptr;
};
int norms = 0;
void launch_rmsnorm(sycl::queue& q, const float* x, int, float* y, int M, int E, float) {
    ++norms;
    q.dirty = true;
    for (int i = 0; i < M * E; ++i) y[i] = 2.0f * x[i];
}
void launch_argmax(sycl::queue& q, const float* L, int V, int32_t* out) {
    q.dirty = true;
    *out = static_cast<int32_t>(std::max_element(L, L + V) - L);
}
struct GraphBase {
    virtual ~GraphBase() = default;
    virtual int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) = 0;
};
struct Graph final : GraphBase, Qwen35TapInterface {
    static constexpr int MAX_PREFILL_CHUNK = 256;
    int prefill_chunk_ = MAX_PREFILL_CHUNK;
    struct { int n_embd = 4, vocab_size = 12; float rms_eps = 0; } cfg;
    struct { sycl::queue q; } devs[2];
    Rank ranks[2];
    struct { void on_tokens(int, const int32_t*, int) {} } hc;
    std::unique_ptr<Mtp> mtp_;
    std::vector<float> vnorm;
    std::vector<float>* hidden_sink_ = nullptr;
    float* d_vnorm = nullptr;
    bool last_hidden_valid_ = false, last_logits_valid_ = false, mtp_h_valid_ = false;
    bool lm_shard, selecting = false, timeout = false;
    int tp, v_local, cur_pos = 0, max_ctx = 4096, active_prof_ = 0, prof_decode_ = 0, prof_prefill_ = 0;
    const void* cancel_flag_ = nullptr;
    std::unique_ptr<Json> json_engine_;

    Graph(int ranks_n, bool shard, bool drafter = false) : lm_shard(shard), tp(ranks_n), v_local(shard ? 12 / tp : 12) {
        for (int r = 0; r < tp; ++r) {
            auto& rk = ranks[r];
            rk.x.resize(256 * 4); rk.norm.resize(256 * 4); rk.logits.resize(size_t(v_local));
            rk.d_x = rk.x.data(); rk.d_norm = rk.norm.data(); rk.d_logits = rk.logits.data(); rk.d_argmax = &rk.argmax;
            rk.lm_head.base = r * v_local;
        }
        if (drafter) { mtp_ = std::make_unique<Mtp>(); vnorm.resize(256 * 4); d_vnorm = vnorm.data(); }
    }
    static float cell(int32_t token, int col) { return float(token * 10 + col); }
    std::vector<int32_t> run_trunk(const int32_t* tokens, int M, bool) {
        @TRUNK_HEAD@
        for (int r = 0; r < tp; ++r) {
            devs[r].q.dirty = true;
            std::fill_n(ranks[r].d_norm, 256 * 4, -7.0f);   // the trunk uses d_norm as scratch
            for (int m = 0; m < M; ++m) for (int e = 0; e < 4; ++e) ranks[r].d_x[m * 4 + e] = cell(tokens[m], e);
        }
        return {};
    }
    void reset_head() {
        @RESET_HEAD@
    }
    void prefill_head() {
        @PREFILL_HEAD@
    }
    void prepare_kv_append(size_t) {}
    void log_kv(const char*) {}
    const int32_t* mtp_rope_delta_rows(int, bool) { return nullptr; }
    void invalidate_rotation(Rank&) {}
    bool logits_selection_active() const { return selecting; }
    void launch_dense_gemm(sycl::queue& q, const Head& w, const float* X, float* Y, int N, int, int) {
        q.dirty = true;
        for (int n = 0; n < N; ++n) Y[n] = X[0] + float(w.base + n);
    }
    void launch_prism_gemm(sycl::queue& q, Rank&, const Head& w, const float* X, float* Y, int N, int K, int M) {
        launch_dense_gemm(q, w, X, Y, N, K, M);
    }
    void finish(int32_t) {
        for (int r = 0; r < tp; ++r) devs[r].q.wait_and_throw();
        if (std::exchange(timeout, false)) throw std::runtime_error("timeout");
    }
    void sample_logits(int, int, int32_t* out) { ranks[0].d_logits[0] = -99; finish(0); *out = 5; }
    void sharded_argmax(bool, int, int32_t* out) { finish(0); *out = 11; }
    void wait_unsharded_argmax(sycl::queue&) { finish(0); }
@METHODS@
};
bool hidden_is(Graph& g, int32_t token) {
    std::vector<float> h(4, -1);
    if (!g.copy_last_hidden_state(h.data(), 4)) return false;
    for (int e = 0; e < 4; ++e) CHECK(h[size_t(e)] == 2 * Graph::cell(token, e));
    return true;
}
bool logits_are(Graph& g, int32_t token) {
    std::vector<float> l(12, -1);
    if (!g.copy_last_logits(l.data(), 12)) return false;
    for (int n = 0; n < 12; ++n) CHECK(l[size_t(n)] == 2 * Graph::cell(token, 0) + float(n));
    return true;
}
void tap(int tp, bool shard, bool drafter) {
    Graph g(tp, shard, drafter);
    const int32_t toks[] = {3, 8, 6};
    float buf[12];
    CHECK(g.tap_hidden_size() == 4 && g.tap_vocab_size() == 12);
    CHECK(!hidden_is(g, 0) && !logits_are(g, 0));                       // nothing evaluated yet
    CHECK(g.forward_chunk(toks, 3, true) == 11);
    CHECK(hidden_is(g, 6) && logits_are(g, 6) && hidden_is(g, 6));      // repeatable, last row only
    CHECK(!g.copy_last_hidden_state(buf, 3) && !g.copy_last_hidden_state(buf, 12) && !g.copy_last_hidden_state(nullptr, 4));
    CHECK(!g.copy_last_logits(buf, 4) && !g.copy_last_logits(nullptr, 12));

    // Every way to lose the row.
    auto valid = [&] { g.forward_chunk(toks, 1, true); CHECK(hidden_is(g, 3) && logits_are(g, 3)); };
    auto gone = [&] { CHECK(!hidden_is(g, 0) && !logits_are(g, 0)); };
    valid(); g.forward_chunk(toks, 3, false); gone();
    valid(); g.reset_head(); gone();
    valid(); g.prefill_head(); gone();
    valid(); g.run_trunk(toks, 2, true); gone();                        // MTP verify
    valid(); g.json_engine_ = std::make_unique<Json>(Json{true});
    CHECK(g.forward_chunk(toks, 1, true) == -1); gone(); g.json_engine_.reset();
    valid(); try { g.forward_chunk(toks, 257, true); CHECK(false); } catch (const std::runtime_error&) {} gone();
    valid(); g.timeout = true;                                          // reported by the token pick
    try { g.forward_chunk(toks, 1, true); CHECK(false); } catch (const std::runtime_error&) {} gone();

    // The sampler edits the logits in place: hidden state only.
    g.selecting = true;
    CHECK(g.forward_chunk(toks, 2, true) == 5);
    CHECK(hidden_is(g, 8) && !logits_are(g, 8));
    g.selecting = false;
    CHECK(!logits_are(g, 8));                                           // switching back does not revive them

    // An earlier device error throws before the caller's buffer is touched (including on peer shard rank 1).
    valid();
    g.devs[0].q.fail = true;
    buf[0] = 42;
    try { g.copy_last_logits(buf, 12); CHECK(false); } catch (const std::runtime_error&) {}
    CHECK(buf[0] == 42);
    if (shard && tp > 1) {
        valid();
        g.devs[1].q.fail = true;
        buf[0] = 77;
        try { g.copy_last_logits(buf, 12); CHECK(false); } catch (const std::runtime_error&) {}
        CHECK(buf[0] == 77);
    }

    // Sink: every chunk's rows, headless chunks too. Without one there is no extra kernel and no copy.
    auto cost = [&](bool head) { norms = 0; g.forward_chunk(toks, 3, head); return norms; };
    const int plain = cost(true), headless = cost(false), copies = g.devs[0].q.tap_copies;
    CHECK(plain == (shard ? tp : 1) + int(drafter) && headless == int(drafter));
    cost(true); CHECK(g.devs[0].q.tap_copies == copies);
    std::vector<float> rows{1, 2, 3};
    g.set_hidden_state_sink(&rows);
    for (bool head : {false, true}) {
        CHECK(cost(head) == (head ? plain : headless) + int(!drafter));   // the drafter's rows are reused
        CHECK(rows.size() == 12);
        for (int m = 0; m < 3; ++m) for (int e = 0; e < 4; ++e)
            CHECK(rows[size_t(m * 4 + e)] == 2 * Graph::cell(toks[m], e));
        if (head) CHECK(hidden_is(g, 6) && logits_are(g, 6));
    }
    std::vector<int32_t> full(256);
    for (int i = 0; i < 256; ++i) full[size_t(i)] = i;
    g.forward_chunk(full.data(), 256, true);
    CHECK(rows.size() == 1024 && rows.back() == 2 * Graph::cell(255, 3) && hidden_is(g, 255));
    if (tp > 1) {
        g.timeout = true;                                               // a headless chunk reports it as well
        try { g.forward_chunk(toks, 3, false); CHECK(false); } catch (const std::runtime_error&) {}
        CHECK(rows.empty());
    }
    g.forward_chunk(toks, 1, false);
    CHECK(rows.size() == 4);
    g.devs[0].q.fail = true;
    try { g.forward_chunk(toks, 1, false); CHECK(false); } catch (const std::runtime_error&) {}
    CHECK(rows.empty());
    g.set_hidden_state_sink(nullptr);
    CHECK(cost(true) == plain && rows.empty());
}
}
int main() {
    for (bool drafter : {false, true}) {
        b70::tap(1, false, drafter);
        b70::tap(2, false, drafter);
        b70::tap(2, true, drafter);
    }
}
"""

# ---- A3: the real layer loop, run_gdn, launch_routed_ffn and Qwen35ProfSpan on a queue with a clock ----------------
PROF_MAIN = CHECK + r"""
#include <cmath>
#include <set>
namespace sycl {
using half = uint16_t;
struct event {
    static inline int defaults = 0;
    double begin = -1, end = -1;
    event() { ++defaults; }
    event(double a, double b) : begin(a), end(b) {}
};
struct queue {
    double now = 0;
    int kernels = 0, barriers = 0;
    bool is_in_order() const { return true; }
    event work() { ++kernels; now += kernels % 3 + 1; return {now - (kernels % 3 + 1), now}; }
    event ext_oneapi_submit_barrier() { ++barriers; return {now, now}; }
    void memcpy(void*, const void*, size_t) { work(); }
};
}
namespace b70 {
struct ProfAccum {
    struct Span { std::string label; double begin, end; };
    bool on = true;
    std::vector<Span> spans;
    void add_sync_pair(const char* label, sycl::event a, sycl::event b, double, bool busy) {
        CHECK(busy && a.begin >= 0 && b.begin >= 0);   // never a default (missing) kernel event
        spans.push_back({label, a.begin, b.end});
    }
};
@SPAN@
inline sycl::event prof_emit(sycl::event e) { return e; }
struct VerifyScope { explicit VerifyScope(bool) {} };
namespace detail { inline bool verify_mode_flag() { return false; } }
#define K(name) template <class... A> sycl::event name(sycl::queue& q, A&&...) { return q.work(); }
K(launch_rmsnorm) K(launch_split_q_gate) K(launch_head_rmsnorm) K(launch_rope) K(launch_kv_write_f16) K(launch_kv_write_q8)
K(launch_mul_sigmoid_gate) K(launch_moe_route) K(launch_scale_inplace) K(launch_swiglu) K(launch_add_sigmoid_gated_shexp)
K(launch_add_inplace) K(launch_gdn_beta_g) K(launch_conv1d_silu_split) K(launch_head_l2_norm) K(launch_gdn_step)
K(launch_gdn_chunkwise_prefill_128)
K(launch_gated_rmsnorm_silu) K(launch_moe_ffn) K(launch_moe_gate_up_act) K(launch_qwen35_p2p_add)
K(launch_qwen35_p2p_add_rmsnorm) K(apply_mrope_table)
template <class... A> bool try_launch_conv1d_silu_split_l2norm_128(A&&...) { return false; }   // take the split path
template <bool Q8, class... A> void launch_gqa_attn_impl(sycl::queue& q, A&&...) { q.work(); }
namespace q35_vision { K(launch_mrope) }
namespace qwen35_mixed_gu { K(launch_gate_up) }
K(launch_moe_down_reduce)
struct GemvPlan { bool gguf_fast_esimd = true, verify = false; };
namespace kernel_plan {
inline GemvPlan gemv_runtime_plan() { return {}; }
inline int kquant_down_plan() { return 0; }
struct Ops { bool esimd_gdn = true; bool splitk_esimd = false; };
inline bool gqa_splitk_esimd_enabled() { return true; }
template <bool = false> Ops ops_dispatch_plan() { return {}; }
}
struct DpasEvents { sycl::event pack, gate_up, down, reduce; };
inline DpasEvents packed(sycl::queue& q, bool with_gu) {
    const auto pack = q.work();
    if (!with_gu) { const auto down = q.work(); return {pack, sycl::event{}, down, q.work()}; }
    const auto gu = q.work();
    const auto down = q.work();
    return {pack, gu, down, q.work()};
}
namespace kquant_moe_dpas {
struct KquantMoeStorage { static constexpr int rows = 8; static int view(KquantMoeStorage*) { return 0; } };
template <class... A> DpasEvents launch_kquant_moe_ffn_dpas_m8(sycl::queue& q, A&&...) { return packed(q, true); }
}
namespace iq3_moe_dpas {
struct MoeIq3ScratchM8 { int ws; const uint32_t *a, *b; };
template <class... A> DpasEvents launch_iq3_moe_ffn_dpas_m8(sycl::queue& q, A&&...) { return packed(q, true); }
template <class... A> DpasEvents launch_iq3_moe_down_dpas_m8_f32(sycl::queue& q, A&&...) { return packed(q, false); }
}
namespace iq12_moe_dpas {
struct MoeIq12ScratchM8 { int ws; const uint32_t *a, *b, *c, *d; };
template <class... A>
DpasEvents launch_iquant_moe_ffn_dpas_m8(sycl::queue& q, uint32_t, uint32_t, const void*, const void*, const void*,
                                         const float*, const float* raw_act, A&&...) {
    return packed(q, !raw_act);
}
}
bool gdn_fused = true, gdn_project = true;
namespace qwen35_gdn {
struct Args {
    int S, hk, hv, hv_total, hv_offset, width;
    float eps;
    const float *qkv, *conv_w, *alpha, *beta, *x, *dt_bias, *ssm_a, *z, *norm, *conv_state_in, *ssm_state_in;
    float *conv_state, *ssm_state, *save_g, *save_beta, *out;
    uint32_t* qk_arrive;
    size_t qk_arrive_count;
    const uint8_t *w_alpha, *w_beta;
};
template <class... A> bool eligible(A&&...) { return gdn_fused; }
template <class... A> bool can_project(A&&...) { return gdn_project; }
template <class Emit> void launch(sycl::queue& q, const Args&, int, bool, Emit emit) { emit(q.work()); }
}
enum class QualityMode { Lossless, Balanced, Speed };
inline int dispatch_m(int) { return 8; }
struct DevWeight { uint32_t type = 0; uint8_t* ptr = nullptr; int N = 0; };
struct TPAllReduce {
    static constexpr int DIAG_OTHER = 0;
    int tp = 1;
    size_t p2p_cap = 0;
    template <class F> void run_parallel(F f) { for (int r = 0; r < tp; ++r) f(r); }
    template <class... A> void allreduce_p2p_rank_custom(int, sycl::queue& q, A&&...) { q.work(); }
    template <class... A> float* allreduce_p2p_rank(int, sycl::queue& q, A&&...) { q.work(); return nullptr; }
    template <class... A> void sum_overwrite_rank(int, sycl::queue& q, A&&...) { q.work(); }
};
struct Graph {
    struct DenseWeight : DevWeight { bool dense_dpas_repacked = false; };
    enum class GdnStackMode { None, QkvZAlphaBeta, ZAlphaBeta };
    enum class MoeReader { Raw, Kquant, Iq3, Iq12 };
    struct MoeLayout { MoeReader gu = MoeReader::Raw, down = MoeReader::Raw; };
    struct IqGrids { uint32_t iq3s[1], iq3xxs[1], iq2s[1], iq2xs[1], iq2xxs[1], iq1m[1]; };
@LAYER@
    struct Partial { int phase = 0; void flip() {} float* cur() { return nullptr; } };
    struct RankState {
        std::vector<LayerShard> layers;
        float *d_x{}, *d_norm{}, *d_partial{}, *d_qfull{}, *d_q{}, *d_qgate{}, *d_k{}, *d_v{}, *d_attn{}, *d_qkv{}, *d_z{},
            *d_alpha_raw{}, *d_beta_raw{}, *d_beta{}, *d_g{}, *d_gdn_q{}, *d_gdn_k{}, *d_gdn_v{}, *d_gdn_out{},
            *d_gdn_norm{}, *d_gate{}, *d_up{}, *d_act{}, *d_shexp_out{}, *d_router_logits{}, *d_exp_wts{}, *d_moe_act{},
            *d_mrope_cs_sn{};
        uint32_t* qk_arrive{};
        int32_t *d_exp_ids{}, *d_mrope_pos{};
        int gqa_splitk_ws = 0;
        IqGrids* iq_grids{};
        Partial p2p_partial;
    };
    struct {
        int n_embd = 4, head_dim = 4, rope_dim = 4, expert_count = 8, expert_used_count = 2, expert_ff_len = 4;
        float rms_eps = 0, rope_theta = 1, expert_weights_scale = 2;
    } cfg;
    struct Dev { sycl::queue q; };
    std::vector<Dev> devs;
    std::vector<RankState> ranks;
    TPAllReduce allreduce;
    ProfAccum* active_prof_ = nullptr;
    int tp, n_trunk = 0, cur_pos = 0, S = 128, H_k = 1, H_v = 1, hv_local = 1, h_local = 1, kv_local = 1, ff_local = 4,
        exp_local = 8, qk_dim = 4, v_dim_loc = 4, conv_dim_loc = 4, mrope_ = 0, mrope_layout_ = 0, prefill_chunk_ = 256;
    bool q8_kv = false, prism_active = false, gdn_zerocopy_verify = true, moe_dpas_enabled = true, tp_p2p_on = false,
         fuse_p2p_norm_ = false, fuse_p2p_add_ = true, gdn_slm_prefill_enabled = true;
    QualityMode quality_mode = QualityMode::Balanced;
    float store[512]{}, partial[512]{};   // buffers are never read, only compared; sized for M=20*n_embd=80
    uint32_t arrive = 0;
    IqGrids grids{};

    Graph(int n, std::vector<LayerShard> layers) : devs(size_t(n)), ranks(size_t(n)), tp(n), n_trunk(int(layers.size())) {
        allreduce.tp = n;
        for (auto& rk : ranks) {
            rk.layers = layers;
            rk.d_x = store; rk.d_shexp_out = store + 256; rk.d_partial = partial;
            rk.d_norm = store + 96; rk.d_exp_wts = store + 192; rk.d_moe_act = store + 224;
            rk.d_exp_ids = reinterpret_cast<int32_t*>(partial + 256);
            rk.qk_arrive = &arrive; rk.iq_grids = &grids;
        }
    }
    size_t gdn_conv_bytes() const { return 4; }
    size_t gdn_ssm_bytes() const { return 4; }
    void invalidate_rotation(RankState&) const {}
    static constexpr uint32_t GGML_Q6_K_P = 1014, GGML_IQ1_S = 19;
    static bool mixed_gate_up(const LayerShard&) noexcept { return false; }   // no layer here mixes gate and up types
    struct DensePfSplit { void clear() noexcept {} };
    struct DensePfOut { const DevWeight& w; float* y; int n; };
    bool dense_pf_team_active(int) const noexcept { return false; }
    bool launch_dense_pf_team(sycl::queue&, DensePfSplit&, std::initializer_list<DensePfOut>, const float*, int, int, bool = false, bool = false) const { return false; }
    template <class... A> bool launch_ptq1_attention_336(A&&...) { return false; }
    template <class... A> bool launch_ptq1_gate_up_swiglu(A&&...) { return false; }
    template <class... A> bool launch_gdn_xmx_prefill(A&&...) { return false; }
    template <class... A> bool launch_moe_expert_major(A&&...) const { return false; }
    bool gdn_xmx_active() const { return false; }
    template <class... A> bool can_reuse_xmx_split(A&&...) const { return false; }
    template <class... A> void launch_dense_gemm(sycl::queue& q, A&&...) { q.work(); }
    template <class... A> void launch_prism_gemm(sycl::queue& q, RankState&, A&&...) { q.work(); }
    template <class... A> void add_lora(A&&...) const noexcept {}
@GDN@
@ROUTED@
    std::vector<int32_t> trunk(int M, bool dc_gdn) {
        const int q_dim_loc = h_local * cfg.head_dim, kv_dim_loc = kv_local * cfg.head_dim, rope_pos0 = 0, mrope_next = 0;
        const float attn_scale = 1.0f;
        const size_t x_elems = size_t(M) * cfg.n_embd;
        const bool rope3d = false, mrope_planned = false;
        std::vector<int32_t> pic_clean;
@TRUNK@
};
using Reader = Graph::MoeReader;
Graph::LayerShard layer(bool recurrent, bool moe, Graph::MoeLayout layout = {}, bool shexp = true) {
    Graph::LayerShard l;
    l.is_recurrent = recurrent;
    l.is_moe = moe;
    l.moe_layout = layout;
    l.has_shexp = moe && shexp;
    l.shexp_ff_local = 4;
    l.fused_moe_gu = true;
    return l;
}
using Labels = std::set<std::string>;
// Spans tile rank 0's whole timeline: no kernel is missed and none is counted twice.
Labels tiled(const ProfAccum& prof, const sycl::queue& q) {
    auto spans = prof.spans;
    std::stable_sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) { return a.begin < b.begin; });
    double at = 0, first_gu = -1, first_down = -1;
    Labels labels;
    for (const auto& s : spans) {
        CHECK(s.begin == at && s.end > s.begin);
        at = s.end;
        labels.insert(s.label);
        if (s.label == "moe_gu" && first_gu < 0) first_gu = s.begin;
        if (s.label == "moe_down" && first_down < 0) first_down = s.begin;
    }
    if (first_gu >= 0 && first_down >= 0) CHECK(first_gu < first_down);
    CHECK(at == q.now);
    return labels;
}
Labels run(int tp, std::vector<Graph::LayerShard> layers, int M = 1, bool verify = false) {
    // Off: the same kernels, no barrier, and no sycl::event beyond the two inert outer spans per layer that were there.
    Graph off(tp, layers);
    sycl::event::defaults = 0;
    off.trunk(M, verify);
    int raw_down = 0;   // the packed-down double itself returns one default gate-up event per chunk
    for (const auto& l : layers)
        if (l.is_moe && l.moe_layout.down != Reader::Raw && l.moe_layout.gu == Reader::Raw) raw_down += (M + 7) / 8;
    CHECK(sycl::event::defaults == tp * (int(layers.size()) * (tp == 1 ? 2 : 4) + raw_down));
    for (const auto& d : off.devs) CHECK(d.q.barriers == 0);

    Graph on(tp, layers);
    ProfAccum prof;
    on.active_prof_ = &prof;
    on.trunk(M, verify);
    for (int r = 0; r < tp; ++r) CHECK(on.devs[size_t(r)].q.kernels == off.devs[size_t(r)].q.kernels);
    if (tp > 1) CHECK(on.devs[1].q.barriers == 0);                  // rank 0 records, its peers pay nothing
    auto labels = tiled(prof, on.devs[0].q);
    CHECK((labels.erase("tp_allreduce") == 1) == (tp > 1));
    return labels;
}
}
int main() {
    using namespace b70;
    for (int tp : {1, 2}) for (int M : {1, 8, 20}) {
        CHECK((run(tp, {layer(false, false)}, M) == Labels{"attn", "ffn"}));   // dense layers keep their two buckets
        for (bool verify : {false, true}) {
            gdn_fused = gdn_project = true;
            CHECK((run(tp, {layer(true, false)}, M, verify) == Labels{"gdn_qkv_z", "gdn_core", "gdn_out", "ffn"}));
            gdn_project = false;
            CHECK((run(tp, {layer(true, false)}, M, verify) ==
                   Labels{"gdn_qkv_z", "gdn_alpha_beta", "gdn_core", "gdn_out", "ffn"}));
            gdn_fused = false;
            CHECK((run(tp, {layer(true, false)}, M, verify) ==
                   Labels{"gdn_qkv_z", "gdn_alpha_beta", "gdn_core", "gdn_norm", "gdn_out", "ffn"}));
        }
        const Labels base{"attn", "moe_router", "moe_route"};
        auto with = [&](Labels more) { more.insert(base.begin(), base.end()); return more; };
        CHECK((run(tp, {layer(false, true, {}, false)}, M) == with({"moe_gu_down"})));
        CHECK((run(tp, {layer(false, true)}, M) ==
               with({"moe_gu_down", "moe_shexp_gu", "moe_shexp_down", "moe_shexp_gate"})));
        for (Graph::MoeLayout packed : {Graph::MoeLayout{Reader::Kquant, Reader::Kquant}, {Reader::Iq3, Reader::Iq3},
                                        {Reader::Raw, Reader::Iq3}, {Reader::Iq12, Reader::Iq12},
                                        {Reader::Raw, Reader::Iq12}, {Reader::Iq3, Reader::Iq12}})
            CHECK((run(tp, {layer(false, true, packed, false)}, M) == with({"moe_gu", "moe_down"})));
        gdn_fused = gdn_project = true;
        CHECK((run(tp, {layer(true, true, {Reader::Kquant, Reader::Kquant}), layer(false, false), layer(true, true)}, M) ==
               Labels{"gdn_qkv_z", "gdn_core", "gdn_out", "moe_router", "moe_route", "moe_gu", "moe_down", "moe_gu_down",
                      "moe_shexp_gu", "moe_shexp_down", "moe_shexp_gate", "attn", "ffn"}));
    }
    // A replay runs inside decode_step_mtp's mtp_gdn_commit span.
    for (bool fused : {true, false}) {
        gdn_fused = fused;
        Graph g(1, {layer(true, false)});
        ProfAccum prof;
        g.active_prof_ = &prof;
        g.run_gdn(0, g.ranks[0].layers[0], nullptr, 2, Graph::GdnPass::Replay);
        CHECK(prof.spans.empty() && g.devs[0].q.barriers == 0 && g.devs[0].q.kernels > 0);
    }
}
"""

# ---- A2 (CLI): the real dump helper on engines with, without and with an unsupported graph -------------------------
DUMP_MAIN = CHECK + r"""
#include <filesystem>
#include <fstream>
#include "qwen35_tap.hpp"
struct Base { virtual ~Base() = default; };
struct Other final : Base {};
struct Tapped final : Base, b70::Qwen35TapInterface {
    bool hidden_ok = true, logits_ok = true;
    bool copy_last_hidden_state(float* p, size_t n) override { std::fill_n(p, n, 1.5f); return hidden_ok; }
    bool copy_last_logits(float* p, size_t n) override {
        for (size_t i = 0; i < n; ++i) p[i] = float(i) - 0.25f;
        return logits_ok;
    }
    void set_hidden_state_sink(std::vector<float>*) override {}
    size_t tap_hidden_size() const override { return 3; }
    size_t tap_vocab_size() const override { return 5; }
};
struct NoGraph {};
struct Engine { std::unique_ptr<Base> graph; };
@HELPER@
int main(int, char** argv) {
    const std::string dir = argv[1], l = dir + "/logits.f32", h = dir + "/hidden.f32", bad = dir + "/missing/x.f32";
    NoGraph none;
    Engine other{std::make_unique<Other>()}, empty{};
    CHECK(dump_prompt_tap(none, "", "") && dump_prompt_tap(other, "", "") && dump_prompt_tap(empty, "", ""));
    CHECK(!dump_prompt_tap(none, l, "") && !dump_prompt_tap(other, "", h) && !dump_prompt_tap(empty, l, h));
    auto owned = std::make_unique<Tapped>();
    Tapped& tap = *owned;
    Engine eng{std::move(owned)};
    tap.logits_ok = false; CHECK(!dump_prompt_tap(eng, l, ""));
    tap.logits_ok = true; tap.hidden_ok = false; CHECK(!dump_prompt_tap(eng, "", h));
    CHECK(!std::ifstream(l).good() && !std::ifstream(h).good());   // a refused copy leaves no file
    tap.hidden_ok = true;
    const bool has_dev_full = std::ofstream("/dev/full", std::ios::binary).is_open();
    CHECK(!dump_prompt_tap(eng, bad, "") && !dump_prompt_tap(eng, "", bad));
    if (has_dev_full) CHECK(!dump_prompt_tap(eng, "", "/dev/full"));
    CHECK(paths_refer_to_same_target(l, dir + "/./logits.f32"));
    CHECK(!paths_refer_to_same_target(l, h));
    CHECK(dump_prompt_tap(eng, l, h));
}
"""


def programs():
    shape = section(GRAPH, "        if (out_w_ti != nullptr &&", "        for (int r = 0; r < tp; ++r) {")
    tap = section(GRAPH, "    // ---- Qwen35TapInterface", "    void launch_routed_ffn(")
    heads = (("@TRUNK_HEAD@", "    std::vector<int32_t> run_trunk("), ("@RESET_HEAD@", "    void reset() override {"),
             ("@PREFILL_HEAD@", "    int32_t prefill_tokens("))
    tap_main = TAP_MAIN.replace("@METHODS@", tap)
    for mark, signature in heads:
        tap_main = tap_main.replace(mark, first_statement(signature))
    prof = (PROF_MAIN
            .replace("@SPAN@", section(MTP, "struct Qwen35ProfSpan {", "struct Qwen35MtpTargetInfo {"))
            .replace("@LAYER@", section(GRAPH, "    struct LayerShard {", "    struct RankState {"))
            .replace("@GDN@", section(GRAPH, "    // Consecutive spans that split one layer half",
                                      "    bool gdn_xmx_active()")
                     # Load-time warmup runs the whole graph, so it isn't part of this span test.
                     .replace(method("    void warmup_prefill_kernels() {"), ""))
            .replace("@ROUTED@", section(GRAPH, "    void launch_routed_ffn(", "    // The 64-layer trunk on rows"))
            .replace("@TRUNK@", section(GRAPH, "        // Attention / GDN half of layer l on rank r",
                                        "    // ---- Wave-12C: official")))
    helper = section(ENGINE, "// --dump-logits / --dump-hidden files:", "#ifdef ARCANE_DYNAMIC_PACKS\n// The DSO owns")
    tap_only = '#include "qwen35_tap.hpp"\nint main() { return sizeof(b70::Qwen35TapInterface) == 0; }\n'
    tap_flags = [*STRICT, "-Wnon-virtual-dtor", f"-I{MODELS}"]
    return {
        "tap-header": (tap_only, tap_flags),
        "shape": (SHAPE.replace("@CHECK@", shape), STRICT),
        "tap": (tap_main, tap_flags),
        "prof": (prof, STRICT),
        "dump": (DUMP_MAIN.replace("@HELPER@", helper), tap_flags),
        "engine-cli": (host_source(), ["-std=c++20", "-DB70_SHARED_HOST_ONLY", *include_flags(), f"-I{ARCANE / 'src'}",
                                       f"-I{ARCANE / 'tools'}"]),
    }


class Stage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)

        def build(item):
            name, (source, flags) = item
            return name, subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(cls.dir / name)], input=source,
                                        text=True, capture_output=True)
        with ThreadPoolExecutor(4) as pool:
            cls.builds = dict(pool.map(build, programs().items()))

    def run_program(self, name, *args, code=0):
        self.assertEqual(self.builds[name].returncode, 0, self.builds[name].stderr)
        proc = subprocess.run([str(self.dir / name), *args], capture_output=True, text=True, timeout=30, env={})
        self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
        return proc

    # ---- A1
    def test_output_weight_shape(self):
        self.run_program("shape")
        self.assertLess(GRAPH.index("if (out_w_ti != nullptr &&"), GRAPH.index("ranks[r].tok_embd = devs[r].upload_weight("))

    # ---- A2
    def test_tap_header_is_small_and_host_only(self):
        text = TAP.read_text(encoding="utf-8")
        self.assertLess(len(text.splitlines()), 120)
        self.assertEqual(re.findall(r"#\s*include\s*(\S+)", text),
                         ["<cstddef>", "<cstdint>", "<stdexcept>", "<string>", "<vector>"])
        self.run_program("tap-header")

    def test_tap_reads_only_the_live_row(self):
        self.run_program("tap")
        self.assertIn("class Qwen35Graph final : public ModelGraph, public Qwen35TapInterface, public Qwen35AudioInterface,\n"
                      "                          public Qwen35TtsInterface, public Qwen35DuplexInterface {", GRAPH)
        fc = method("    int32_t forward_chunk(")
        self.assertLess(fc.index("hidden_sink_->reserve("), fc.index("run_trunk("))

    def test_tap_is_cleared_first(self):
        clear = "last_hidden_valid_ = last_logits_valid_ = false;"
        for signature in ("    void reset() override {", "    std::vector<int32_t> run_trunk(",
                          "    int32_t prefill_tokens(", "    int32_t forward_chunk("):
            with self.subTest(signature=signature.strip()):
                self.assertTrue(first_statement(signature).startswith(clear))

    def test_extracted_methods_are_untouched(self):
        # test_qwen35_vmm_kv_cpu.py compiles these two against a graph without the tap members.
        for signature in ("    void decode_step_mtp(", "    void hc_before_restore("):
            with self.subTest(signature=signature.strip()):
                self.assertIsNone(re.search(r"last_(hidden|logits)_valid_|hidden_sink_|publish_tap|leaf", method(signature)))

    def test_dump_helper(self):
        proc = self.run_program("dump", str(self.dir))
        self.assertEqual(struct.unpack("=5f", (self.dir / "logits.f32").read_bytes()), (-0.25, 0.75, 1.75, 2.75, 3.75))
        self.assertEqual(struct.unpack("=3f", (self.dir / "hidden.f32").read_bytes()), (1.5, 1.5, 1.5))
        self.assertEqual(proc.stderr.count("need a qwen35 / qwen35moe / minicpmo5_5 / zyxt model"), 3)
        self.assertEqual(proc.stderr.count("cannot write"), 3)
        self.assertEqual(proc.stderr.count("for the last prompt row"), 2)

    def test_dump_flags(self):
        def cli(*args, code):
            return self.run_program("engine-cli", "--model", "fake.gguf", *args, code=code)
        out = str(self.dir / "cli.f32")
        run = ("--tokens", "7", "--gen", "4")
        self.assertIn("DECODE  4 tok", cli(*run, code=0).stdout)
        for flag in ("--dump-logits", "--dump-hidden"):
            with self.subTest(flag=flag):
                # The stand-in engine has no graph: the run stops after the prompt, before any decode output.
                proc = cli(*run, flag, out, code=1)
                self.assertIn("need a qwen35 / qwen35moe / minicpmo5_5 / zyxt model", proc.stderr)
                self.assertNotIn("DECODE", proc.stdout)
                for bad in ((flag,), (flag, ""), (flag, "--gen", "4")):
                    self.assertIn(f"{flag} needs a path", cli(*bad, code=2).stderr)
                for mode in (("--serve",), ("--wide-bench", "2"), ("--tokenize-only",)):
                    self.assertIn("need a single prompt run", cli(*mode, flag, out, code=2).stderr)
                self.assertIn(f"[{flag} <path>]", cli("--help", code=0).stdout)
        self.assertIn("different files", cli("--dump-logits", out, "--dump-hidden", out, code=2).stderr)
        alias = str(self.dir / "." / "cli.f32")
        self.assertIn("different files", cli("--dump-logits", out, "--dump-hidden", alias, code=2).stderr)
        model_file = self.dir / "model.gguf"
        model_file.write_bytes(b"GGUF")
        model_alias = str(self.dir / "." / "model.gguf")
        for flag in ("--dump-logits", "--dump-hidden"):
            p = self.run_program("engine-cli", "--model", str(model_file), flag, model_alias, code=2)
            self.assertIn("must not overwrite --model", p.stderr)
        self.assertEqual(model_file.read_bytes(), b"GGUF")
        self.assertFalse(Path(out).exists())

    def test_dump_runs_between_prefill_and_decode(self):
        body = section(ENGINE, "auto run_loaded = ", 'std::printf("TOKENS ')
        call = body.index("if (!dump_prompt_tap(eng, dump_logits_path, dump_hidden_path)) return 1;")
        self.assertLess(body.index("eng.prefill(prompt)"), call)
        self.assertLess(body.index("auto t1 ="), call)      # outside both timed intervals
        self.assertLess(call, body.index("auto t2 ="))
        self.assertLess(call, body.index("eng.decode_step_mtp("))

    # ---- A3
    def test_profiler_spans_tile_the_trunk(self):
        self.run_program("prof")
        self.assertNotIn('"gdn_step"', GRAPH)


if __name__ == "__main__":
    unittest.main()
