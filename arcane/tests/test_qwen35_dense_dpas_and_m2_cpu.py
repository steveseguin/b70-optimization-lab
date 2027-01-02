#!/usr/bin/env python3
"""CPU tests of qwen35_graph.hpp: the dense DPAS layout policy, the fused ssm_beta_alpha.weight, shape checks of the trunk,
launch limits of the config, MoE layers with two gate/up types, the repack scratch, and the --ctx clamp warning.

The code under test is cut out of the production headers and compiled with g++ against small SYCL / device mocks. No GPU.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GRAPH = (ARCANE / "src/models/qwen35_graph.hpp").read_text(encoding="utf-8")
MTP = (ARCANE / "src/models/qwen35_mtp.hpp").read_text(encoding="utf-8")
DPAS = (ARCANE / "include/kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp").read_text(encoding="utf-8")
GGUF = (ARCANE / "include/loaders/gguf.hpp").read_text(encoding="utf-8")
CXX = os.environ.get("CXX_HOST", "g++")


def block(src: str, signature: str) -> str:
    """The text from `signature` (exactly one match) to the brace that closes its body (a `{}` default argument is not one)."""
    if src.count(signature) != 1:
        raise AssertionError(f"{signature!r} found {src.count(signature)} times")
    start = src.index(signature)
    depth = parens = 0
    for m in re.compile(r'//[^\n]*|"(?:\\.|[^"\\])*"|[{}()]').finditer(src, start):
        if depth == 0 and m[0] in "()":
            parens += 1 if m[0] == "(" else -1
        elif depth == 0 and parens:
            continue
        elif m[0] == "{":
            depth += 1
        elif m[0] == "}":
            depth -= 1
            if depth == 0:
                return src[start:m.end()]
    raise AssertionError(f"no closing brace for {signature!r}")


def norm(src: str) -> str:
    return re.sub(r"\s+", " ", src)


PRELUDE = r"""
#define B70_SHARED_HOST_ONLY 1
#include "ggml_types.hpp"
#include "kernel_plan_types.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
namespace sycl { struct event {}; struct queue { bool is_in_order() const { return true; } void wait_and_throw() {} }; }
namespace b70 {
struct MappedFile {};
@TENSOR_INFO@;
@MATCH_DIMS@
template <class F> std::string error_of(F&& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}
inline bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
"""

DPAS_CODE = r"""
using ProfEmitFn = void (*)(const sycl::event&);
int g_launches = 0;
namespace dense_kquant_iq4xs_dpas {
@BLOCK_BYTES@
@ELIGIBLE@
@LAUNCH_CFG@;
@SELECT_CFG@
template <int RC, int N_TILES, int WG_N, int WG_K, int MT_M, bool BOUNDED = false>
sycl::event launch_dense_dpas_slice(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, const float*, bool) {
    ++g_launches;
    return {};
}
template <int RC>
sycl::event dispatch_cfg_rc(sycl::queue&, uint32_t, const uint8_t*, const float*, float*, int, int, int, LaunchCfg, const float*, bool) {
    ++g_launches;
    return {};
}
@LAUNCH_M8@
}
@POLICY@
namespace dp = qwen35_dense_dpas;
"""

POLICY_MAIN = r"""
// What the real launcher submits.
int counted(uint32_t type, int K, int N, int M, const DenseDpasPlan& plan) {
    alignas(64) static uint8_t w[64]; alignas(64) static float x[16], y[16];
    sycl::queue q;
    g_launches = 0;
    // Only the mocks see the out-of-range pointers it derives from x and y.
    CHECK(dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(q, type, w, x, y, N, K, M, nullptr, false, nullptr, 0, plan));
    return g_launches;
}
}
int main() {
    using namespace b70;
    const DenseDpasPlan on{}, no_mt{false, true, false}, no_tail{true, false, false}, verify{true, true, true};
    for (uint32_t type : {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ4_XS})
        for (int K : {256, 1024, 2048, 2560, 3072, 4096, 5120, 6144, 9216, 12288})
            for (int N : {16, 256, 1024, 2048, 2560, 4096, 5120, 8192, 24576, 248320})
                for (int M : {1, 4, 8, 15, 16, 17, 23, 24, 31, 32, 48, 63, 255, 256, 257, 512, 768})
                    for (const auto& p : {on, no_mt, no_tail, verify})
                        CHECK(dp::proj_launches_per_chunk(type, K, N, M, p) == counted(type, K, N, M, p));

    struct Case { uint32_t type; int K, N, at256; };
    const Case cases[] = {
        // Qwen3.5-4B, n_embd 2560
        {GGML_Q4_K, 2560, 18432, 32}, {GGML_Q4_K, 2560, 8192, 32}, {GGML_Q5_K, 2560, 8192, 32}, {GGML_Q4_K, 2560, 4096, 32},
        {GGML_Q4_K, 2560, 1024, 1}, {GGML_Q6_K, 2560, 8192, 1}, {GGML_Q5_K, 4096, 2560, 32}, {GGML_Q4_K, 9216, 2560, 1},
        // Qwen3.5-9B and Ajax-9B, n_embd 4096
        {GGML_Q4_K, 4096, 24576, 32}, {GGML_Q5_K, 4096, 8192, 32}, {GGML_IQ4_XS, 4096, 8192, 32}, {GGML_Q4_K, 4096, 4096, 32},
        {GGML_Q4_K, 4096, 1024, 32}, {GGML_Q6_K, 4096, 1024, 32}, {GGML_Q6_K, 4096, 4096, 1}, {GGML_Q4_K, 12288, 4096, 1},
        // Qwen3.5-27B, n_embd 5120
        {GGML_Q4_K, 5120, 34816, 1}, {GGML_Q4_K, 5120, 12288, 1}, {GGML_Q5_K, 5120, 10240, 1}, {GGML_Q4_K, 5120, 2048, 1},
        {GGML_Q6_K, 6144, 5120, 1}, {GGML_Q4_K, 17408, 5120, 1},
    };
    for (const auto& c : cases) {
        const int a = dp::proj_launches_per_chunk(c.type, c.K, c.N, 256), b = dp::proj_launches_per_chunk(c.type, c.K, c.N, 512);
        CHECK(a == c.at256);
        CHECK(b == (c.at256 == 1 ? 1 : 64));
        CHECK(dp::has_prefill_mt(c.type, c.K, c.N) == (a <= 2 && b <= 2));
        CHECK(!dp::has_prefill_mt(c.type, c.K, c.N, no_mt));   // B70_DENSE_DPAS_PREFILL_MT=0
    }
    // Fail closed on what the reader cannot take.
    CHECK(!dp::has_prefill_mt(GGML_Q8_0, 5120, 5120) && !dp::has_prefill_mt(GGML_Q6_K_P, 5120, 5120));
    CHECK(!dp::has_prefill_mt(GGML_Q4_K, 5000, 5120) && !dp::has_prefill_mt(GGML_Q4_K, 5120, 5121));
    CHECK(!dp::has_prefill_mt(GGML_Q4_K, 0, 5120) && !dp::has_prefill_mt(GGML_Q4_K, 5120, 0));
    CHECK(dp::proj_launches_per_chunk(GGML_Q4_K, 5120, 5120, 0) == 0);

    using Mode = dp::Mode;
    CHECK(dp::parse_mode(nullptr) == Mode::Auto && dp::parse_mode("") == Mode::Auto && dp::parse_mode("auto") == Mode::Auto);
    CHECK(dp::parse_mode("0") == Mode::Off && dp::parse_mode("1") == Mode::Force);
}
"""

# The layout members of Qwen35Graph, with conversions that only move the flags.
LAYOUT_GRAPH = r"""
struct DevWeight {
    uint8_t* ptr = nullptr; uint32_t type = 0; int K = 0, N = 0, n_experts = 1; size_t row_bytes = 0, expert_bytes = 0, nbytes = 0;
};
enum class QualityMode { Lossless, Balanced, Speed };
namespace q8p_dpas { inline bool can_launch_q8p_dpas_m8(sycl::queue&, uint32_t, const void*, const void*, const void*, int, int, int) { return false; } }
@MIXED_HOST@
}
struct Graph {
    struct DenseWeight : DevWeight { using DevWeight::operator=; bool dense_dpas_repacked = false; };
    enum class GdnStackMode { None, QkvZAlphaBeta, ZAlphaBeta };
    enum class MoeReader { Raw, Kquant, Iq3, Iq12 };
    struct MoeLayout { MoeReader gu = MoeReader::Raw, down = MoeReader::Raw; };
    struct LayerShard {
        bool is_moe = false, fused_moe_gu = false, wo_lossless_planar = false, shexp_down_lossless_planar = false;
        DenseWeight wq, wk, wv, wo, wqkv, wgate_attn, w_ssm_alpha, w_ssm_beta, w_gdn_stacked, ssm_out, wgu, wgate, wup, wdown;
        DenseWeight w_router, w_gate_shexp, w_up_shexp, w_down_shexp;
        DevWeight w_gate_exps, w_up_exps, w_down_exps;
        MoeLayout moe_layout;
        GdnStackMode gdn_stack_mode = GdnStackMode::None;
        @IN_GDN_STACK@
    };
    struct RankState { DevWeight tok_embd; DenseWeight lm_head; bool uses_quality_dpas = false; float *d_norm = nullptr, *d_x = nullptr; std::vector<LayerShard> layers; };
    struct Dev { sycl::queue q; };
    struct { template <class F> void run_parallel(F&& f) { f(0); } } allreduce;
    int tp = 1;
    std::vector<Dev> devs{1};
    std::vector<RankState> ranks{1};
    bool has_moe = false, moe_dpas_enabled = true, q8p_dpas_enabled = true, wo_layout_pending = false, dense_dpas_valid = true;
    QualityMode quality_mode = QualityMode::Lossless;
    qwen35_dense_dpas::Mode dense_dpas_mode;
    bool dense_dpas_enabled = dense_dpas_mode != qwen35_dense_dpas::Mode::Off;
    bool trunk_dense_dpas_enabled = dense_dpas_enabled;
    bool dense_dpas_forced = dense_dpas_mode == qwen35_dense_dpas::Mode::Force;
    DenseDpasPlan dense_dpas_prefill_plan{};
    bool lm_head_dense_dpas = true;
    explicit Graph(const char* env) : dense_dpas_mode(qwen35_dense_dpas::parse_mode(env)) {}

    MoeLayout eligible_moe_layout(int, const LayerShard& lw) const {
        return mixed_gate_up(lw) ? MoeLayout{} : MoeLayout{MoeReader::Kquant, MoeReader::Kquant};
    }
    void prepare_iq_grids() {}
    void release_iq_grids(int) {}
    static void convert_moe_bank(sycl::queue&, DevWeight&, MoeReader, bool) {}
    static void set_dense_layout(sycl::queue&, DenseWeight& w, bool pack) {
        if (pack ? !is_dense_dpas_eligible(w) : !w.dense_dpas_repacked) return;
        CHECK(w.dense_dpas_repacked != pack);
        w.dense_dpas_repacked = pack;
    }
    // Same early returns as production.
    bool set_planar_wo_layout(sycl::queue&, RankState&, DenseWeight& w, bool pack) const {
        const bool from_raw = w.type == GGML_Q6_K && !w.dense_dpas_repacked;
        if (!from_raw && w.dense_dpas_repacked == pack) return false;
        w.type = pack ? GGML_Q6_K : GGML_Q6_K_P;
        w.dense_dpas_repacked = pack;
        return true;
    }
@MEMBERS@

    static DenseWeight weight(uint32_t type, int K, int N) {
        alignas(64) static uint8_t bytes[64];
        DenseWeight w;
        w.ptr = bytes, w.type = type, w.K = K, w.N = N;
        w.row_bytes = ggml_row_bytes(type, K), w.nbytes = w.expert_bytes = w.row_bytes * size_t(N);
        return w;
    }
    void set_mode(QualityMode m) { set_weight_quality_layout(m); quality_mode = m; }
    std::vector<bool> packed() {
        std::vector<bool> v{ranks[0].lm_head.dense_dpas_repacked};
        for (auto& lw : ranks[0].layers) for (auto* w : trunk_projections(lw)) v.push_back(w->dense_dpas_repacked);
        return v;
    }
};
// One GDN and one attention layer.
Graph model(const char* env, int E, int ff, int q_dim, int v_dim, int conv) {
    Graph g(env);
    auto W = Graph::weight;
    auto& rk = g.ranks[0];
    static uint8_t other[64];
    rk.lm_head = W(GGML_Q6_K, E, 248320);
    rk.tok_embd = W(GGML_Q4_K, E, 248320);
    rk.tok_embd.ptr = other;
    rk.layers.resize(2);
    auto& a = rk.layers[0];
    a.wqkv = W(GGML_Q5_K, E, conv), a.wgate_attn = W(GGML_Q4_K, E, v_dim), a.ssm_out = W(GGML_Q4_K, v_dim, E);
    a.w_ssm_alpha = W(GGML_Q4_K, E, 32), a.w_ssm_beta = W(GGML_Q4_K, E, 32);
    a.wgu = W(GGML_Q4_K, E, 2 * ff), a.wdown = W(GGML_Q4_K, ff, E);
    auto& b = rk.layers[1];
    b.wq = W(GGML_Q4_K, E, 2 * q_dim), b.wk = b.wv = W(GGML_Q4_K, E, 1024), b.wo = W(GGML_Q4_K, q_dim, E);
    b.wgu = a.wgu, b.wdown = a.wdown;
    g.choose_dense_dpas_head();
    return g;
}
}
using namespace b70;
int main() {
    for (const char* env : {(const char*)nullptr, "auto", "0", "1"}) {
        const bool autom = !env || !std::strcmp(env, "auto"), force = env && !std::strcmp(env, "1");
        struct M { Graph g; int kind; };
        M models[] = {{model(env, 2560, 9216, 4096, 4096, 8192), 4}, {model(env, 4096, 12288, 4096, 4096, 8192), 9},
                      {model(env, 5120, 17408, 6144, 6144, 10240), 27}};
        for (auto& [g, kind] : models) {
            const auto raw = g.packed();
            CHECK(std::none_of(raw.begin(), raw.end(), [](bool b) { return b; }));
            g.set_mode(QualityMode::Balanced);
            const auto balanced = g.packed();
            auto &a = g.ranks[0].layers[0], &b = g.ranks[0].layers[1];
            const bool large = force || (autom && kind == 27);   // K > 4096 everywhere
            CHECK(a.wqkv.dense_dpas_repacked == large && a.wgate_attn.dense_dpas_repacked == large);
            CHECK(a.wgu.dense_dpas_repacked == large && b.wq.dense_dpas_repacked == large && b.wo.dense_dpas_repacked == large);
            // 4B: k alone would qualify, but it shares a prefill team with q. v has its own launch.
            CHECK(b.wk.dense_dpas_repacked == large);
            CHECK(b.wv.dense_dpas_repacked == (large || (autom && kind == 4)));
            CHECK(a.wdown.dense_dpas_repacked == (force || autom));   // K = n_ff > 4096
            CHECK(!a.w_ssm_alpha.dense_dpas_repacked && !a.w_ssm_beta.dense_dpas_repacked);
            CHECK(g.ranks[0].lm_head.dense_dpas_repacked == large);
            g.set_mode(QualityMode::Speed);
            CHECK(g.packed() == balanced);
            g.set_mode(QualityMode::Lossless);
            CHECK(g.packed() == raw && !g.ranks[0].uses_quality_dpas);
            g.set_mode(QualityMode::Balanced);
            CHECK(g.packed() == balanced);
        }
    }
    // attn_output in Q6_K: planar in Lossless. K = 4096, N = 2560 stays planar in every mode unless forced; 6144 packs.
    for (const char* env : {(const char*)nullptr, "1"})
        for (const int K : {4096, 6144}) {
            Graph g(env);
            g.ranks[0].layers.resize(1);
            auto& lw = g.ranks[0].layers[0];
            lw.wo = Graph::weight(GGML_Q6_K, K, 2560);
            lw.wo.type = GGML_Q6_K_P;
            lw.wo_lossless_planar = true;
            g.choose_dense_dpas_head();
            const bool packs = env || K == 6144;
            CHECK(g.lm_head_dense_dpas == packs);
            for (int i = 0; i < 2; ++i) {
                g.set_mode(QualityMode::Balanced);
                CHECK(lw.wo.dense_dpas_repacked == packs && lw.wo.type == (packs ? GGML_Q6_K : GGML_Q6_K_P));
                g.set_mode(QualityMode::Lossless);
                CHECK(!lw.wo.dense_dpas_repacked && lw.wo.type == GGML_Q6_K_P);
            }
        }
    // Rows of a stacked GDN allocation are never packed.
    {
        Graph g("1");
        g.ranks[0].layers.resize(1);
        auto& lw = g.ranks[0].layers[0];
        lw.wgate_attn = Graph::weight(GGML_Q4_K, 5120, 6144);
        lw.gdn_stack_mode = Graph::GdnStackMode::ZAlphaBeta;
        g.set_mode(QualityMode::Balanced);
        CHECK(!lw.wgate_attn.dense_dpas_repacked);
    }
    // A mixed MoE layer keeps its banks raw, and marks the rank in quality modes only (hc_key). Fused: w_up_exps is unset.
    for (const bool mixed : {true, false}) {
        Graph g(nullptr);
        g.has_moe = true;
        g.ranks[0].layers.resize(1);
        auto& lw = g.ranks[0].layers[0];
        lw.is_moe = true;
        lw.fused_moe_gu = !mixed;
        lw.w_gate_exps.type = GGML_Q4_K, lw.w_up_exps.type = mixed ? uint32_t(GGML_Q5_K) : 0u, lw.w_down_exps.type = GGML_Q6_K;
        CHECK(Graph::mixed_gate_up(lw) == mixed);
        g.set_mode(QualityMode::Balanced);
        CHECK((lw.moe_layout.down == Graph::MoeReader::Raw) == mixed && g.ranks[0].uses_quality_dpas);
        g.set_mode(QualityMode::Lossless);
        CHECK(!g.ranks[0].uses_quality_dpas && lw.moe_layout.down == Graph::MoeReader::Raw);
    }
}
"""

LOAD_MAIN = r"""
@LOAD@
@MIXED_HOST@
} // namespace qwen35_mixed_gu
struct GGUFFile {
    std::unordered_map<std::string, TensorInfo> t;
    const TensorInfo* find(const std::string& n) const { auto it = t.find(n); return it == t.end() ? nullptr : &it->second; }
};
@FUSED_BA@
TensorInfo tensor(std::string name, uint32_t type, uint32_t n_dims, std::array<uint64_t, 4> ne) {
    TensorInfo t;
    t.name = std::move(name), t.type = type, t.n_dims = n_dims;
    std::copy(ne.begin(), ne.end(), t.ne);
    return t;
}
// The loader's own statements, run against a device that copies rows.
struct Slice { std::vector<float> v; const MappedFile* mf = nullptr; };
struct Dev {
    Slice upload_weight_row_slice(const TensorInfo& ti, int row0, int n, std::vector<uint8_t>&, const MappedFile* mf) {
        const auto* p = reinterpret_cast<const float*>(ti.host_ptr) + size_t(row0) * ti.ne[0];
        return {std::vector<float>(p, p + size_t(n) * ti.ne[0]), mf};
    }
};
void slices(int E, int H_v, int tp) {
    std::vector<float> data(size_t(E) * 2 * H_v);
    for (size_t i = 0; i < data.size(); ++i) data[i] = float(i / E);   // the row number
    auto ba = tensor("blk.0.ssm_beta_alpha.weight", GGML_F32, 4, {uint64_t(E), uint64_t(2 * H_v), 1, 1});
    ba.host_ptr = reinterpret_cast<const uint8_t*>(data.data());
    const TensorInfo* wba_ti = &ba;
    struct { int n_embd; } cfg{E};
    std::vector<Dev> devs(tp);
    std::vector<uint8_t> stage;
    const MappedFile file;
    const int hv_local = H_v / tp;
    for (int r = 0; r < tp; ++r) {
        const MappedFile* mf_r = r == tp - 1 ? &file : nullptr;
        struct { Slice w_ssm_beta, w_ssm_alpha; } lw;
        @BA_UPLOAD@
        CHECK(lw.w_ssm_beta.v.size() == size_t(E) * hv_local && lw.w_ssm_alpha.v.size() == size_t(E) * hv_local);
        for (int i = 0; i < hv_local; ++i) {
            CHECK(lw.w_ssm_beta.v[size_t(i) * E] == float(r * hv_local + i));
            CHECK(lw.w_ssm_alpha.v[size_t(i) * E + E - 1] == float(H_v + r * hv_local + i));
        }
        CHECK(lw.w_ssm_beta.mf == nullptr && lw.w_ssm_alpha.mf == mf_r);
    }
}
}
int main(int argc, char**) {
    using namespace b70;
    for (int tp : {1, 2, 4}) slices(16, 64 / 2, tp);

    using qwen35_load::beta_alpha_rows;
    auto ba = [](uint32_t type, uint32_t nd, std::array<uint64_t, 4> ne) { return tensor("blk.7.ssm_beta_alpha.weight", type, nd, ne); };
    const auto good = ba(GGML_F32, 4, {2048, 64, 1, 1});
    CHECK(beta_alpha_rows(good, 2048, 32, 1, 0).beta == 0 && beta_alpha_rows(good, 2048, 32, 1, 0).alpha == 32);
    CHECK(beta_alpha_rows(good, 2048, 32, 4, 3).beta == 24 && beta_alpha_rows(good, 2048, 32, 4, 3).alpha == 56);
    CHECK(beta_alpha_rows(ba(GGML_F32, 2, {2048, 64, 1, 1}), 2048, 32, 2, 1).alpha == 48);
    for (const auto& bad : {ba(GGML_F32, 4, {2048, 32, 1, 1}), ba(GGML_F32, 4, {64, 2048, 1, 1}), ba(GGML_F32, 4, {2560, 64, 1, 1}),
                            ba(GGML_F32, 4, {2048, 64, 1, 2}), ba(GGML_F32, 4, {2048, 64, 2, 1}), ba(GGML_F32, 1, {2048, 64, 1, 1}),
                            ba(GGML_Q8_0, 4, {2048, 64, 1, 1}), ba(GGML_BF16, 4, {2048, 64, 1, 1})})
        CHECK(has(error_of([&] { beta_alpha_rows(bad, 2048, 32, 1, 0); }), "blk.7.ssm_beta_alpha.weight"));
    CHECK(!error_of([&] { beta_alpha_rows(good, 2048, 32, 3, 0); }).empty());
    CHECK(!error_of([&] { beta_alpha_rows(good, 2048, 32, 2, 2); }).empty());

    // The separate tensors win; the fused one fills in when either is missing.
    GGUFFile g;
    g.t["blk.0.ssm_beta_alpha.weight"] = good;
    CHECK(fused_beta_alpha(g, "blk.0.") && !fused_beta_alpha(g, "blk.1."));
    g.t["blk.0.ssm_alpha.weight"] = good;
    CHECK(fused_beta_alpha(g, "blk.0."));
    g.t["blk.0.ssm_beta.weight"] = good;
    CHECK(!fused_beta_alpha(g, "blk.0."));

    // Trailing singletons pass, anything else does not.
    using qwen35_load::require_dims;
    for (uint32_t nd : {2u, 3u, 4u}) {
        CHECK(q35_match_dims(tensor("w", 0, nd, {2048, 8192, 1, 1}), 2));
        require_dims(tensor("w", 0, nd, {2048, 8192, 1, 1}), 2048, 8192);
    }
    require_dims(tensor("n", 0, 1, {2048, 1, 1, 1}), 2048);
    require_dims(tensor("n", 0, 4, {2048, 1, 1, 1}), 2048);
    CHECK(!q35_match_dims(tensor("w", 0, 4, {2048, 8192, 1, 2}), 2) && !q35_match_dims(tensor("w", 0, 5, {2048, 8192, 1, 1}), 2));
    for (const auto& bad : {tensor("w", 0, 4, {2048, 8192, 1, 2}), tensor("w", 0, 3, {2048, 8192, 2, 1}), tensor("w", 0, 2, {8192, 2048, 1, 1}),
                            tensor("w", 0, 2, {2048, 8191, 1, 1}), tensor("w", 0, 1, {2048, 8192, 1, 1})})
        CHECK(has(error_of([&] { require_dims(bad, 2048, 8192); }), "expected [2048, 8192]"));
    CHECK(!error_of([&] { require_dims(tensor("n", 0, 2, {2048, 2, 1, 1}), 2048); }).empty());

    namespace mg = qwen35_mixed_gu;
    auto bank = [](uint32_t type, std::array<uint64_t, 4> ne = {2048, 512, 256, 1}, uint32_t nd = 3) { return tensor("exps", type, nd, ne); };
    auto pair = [&](const TensorInfo& gate, const TensorInfo& up) { return error_of([&] { mg::require_gate_up_pair(gate, up, 2048, 512, 256, 5); }); };
    static_assert(mg::is_mixed(false, GGML_Q4_K, GGML_Q5_K) && !mg::is_mixed(false, GGML_Q4_K, GGML_Q4_K) && !mg::is_mixed(true, GGML_Q4_K, 0));
    for (uint32_t a : {GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_IQ4_XS})
        for (uint32_t b : {GGML_Q4_K, GGML_Q5_K}) CHECK(pair(bank(a), bank(b)).empty() && pair(bank(b), bank(a)).empty());
    CHECK(pair(bank(GGML_Q4_K, {2048, 512, 256, 1}, 4), bank(GGML_Q5_K)).empty());
    CHECK(pair(bank(GGML_IQ2_XXS), bank(GGML_IQ2_XXS)).empty());   // one type: the existing readers decide
    for (uint32_t t : {GGML_IQ2_XXS, GGML_IQ3_S, GGML_Q5_K_P}) CHECK(has(pair(bank(GGML_Q4_K), bank(t)), "on layer 5"));
    for (const auto& ne : {std::array<uint64_t, 4>{2048, 512, 256, 2}, {2048, 512, 128, 1}, {2048, 256, 256, 1}, {1024, 512, 256, 1}}) {
        CHECK(!pair(bank(GGML_Q4_K, ne, 4), bank(GGML_Q5_K)).empty());
        CHECK(!pair(bank(GGML_Q4_K), bank(GGML_Q5_K, ne, 4)).empty());
    }
    auto down = [&](std::array<uint64_t, 4> ne, uint32_t nd) { return error_of([&] { mg::require_bank(bank(GGML_Q6_K, ne, nd), 512, 2048, 256); }); };
    CHECK(down({512, 2048, 256, 1}, 3).empty() && down({512, 2048, 256, 1}, 4).empty());
    CHECK(!down({2048, 512, 256, 1}, 3).empty() && !down({512, 2048, 256, 2}, 4).empty() && !down({512, 2048, 255, 1}, 3).empty());
    CHECK(!down({512, 2048, 256, 1}, 2).empty());
    // 64-bit sizes are compared whole: 2^32 + 512 is not 512, and 2 * ff does not wrap.
    constexpr int64_t wrap = int64_t(1) << 32;
    for (int i = 0; i < 3; ++i) {
        int64_t d[3] = {512, 2048, 256};
        d[i] += wrap;
        CHECK(!error_of([&] { mg::require_bank(bank(GGML_Q6_K, {512, 2048, 256, 1}), d[0], d[1], d[2]); }).empty());
    }
    const uint64_t big_ff = uint64_t(std::numeric_limits<int>::max());
    mg::require_bank(bank(GGML_Q6_K, {2048, 2 * big_ff, 256, 1}), 2048, int64_t(2) * std::numeric_limits<int>::max(), 256);

    // Launch limits, for every architecture.
    struct Config {
        int n_embd = 2048, n_ff = 0, vocab_size = 248320, n_heads = 16, n_kv_heads = 2, head_dim = 128, rope_dim = 64;
        int ssm_group_count = 16, ssm_time_step_rank = 32, ssm_state_size = 128;
        int expert_count = 256, expert_used_count = 8, expert_ff_len = 512;
    };
    auto limits = [](auto&& change, int ctx = 8192) {
        Config c;
        change(c);
        return error_of([&] { qwen35_load::require_launch_dims(c, ctx, 768); });
    };
    auto dense = [](Config& c) { c.expert_count = c.expert_used_count = c.expert_ff_len = 0, c.n_ff = 17408, c.n_embd = 5120; };
    CHECK(limits([](Config&) {}).empty() && limits(dense).empty());
    for (int hd : {16, 128, 256, 512}) CHECK(limits([&](Config& c) { c.head_dim = hd; c.rope_dim = hd / 2; }).empty());
    for (int hd : {-16, 0, 8, 100, 248, 513, 528, 1024, 1 << 30}) {
        CHECK(has(limits([&](Config& c) { c.head_dim = hd; }), "attention"));
        CHECK(has(limits([&](Config& c) { dense(c), c.head_dim = hd; }), "attention"));
    }
    constexpr int imax = std::numeric_limits<int>::max();
    for (int heads : {0, -1, 1 << 23, 1 << 24, imax}) CHECK(has(limits([&](Config& c) { c.n_heads = heads; }), "attention"));   // 2^23 * 2 * 128 = 2^31
    for (int kv : {0, -2, 17, imax}) CHECK(has(limits([&](Config& c) { c.n_kv_heads = kv; }), "attention"));
    for (int E : {0, -1, 1 << 23, imax}) CHECK(has(limits([&](Config& c) { c.n_embd = E; }), "model"));
    CHECK(has(limits([](Config&) {}, 0), "model") && has(limits([](Config& c) { c.vocab_size = 0; }), "model"));
    for (int big : {0, -1, 1 << 30, imax}) {
        CHECK(has(limits([&](Config& c) { c.ssm_group_count = big; }), "GDN"));
        CHECK(has(limits([&](Config& c) { c.ssm_time_step_rank = big; }), "GDN"));
        CHECK(has(limits([&](Config& c) { c.ssm_state_size = big; }), "GDN"));
        CHECK(has(limits([&](Config& c) { c.expert_ff_len = big; }), "expert FFN"));
        CHECK(has(limits([&](Config& c) { c.expert_used_count = big; }), "expert FFN"));
        CHECK(has(limits([&](Config& c) { dense(c), c.n_ff = big; }), "invalid Qwen35 FFN"));
    }
    CHECK(has(limits([](Config& c) { c.ssm_group_count = c.ssm_time_step_rank = c.ssm_state_size = imax; }), "GDN"));
    // Non-Prism universal GDN state register and RoPE bounds (Astra v2 P1 #2).
    for (int s : {0, -16, 15, 24, 272, 512}) {
        CHECK(has(limits([&](Config& c) { c.ssm_state_size = s; }), "GDN"));
        CHECK(has(limits([&](Config& c) { dense(c), c.ssm_state_size = s; }), "GDN"));
    }
    for (int rd : {0, -2, 3, 129, 256}) {
        CHECK(has(limits([&](Config& c) { c.rope_dim = rd; }), "attention"));
        CHECK(has(limits([&](Config& c) { dense(c), c.rope_dim = rd; }), "attention"));
    }
    CHECK(limits([&](Config& c) { c.rope_dim = c.head_dim; }).empty());
    CHECK(limits([&](Config& c) { c.ssm_state_size = 256; }).empty());

    // --ctx, printed last for the Python side.
    struct { int max_ctx_train = 262144; } cfg;
    int max_ctx = 0;
    for (int ctx_limit : {0, 4096, 262144, 262143 + argc * 2}) {
        @CTX@
        CHECK(max_ctx == (ctx_limit == 0 ? 8192 : std::min(ctx_limit, 262144)));
    }
}
"""

DISPATCH_MAIN = r"""
@MIXED_HOST@
}
enum class QualityMode { Lossless, Balanced, Speed };
enum class MoeReader { Raw, Kquant };
struct Weight { const uint8_t* ptr = nullptr; uint32_t type = 0; };
struct Down { int calls = 0; bool add = false, allow_iq1s = false, exact = false, fast_esimd = false; int lo = 0, hi = 0; } down;
std::string order;
namespace qwen35_mixed_gu {
void launch_gate_up(sycl::queue&, const Weight& gate, const Weight& up, const float*, const int32_t*, float*, int, int top, int ff, int e, int, int) {
    CHECK(gate.type == GGML_Q4_K && up.type == GGML_Q5_K && top == 8 && ff == 512 && e == 2048);
    order += "gu ";
}
}
void launch_moe_down_reduce(sycl::queue&, uint32_t, const uint8_t*, const float*, const int32_t*, const float*, float*, int, int, int e, int ff,
                            bool add, int lo, int hi, bool allow_iq1s, const GemvPlan& plan, bool exact) {
    CHECK(e == 2048 && ff == 512);
    down = {down.calls + 1, add, allow_iq1s, exact, plan.gguf_fast_esimd, lo, hi};
    order += "down ";
}
bool g_verify = false, g_fast_esimd = true;
namespace kernel_plan { GemvPlan gemv_runtime_plan() { GemvPlan p; p.verify = g_verify, p.gguf_fast_esimd = g_fast_esimd; return p; } }
// Returns true if the layer fell through to the single-type readers.
bool run(QualityMode quality_mode, bool mixed, int tp, MoeReader packed, uint32_t down_type, int M = 32) {
    struct { float *d_norm = nullptr, *d_moe_act = nullptr, *d_exp_wts = nullptr; int32_t* d_exp_ids = nullptr; } rk;
    struct { MoeReader gu = MoeReader::Raw, down; } layout;
    layout.down = packed;
    struct { Weight w_up_exps; bool mixed; } lw{{nullptr, GGML_Q5_K}, mixed};
    auto mixed_gate_up = [](const auto& l) { return l.mixed; };
    struct { void next(const char* s) { order += std::string(s) + ":"; } } leaf;
    const Weight gu{nullptr, GGML_Q4_K}, dn{nullptr, down_type};
    sycl::queue q;
    float* dst = nullptr;
    const int top = 8, ff = 512, e = 2048, lo = 0, hi = 256 / tp;
    const bool residual = tp == 1;
    bool fell_through = false;
    [&] {
        @MIXED_BRANCH@
        fell_through = true;
    }();
    return fell_through;
}
}
int main() {
    using namespace b70;
    using Q = QualityMode;
    for (const Q mode : {Q::Lossless, Q::Balanced, Q::Speed})
        for (const bool verify : {false, true})
            for (const int tp : {1, 2}) {
                down = {}, order.clear(), g_verify = verify;
                CHECK(!run(mode, true, tp, MoeReader::Raw, GGML_Q6_K));
                const bool exact = mode == Q::Lossless || verify;
                CHECK(order == "moe_gu:gu moe_down:down " && down.calls == 1);
                CHECK(down.exact == exact && down.allow_iq1s == !exact && down.add == (tp == 1) && down.hi == 256 / tp);
            }
    // For M <= 8 the plan, and not exact_fp32, keeps Lossless off the ESIMD down kernel. The other modes keep the user's setting,
    // in a verify pass too: it has to match their own decode.
    for (const bool env : {true, false})
        for (const Q mode : {Q::Lossless, Q::Balanced, Q::Speed})
            for (const bool verify : {false, true})
                for (const uint32_t type : {GGML_Q5_K, GGML_Q6_K})
                    for (const int M : {1, 4, 8, 32}) {
                        down = {}, g_verify = verify, g_fast_esimd = env;
                        CHECK(!run(mode, true, 1, MoeReader::Raw, type, M) && down.calls == 1);
                        CHECK(down.fast_esimd == (env && mode != Q::Lossless));
                    }
    g_verify = false, g_fast_esimd = true;
    CHECK(!run(Q::Balanced, true, 1, MoeReader::Raw, GGML_IQ1_S) && down.exact);
    order.clear();
    CHECK(run(Q::Balanced, false, 1, MoeReader::Raw, GGML_Q6_K) && order.empty());
    CHECK(has(error_of([] { run(Q::Balanced, true, 1, MoeReader::Kquant, GGML_Q6_K); }), "packed reader"));
}
"""

SCRATCH_MAIN = r"""
struct Ctx { int id; };
}
int g_waits = 0;
std::vector<std::pair<void*, int>> g_freed;
namespace sycl { void free(void* p, const b70::Ctx& c) { CHECK(g_waits > 0); g_freed.push_back({p, c.id}); } }
namespace b70 {
struct Queue { bool fail = false; void wait() { ++g_waits; if (fail) throw std::runtime_error("device lost"); } };
struct Dev { Queue q; Ctx ctx; };
@SCRATCH@;
}
int main() {
    using namespace b70;
    using Scratch = Qwen35RepackScratch<std::vector<Dev>>;
    uint8_t a[1], b[1];
    std::vector<Dev> devs{{{}, {0}}, {{}, {1}}, {{}, {2}}};
    // A tensor check that throws after the first repack: every rank's buffer is freed once, in its own context.
    CHECK(error_of([&] {
        Scratch rp(devs, 3);
        rp.tmp[0] = a, rp.cap[0] = 1, rp.tmp[2] = b, rp.cap[2] = 1;
        throw std::runtime_error("late");
    }) == "late");
    CHECK((g_freed == std::vector<std::pair<void*, int>>{{a, 0}, {b, 2}}) && g_waits == 2);
    // release() then the destructor: one free.
    g_freed.clear();
    {
        Scratch rp(devs, 3);
        rp.tmp[1] = a, rp.cap[1] = 1;
        rp.release();
        CHECK(g_freed.size() == 1 && !rp.tmp[1] && rp.cap[1] == 0);
    }
    CHECK(g_freed.size() == 1);
    // A queue that cannot be drained keeps its buffer. The other ranks still free theirs, and the first error survives.
    g_freed.clear();
    devs[0].q.fail = true;
    CHECK(error_of([&] {
        Scratch rp(devs, 3);
        rp.tmp[0] = a, rp.tmp[1] = b;
        throw std::runtime_error("first");
    }) == "first");
    CHECK((g_freed == std::vector<std::pair<void*, int>>{{b, 1}}));
}
"""


def prelude() -> str:
    return (PRELUDE.replace("@TENSOR_INFO@", block(GGUF, "struct TensorInfo {"))
            .replace("@MATCH_DIMS@", block(MTP, "inline bool q35_match_dims(const TensorInfo& t, uint32_t want) noexcept")))


def dpas_code() -> str:
    return (DPAS_CODE.replace("@BLOCK_BYTES@", block(DPAS, "inline constexpr size_t block_bytes(uint32_t wtype)"))
            .replace("@ELIGIBLE@", block(DPAS, "inline bool is_dense_dpas_eligible("))
            .replace("@LAUNCH_CFG@", block(DPAS, "struct LaunchCfg {"))
            .replace("@SELECT_CFG@", block(DPAS, "inline LaunchCfg select_cfg("))
            .replace("@LAUNCH_M8@", block(DPAS, "inline bool launch_dense_dpas_m8("))
            .replace("@POLICY@", block(GRAPH, "namespace qwen35_dense_dpas {")))


LOAD = block(GRAPH, "namespace qwen35_load {")
MIXED = block(GRAPH, "namespace qwen35_mixed_gu {")
MIXED_HOST = MIXED[:MIXED.index("// Stage 1 (UP_SILU")]   # left open: the kernels need a SYCL compiler


class Qwen35DenseDpasAndM2(unittest.TestCase):
    def run_cpp(self, code: str) -> subprocess.CompletedProcess[str]:
        self.assertNotRegex(code, r"@[A-Z_0-9]+@")
        with tempfile.TemporaryDirectory() as tmp:
            src, exe = Path(tmp) / "t.cpp", Path(tmp) / "t"
            src.write_text(code, encoding="utf-8")
            cc = subprocess.run([CXX, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                                 "-I", str(ARCANE / "include/loaders"), "-I", str(ARCANE / "include/runtime"),
                                 str(src), "-o", str(exe)], text=True, capture_output=True, timeout=60)
            self.assertEqual(cc.returncode, 0, cc.stderr[:6000])
            run = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30, env={})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            return run

    def test_launches_per_chunk_and_gate(self):
        self.run_cpp(prelude() + dpas_code() + POLICY_MAIN)

    def test_layout_policy_and_mode_toggles(self):
        members = "\n".join(block(GRAPH, s) for s in (
            "static bool is_dense_dpas_eligible(const DevWeight& w)", "bool dense_dpas_shape_ok(",
            "bool switches_planar(const LayerShard& lw, const DenseWeight& w) const",
            "bool packs_dense_dpas(const LayerShard& lw, const DenseWeight& w) const",
            "static std::array<DenseWeight*, 17> trunk_projections(LayerShard& lw)", "void choose_dense_dpas_head() {",
            "static bool mixed_gate_up(const LayerShard& lw) noexcept", "void set_weight_quality_layout(QualityMode next) {"))
        code = (LAYOUT_GRAPH.replace("@MIXED_HOST@", LOAD + "\n" + MIXED_HOST)
                .replace("@IN_GDN_STACK@", block(GRAPH, "bool in_gdn_stack(const DenseWeight* w) const noexcept"))
                .replace("@MEMBERS@", members))
        err = self.run_cpp(prelude() + dpas_code() + code).stderr
        # Of 11 eligible projections: 4B keeps both ffn_down and attn_v, 9B both ffn_down, 27B all.
        for kept, skipped, head in ((3, 8, "raw"), (2, 9, "raw"), (11, 0, "kept")):
            self.assertRegex(err, rf"\[Qwen35\] dense DPAS \(auto\): {kept} trunk projections kept, {skipped} skipped .*lm_head {head}\n")
        self.assertRegex(err, r"\[Qwen35\] dense DPAS \(forced\): 11 trunk projections kept, 0 skipped .*lm_head kept\n")

    def test_policy_wiring(self):
        graph = norm(GRAPH)
        self.assertEqual(GRAPH.count('"B70_QWEN35_DENSE_DPAS"'), 1)
        self.assertIn('parse_mode(std::getenv("B70_QWEN35_DENSE_DPAS"))', graph)
        # A projection no mode packs goes straight to its Lossless layout and may be a row range of the GDN stack.
        self.assertIn("trunk_dense_dpas_enabled && dense_dpas_shape_ok(w.type, w.N, w.K) && planar_on", graph)
        self.assertIn("const bool repacked = trunk_dense_dpas_enabled && rows > 128 && "
                      "dense_dpas_shape_ok(ti.type, rows, cfg.n_embd); return gdn_stack_on && !repacked &&", graph)
        # Every layer is loaded when the head is decided.
        self.assertLess(graph.index("require_dims(wd_ti,"), graph.index(" choose_dense_dpas_head();"))
        self.assertIn("o.w.dense_dpas_repacked ||", block(GRAPH, "bool launch_dense_pf_team("))

    def test_loader_shapes_and_ctx_warning(self):
        ctx = GRAPH[GRAPH.index("        if (ctx_limit > cfg.max_ctx_train)"):]
        end = "max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);"
        ctx = ctx[:ctx.index(end) + len(end)]
        code = (LOAD_MAIN.replace("@LOAD@", LOAD).replace("@MIXED_HOST@", MIXED_HOST).replace("@CTX@", ctx)
                .replace("@FUSED_BA@", block(GRAPH, "static const TensorInfo* fused_beta_alpha("))
                .replace("@BA_UPLOAD@", block(GRAPH, "if (wba_ti) {")))
        self.assertEqual(self.run_cpp(prelude() + code).stderr,
                         "[Qwen35] WARN: --ctx 262145 clamped to model context_length=262144\n")

    def test_repack_scratch_is_freed_on_unwind(self):
        self.run_cpp(prelude() + SCRATCH_MAIN.replace("@SCRATCH@", block(GRAPH, "template <class Devices>\nstruct Qwen35RepackScratch {")))
        graph = norm(GRAPH)
        self.assertNotRegex(graph, r"\brp_(tmp|cap)\b")
        # devs is a member and complete, so it outlives the scratch. Nothing is repacked before the scratch exists.
        ctor = graph[graph.index("Qwen35Graph(const GGUFFile& gguf, const std::vector<int>& cards"):]
        made = ctor.index("Qwen35RepackScratch<std::vector<DeviceContext>> rp(devs, static_cast<size_t>(tp));")
        self.assertLess(ctor.index("devs.emplace_back(gpus[c], c);"), made)
        self.assertLess(made, ctor.index("repack_q8_0_dev_weight("))
        self.assertLess(ctor.index("require_dims(wd_ti,"), ctor.index("rp.release();"))

    def test_loader_wiring(self):
        graph = norm(GRAPH)
        # The limits hold for every architecture, before the first int product and the first device allocation.
        ctor = graph[graph.index("Qwen35Graph(const GGUFFile& gguf, const std::vector<int>& cards"):]
        limits = ctor.index("qwen35_load::require_launch_dims(cfg, max_ctx, std::max(MAX_PREFILL_CHUNK, PREFILL_CHUNK_LIMIT));")
        self.assertEqual(ctor[:limits].count("{") - ctor[:limits].count("}"), 1)   # not inside a condition
        for later in ("h_local = cfg.n_heads / tp;", "load_prism_metadata(gguf);", "devs.reserve(tp);", "const int q_dim_full ="):
            self.assertLess(limits, ctor.index(later), later)
        for name in ("emb_ti", "out_norm_ti", "an_ti", "fn_ti", "wq_ti", "wk_ti", "wv_ti", "wo_ti", "*qn_ti", "*kn_ti", "wqkv_ti",
                     "wga_ti", "*wa_ti", "*wb_ti", "wout_ti", "sa_ti", "dt_ti", "sn_ti", "*router_ti", "*gis_ti", "wg_ti", "wu_ti", "wd_ti"):
            self.assertEqual(graph.count(f"require_dims({name}, "), 1, name)
        self.assertIn("const bool tail = !wba_ti && stackable(", graph)
        self.assertEqual(graph.count("if (!wba_ti) { lw.w_ssm_alpha = devs[r].upload_weight"), 2)   # TP = 1 and TP > 1
        self.assertIn("qwen35_mixed_gu::require_bank(de_ti, cfg.expert_ff_len, cfg.n_embd, cfg.expert_count);", graph)
        prism = norm(block(GRAPH, "void load_prism_metadata(const GGUFFile& gguf) {"))
        self.assertLess(prism.index("does not support the fused"), prism.index('check(pre + "ssm_alpha.weight"'))
        lora = norm(block(GRAPH, "void set_lora(const ::b70::lora::LoraAdapterSet& set, const GGUFFile& gguf) {"))
        self.assertLess(lora.index("throw std::invalid_argument(\"LoRA tensor \" + pre + name + \" is not supported"),
                        lora.index('claim("ssm_alpha.weight"'))

    def test_mixed_gate_up_dispatch(self):
        routed = block(GRAPH, "void launch_routed_ffn(int r, const LayerShard& lw, float* dst, int M) {")
        branch = block(routed, "if (mixed_gate_up(lw)) {")
        self.assertLess(routed.index(branch), routed.index("launch_moe_expert_major("))
        code = DISPATCH_MAIN.replace("@MIXED_HOST@", LOAD + "\n" + MIXED_HOST).replace("@MIXED_BRANCH@", branch)
        self.run_cpp(prelude() + code)
        layout = norm(block(GRAPH, "MoeLayout eligible_moe_layout(int r, const LayerShard& lw) const {"))
        self.assertLess(layout.index("if (mixed_gate_up(lw)) return {};"), layout.index("can_launch_kquant_moe_dpas_m8("))

    def test_mixed_kernels_match_the_qwen4_ones(self):
        """Same kernel body as qwen4_mixed_gu, which has the GPU parity test."""
        qwen4 = (ARCANE / "src/models/qwen4_graph.hpp").read_text(encoding="utf-8")
        ours, theirs = (norm(re.sub(r"//[^\n]*", "", block(block(src, ns), "struct StageKernel {")))
                        for src, ns in ((GRAPH, "namespace qwen35_mixed_gu {"),
                                        (qwen4[qwen4.index("// Gate/up of split MoE experts whose"):], "namespace qwen4_mixed_gu {")))
        self.assertEqual(ours.replace(" ", ""), theirs.replace(" ", ""))
        # The load-time list and the kernel switch agree.
        supported = re.findall(r"t == (GGML_\w+)", block(MIXED, "constexpr bool is_supported_type("))
        self.assertEqual(supported, re.findall(r"case (GGML_\w+):", block(MIXED, "switch (w.type) {")))


if __name__ == "__main__":
    unittest.main()
