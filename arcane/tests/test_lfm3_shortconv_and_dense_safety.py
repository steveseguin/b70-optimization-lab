#!/usr/bin/env python3
"""Run the production convolution functors and graph admission code on a CPU."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def section(source, start, stop):
    begin = source.index(start)
    return source[begin:source.index(stop, begin)].replace(" override", "")


def harness():
    lfm = (ROOT / "src/models/lfm3_graph.hpp").read_text()
    dense = (ROOT / "src/models/dense_graph.hpp").read_text()
    return (CPP.replace("@conv@", section(lfm, "inline void require_in_order(", "// lfm2moe router"))
            .replace("@mode@", section(lfm, "    bool set_quality_mode(", "    // ---- Wave-10A"))
            .replace("@picture@", section(lfm, "    const Pic* find_picture(", "    // First fit"))
            .replace("@reset@", section(dense, "    void reset()", "    const char* decode_wire_active"))
            .replace("@prefill@", section(dense, "    int32_t prefill_tokens(", "    void finish_request"))
            .replace("@restore@", section(dense, "    void hc_before_restore(", "    size_t total_vram_bytes"))
            .replace("@dense@", section(dense, "    static void validate_projections(", "\nprivate:")))


CPP = r"""
#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "prompt_lookup.hpp"
#include "model_graph.hpp"
#include "prof_step_stub.hpp"
#include <cassert>
#include <map>
#include <random>
#include <tuple>

namespace sycl {
namespace ext::oneapi::experimental { struct properties_tag {}; }
template<int D> struct nd_item {
    size_t index[D];
    size_t get_global_id(int i) const { return index[i]; }
};
template<int D> struct nd_range {
    std::array<size_t, D> global;
    nd_range(size_t n, size_t) : global{n} {}
    nd_range(std::array<size_t, D> n, std::array<size_t, D>) : global(n) {}
};
struct queue {
    int serial = 0, parallel = 0;
    bool is_in_order() const { return true; }
    template<class K> int parallel_for(nd_range<1> r, K k) {
        ++serial;
        for (size_t e = 0; e < r.global[0]; ++e) k(nd_item<1>{e});
        return 0;
    }
    template<class K> int parallel_for(nd_range<2> r, K k) {
        ++parallel;
        // Run the last rows first to catch a premature write to committed history.
        for (size_t t = r.global[0]; t-- > 0;)
            for (size_t e = 0; e < r.global[1]; ++e) k(nd_item<2>{t, e});
        return 0;
    }
};
}

namespace test {
using namespace b70;
int kernel_properties() { return 0; }
void prof_emit(int) {}
@conv@

template<int K> void check_conv(int E, bool fast) {
    std::mt19937 rng(8123 + K + E);
    auto floats = [&](int n) {
        std::vector<float> v(n);
        for (float& f : v) f = std::uniform_real_distribution<float>(-3.f, 3.f)(rng);
        return v;
    };
    auto w = floats(E * K), state = floats(E * (K - 1)), reference = state;
    for (int M : {1, 7, 8, 9, 31, 64, 256, 1}) {
        auto bcx = floats(3 * M * E);
        std::vector<float> expected(M * E), out(M * E);
        ShortconvKernel<K> serial{bcx.data(), w.data(), reference.data(), nullptr, expected.data(), M, E};
        for (int e = 0; e < E; ++e) serial(sycl::nd_item<1>{size_t(e)});
        auto check = [&](bool verify, bool window) {
            sycl::queue q;
            VerifyScope scope(verify);
            auto before = state;
            std::vector<float> scratch((K - 1 + M) * E);
            std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
            launch_shortconv(q, bcx.data(), w.data(), state.data(), out.data(), M, E, K,
                             window ? scratch.data() : nullptr);
            const bool parallel = fast && M >= 8 && !verify && !window;
            assert(q.serial == !parallel && q.parallel == (parallel ? 2 : 0));
            assert(std::memcmp(out.data(), expected.data(), out.size() * sizeof(float)) == 0);
            const size_t bytes = state.size() * sizeof(float);
            if (window) {
                assert(std::memcmp(state.data(), before.data(), bytes) == 0);
                assert(std::memcmp(scratch.data(), before.data(), bytes) == 0);
                assert(std::memcmp(scratch.data() + M * E, reference.data(), bytes) == 0);
            } else {
                assert(std::memcmp(state.data(), reference.data(), bytes) == 0);
            }
            if (verify) state = before;
        };
        if (M == 8) {
            check(true, false);
            check(false, true);  // Balanced lookup still needs a speculative window.
            check(true, true);
        }
        check(false, false);  // Carry the actual committed state into the next chunk.
    }
}

struct Lfm {
    int cur_pos = 0;
    bool q8_kv = false;
    QualityMode quality_mode_ = QualityMode::Lossless;
    static constexpr int kPictureId0 = 100;
    struct Pic { int first_id, count, projector_id; };
    struct Encoder { int id = 2; int projector_identity() const { return id; } } encoder, *vision_ = &encoder;
    std::map<int, int> picture_index_{{100, 7}};
    std::map<int, Pic> pics_{{7, {100, 3, 2}}};
    bool tied_emb_q8p_ = false;
    struct { size_t last_prompt_snapshot_len = 0; } hc;
    void print_q8p_banner() {}
    @mode@
    @picture@
};

struct GGUFFile {
    ModelConfig cfg;
    std::map<std::string, TensorInfo> tensors;
    const TensorInfo& require(const std::string& key) const { return tensors.at(key); }
    const TensorInfo* find(const std::string& key) const {
        return tensors.contains(key) ? &require(key) : nullptr;
    }
};

namespace hc_glue {
template<class G> int32_t prefill(G& g, const int32_t* t, size_t n, int chunk, int) {
    for (size_t i = 0; i < n; i += chunk)
        g.forward_chunk(t + i, std::min(size_t(chunk), n - i), false);
    return -1;
}
}
struct DenseGraph : ModelGraphBase {
    int tp = 1;
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return 0; }
    static constexpr int MAX_PREFILL_CHUNK = 256, MAX_BATCH = 64, MAX_WIDE_BATCH = 64;
    ModelConfig cfg;
    int wide_slots = 3, slot_ctx = 16, cur_pos = 0, lookup_draft_k_ = 0, calls = 0;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    bool in_prefill_ = false, q8_kv = false;
    QualityMode quality_mode_ = QualityMode::Lossless;
    DecodeWire decode_wire_ = DecodeWire::Auto;
    GraphProf prof_{"dense"};
    RuntimePromptLookup lookup_;
    std::vector<int32_t> lookup_hist_;
    struct {
        std::vector<int32_t> hist;
        size_t last_prompt_snapshot_len = 0;
        void on_reset() { hist.clear(); }
        void on_tokens(int, const int32_t* t, int n) { hist.insert(hist.end(), t, t + n); }
    } hc;
    struct Queue {
        bool fail = false;
        Queue& memcpy(int32_t* dst, const int32_t* src, size_t bytes) {
            std::memcpy(dst, src, bytes);
            return *this;
        }
        void wait_and_throw() { if (fail) throw std::runtime_error("queue error"); }
    };
    struct { Queue q; } devs[1];
    struct {
        bool has_p2p() const { return false; }
        struct { void abort() { throw std::logic_error("unexpected TP barrier abort"); } } barrier;
    } allreduce;
    struct {
        struct { void reset() {} float* cur() { return nullptr; } } p2p_partial;
        struct { int type = 0; float* ptr = nullptr; size_t nbytes = 0; } lm_head;
        float x[256]{}, *d_x = x, *d_norm = x, *d_logits = x, *output_norm = x, *d_partial = x;
        int32_t d_argmax[64]{};
    } ranks[1];
    int32_t sample_last_row_1rank(Queue&, float*, int, int, const JsonVerifyPlan*, int) {
        throw std::logic_error("unexpected sampled or constrained logits path");
    }
    void run_layers(const int32_t*, const int32_t*, const int32_t*, int, bool) { ++calls; }
    void launch_rmsnorm(Queue&, auto...) {}
    void launch_gemm(Queue&, auto...) {}
    void launch_argmax(Queue&, auto...) {}
    void launch_argmax_batched(Queue&, auto...) {}
    @reset@
    @prefill@
    @restore@
    @dense@
};

template<class Error, class Fn> void rejects(Fn f) {
    try { f(); } catch (const Error&) { return; }
    assert(false && "expected an exception");
}

void check_shapes() {
    GGUFFile g;
    auto& c = g.cfg;
    c.n_embd = 48; c.n_heads = 4; c.n_kv_heads = 2; c.head_dim = c.rope_dim = 16;
    c.n_layers = 1; c.n_ff = 96; c.vocab_size = 128;
    auto add = [&](std::string name, std::initializer_list<int> dims) {
        auto& w = g.tensors[name];
        w.name = name;
        w.n_dims = dims.size();
        std::copy(dims.begin(), dims.end(), w.ne);
    };
    add("token_embd.weight", {48, 128});
    add("output_norm.weight", {48});
    add("blk.0.attn_norm.weight", {48});
    add("blk.0.ffn_norm.weight", {48});
    add("blk.0.attn_q.weight", {48, 64});
    add("blk.0.attn_k.weight", {48, 32});
    add("blk.0.attn_v.weight", {48, 32});
    add("blk.0.attn_output.weight", {64, 48});
    add("blk.0.ffn_up.weight", {48, 192});
    add("blk.0.ffn_down.weight", {96, 48});
    auto validate = [&] { DenseGraph::validate_projections(g); };
    validate();
    for (int bad : {0, 3}) {
        c.n_kv_heads = bad;
        rejects<std::runtime_error>(validate);
    }
    c.n_kv_heads = 2;
    for (auto& [name, w] : g.tensors) {
        ++w.ne[w.n_dims - 1];
        rejects<std::runtime_error>(validate);
        --w.ne[w.n_dims - 1];
    }
    add("blk.0.attn_qkv.weight", {48, 128});
    c.expert_count = 4; c.expert_used_count = 2; c.expert_ff_len = 32;
    add("blk.0.ffn_gate_inp.weight", {48, 4});
    add("blk.0.ffn_gate_exps.weight", {48, 32, 4});
    add("blk.0.ffn_up_exps.weight", {48, 32, 4});
    add("blk.0.ffn_down_exps.weight", {32, 48, 4});
    validate();
    g.tensors.at("blk.0.ffn_up_exps.weight").type = GGML_Q8_0;
    rejects<std::runtime_error>(validate);
    add("blk.0.ffn_gate_up_exps.weight", {48, 64, 4});
    validate();
    --g.tensors.at("blk.0.ffn_gate_up_exps.weight").ne[2];
    rejects<std::runtime_error>(validate);
}

void check_dense() {
    DenseGraph g;
    g.cfg.vocab_size = 32;
    g.cfg.n_embd = 1;
    int32_t tokens[] = {0, 31, 4}, out[3]{};
    auto wide = [&](int s, int pos) { g.forward_wide_batch(tokens, &s, &pos, 1, out); };
    auto snapshot = [&] {
        return std::make_tuple(g.calls, g.cur_pos, g.wide_slot_len, g.lookup_hist_,
                               g.sampling_history, g.hc.hist, g.in_prefill_);
    };
    auto invalid = [&](auto f) {
        const auto before = snapshot();
        rejects<std::invalid_argument>(f);
        assert(snapshot() == before);
    };
    g.prefill_tokens(tokens, 3, 2);
    assert(g.cur_pos == 3 && g.wide_slot_len[0] == 3);
    g.sampling_history = {1, 2};
    int32_t slots[] = {0, 1}, positions[] = {3, 0};
    for (int bad : {-1, 32, INT32_MAX}) {
        int32_t ids[] = {0, bad};
        invalid([&] { g.forward_chunk(ids, 2, false); });
        invalid([&] { g.prefill_tokens(ids, 2, 1); });
        invalid([&] { g.forward_wide_batch(ids, slots, positions, 2, out); });
        std::vector<int32_t> generated;
        invalid([&] { g.decode_step_mtp(bad, 3, generated, nullptr, nullptr, nullptr); });
    }
    invalid([&] { wide(1, 1); });  // no prefix
    invalid([&] { wide(0, 2); });  // rewind
    invalid([&] { wide(0, 4); });  // gap
    int32_t dup[] = {0, 0};
    invalid([&] { g.forward_wide_batch(tokens, dup, positions, 2, out); });
    wide(2, 0);
    wide(2, 1);
    assert(g.cur_pos == 3 && g.hc.hist.size() == 3 && g.sampling_history.size() == 2);
    g.forward_wide_batch(tokens, slots, positions, 2, out);
    assert(g.cur_pos == 0 && g.hc.hist.empty() && g.sampling_history.empty());
    assert(g.wide_slot_len[0] == 4 && g.wide_slot_len[1] == 1 && g.wide_slot_len[2] == 2);
    assert(!g.set_quality_mode(1, 0, 0));
    wide(0, 4);
    wide(2, 0);
    invalid([&] { wide(2, 2); });
    wide(2, 1);
    g.devs[0].q.fail = true;
    rejects<std::runtime_error>([&] { wide(2, 2); });
    g.devs[0].q.fail = false;
    wide(2, 2);
    g.reset();
    assert(!g.has_live_slots());
    invalid([&] { wide(2, 3); });
    g.wide_slots = 1;
    assert(g.set_runtime_option("prompt_lookup", 5));
    g.prefill_tokens(tokens, 3, 1);
    assert(g.lookup_hist_.size() == 3);
    wide(0, 0);
    assert(g.cur_pos == 0 && g.lookup_hist_.empty() && g.wide_slot_len[0] == 1);
    g.hc_before_restore(5);
    assert(!g.has_live_slots());
    g.hc_after_restore(5);
    wide(0, 5);
    g.forward_chunk(tokens, 2, false);
    assert(g.cur_pos == 2 && g.wide_slot_len[0] == 2);
    invalid([&] { wide(0, 6); });

    // Use the real ModelGraphBase constraint state with a byte vocabulary and EOS.
    std::vector<std::string> pieces;
    for (int i = 0; i < 256; ++i) pieces.emplace_back(1, char(i));
    pieces.emplace_back("<eos>");
    g.cfg.vocab_size = pieces.size();
    g.set_json_mode(std::make_unique<json_schema::Engine>(
        json_schema::Vocabulary(std::move(pieces), 256), json_schema::Schema::json_object()), g.cfg.vocab_size);
    invalid([&] { wide(0, 0); });
    g.json_commit('{');
    g.json_commit('}');
    g.json_commit(256);
    const auto before = snapshot();
    assert(g.forward_chunk(tokens, 1, true) == -1);
    std::vector<int32_t> generated = {99};
    int drafted = -1, accepted = -1;
    g.decode_step_mtp(0, 3, generated, &drafted, &accepted, nullptr);
    assert(generated.empty() && drafted == 0 && accepted == 0);
    assert(snapshot() == before);
}

void run(bool fast) {
    for (int E : {129, 2048}) {
        check_conv<3>(E, fast); check_conv<4>(E, fast); check_conv<5>(E, fast);
        check_conv<6>(E, fast); check_conv<7>(E, fast);
    }
    Lfm g;
    assert(g.set_quality_mode(1, 0, 0) && g.find_picture(102));
    g.cur_pos = 1;
    assert(!g.set_quality_mode(0, 0, 0) && g.quality_mode_ == QualityMode::Balanced);
    g.cur_pos = 0;
    g.q8_kv = true;
    assert(!g.set_quality_mode(0, 0, 0));
    g.q8_kv = false;
    assert(g.set_quality_mode(0, 0, 0));
    g.encoder.id = 1;
    assert(!g.find_picture(102));
    g.pics_.at(7).projector_id = 1;
    assert(g.find_picture(102) && !g.find_picture(103));
    check_shapes();
    check_dense();
}
}
int main(int argc, char**) { test::run(argc == 1); }
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "shortconv_dense"
        cxx = shlex.split(os.environ.get("CXX", "c++"))
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        subprocess.run([*cxx, *flags, "-std=c++20", "-O2", "-ffp-contract=off", "-UNDEBUG",
                        "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-DB70_SHARED_HOST_ONLY",
                        f"-I{ROOT}/include/runtime", f"-I{ROOT}/include/loaders",
                        f"-I{ROOT}/src/models", f"-I{ROOT}/include/kernels/sampling", f"-I{ROOT}/tests", "-x", "c++", "-", "-o", exe],
                       input=harness(), text=True, check=True)
        env = os.environ.copy()
        env.pop("B70_LFM3_FAST_CONV", None)
        subprocess.run([exe], check=True, env=env)
        subprocess.run([exe, "serial"], check=True, env={**env, "B70_LFM3_FAST_CONV": "0"})
    print("PASS CPU 0-ULP outputs and state, K=3..7, M=1/7/8/9/31/64/256, E=129/2048")
    print("PASS serial fallback, verification, LFM quality and pictures, Dense shapes, OOV, slot prefixes and JSON stops")


if __name__ == "__main__":
    main()
