#!/usr/bin/env python3
"""Compile LFM3's production forwarding and embedding code with queue stubs."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / "src/models/lfm3_graph.hpp").read_text()

def method(first):
    begin = source.index(first)
    end = source.index("\n    }\n", begin) + len("\n    }\n")
    return source[begin:end]

flag_start = source.index("    const bool inline_logits_embedding =")
flag_end = source.index("\n    }();", flag_start) + len("\n    }();")
cpp = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int MAX_PREFILL_CHUNK = 256;
constexpr int kVerifyChunkMax = 8;
enum class QualityMode { Lossless, Balanced };
struct VerifyScope { explicit VerifyScope(bool) {} };
bool verify_mode_on() { return false; }
struct Queue {
    std::vector<std::function<void()>> pending;
    int uploads = 0, reads = 0, waits = 0, error_at = 0;
    Queue& memcpy(int32_t* dst, const int32_t* src, size_t bytes) {
        if (dst == device_tokens) ++uploads;
        else ++reads;
        pending.emplace_back([=] { std::memcpy(dst, src, bytes); });
        return *this;
    }
    // Wave-16P picture-row copies only run with an attached vision encoder.
    Queue& memcpy(float*, const float*, size_t) { throw std::logic_error("unexpected picture copy"); }
    void wait_and_throw() {
        if (++waits == error_at) {
            pending.clear();
            throw std::runtime_error("test queue failure");
        }
        for (auto& f : pending) f();
        pending.clear();
    }
    int32_t* device_tokens = nullptr;
    std::vector<int32_t> seen;
};
struct Device { Queue q; };
struct InlineTokens8 { int32_t ids[8]{}; };
void launch_embed_lookup(Queue& q, int, const uint8_t*, const int32_t* ids, float*, int m, int,
                         float, InlineTokens8 captured = {}) {
    assert(ids || m <= 8);
    // Match the production API's by-value value capture, and delayed consumption.
    q.pending.emplace_back([&q, ids, m, captured] {
        for (int i = 0; i < m; ++i) q.seen.push_back(ids ? ids[i] : captured.ids[i]);
    });
}
void launch_rmsnorm(Queue&, const float*, const float*, float*, int, int, float) {}
void launch_gemm(Queue&, int, const uint8_t*, const float*, float*, int, int, int) {}
void launch_argmax(Queue&, const float*, int, int32_t*) {}
namespace lfm3_detail { void launch_scale(Queue&, float*, size_t, float) {} }
// Wave-LFM1: the fixture has a raw embedding, so the planar lookup must never run.
constexpr int GGML_Q8_0_P = 1008;
namespace lfm3::q8p_moe {
struct InlineIds8 { int32_t ids[8]{}; };
void launch_embed_lookup_q8p(Queue&, const uint8_t*, const int32_t*, float*, int, int, int, InlineIds8 = {}) {
    throw std::logic_error("unexpected planar embedding lookup");
}
}
void validate_token_ids(const int32_t* ids, int n, int vocab) {
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= vocab) throw std::invalid_argument("bad ID");
}
struct Base { virtual int32_t forward_chunk(const int32_t*, int, bool) = 0; };
struct Graph : Base {
    struct Config { int n_embd = 1, vocab_size = 4096; float rms_eps = 0; } cfg;
    struct Weight { int type = 0; const uint8_t* ptr = nullptr; } tok_embd, lm_head;
    float lm_head_scale = 1;
    int cur_pos = 0, max_ctx = MAX_PREFILL_CHUNK, grown_to = 0;
    int32_t backing[MAX_PREFILL_CHUNK]{}, argmax = 17;
    float x[MAX_PREFILL_CHUNK]{}, *d_x = x, *d_norm = x, *output_norm = x, *d_logits = x;
    int32_t *d_tokens = backing, *d_argmax = &argmax;
    Device d, *dev = &d;
    struct { void on_tokens(int, const int32_t*, int) {} } hc;
    bool in_prefill_ = false;
    QualityMode quality_mode_ = QualityMode::Lossless;
    int lookup_draft_k_ = 0;
    std::vector<int32_t> lookup_hist_;
    // Wave-16P picture state read by the extracted methods; this fixture is text-only.
    struct Pic { size_t offset = 0; int32_t first_id = 0; int count = 0; };
    bool vision_ = false, seq_had_picture_ = false;
    float* picture_slab_ = nullptr;
    std::map<int32_t, uint32_t> picture_index_;
    const Pic* find_picture(int32_t) const noexcept { return nullptr; }
    bool is_picture(int32_t id) const noexcept { return find_picture(id) != nullptr; }
    static size_t elems(int m, int n) { return static_cast<size_t>(m) * static_cast<size_t>(n); }
    Graph() { d.q.device_tokens = d_tokens; }
    void ensure_vmm_kv(int end_pos) { grown_to = end_pos; }
    // Wave-LFM1 banner and B70_PROF sections, both off.
    int q8p_banner_state_ = 0, prof_prefill_ = 0, prof_decode_ = 0, *prof_ = nullptr;
    void print_q8p_banner() {}
    struct ProfScope { ProfScope(Queue&, int*) {} void span(const char*) {} };
    struct ProfStep { ProfStep(Graph&, int&, int) {} };
    // This fixture covers greedy text forwarding, not the JSON mask or sampler.
    struct JsonState { bool stopped() const { return true; } };
    const JsonState* json_engine_ = nullptr;
    bool logits_selection_active() const { return false; }
    int32_t sample_last_row_1rank(Queue&, float*, int, int) {
        throw std::logic_error("unexpected constrained or sampled logits path");
    }
    void run_layers(const int32_t* tokens, int m, bool inline_tokens, bool = false) {
        submit_embedding(tokens, m, inline_tokens);
    }
""" + source[flag_start:flag_end] + "\n" + method("    void submit_embedding(") + \
    "\n" + method("    void submit_token_embedding(") + \
    "\n" + method("    void append_lookup_history(") + "\n" + method("    void commit_tokens(") + \
    "\n" + method("    void forward_rows(") + \
    "\n" + method("    int32_t forward_chunk(") + r"""
};
int main(int argc, char** argv) {
    assert(argc == 2);
    const bool enabled = argv[1][0] == '1';
    int cases = 0;
    for (int m : {1, 2, 7, 8, 9, 256}) for (bool logits : {false, true}) {
        Graph g;
        const bool inlined = enabled && logits && m <= 8;
        std::vector<int32_t> tokens(m);
        for (int i = 0; i < m; ++i) tokens[i] = (313 + i * 643) % 4096;
        const auto expected = tokens;
        assert(g.forward_chunk(tokens.data(), m, logits) == (logits ? 17 : -1));
        assert(g.cur_pos == m && g.grown_to == m);
        assert(g.lookup_hist_.empty());
        assert(g.d.q.uploads == !inlined && g.d.q.reads == logits);
        assert(g.d.q.waits == (!inlined + logits));
        if (!logits) {
            std::fill(tokens.begin(), tokens.end(), -1);
            g.d.q.wait_and_throw();
        }
        assert(g.d.q.seen == expected);
        ++cases;
    }
    // Simulate no-logits prefill pending when the next eligible drain throws:
    // legacy sees it before argmax; inline sees it at the final drain.
    Graph g;
    int32_t token = 8;
    g.forward_chunk(&token, 1, false);
    g.d.q.error_at = g.d.q.waits + 1;
    try { (void)g.forward_chunk(&token, 1, true); assert(false); }
    catch (const std::runtime_error&) {}
    assert(g.cur_pos == 1 && g.d.q.reads == enabled);
    ++cases;
    Graph invalid;
    token = -1;
    try { (void)invalid.forward_chunk(&token, 1, true); assert(false); }
    catch (const std::invalid_argument&) {}
    assert(invalid.grown_to == 0 && invalid.d.q.waits == 0);
    ++cases;
    // A completed constrained request must exit before embedding or committing.
    Graph stopped;
    const Graph::JsonState done;
    stopped.json_engine_ = &done;
    token = 8;
    assert(stopped.forward_chunk(&token, 1, true) == -1);
    assert(stopped.cur_pos == 0 && stopped.grown_to == 0);
    assert(stopped.d.q.waits == 0 && stopped.d.q.pending.empty());
    ++cases;
    if (enabled) {
        Graph detached;
        token = 127;
        detached.submit_embedding(&token, 1, true);
        token = -1;
        detached.d.q.wait_and_throw();
        assert(detached.d.q.seen == std::vector<int32_t>{127});
        ++cases;
    }
    return cases != (enabled ? 16 : 15);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    source_path = Path(tmp) / "inline.cpp"
    exe = Path(tmp) / "inline"
    source_path.write_text(cpp)
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    flags = shlex.split(os.environ.get("CXXFLAGS", ""))
    subprocess.run([*cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    *flags, str(source_path), "-o", str(exe)], check=True)
    for setting in (None, "0", "true", "10", "1"):
        env = os.environ.copy()
        env.pop("B70_LFM3_INLINE_LOGITS_EMBED", None)
        if setting is not None:
            env["B70_LFM3_INLINE_LOGITS_EMBED"] = setting
        subprocess.run([str(exe), "1" if setting == "1" else "0"], env=env, check=True)
    print("76 LFM3 inline embedding cases passed (host queue stubs only)")
