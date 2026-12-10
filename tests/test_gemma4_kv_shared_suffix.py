#!/usr/bin/env python3
"""Compile the Gemma4 scheduling path with CPU recording stubs, not GPU kernels.

forward_chunk, finish_chunk and forward_wide_batch are compiled verbatim from gemma4_graph.hpp; run_layers keeps its
real signature, layer_limit rule and layer loop header with the device work replaced by recording. The stubs below
(COMMON_STUBS, MOCK_COMMON) are shared with test_gemma4_final_kv_write.py and cover the members those methods touch
since Waves 13-15 (TP ranks, pictures, B70_PROF spans, sampling, the host prefix cache).
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

DEFAULT_SOURCE = (Path(__file__).resolve().parents[1] /
                  "experiments/own-xpu-runtime/b70-engine/src/models/gemma4_graph.hpp")


def method(source, signature):
    start = source.index(signature)
    begin = source.index("{", start)
    depth = 1
    end = begin + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end].replace(" override ", " ")


def flag_fields(source, names):
    """The graph's env-flag members (const bool name = [] { ... }();), verbatim."""
    fields = []
    for name in names:
        field = re.search(r"const bool " + name + r" = \[\] \{.*?\}\(\);", source, re.S)
        if not field:
            raise ValueError(f"Gemma4 flag {name} not found")
        fields.append(field.group())
    return "\n".join(fields) + "\n"


def forward_methods(source):
    """forward_chunk, finish_chunk and forward_wide_batch, verbatim."""
    return "\n".join(method(source, sig) for sig in (
        "int32_t forward_chunk(", "int32_t finish_chunk(", "void forward_wide_batch(")) + "\n"


def run_layers_template(source):
    """run_layers' template head and signature (it is a member template since the picture path)."""
    head = re.search(r"template<bool Image = false>\s+void run_layers\(", source)
    if not head:
        raise ValueError("Gemma4 run_layers template head changed; review this test")
    layers = method(source, "void run_layers(")
    return "template<bool Image = false>\n" + layers, layers[:layers.index("{")]


# Free-function and namespace stubs for the verbatim forward methods and run_layers (any queue type).
COMMON_STUBS = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

struct ProfAccum { bool on = false; };
struct Gemma4ProfSpan {
    template<class Q> Gemma4ProfSpan(Q&, ProfAccum*, const char*) {}
    ~Gemma4ProfSpan() {}
};
namespace sampler {
constexpr uint32_t kNoToken = 0xffffffffu;
template<class... T> void sample_rows_tp(T&&...) { throw std::logic_error("sampling is not part of this test"); }
}
template<class... T> void validate_token_ids(T&&...) {}
namespace b70 {
namespace detail { inline bool verify_mode_flag() { return false; } }
struct VerifyScope { explicit VerifyScope(bool) {} ~VerifyScope() {} };
}
template<class D> struct DevList {
    D* p;
    D& operator[](size_t i) const { assert(i == 0); return p[i]; }
    D* begin() const { return p; }
    D* end() const { return p + 1; }
};
"""

# Members of struct Mock used by the verbatim methods. Needs Mock::Device and a `dev` member declared before it.
MOCK_COMMON = r"""
    struct Picture { std::vector<float> rows; };
    struct HostCache { void on_tokens(int, const int32_t*, int) {} void invalidate() {} } hc;
    struct MtpStub { float* d_h = nullptr; };
    std::unique_ptr<MtpStub> mtp_;
    bool mtp_h_valid_ = false, lm_shard = false;
    int tp = 1;
    ProfAccum prof_prefill_, prof_decode_;
    ProfAccum* active_prof_ = nullptr;
    struct ProfStep {
        template<class G> ProfStep(G*, ProfAccum&, int) {}
        ~ProfStep() {}
    };
    int sampling_ = 0, sampler_scratch_ = 0;
    bool sampling_active() const { return false; }
    std::vector<int32_t> sampling_row_history() const { return {}; }
    template<class Q> int32_t sample_last_row_1rank(Q&, const float*, int, int) { throw std::logic_error("sampling"); }
    int shard_logits(bool) { return 0; }
    void shard_lm_head(int, bool, int) { throw std::logic_error("lm_shard is TP > 1 only"); }
    void sharded_argmax(bool, int, int32_t*) { throw std::logic_error("lm_shard is TP > 1 only"); }
    size_t first_non_vocab(const int32_t*, size_t n) const { return n; }
    int32_t forward_multimodal(const int32_t*, size_t, int, bool) { throw std::logic_error("no pictures here"); }
    Mock& peer(int) { throw std::logic_error("TP > 1 rank in a one-card test"); }
    DevList<Device> devs{&dev};
"""


def harness(source):
    flags = flag_fields(source, ("skip_kv_shared_suffix",))
    _, signature = run_layers_template(source)
    layers = method(source, "void run_layers(")
    # Preserve the real loop limit and loop header, but replace device work
    # with recording. The source guard below ties the model to the writer rule.
    limit = re.search(r"const int layer_limit = [^;]+;", layers)
    bound = re.findall(r"for \(int l = 0; l < layer_limit; \+\+l\) \{", layers)
    if not limit or len(bound) != 1 or "lw.has_kv     = (l < n_layer_kv_from_start);" not in source:
        raise ValueError("Gemma4 layer loop or KV ownership changed; review this test")
    return COMMON_STUBS + PREFIX + MOCK_COMMON + "\n" + flags + forward_methods(source) + \
        "template<bool Image = false>\n" + signature + "{\n" + r"""
        assert(tokens && rows > 0);
        assert(!picture && !Image);
        const int M = rows;
        assert(wide == (slots != nullptr) && wide == (pos_arr != nullptr));
        const int pos = wide ? pos_arr[0] : cur_pos;
        calls.push_back({M, pos, wide, 0});
        """ + limit.group() + "\n        " + bound[0] + r"""
            ++calls.back().layers;
            if (l < n_layer_kv_from_start) writes += M;
        }
    }
    };
    """ + CASES


PREFIX = r"""
struct Queue {
    int waits = 0;
    bool is_in_order() const { return true; }
    void memcpy(int32_t* dst, const int32_t* src, size_t n) { std::copy_n(src, n / sizeof(int32_t), dst); }
    void memcpy(float* dst, const float* src, size_t n) { std::copy_n(src, n / sizeof(float), dst); }
    void wait() {}
    void wait_and_throw() { ++waits; }
};
template<class... T> void launch_rmsnorm(T...) {}
template<class... T> void launch_gemm(T...) {}
template<class... T> void launch_logit_softcap(T...) {}
template<class... T> void launch_argmax(T...) {}
template<class... T> void launch_argmax_batched(T...) {}

struct Mock {
    static constexpr int MAX_PREFILL_CHUNK = 256, MAX_BATCH = 8, MAX_WIDE_BATCH = 8;
    struct Config { int n_layers = 35, n_embd = 1, vocab_size = 32; float rms_eps = 0.01f, final_logit_softcap = 0; } cfg;
    struct Weight { int type = 0; const float* ptr = nullptr; } lm_head;
    struct Device { Queue q; } dev;
    struct Call { int rows, pos; bool wide; int layers; };
    std::vector<Call> calls;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    int wide_slots = 2, cur_pos = 0, slot_ctx = 8192;
    int n_layer_kv_from_start = 15, writes = 0;
    float scratch[MAX_PREFILL_CHUNK]{};
    float *d_x = scratch, *d_norm = scratch, *d_logits = scratch, *output_norm = scratch;
    int32_t result[MAX_WIDE_BATCH]{17, 17, 17, 17, 17, 17, 17, 17};
    int32_t* d_argmax = result;
"""

CASES = r"""
int main() {
    int cases = 0;
    for (const char* env : {static_cast<const char*>(nullptr), "", "0", "1", "10", "true", "1 "}) {
        if (env) setenv("B70_GEMMA4_SKIP_KV_SHARED_SUFFIX", env, 1);
        else unsetenv("B70_GEMMA4_SKIP_KV_SHARED_SUFFIX");
        const bool opt_in = !(env && std::string(env) == "0");
        for (const auto shape : {std::array<int, 2>{35, 15}, {42, 24}, {30, 30}}) {
            for (const int prompt : {1, 255, 256, 257, 511, 512, 513, 2048, 8192}) {
                Mock m;
                m.cfg.n_layers = shape[0];
                m.n_layer_kv_from_start = shape[1];
                int32_t toks[260]{};
                for (int pos = 0; pos < prompt;) {
                    const int count = std::min(256, prompt - pos);
                    const bool last = pos + count == prompt;
                    assert(m.forward_chunk(toks, count, last) == (last ? 17 : -1));
                    const auto call = m.calls.back();
                    assert(!call.wide && call.pos == pos && call.rows == count);
                    assert(call.layers == (!last && opt_in ? shape[1] : shape[0]));
                    pos += count;
                    assert(m.cur_pos == pos && m.wide_slot_len[0] == pos);
                    assert(m.writes == shape[1] * pos);
                    assert(m.dev.q.waits == (last ? 1 : 0));
                }
                for (int invalid : {0, 257}) {
                    const auto before = m.calls.size();
                    try { m.forward_chunk(toks, invalid, false); assert(false); }
                    catch (const std::runtime_error&) {}
                    catch (const std::invalid_argument&) {}
                    assert(m.calls.size() == before && m.cur_pos == prompt);
                }
                if (prompt < m.slot_ctx) {
                    assert(m.forward_chunk(toks, 1, false) == -1);
                    assert(m.calls.back().layers == (opt_in ? shape[1] : shape[0]));
                    int32_t slots[] = {0, 1}, positions[] = {prompt, 0}, out[2]{};
                    m.forward_wide_batch(toks, slots, positions, 2, out);
                    assert(m.calls.back().wide && m.calls.back().layers == shape[0]);
                    assert(m.cur_pos == prompt + 1 && m.wide_slot_len[1] == 1);
                    assert(m.dev.q.waits == 2);
                } else {
                    try { m.forward_chunk(toks, 1, false); assert(false); }
                    catch (const std::runtime_error&) {}
                    assert(m.cur_pos == prompt);
                }
                ++cases;
            }
        }
    }
    std::cout << cases << " Gemma4 CPU scheduling cases passed\n";
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "test.cpp"
        exe = Path(tmp) / "test"
        cpp.write_text(harness(args.source.read_text(encoding="utf-8")), encoding="utf-8")
        cmd = shlex.split(os.environ.get("CXX", "c++")) + [
            "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
        ] + shlex.split(os.environ.get("CXXFLAGS", "")) + [str(cpp), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
