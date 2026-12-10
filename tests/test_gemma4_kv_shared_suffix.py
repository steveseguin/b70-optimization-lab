#!/usr/bin/env python3
"""Compile the Gemma4 scheduling path with CPU recording stubs, not GPU kernels."""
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


def harness(source):
    flag = re.search(r"const bool skip_kv_shared_suffix = \[\] \{.*?\}\(\);", source, re.S)
    if not flag:
        raise ValueError("Gemma4 suffix opt-in not found")
    forward = method(source, "int32_t forward_chunk(")
    wide = method(source, "void forward_wide_batch(")
    layers = method(source, "void run_layers(")
    signature = layers.split("{", 1)[0]
    # Preserve the real loop limit and for header, but replace device work
    # with recording. The source guard below ties the model to the writer rule.
    bound = re.search(
        r"(?:const int layer_limit = [^;]+;\s+)?"
        r"for \(int l = 0; l < (?:layer_limit|cfg\.n_layers); \+\+l\) \{", layers
    )
    if not bound or "lw.has_kv     = (l < n_layer_kv_from_start);" not in source:
        raise ValueError("Gemma4 layer loop or KV ownership changed; review this test")
    return PREFIX + "\n" + flag.group() + "\n" + forward + "\n" + wide + "\n" + signature + "{\n" + r"""
        assert(tokens && M > 0);
        assert(wide == (slots != nullptr) && wide == (pos_arr != nullptr));
        const int pos = wide ? pos_arr[0] : cur_pos;
        calls.push_back({M, pos, wide, 0});
    """ + bound.group() + r"""
            ++calls.back().layers;
            if (l < n_layer_kv_from_start) writes += M;
        }
    }
    };
    """ + CASES


PREFIX = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Queue {
    int waits = 0;
    void memcpy(int32_t* dst, const int32_t* src, size_t) { *dst = *src; }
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
    int32_t result = 17, *d_argmax = &result;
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
                int32_t toks[256]{};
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
