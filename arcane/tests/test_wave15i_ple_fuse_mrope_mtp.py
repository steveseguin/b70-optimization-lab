#!/usr/bin/env python3
"""Wave-15I / 15J CPU gates (no GPU, no engine build).

1. Gemma-4 PLE fusion (B70_GEMMA4_PLE_FUSE): compiles the Wave-15I kernel block of gemma4_graph.hpp verbatim, the
   unfused reference launches verbatim (launch_rmsnorm / launch_add_inplace from shared/xe2_ops.hpp and the existing
   gemma4_ple_ops.hpp tail kernel), with the engine's floating-point flags, and runs them on the OpenCL CPU device
   (B70_TEST_SYCL_DEVICE overrides, e.g. level_zero:gpu). Every output float must be bit-identical:
   - post-FFN tail: launch_gemma4_ple_post_norm_add_scale(x, ffn_out, w, null) == launch_rmsnorm + launch_add_inplace;
   - PLE tail + next attn_norm: launch_gemma4_ple_tail_attn_norm == ple_post_norm_add_scale + launch_rmsnorm;
   - a whole layer chain in the graph's fused order against the unfused order (every attn_norm input and final x).
2. Gemma-4 post fusion (Wave-15J, B70_GEMMA4_POST_FUSE): compiles the Wave-15J kernel block verbatim the same way
   and checks, bit for bit on the same device:
   - post-attention / dense FFN tail: launch_gemma4_ple_post_norm_add_scale(x, y, w, s) == launch_rmsnorm +
     launch_add_inplace [+ launch_scale_by_dev_scalar];
   - MoE tail: launch_gemma4_moe_merge_post_norm_add == rmsnorm(post_ffw_norm_2) + add_inplace(dense, moe) +
     rmsnorm(post_ffw_norm) + add_inplace(x) [+ launch_scale_by_dev_scalar];
   - whole-trunk chains in the graph's fused order against the unfused order (26B-A4B MoE and a dense trunk).
3. Qwen3.5 MTP M-RoPE offset: compiles the real Qwen35Mtp methods (qwen35_mtp.hpp), the real MropePlanner
   (qwen35_vision.hpp) and the graph's delta helpers (qwen35_graph.hpp) against recording stubs with g++. Checks that
   rope_delta = 0 / null keeps the previous launch sequence and arguments, that a nonzero offset moves only the
   RoPE position (never the K/V row or the attention window), and that per-row offsets match the HF rule.
"""
import os
from pathlib import Path
from arcane_include import include_flags
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1]
MODELS = ENGINE / "src/models"
NORM_HC = ENGINE / "include/kernels/norm_hc"


def block(source, start_marker, open_index=None):
    """Text from start_marker through its matching closing brace (and a trailing ';' when present)."""
    start = source.index(start_marker)
    begin = source.index("{", start if open_index is None else open_index)
    depth, end = 1, begin + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    if source[end:end + 1] == ";":
        end += 1
    return source[start:end]


def method(source, signature):
    """A member function from the start of its line through its closing brace."""
    start = source.index(signature)
    line = source.rindex("\n", 0, start) + 1
    return block(source[line:], source[line:start + len(signature)])


def scratch_dir():
    base = os.environ.get("TMPDIR")
    for cand in ("/mnt/fast-ai/arcane-cache/tmp", "/mnt/fast-ai/inkling-cache/tmp"):
        if not base and Path(cand).is_dir():
            base = cand
    return tempfile.TemporaryDirectory(dir=base)


SYCL_MAIN = r"""
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using b70::launch_rmsnorm;
using b70::launch_add_inplace;
using b70::launch_gemma4_ple_post_norm_add_scale;
using b70::launch_gemma4_ple_tail_attn_norm;

size_t g_checked = 0;

void same(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
    if (a.size() != b.size()) throw std::runtime_error(what + ": size");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]))
            throw std::runtime_error(what + ": element " + std::to_string(i) + " differs (" + std::to_string(a[i]) +
                                     " vs " + std::to_string(b[i]) + ")");
    }
    g_checked += a.size();
}

std::vector<float> rnd(std::mt19937& g, size_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

struct Dev {
    sycl::queue& q;
    std::vector<float*> owned;
    float* up(const std::vector<float>& h) {
        float* p = sycl::malloc_device<float>(h.size(), q);
        owned.push_back(p);
        q.memcpy(p, h.data(), h.size() * sizeof(float)).wait();
        return p;
    }
    float* zeros(size_t n) { return up(std::vector<float>(n, 0.0f)); }
    std::vector<float> down(const float* p, size_t n) {
        std::vector<float> h(n);
        q.memcpy(h.data(), p, n * sizeof(float)).wait();
        return h;
    }
    ~Dev() { for (float* p : owned) sycl::free(p, q); }
};

void check_shapes(sycl::queue& q, int M, int E, uint32_t seed) {
    std::mt19937 g(seed);
    Dev d{q, {}};
    const float eps = 1.0e-6f;
    const auto x0 = rnd(g, size_t(M) * E, 3.0f), ffn = rnd(g, size_t(M) * E, 40.0f), ple = rnd(g, size_t(M) * E, 0.02f);
    const auto w_post = rnd(g, E, 1.0f), w_ple = rnd(g, E, 1.0f), w_next = rnd(g, E, 1.0f);
    const std::vector<float> scale{0.37f};
    float *dw_post = d.up(w_post), *dw_ple = d.up(w_ple), *dw_next = d.up(w_next), *dscale = d.up(scale);
    float *dffn = d.up(ffn), *dple = d.up(ple);
    const size_t n = size_t(M) * E;
    // (1) post-FFN tail.
    {
        float *xr = d.up(x0), *xf = d.up(x0), *norm = d.zeros(n);
        launch_rmsnorm(q, dffn, dw_post, norm, M, E, eps);
        launch_add_inplace(q, xr, norm, n);
        launch_gemma4_ple_post_norm_add_scale(q, xf, dffn, dw_post, nullptr, M, E, eps);
        q.wait_and_throw();
        same(d.down(xr, n), d.down(xf, n), "post-FFN tail M=" + std::to_string(M) + " E=" + std::to_string(E));
    }
    // (2) PLE tail + next attn_norm, with and without the layer output scale.
    for (const float* sc : {static_cast<const float*>(nullptr), static_cast<const float*>(dscale)}) {
        float *xr = d.up(x0), *xf = d.up(x0), *nr = d.zeros(n), *nf = d.zeros(n);
        launch_gemma4_ple_post_norm_add_scale(q, xr, dple, dw_ple, sc, M, E, eps);
        launch_rmsnorm(q, xr, dw_next, nr, M, E, eps);
        launch_gemma4_ple_tail_attn_norm(q, xf, dple, dw_ple, sc, dw_next, nf, M, E, eps);
        q.wait_and_throw();
        const std::string tag = std::string(sc ? "scaled" : "unscaled") + " M=" + std::to_string(M) + " E=" + std::to_string(E);
        same(d.down(xr, n), d.down(xf, n), "PLE tail x " + tag);
        same(d.down(nr, n), d.down(nf, n), "PLE tail attn_norm " + tag);
    }
}

// The graph's per-layer order with the GEMMs replaced by fixed per-layer inputs: unfused
//   attn_norm(x) | rmsnorm(ffn, post_ffw) + add | ple_post_norm_add_scale(ple)
// against the fused order (Wave-15I): layer 0 attn_norm via launch_rmsnorm, then per layer the fused post-FFN tail
// and the fused PLE tail that also writes layer l + 1's attn_norm. Every attn_norm output and the final x match.
void check_chain(sycl::queue& q, int M, int E, int L, uint32_t seed) {
    std::mt19937 g(seed);
    Dev d{q, {}};
    const float eps = 1.0e-6f;
    const size_t n = size_t(M) * E;
    const auto x0 = rnd(g, n, 1.0f);
    std::vector<float*> ffn, ple, w_attn, w_post, w_ple, sc;
    for (int l = 0; l < L; ++l) {
        ffn.push_back(d.up(rnd(g, n, 10.0f)));
        ple.push_back(d.up(rnd(g, n, 0.05f)));
        w_attn.push_back(d.up(rnd(g, E, 1.0f)));
        w_post.push_back(d.up(rnd(g, E, 1.0f)));
        w_ple.push_back(d.up(rnd(g, E, 1.0f)));
        sc.push_back(l % 3 == 2 ? nullptr : d.up(std::vector<float>{0.5f + 0.1f * float(l)}));
    }
    float *xr = d.up(x0), *xf = d.up(x0), *nr = d.zeros(n), *nf = d.zeros(n), *tmp = d.zeros(n);
    for (int l = 0; l < L; ++l) {
        launch_rmsnorm(q, xr, w_attn[l], nr, M, E, eps);
        if (l == 0) launch_rmsnorm(q, xf, w_attn[0], nf, M, E, eps);
        q.wait_and_throw();
        same(d.down(nr, n), d.down(nf, n), "chain attn_norm layer " + std::to_string(l));
        launch_rmsnorm(q, ffn[l], w_post[l], tmp, M, E, eps);
        launch_add_inplace(q, xr, tmp, n);
        launch_gemma4_ple_post_norm_add_scale(q, xr, ple[l], w_ple[l], sc[l], M, E, eps);
        launch_gemma4_ple_post_norm_add_scale(q, xf, ffn[l], w_post[l], nullptr, M, E, eps);
        if (l + 1 < L) launch_gemma4_ple_tail_attn_norm(q, xf, ple[l], w_ple[l], sc[l], w_attn[l + 1], nf, M, E, eps);
        else           launch_gemma4_ple_post_norm_add_scale(q, xf, ple[l], w_ple[l], sc[l], M, E, eps);
    }
    q.wait_and_throw();
    same(d.down(xr, n), d.down(xf, n), "chain final x");
}
} // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::cout << "device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    uint32_t seed = 1;
    for (const int E : {2560, 1536, 300, 256})
        for (const int M : {1, 2, 5, 64, 256}) check_shapes(q, M, E, seed++);
    check_chain(q, 1, 2560, 42, 101);   // E4B decode
    check_chain(q, 4, 2560, 42, 102);   // E4B MTP verify rows
    check_chain(q, 1, 1536, 35, 103);   // E2B decode
    std::cout << g_checked << " floats bit-identical (fused vs unfused Gemma-4 PLE kernels)\n";
}
"""


SYCL_MAIN_15J = r"""
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using b70::launch_rmsnorm;
using b70::launch_add_inplace;
using b70::launch_scale_by_dev_scalar;
using b70::launch_gemma4_ple_post_norm_add_scale;
using b70::launch_gemma4_moe_merge_post_norm_add;

size_t g_checked = 0;

void same(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
    if (a.size() != b.size()) throw std::runtime_error(what + ": size");
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]))
            throw std::runtime_error(what + ": element " + std::to_string(i) + " differs (" + std::to_string(a[i]) +
                                     " vs " + std::to_string(b[i]) + ")");
    }
    g_checked += a.size();
}

std::vector<float> rnd(std::mt19937& g, size_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

struct Dev {
    sycl::queue& q;
    std::vector<float*> owned;
    float* up(const std::vector<float>& h) {
        float* p = sycl::malloc_device<float>(h.size(), q);
        owned.push_back(p);
        q.memcpy(p, h.data(), h.size() * sizeof(float)).wait();
        return p;
    }
    float* zeros(size_t n) { return up(std::vector<float>(n, 0.0f)); }
    std::vector<float> down(const float* p, size_t n) {
        std::vector<float> h(n);
        q.memcpy(h.data(), p, n * sizeof(float)).wait();
        return h;
    }
    ~Dev() { for (float* p : owned) sycl::free(p, q); }
};

// The graph's unfused launches (B70_GEMMA4_POST_FUSE=0).
void post_ref(sycl::queue& q, float* x, const float* y, const float* w, const float* sc, float* norm,
              int M, int E, float eps) {
    const size_t n = size_t(M) * E;
    launch_rmsnorm(q, y, w, norm, M, E, eps);
    launch_add_inplace(q, x, norm, n);
    if (sc) launch_scale_by_dev_scalar(q, x, sc, n);
}
void moe_ref(sycl::queue& q, float* x, float* dense_n, const float* moe, const float* w2, const float* w,
             const float* sc, float* moe_n, float* norm, int M, int E, float eps) {
    const size_t n = size_t(M) * E;
    launch_rmsnorm(q, moe, w2, moe_n, M, E, eps);
    launch_add_inplace(q, dense_n, moe_n, n);
    launch_rmsnorm(q, dense_n, w, norm, M, E, eps);
    launch_add_inplace(q, x, norm, n);
    if (sc) launch_scale_by_dev_scalar(q, x, sc, n);
}

void check_shapes(sycl::queue& q, int M, int E, uint32_t seed) {
    std::mt19937 g(seed);
    Dev d{q, {}};
    const float eps = 1.0e-6f;
    const size_t n = size_t(M) * E;
    const auto x0 = rnd(g, n, 3.0f), y = rnd(g, n, 40.0f), dense = rnd(g, n, 1.5f), moe = rnd(g, n, 25.0f);
    float *dy = d.up(y), *dmoe = d.up(moe);
    float *dw = d.up(rnd(g, E, 1.0f)), *dw2 = d.up(rnd(g, E, 1.0f)), *dsc = d.up(std::vector<float>{0.37f});
    for (const float* sc : {static_cast<const float*>(nullptr), static_cast<const float*>(dsc)}) {
        const std::string tag = std::string(sc ? "scaled" : "unscaled") + " M=" + std::to_string(M) + " E=" +
                                std::to_string(E);
        {   // post-attention / dense FFN tail
            float *xr = d.up(x0), *xf = d.up(x0), *norm = d.zeros(n);
            post_ref(q, xr, dy, dw, sc, norm, M, E, eps);
            launch_gemma4_ple_post_norm_add_scale(q, xf, dy, dw, sc, M, E, eps);
            q.wait_and_throw();
            same(d.down(xr, n), d.down(xf, n), "post tail " + tag);
        }
        {   // MoE tail
            float *xr = d.up(x0), *xf = d.up(x0), *dr = d.up(dense), *df = d.up(dense);
            float *moe_n = d.zeros(n), *norm = d.zeros(n);
            moe_ref(q, xr, dr, dmoe, dw2, dw, sc, moe_n, norm, M, E, eps);
            launch_gemma4_moe_merge_post_norm_add(q, xf, df, dmoe, dw2, dw, sc, M, E, eps);
            q.wait_and_throw();
            same(d.down(xr, n), d.down(xf, n), "MoE tail " + tag);
            same(d.down(df, n), dense, "MoE tail leaves dense_n unchanged " + tag);
        }
    }
}

// One trunk with the GEMMs replaced by fixed per-layer inputs, unfused order against the fused order (Wave-15J):
//   post-attention tail, then (MoE) post_ffw_norm_1-normalized dense + raw MoE merged tail or (dense) FFN tail,
//   then layer_output_scale. Every layer's x matches.
void check_chain(sycl::queue& q, int M, int E, int L, bool moe_layers, uint32_t seed) {
    std::mt19937 g(seed);
    Dev d{q, {}};
    const float eps = 1.0e-6f;
    const size_t n = size_t(M) * E;
    float *xr = d.up(rnd(g, n, 1.0f)), *xf = d.zeros(n), *norm = d.zeros(n), *moe_n = d.zeros(n);
    float *dense_r = d.zeros(n), *dense_f = d.zeros(n);
    q.memcpy(xf, xr, n * sizeof(float)).wait();
    for (int l = 0; l < L; ++l) {
        float *attn = d.up(rnd(g, n, 8.0f)), *ffn = d.up(rnd(g, n, 30.0f)), *dense = d.up(rnd(g, n, 1.0f));
        float *w_attn = d.up(rnd(g, E, 1.0f)), *w_post = d.up(rnd(g, E, 1.0f)), *w2 = d.up(rnd(g, E, 1.0f));
        float* sc = l % 5 == 4 ? nullptr : d.up(std::vector<float>{0.6f + 0.01f * float(l)});
        post_ref(q, xr, attn, w_attn, nullptr, norm, M, E, eps);
        launch_gemma4_ple_post_norm_add_scale(q, xf, attn, w_attn, nullptr, M, E, eps);
        if (moe_layers) {
            q.memcpy(dense_r, dense, n * sizeof(float));
            q.memcpy(dense_f, dense, n * sizeof(float));
            moe_ref(q, xr, dense_r, ffn, w2, w_post, sc, moe_n, norm, M, E, eps);
            launch_gemma4_moe_merge_post_norm_add(q, xf, dense_f, ffn, w2, w_post, sc, M, E, eps);
        } else {
            post_ref(q, xr, ffn, w_post, sc, norm, M, E, eps);
            launch_gemma4_ple_post_norm_add_scale(q, xf, ffn, w_post, sc, M, E, eps);
        }
        q.wait_and_throw();
        same(d.down(xr, n), d.down(xf, n), std::string(moe_layers ? "MoE" : "dense") + " chain layer " +
                                          std::to_string(l));
    }
}
} // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    std::cout << "device: " << q.get_device().get_info<sycl::info::device::name>() << "\n";
    uint32_t seed = 1;
    for (const int E : {2816, 3840, 2560, 300, 256})
        for (const int M : {1, 2, 5, 64, 256}) check_shapes(q, M, E, seed++);
    check_chain(q, 1, 2816, 30, true, 201);    // 26B-A4B decode
    check_chain(q, 4, 2816, 30, true, 202);    // 26B-A4B MTP verify rows
    check_chain(q, 1, 3840, 48, false, 203);   // dense trunk decode
    check_chain(q, 3, 2560, 42, false, 204);   // E4B-width dense tails
    std::cout << g_checked << " floats bit-identical (fused vs unfused Gemma-4 post-norm tails)\n";
}
"""


def compile_and_run_sycl(test, blocks, main, name):
    """Build verbatim kernel blocks + the reference launches with the engine's FP flags; run on the test device."""
    icpx = shutil.which("icpx")
    if not icpx:
        print(f"SKIPPED: {name} gate needs icpx (source /opt/intel/oneapi/setvars.sh)", file=sys.stderr)
        test.skipTest("icpx not on PATH")
    ops = (NORM_HC / "xe2_ops.hpp").read_text(encoding="utf-8")
    refs = "\n".join(method(ops, sig) for sig in ("inline void launch_rmsnorm(", "inline void launch_add_inplace(",
                                                   "inline void launch_scale_by_dev_scalar("))
    source = ("#include <sycl/sycl.hpp>\n#include <sycl/ext/intel/experimental/grf_size_properties.hpp>\n"
              "#include <cstddef>\n#include <stdexcept>\n"
              "namespace b70 {\ninline sycl::event prof_emit(sycl::event ev) { return ev; }\n" + refs + "\n}\n"
              '#include "gemma4_ple_ops.hpp"\nnamespace b70 {\n' + "\n".join(blocks) + "\n}\n" + main)
    with scratch_dir() as tmp:
        src, exe = Path(tmp) / f"{name}.cpp", Path(tmp) / name
        src.write_text(source, encoding="utf-8")
        # The engine's floating-point flags (scripts/build.sh COMMON_FLAGS), JIT for the selected device.
        cmd = [icpx, "-fsycl", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-fp-model=precise",
               "-ffp-contract=off", "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt",
               "-Wno-overriding-option", "-I", str(MODELS), *include_flags(), str(src), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        env = dict(os.environ, ONEAPI_DEVICE_SELECTOR=os.environ.get("B70_TEST_SYCL_DEVICE", "opencl:cpu"))
        run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        sys.stdout.write(run.stdout)
        sys.stderr.write(run.stderr)
        return run.returncode


def marked(source, name):
    return source[source.index(f"// BEGIN {name}"):source.index(f"// END {name}")]


HOST_MAIN = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sycl {
struct half { float v; };
struct queue {
    void memcpy(void* d, const void* s, size_t n) { std::memcpy(d, s, n); }
    void wait_and_throw() {}
};
} // namespace sycl

namespace b70 {
inline bool env_flag(const char* name, bool def) {
    const char* e = std::getenv(name);
    return e ? !(e[0] == '0' && e[1] == '\0') : def;
}
struct DevWeight { uint32_t type = 0; const uint8_t* ptr = nullptr; };
namespace ptq10 { inline bool is_prism_quant(uint32_t) { return false; } }
struct Rec { std::string op; int M; int pos; float tag; };
std::vector<Rec> trace;
float* g_q = nullptr;
float* g_k = nullptr;

inline void launch_embed_lookup(sycl::queue&, uint32_t, const uint8_t*, const int32_t* tok, float*, int M, int, float) {
    trace.push_back({"embed", M, -1, float(tok[0])});
}
template <class... A> void launch_mtp_eh_concat(sycl::queue&, float*, const float* h, A...) {
    trace.push_back({"h_in", 0, -1, h[0]});
}
template <class... A> void launch_gemm(A&&...) {}
template <class... A> void launch_rmsnorm(A&&...) {}
template <class... A> void launch_split_q_gate(A&&...) {}
template <class... A> void launch_head_rmsnorm(A&&...) {}
template <class... A> void launch_mul_sigmoid_gate(A&&...) {}
template <class... A> void launch_swiglu(A&&...) {}
template <class... A> void launch_argmax(A&&...) {}
inline void launch_rope(sycl::queue&, float* buf, int M, int, int, int, int pos0, float, bool, const float*) {
    trace.push_back({buf == g_q ? "rope_q" : buf == g_k ? "rope_k" : "rope_?", M, pos0, 0.0f});
}
inline void launch_kv_write_f16(sycl::queue&, float*, float*, sycl::half*, sycl::half*, int M, int pos0, int, int) {
    trace.push_back({"kv_write", M, pos0, 0.0f});
}
template <bool Q8, class A1, class A2, class A3, class A4, class A5, class A6, class A7, class A8, class... R>
void launch_gqa_attn_impl(sycl::queue&, A1, A2, A3, A4, A5, A6, A7, A8, int M, int pos0, R...) {
    trace.push_back({"attn", M, pos0, 0.0f});
}
namespace kernel_plan { template <bool Q8 = false> int ops_dispatch_plan() { return 0; } }

namespace q35_vision {
@VISION@
} // namespace q35_vision

constexpr int E = 4;
struct Mtp {
    static constexpr int MAX_DRAFT = 4;
    static constexpr int MAX_ROWS = 64;
    struct { bool is_moe = false; int n_embd = E, n_ff = 8, n_heads = 2, n_kv_heads = 1, head_dim = 4, rope_dim = 4, vocab = 100,
             max_ctx = 4096; float rope_theta = 1.0e6f, rms_eps = 1.0e-6f; } t;
    static void fail(const char* m) { throw std::runtime_error(m); }
    void lookup_tok_embd(sycl::queue& q, const DevWeight& tok_embd, int M) {
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tok, d_emb, M, t.n_embd, 1.0f);
    }
    void run_moe_ffn(sycl::queue&, int) {}
    float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    float *q_norm = nullptr, *k_norm = nullptr;
    DevWeight eh_proj, wq, wk, wv, wo, wgate, wup, wdown, wgu;
    bool fused_gu = false;
    int draft_vocab = 100;
    sycl::half *k_f16 = nullptr, *v_f16 = nullptr;
    std::vector<int32_t> tok_buf = std::vector<int32_t>(MAX_ROWS), argmax_buf = std::vector<int32_t>(1, 7);
    std::vector<float> q_buf = std::vector<float>(64), k_buf = std::vector<float>(64);
    std::vector<float> hin_buf = std::vector<float>(size_t(MAX_ROWS) * E), h_buf = std::vector<float>(E, -1.0f);
    int32_t* d_tok = tok_buf.data();
    int32_t* d_argmax = argmax_buf.data();
    float *d_emb = nullptr, *d_cat = nullptr, *d_x = nullptr, *d_norm = nullptr;
    float *d_qfull = nullptr, *d_q = q_buf.data(), *d_qgate = nullptr, *d_k = k_buf.data(), *d_v = nullptr;
    float *d_attn = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float* d_h = h_buf.data();
    float* d_hin = hin_buf.data();
    struct {} gqa_splitk_ws;
@MTP@
};

struct Graph {
    bool mrope_on_ = true;
    bool mtp_ = true;
    struct { int vocab_size = 100; } cfg;
    static constexpr int picture_id0 = 1000;
    @PICTURE_ROWS@
    std::unordered_map<int32_t, PictureRow> picture_rows;
    q35_vision::MropePlanner mrope_;
    std::vector<int32_t> mrope_host_;
    std::vector<int32_t> mtp_row_delta_;
@GRAPH@
    int plan_chunk(const std::vector<int32_t>& ids, int cur_pos, const q35_vision::MropePicture& pic,
                   const q35_vision::MropePicture* second = nullptr) {
        for (const auto* image : {&pic, second}) {
            if (!image) continue;
            const int end = image->first_id + image->grid_t * image->grid_h * image->grid_w;
            for (int id = image->first_id; id < end; ++id) picture_rows[id] = {nullptr, end, *image};
        }
        const int M = int(ids.size());
        const auto* tokens = ids.data();
        std::vector<int32_t> pic_clean;
        int rope_pos0 = cur_pos;
        bool rope3d = false, mrope_planned = false;
        q35_vision::MropePlanner mrope_next;
        @PLAN_CHUNK@
        for (int m = 0; m < M; ++m)
            if (lookup[m] != (tokens[m] >= picture_id0 ? 0 : tokens[m]))
                throw std::runtime_error("picture token cleanup");
        if (rope3d != (mrope_on_ && !spans.empty())) throw std::runtime_error("picture span dispatch");
        if (mrope_planned) mrope_ = mrope_next;
        return rope_pos0;
    }
};
} // namespace b70

using namespace b70;

static void expect(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << "\n"; std::exit(1); }
}

// Rope/kv/attn records of one block, in launch order.
struct Block { int M = 0, kv = -1, rope_k = -1, rope_q = -1, attn = -1; float tok = 0, h = 0; };
static std::vector<Block> blocks() {
    std::vector<Block> out;
    for (const auto& r : trace) {
        if (r.op == "embed") { out.push_back({}); out.back().M = r.M; out.back().tok = r.tag; }
        else if (r.op == "h_in") out.back().h = r.tag;
        else if (r.op == "rope_k") { expect(r.M == out.back().M, "rope_k rows"); out.back().rope_k = r.pos; }
        else if (r.op == "rope_q") { expect(r.M == out.back().M, "rope_q rows"); out.back().rope_q = r.pos; }
        else if (r.op == "kv_write") { expect(r.M == out.back().M, "kv rows"); out.back().kv = r.pos; }
        else if (r.op == "attn") { expect(r.M == out.back().M, "attn rows"); out.back().attn = r.pos; }
        else expect(false, "unknown launch");
    }
    trace.clear();
    return out;
}

int main() {
    const bool full = !env_flag("B70_QWEN35_MTP_KV_ONLY_RESYNC", true);
    Mtp mtp;
    g_q = mtp.d_q;
    g_k = mtp.d_k;
    const DevWeight emb, head;
    std::vector<int32_t> tokens(200);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = int32_t(10 + i);
    std::vector<float> hrows(tokens.size() * E);
    for (size_t r = 0; r < tokens.size(); ++r) std::fill_n(hrows.begin() + long(r * E), E, float(r + 1));
    sycl::queue q;
    size_t checks = 0;

    // resync without offsets: the previous sub-chunks (64, 64, 22) with rope position == K/V row (zero regression).
    for (const auto* rd : {static_cast<const int32_t*>(nullptr)}) {
        mtp.resync(q, emb, tokens.data(), hrows.data(), 150, 5, rd);
        const auto b = blocks();
        expect(b.size() == 3 && b[0].M == 64 && b[1].M == 64 && b[2].M == 22, "null offsets keep 64-row sub-chunks");
        for (size_t i = 0; i < b.size(); ++i) {
            const int done = int(i) * 64;
            expect(b[i].kv == 5 + done && b[i].rope_k == b[i].kv, "null offsets: rope == kv position");
            expect(b[i].tok == float(tokens[size_t(done)]), "sub-chunk token pairing");
            expect(b[i].h == (done == 0 ? -1.0f : float(done)), "sub-chunk h pairing");
            if (full) expect(b[i].rope_q == b[i].kv && b[i].attn == b[i].kv, "null offsets: full block positions");
            else expect(b[i].rope_q == -1 && b[i].attn == -1, "kv-only resync");
            ++checks;
        }
    }
    // An all-zero offset array is the same launch sequence as null.
    {
        std::vector<int32_t> zeros(150, 0);
        mtp.resync(q, emb, tokens.data(), hrows.data(), 150, 5, zeros.data());
        const auto b = blocks();
        expect(b.size() == 3 && b[2].M == 22 && b[2].kv == 133 && b[2].rope_k == 133, "zero offsets == null");
        ++checks;
    }

    // Graph helpers on a picture sequence. Picture 1x4x4 (ids 1000..1015): base = seq0 + delta, extent 4, rows 16,
    // so text after it continues at base + 4 (HF get_rope_index): delta -12.
    Graph gr;
    const q35_vision::MropePicture pic{1000, 1, 4, 4};
    std::vector<int32_t> c1{1, 2, 3, 4, 5};
    gr.plan_chunk(c1, 0, pic);
    expect(gr.mtp_rope_delta_rows(5, false) == nullptr, "text-only chunk: null offsets");
    expect(gr.mtp_text_rope_delta() == 0, "text-only: zero draft offset");
    std::vector<int32_t> c2{6};
    for (int i = 0; i < 16; ++i) c2.push_back(1000 + i);
    c2.insert(c2.end(), {7, 8, 9});
    gr.plan_chunk(c2, 5, pic);
    const int32_t* rd = gr.mtp_rope_delta_rows(int(c2.size()), true);
    expect(rd != nullptr, "picture chunk: offsets");
    for (int m = 0; m < int(c2.size()); ++m) {
        const int want = m < 17 ? 0 : -12;   // text before / picture rows keep 0; text after: base(6) + 4 - s
        expect(rd[m] == want, "picture chunk per-row offset");
        if (c2[size_t(m)] < 100) expect(5 + m + rd[m] == gr.mrope_host_[size_t(m)], "text offset == target rope position");
        ++checks;
    }
    expect(gr.mtp_text_rope_delta() == -12, "closed run: draft offset");
    // Feed those offsets to resync: the block splits where the offset changes; only RoPE moves.
    std::vector<int32_t> offs(rd, rd + c2.size());
    mtp.resync(q, emb, c2.data(), hrows.data(), int(c2.size()), 5, offs.data());
    {
        const auto b = blocks();
        expect(b.size() == 2 && b[0].M == 17 && b[1].M == 3, "resync splits at the offset change");
        expect(b[0].kv == 5 && b[0].rope_k == 5, "rows before the change");
        expect(b[1].kv == 22 && b[1].rope_k == 10, "rows after the picture rotate at base + extent");
        expect(b[1].tok == 7.0f && b[1].h == 17.0f, "split keeps token / h pairing");
        if (full) expect(b[1].rope_q == 10 && b[1].attn == 22, "full block: attention window stays at the K/V row");
        checks += 2;
    }
    // Decode after the picture: text rows share one offset.
    std::vector<int32_t> c3{11};
    const auto staged = gr.mrope_host_;
    const int text_base = gr.plan_chunk(c3, 25, pic);
    const int32_t* rd3 = gr.mtp_rope_delta_rows(1, false);
    expect(rd3 && rd3[0] == -12 && 25 + rd3[0] == text_base && staged == gr.mrope_host_,
           "text chunk after a picture uses scalar positions");
    // A picture that ends its chunk leaves the run open: the next text row closes it, so drafts take -12 already.
    Graph open;
    std::vector<int32_t> c4{1, 2};
    for (int i = 0; i < 16; ++i) c4.push_back(1000 + i);
    open.plan_chunk(c4, 0, pic);
    expect(open.mrope_.run_open() && open.mrope_.delta() == 0, "open run");
    expect(open.mtp_text_rope_delta() == -12, "open run: offset after the closing text row");
    {
        auto probe = open.mrope_;
        std::vector<int32_t> pos;
        int pos0 = 0;
        const int32_t id = 5;
        probe.plan(18, 1, &id, [](int) -> const q35_vision::MropePicture* { return nullptr; }, pos, pos0);
        expect(pos0 == 18 - 12, "the target's next text row rotates at s + offset");
    }
    expect(open.mrope_.run_open(), "the probe leaves the planner untouched");
    Graph off;
    off.mrope_on_ = false;
    expect(off.mtp_text_rope_delta() == 0 && off.mtp_rope_delta_rows(20, true) == nullptr,
           "B70_QWEN35_MROPE=0: zero offsets");
    checks += 4;

    // Adjacent picture runs have no text to signal a delta change, and repeated IDs can start a new run.
    {
        const q35_vision::MropePicture second{2000, 1, 3, 5};
        for (const bool repeat : {false, true}) {
            std::vector<int32_t> seq{1, 2};
            for (int i = 0; i < 16; ++i) seq.push_back(1000 + i);
            const int n2 = repeat ? 16 : 15;
            for (int i = 0; i < n2; ++i) seq.push_back((repeat ? 1000 : 2000) + i);
            seq.insert(seq.end(), {3, 4});
            for (const int chunk : {1, 2, 3, 7, 16, 17, 18, 19, 25, 31, 32, 64, 255, 256}) {
                Graph adjacent;
                for (int start = 0; start < int(seq.size()); start += chunk) {
                    const int end = std::min(start + chunk, int(seq.size()));
                    const std::vector<int32_t> ids(seq.begin() + start, seq.begin() + end);
                    const bool has_pic = std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 100; });
                    adjacent.plan_chunk(ids, start, pic, &second);
                    const int32_t* offsets = adjacent.mtp_rope_delta_rows(end - start, has_pic);
                    for (int row = start; row < end; ++row) {
                        const int want = row < 18 ? 0 : row < 18 + n2 ? -12 : repeat ? -24 : -22;
                        if ((offsets ? offsets[row - start] : 0) != want) {
                            std::cerr << "chunk=" << chunk << " row=" << row << " expected=" << want
                                      << " got=" << (offsets ? offsets[row - start] : 0) << "\n";
                            expect(false, "adjacent picture offset across chunks");
                        }
                        ++checks;
                    }
                }
            }
        }
    }

    // draft(): each step at P + i; offset 0 is the previous launch sequence, -12 moves only RoPE.
    for (const int delta : {0, -12}) {
        int32_t out[4] = {};
        mtp.draft(q, emb, head, 3, 30, 3, out, delta);
        const auto b = blocks();
        expect(b.size() == 3, "draft steps");
        for (int i = 0; i < 3; ++i) {
            expect(b[size_t(i)].M == 1 && b[size_t(i)].kv == 30 + i && b[size_t(i)].attn == 30 + i, "draft K/V row");
            expect(b[size_t(i)].rope_q == 30 + i + delta && b[size_t(i)].rope_k == 30 + i + delta, "draft rope position");
            expect(out[i] == 7, "draft token");
            ++checks;
        }
        mtp.resync_after_draft(q, emb, tokens.data(), hrows.data(), 3, 30, delta);
        const auto r = blocks();
        expect(r.size() == 1 && r[0].M == 2 && r[0].kv == 31 && r[0].rope_k == 31 + delta, "decode resync offset");
        ++checks;
    }
    // Default argument: the previous call shape (no offset) is unchanged.
    {
        int32_t out[4] = {};
        mtp.draft(q, emb, head, 3, 40, 2, out);
        const auto b = blocks();
        expect(b.size() == 2 && b[1].rope_k == 41 && b[1].kv == 41, "draft default offset");
        ++checks;
    }
    std::cout << checks << " Qwen35 MTP M-RoPE offset checks passed (" << (full ? "full" : "kv-only")
              << " resync blocks)\n";
}
"""


class Gemma4PleFuseCpu(unittest.TestCase):
    def test_fused_kernels_bit_exact(self):
        graph = (MODELS / "gemma4_graph.hpp").read_text(encoding="utf-8")
        fused = marked(graph, "Wave-15I PLE fusion kernels")
        self.assertIn("struct Gemma4PleTailAttnNormKernel", fused)
        # The graph's fused paths must use exactly these kernels, behind the flag.
        self.assertIn('std::getenv("B70_GEMMA4_PLE_FUSE")', graph)
        self.assertEqual(graph.count("launch_gemma4_ple_tail_attn_norm(q, rk.d_x, rk.d_tmp, lw.ple_post_norm,"), 1)
        self.assertEqual(graph.count("if (ple_fused || post_fused) {"), 1)
        rc = compile_and_run_sycl(self, [fused], SYCL_MAIN, "ple_fuse")
        self.assertEqual(rc, 0, "fused Gemma-4 PLE kernels differ from the unfused launches")


class Gemma4PostFuseCpu(unittest.TestCase):
    def test_post_fusion_bit_exact(self):
        graph = (MODELS / "gemma4_graph.hpp").read_text(encoding="utf-8")
        fused = marked(graph, "Wave-15J post fusion kernels")
        self.assertIn("struct Gemma4MoeMergePostNormAddKernel", fused)
        # The graph's fused paths use exactly these kernels with these arguments, behind the flag.
        self.assertIn('std::getenv("B70_GEMMA4_POST_FUSE")', graph)
        self.assertIn("const bool post_fused = post_fuse && q.is_in_order();", graph)
        self.assertEqual(graph.count("launch_gemma4_ple_post_norm_add_scale(q, rk.d_x, attn_out, lw.post_attn_norm, "
                                     "nullptr,"), 1)
        self.assertEqual(graph.count("launch_gemma4_ple_post_norm_add_scale(q, rk.d_x, ffn_out, lw.post_ffn_norm, "
                                     "tail_scale,"), 1)
        self.assertEqual(graph.count("launch_gemma4_moe_merge_post_norm_add(q, rk.d_x, rk.d_dense_out, moe_out,"), 1)
        self.assertIn("const float* tail_scale = post_fused && !has_ple ? lw.layer_output_scale : nullptr;", graph)
        self.assertIn("} else if (lw.layer_output_scale && !tail_scale) {", graph)
        self.assertIn("launches per full-trunk", graph)
        self.assertNotIn("launches per token", graph)
        rc = compile_and_run_sycl(self, [fused], SYCL_MAIN_15J, "post_fuse")
        self.assertEqual(rc, 0, "fused Gemma-4 post-norm tails differ from the unfused launches")


class Qwen35MtpMropeDelta(unittest.TestCase):
    def test_rope_delta_forwarding(self):
        mtp_src = (MODELS / "qwen35_mtp.hpp").read_text(encoding="utf-8")
        graph = (MODELS / "qwen35_graph.hpp").read_text(encoding="utf-8")
        vision = (MODELS / "qwen35_vision.hpp").read_text(encoding="utf-8")
        mtp = "\n".join(method(mtp_src, sig) for sig in (
            "void run_block(sycl::queue&", "void run_block_kv_only(", "void run_resync_block(",
            "static int uniform_delta_rows(", "void resync(sycl::queue&", "void resync_after_draft(",
            "void draft(sycl::queue&"))
        helpers = "\n".join(method(graph, sig) for sig in (
            "int mtp_text_rope_delta() const", "const int32_t* mtp_rope_delta_rows("))
        axes = vision[vision.index("inline constexpr int MROPE_AXES"):]
        axes = axes[:axes.index("\n") + 1]
        planner = block(vision, "struct MropePicture {") + "\n" + block(vision, "class MropePlanner {")
        # The graph passes the offsets to the drafter (the source contract this gate checks).
        self.assertIn("mtp_->draft(q0, r0.tok_embd, r0.lm_head, cur_tok, P, k, toks + 1, mrope_delta);", graph)
        self.assertIn("mtp_->resync_after_draft(q0, r0.tok_embd, toks, d_vnorm, commit, P, mrope_delta);", graph)
        self.assertIn("row_delta);", graph[graph.index("mtp_->resync(devs[0].q"):][:200])
        rows = block(graph, "struct PictureRow {") + "\n" + block(graph, "struct PictureSpan {")
        start = graph.index("std::vector<PictureSpan> spans;")
        planning = graph[start:graph.index("Qwen35ProfSpan emb_span", start)]
        source = (HOST_MAIN.replace("@VISION@", axes + planner).replace("@MTP@", mtp).replace("@GRAPH@", helpers)
                  .replace("@PICTURE_ROWS@", rows).replace("@PLAN_CHUNK@", planning))
        cxx = shlex.split(os.environ.get("CXX", "c++"))
        with scratch_dir() as tmp:
            src, exe = Path(tmp) / "mtp_delta.cpp", Path(tmp) / "mtp_delta"
            src.write_text(source, encoding="utf-8")
            subprocess.run(cxx + ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                                  str(src), "-o", str(exe)], check=True)
            for kv_only in ("1", "0"):
                run = subprocess.run([str(exe)], env=dict(os.environ, B70_QWEN35_MTP_KV_ONLY_RESYNC=kv_only),
                                     capture_output=True, text=True)
                sys.stdout.write(run.stdout)
                sys.stderr.write(run.stderr)
                self.assertEqual(run.returncode, 0, "Qwen35 MTP M-RoPE offset check failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
