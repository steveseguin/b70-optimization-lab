#!/usr/bin/env python3
"""CPU-only Qwen35 regressions. The in-order queue and model math are host doubles."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import random
import re
import shlex
import struct
import subprocess
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
GRAPH = (ROOT / "src/models/qwen35_graph.hpp").read_text()
MTP = (ROOT / "src/models/qwen35_mtp.hpp").read_text()
DEVICE = (ROOT / "include/runtime/device.hpp").read_text()
OPS = (ROOT / "include/kernels/norm_hc/xe2_ops.hpp").read_text()


def section(src, start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def method(src, signature):
    return section(src, signature, "\n    }") + "\n    }"


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def reduce_sum(values):
    # The serial oracle and threaded simulation use the same 16-lane FP32 tree.
    while len(values) > 1:
        half = len(values) // 2
        values = [f32(a + b) for a, b in zip(values, values[half:])]
    return values[0]


def weights(picks):
    total = 0.
    for score, _ in picks:
        total = f32(total + score)
    inv = f32(1 / f32(total + f32(1e-20)))
    return [(idx, struct.pack("f", score * inv)) for score, idx in picks]


def route(pool, slots, logits, top, seed):
    """One thread per subgroup. Tag SLM writes to catch even numerically silent races."""
    slm = {key: [None] * 16 for key in slots}
    maxima, sums, candidates = (slm[key] for key in slots)
    barrier = threading.Barrier(16, timeout=5)
    early_sum, early_pick = threading.Event(), threading.Event()
    picks, races = [], []

    def read(buf, phase):
        data = buf.copy()
        if any(tag != phase for tag, _ in data):
            races.append(phase)
        return [v for _, v in data]

    def subgroup(sg):
        rng = random.Random(100 * seed + sg)
        start = 16 * sg
        row = logits[start:start + 16]
        maxima[sg] = ("max", max(row, default=-1e38))
        barrier.wait()
        # Force overlap at both transitions, in addition to random scheduling jitter.
        if sg == 0:
            early_sum.wait(2)
        time.sleep(rng.random() / 2000)
        mx = max(read(maxima, "max"))
        ex = [f32(math.exp(f32(v - mx))) for v in row]
        sums[sg] = ("sum", reduce_sum(ex + [0.] * (16 - len(ex))))
        early_sum.set()
        barrier.wait()
        if sg == 0:
            early_pick.wait(2)
        time.sleep(rng.random() / 2000)
        total = reduce_sum(read(sums, "sum"))
        inv = f32(1 / total) if total > 0 else 0.
        scores = [f32(x * inv) for x in ex]
        for k in range(top):
            v = max(scores, default=-1e38)
            candidates[sg] = (k, v)
            indices[sg] = start + scores.index(v) if scores else len(logits)
            early_pick.set()
            barrier.wait()
            if sg == 0:
                best = read(candidates, k)
                winner = min(range(16), key=lambda i: (-best[i], indices[i]))
                picks.append((best[winner], indices[winner]))
            barrier.wait()
            idx = picks[k][1] - start
            if 0 <= idx < len(scores):
                scores[idx] = -1e38

    indices = [0] * 16
    list(pool.map(subgroup, range(16)))
    return races, weights(picks)


class Qwen35Host(unittest.TestCase):
    def test_softmax_slm(self):
        kernel = section(OPS, "if (n_experts <= 256) {", "if (sg_id == 0 && lane == 0)")
        # Drive the aliasing model with the kernel's actual stores and corresponding reads.
        slots = [re.search(r"(\w+)\[sg_id\] = " + rhs + ";", kernel)[1]
                 for rhs in ("sg_mx", "sg_sm", "sg_m")]
        for slot, target in zip(slots, ("gmax", "gsum", "sv")):
            self.assertRegex(kernel, rf"float {target} = [^;]*\b{slot}\[lane\]")
        self.assertEqual(kernel.count("it.barrier("), 4)
        with ThreadPoolExecutor(16) as pool:
            # Negative control: the old single-buffer scheme must exhibit both races.
            races, _ = route(pool, ["shared"] * 3, [0.] * 256, 1, 0)
            self.assertEqual(set(races), {"max", "sum"})
            for seed, n in enumerate((1, 15, 16, 17, 63, 128, 191, 255, 256, 256)):
                rng = random.Random(seed)
                logits = [f32(rng.uniform(-20, 20)) for _ in range(n)]
                logits[0] = logits[-1] = 21.0  # tie across subgroups
                if seed == 9:
                    logits = [0.] * n
                top = min(n, 16 if seed % 2 else 8)
                mx = max(logits)
                ex = [f32(math.exp(f32(x - mx))) for x in logits] + [0.] * (256 - n)
                inv = f32(1 / reduce_sum([reduce_sum(ex[i:i+16]) for i in range(0, 256, 16)]))
                oracle = sorted(((f32(ex[i] * inv), i) for i in range(n)), key=lambda p: (-p[0], p[1]))
                races, actual = route(pool, slots, logits, top, seed)
                self.assertFalse(races)
                self.assertEqual(actual, weights(oracle[:top]))

    def test_native_host_paths(self):
        methods = {
            "upload_f32": method(DEVICE, "float* upload_f32("),
            "conv": method(GRAPH, "float* upload_conv1d("),
            "lookup": method(MTP, "void lookup_tok_embd("),
            "host": method(MTP, "void draft(sycl::queue&"),
            "chain": method(GRAPH, "void draft_with_graph_head("),
            "dispatch": section(GRAPH, "if (gpu_mtp_ || prism_active", "\n        }"),
            "rows": section(GRAPH, "const auto is_stop =", "\n        {\n            ::b70::VerifyScope"),
            "accept": section(GRAPH, "int acc = 0;", "if (mtp_adaptive_)"),
            "picture": method(GRAPH, "void require_picture_mode("),
            "switch": section(GRAPH, "const bool gpu_mtp_ =", ";") + ";",
        }
        cpp = HOST
        for name, part in methods.items():
            cpp = cpp.replace("@" + name + "@", part)
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "host"
            cmd = shlex.split(os.environ.get("CXX", "g++"))
            cmd += ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                    "-DB70_SHARED_HOST_ONLY", "-I" + str(ROOT / "include/loaders"),
                    "-I" + str(ROOT / "include/runtime"), "-x", "c++", "-", "-o", str(exe)]
            subprocess.run(cmd, input=cpp, text=True, check=True)
            subprocess.run([exe], check=True)


HOST = r"""
#include "gguf.hpp"
#include <cassert>
#include <functional>
#include <array>
using namespace b70;

namespace sycl {
struct queue {
    std::vector<std::function<void()>> pending;
    int waits = 0, fills = 0, reads = 0;
    const void* draft_ids = nullptr;
    void fill(int32_t* p, int32_t v, int n) {
        ++fills;
        pending.push_back([=]{ std::fill_n(p, n, v); });
    }
    void memcpy(void* dst, const void* src, size_t n) {
        if (src == draft_ids) ++reads;
        pending.push_back([=]{ std::memcpy(dst, src, n); });
    }
    void wait_and_throw() {
        ++waits;
        for (auto& op : pending) op();
        pending.clear();
    }
    void wait() { wait_and_throw(); }
};
}
struct Device {
    sycl::queue q;
    std::vector<float> buf;
    template<class T> T* alloc_dev(size_t n) { buf.resize(n); return buf.data(); }
    @upload_f32@
};
inline bool q35_match_dims(const TensorInfo& t, uint32_t want) noexcept {
    if (t.n_dims < want || t.n_dims > 4) return false;
    for (uint32_t d = want; d < t.n_dims; ++d)
        if (t.ne[d] != 1) return false;
    return true;
}
struct Conv {
    int tp, qk_dim, v_dim_loc;
    Device devs[4]{};
    @conv@
};
void check_conv() {
    constexpr int qk = 16 * 128, v = 32 * 128, width = 2*qk + v;
    for (auto type : {GGML_F32, GGML_F16, GGML_BF16}) {
        TensorInfo ti;
        ti.type = type;
        ti.nbytes = 4 * width * (type == GGML_F32 ? 4 : 2);
        std::vector<uint8_t> raw(ti.nbytes);
        for (size_t i=0; i<raw.size(); ++i) raw[i] = uint8_t(i*17 + (i>>7) + (i>>13));
        ti.host_ptr = raw.data();
        for (unsigned dims : {1u,2u}) {
            ti.n_dims = dims;
            ti.ne[0] = dims == 1 ? 4*width : 4;
            ti.ne[1] = dims == 1 ? 1 : width;
            Conv one{1,qk,v};
            const float* ref = one.upload_conv1d(ti,0);
            for (int tp : {2,4}) {
                Conv graph{tp,qk,v/tp};
                for (int r=0; r<tp; ++r) {
                    const float* shard = graph.upload_conv1d(ti,r);
                    assert(graph.devs[r].buf.size() == size_t(4*(2*qk+v/tp)));
                    assert(!std::memcmp(shard,ref,8*qk*sizeof(float)));
                    assert(!std::memcmp(shard+8*qk,ref+8*qk+r*4*(v/tp),4*(v/tp)*sizeof(float)));
                }
                for (int wrong : {0,1,2}) {
                    TensorInfo bad = ti;
                    if (wrong == 0) --bad.ne[0];
                    if (wrong == 1) --bad.nbytes;
                    if (wrong == 2) bad.type = GGML_Q8_0;
                    try { graph.upload_conv1d(bad,0); assert(false); }
                    catch (const std::invalid_argument&) {}
                }
            }
        }
    }
}

struct DevWeight { uint32_t type=GGML_F32; uint8_t* ptr=nullptr; bool dense_dpas_repacked=false; };
struct RankState { DevWeight tok_embd, lm_head; };
void launch_embed_lookup(sycl::queue& q, uint32_t, uint8_t*, const int32_t* ids, float* out, int, int, float) {
    q.pending.push_back([=]{ *out = float(*ids); });
}
namespace ptq10 {
bool is_prism_quant(uint32_t t) { return t == GGML_PTQ1_0; }
void launch_embed_lookup(sycl::queue& q, uint8_t* w, const int32_t* ids, float* out, int m, int e, int, uint32_t t) {
    ::launch_embed_lookup(q,t,w,ids,out,m,e,1.f);
}
void launch_fwht(sycl::queue& q, float* x, const float*, float*, int, int, bool, int, int, int, int) {
    q.pending.push_back([=]{ *x = -*x; });
}
}
void launch_rmsnorm(sycl::queue& q, float* x, float*, float* h, int, int, float) {
    q.pending.push_back([=]{ *h = *x * 0.3125f; });
}
void launch_gemm(sycl::queue& q, uint32_t, uint8_t*, float* h, float* logits, int n, int, int) {
    q.pending.push_back([=]{
        std::fill_n(logits,n,-1.f);
        logits[int(std::abs(*h)*17) % n] = 1.f;
    });
}
void launch_argmax(sycl::queue& q, float* logits, int n, int32_t* out) {
    q.pending.push_back([=]{ *out = std::max_element(logits, logits+n) - logits; });
}
struct Mtp {
    struct {
        int n_embd=1, vocab=64, prism_block_size=1;
        float rms_eps=0;
        bool prism_inverse_embedding=false, prism_explicit_signs=false;
        const float* prism_embd_signs=nullptr;
    } t;
    int draft_vocab=64;
    int32_t d_tok[1]{}, d_argmax[1]{};
    float d_h[1]{-1.25f}, d_hin[1]{}, d_x[1]{}, head_norm[1]{}, d_logits[64]{}, d_emb[1]{};
    std::vector<uint32_t> trace;
    void fail(const char* msg) { throw std::runtime_error(msg); }
    void run_block(sycl::queue& q, const float* h, int m, int p, int delta) {
        assert(m==1);
        q.pending.push_back([=,this]{
            trace.push_back(std::bit_cast<uint32_t>(*d_emb));
            trace.push_back(std::bit_cast<uint32_t>(*h));
            trace.push_back(p);
            *d_x = *h + *d_emb + float(p + delta) * .125f;
        });
    }
    @lookup@
    @host@
};
struct Graph {
    @switch@
    struct { int n_embd=1, eos_id=9, eot_id=10; float rms_eps=0; } cfg;
    Mtp mtp, *mtp_=&mtp;
    int32_t d_vids[5]{};
    int rotations=0;
    bool q8p_dpas_active() { return true; }
    void invalidate_rotation(RankState&) { ++rotations; }
    void launch_prism_gemm(sycl::queue& q, RankState&, DevWeight& w, float* h, float* logits, int n, int e, int m) {
        launch_gemm(q,w.type,w.ptr,h,logits,n,e,m);
    }
    @chain@
    void run(int32_t* toks, int k, bool prism_active, int tp, int mrope_delta) {
        RankState r0;
        if (prism_active) r0.tok_embd.type = r0.lm_head.type = GGML_PTQ1_0;
        mtp.t.prism_inverse_embedding = prism_active;
        mtp.draft_vocab = 64/tp;
        sycl::queue q0;
        q0.draft_ids = gpu_mtp_ ? d_vids+1 : mtp.d_argmax;
        const int P=37, cur_tok=toks[0];
        @dispatch@
        assert(q0.pending.empty() && q0.waits == (gpu_mtp_ ? 1 : k) && q0.reads == q0.waits);
        if (gpu_mtp_) assert(q0.fills == 1 && !std::memcmp(toks,d_vids,(k+1)*sizeof(int32_t)));
        if (prism_active) assert(rotations == 2*k);
    }
    int verify(const int32_t* toks, int k, const std::vector<int32_t>* stop_ids, const int32_t* tgt, int expected) {
        @rows@
        assert(M == expected);
        @accept@
        return acc+1;
    }
    struct Pic { uint64_t projector_id; };
    struct Encoder { uint64_t mode=1; uint64_t projector_identity() const { return mode; } } encoder, *vision_=&encoder;
    std::unordered_map<uint32_t,Pic> pics_{{7,{1}}};
    @picture@
};
int main() {
    check_conv();
    Graph pic;
    pic.require_picture_mode(7);
    pic.encoder.mode = 0;
    try { pic.require_picture_mode(7); assert(false); }
    catch (const std::invalid_argument& e) {
        assert(std::string(e.what()) == "picture-mode-stale: re-register image after quality mode change");
    }
    pic.pics_.at(7).projector_id = 0;
    pic.require_picture_mode(7);
    for (int k=1; k<=4; ++k) for (int tp : {1,2,4}) for (bool prism : {false,true}) for (int delta : {0,-12}) {
        if (prism && tp!=1) continue;
        unsetenv("B70_QWEN35_GPU_MTP");
        Graph gpu;
        setenv("B70_QWEN35_GPU_MTP","0",1);
        Graph host;
        assert(gpu.gpu_mtp_ && !host.gpu_mtp_);
        std::array<int32_t,5> a{61}, b{61};
        gpu.run(a.data(),k,prism,tp,delta);
        host.run(b.data(),k,prism,tp,delta);
        assert(a == b && gpu.mtp.trace == host.mtp.trace);
        for (int i=0; i<k; ++i) {
            assert(gpu.mtp.trace[3*i+2] == unsigned(37+i));
            assert(a[i+1] >= 0 && a[i+1] < 64/tp);
        }
        // Compare against verifying the whole chain, then stopping on the first target EOS.
        const int32_t toks[]{61,1,2,3,4};
        for (int stop=1; stop<=k+1; ++stop) for (int reject=0; reject<=k; ++reject) {
            const std::vector<int32_t> stops{stop,10};
            int32_t tgt[]{1,2,3,4,63};
            tgt[reject] = 63; // target pick outside a sharded draft vocabulary
            assert(gpu.verify(toks,k,&stops,tgt,stop) == std::min(stop,reject+1));
            tgt[reject] = 10;
            assert(gpu.verify(toks,k,&stops,tgt,stop) == std::min(stop,reject+1));
        }
        int32_t eos[]{61,9,2,3,4}, tgt[]{9,2,3,4,63};
        const std::vector<int32_t> empty;
        assert(gpu.verify(eos,k,nullptr,tgt,1) == 1);
        assert(gpu.verify(eos,k,&empty,tgt,k+1) == k+1);
    }
}
"""

if __name__ == "__main__":
    unittest.main(verbosity=2)
