#!/usr/bin/env python3
"""CPU dispatch/hidden-row test; mock operators do not validate native KV bits."""
import os
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / "src/models/qwen35_mtp.hpp").read_text()
methods = source[source.index("    // The nextn block"):source.index("} // namespace b70")]
cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static int gemms, full_attn, waits;
static std::vector<int> writes;
bool env_flag(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    return value && *value ? std::atoi(value) != 0 : fallback;
}
namespace sycl {
using half = uint16_t;
struct queue {
    void memcpy(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
    void wait_and_throw() { ++waits; }
};
}

struct DevWeight { int type = 0; void* ptr = nullptr; };
namespace ptq10 { inline bool is_prism_quant(int) { return false; } }
#define MOCK(name) template<class... T> void name(T...) {}
MOCK(launch_embed_lookup)
MOCK(launch_mtp_eh_concat)
MOCK(launch_rmsnorm)
MOCK(launch_split_q_gate)
MOCK(launch_head_rmsnorm)
MOCK(launch_rope)
MOCK(launch_mul_sigmoid_gate)
MOCK(launch_swiglu)
#undef MOCK
template<class... T> void launch_gemm(T...) { ++gemms; }
template<bool, class... T> void launch_gqa_attn_impl(T...) { ++full_attn; }
namespace kernel_plan { template<bool = false> int ops_dispatch_plan() { return 0; } }
void launch_argmax(sycl::queue&, float*, int, int32_t* out) { *out = 7; }
void launch_kv_write_f16(sycl::queue&, float*, float*, sycl::half*, sycl::half*,
                         int m, int pos, int, int) {
    for (int i = 0; i < m; ++i) writes.push_back(pos + i);
}
struct Qwen35Mtp {
    static constexpr int MAX_ROWS = 64, MAX_DRAFT = 4;
    struct {
        bool is_moe = false;
        int n_embd=2, n_heads=2, n_kv_heads=1, head_dim=2, rope_dim=2,
            vocab=8, n_ff=4, max_ctx=256;
        float rope_theta=1, rms_eps=1;
    } t;
    struct {} gqa_splitk_ws;
    bool fused_gu = false;
    int draft_vocab = 8;
    float state[2]{-2,-1}, shifted[128]{};
    int32_t tokens[64]{}, pick = -1;
    int32_t *d_tok=tokens, *d_argmax=&pick;
    float *d_h=state, *d_hin=shifted;
    float *enorm{}, *hnorm{}, *head_norm{}, *attn_norm{}, *ffn_norm{}, *q_norm{}, *k_norm{};
    float *d_emb{}, *d_cat{}, *d_x{}, *d_norm{}, *d_qfull{}, *d_q{}, *d_qgate{},
          *d_k{}, *d_v{}, *d_attn{}, *d_gate{}, *d_up{}, *d_act{}, *d_logits{};
    sycl::half *k_f16{}, *v_f16{};
    DevWeight eh_proj, wq, wk, wv, wo, wgate, wup, wdown, wgu;
    static void fail(const char* m) { throw std::runtime_error(m); }
    void lookup_tok_embd(sycl::queue& q, const DevWeight& tok_embd, int M) {
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tok, d_emb, M, t.n_embd, 1.0f);
    }
    void run_moe_ffn(sycl::queue&, int) { assert(false && "dense resync dispatched a routed FFN"); }
""" + methods + r"""
int main(int argc, char** argv) {
    assert(argc == 2);
    const bool fast = std::atoi(argv[1]) != 0;
    sycl::queue q;
    const DevWeight w;
    for (bool fused : {false, true}) {
        for (int p : {0,13,127}) {
            for (int m : {1,2,3,4,5,63,64,65,129}) {
                Qwen35Mtp d;
                d.fused_gu = fused;
                std::vector<int32_t> ids(m, 3);
                std::vector<float> rows(2*m);
                for (int i=0; i<2*m; ++i) rows[i]=static_cast<float>(i+11);
                gemms=full_attn=waits=0;
                writes.clear();
                d.resync(q, w, ids.data(), rows.data(), m, p);
                const int chunks=(m+63)/64;
                assert(gemms == (fast ? 3 : (fused ? 7 : 8))*chunks);
                assert(full_attn == (fast ? 0 : chunks));
                assert(waits == 1 && writes.size() == static_cast<size_t>(m));
                for (int i=0; i<m; ++i) assert(writes[i] == p+i);
                assert(d.state[0] == rows[2*m-2] && d.state[1] == rows[2*m-1]);
                const int last=(chunks-1)*64;
                assert(d.shifted[0] == (last ? rows[2*last-2] : -2));
                assert(d.shifted[1] == (last ? rows[2*last-1] : -1));
                for (int i=1; i<m-last; ++i) {
                    assert(d.shifted[2*i] == rows[2*(last+i)-2]);
                    assert(d.shifted[2*i+1] == rows[2*(last+i)-1]);
                }
                if (p+m+5 > d.t.max_ctx) continue;
                int32_t proposals[4]{};
                gemms=full_attn=waits=0;
                writes.clear();
                d.draft(q,w,w,3,p+m,4,proposals);
                assert(gemms == (fused ? 32 : 36) && full_attn == 4 && waits == 4);
                assert(writes.size() == 4);
                for (int i=0; i<4; ++i) {
                    assert(writes[i] == p+m+i && proposals[i] == 7);
                }
                const int p2=p+m;
                for (int commit=1; commit<=5; ++commit) {
                    float verified[10]{11,12,13,14,15,16,17,18,19,20};
                    int32_t attempted[5]{3,7,7,7,7};
                    gemms=full_attn=waits=0;
                    writes.clear();
                    d.resync_after_draft(q,w,attempted,verified,commit,p2);
                    const bool rest=commit>1;
                    assert(gemms == (rest ? (fast ? 3 : (fused ? 7 : 8)) : 0));
                    assert(full_attn == (rest && !fast ? 1 : 0));
                    assert(waits == static_cast<int>(rest));
                    assert(writes.size() == static_cast<size_t>(commit-1));
                    for (int i=1; i<commit; ++i) {
                        assert(writes[i-1] == p2+i);
                        assert(d.shifted[2*(i-1)] == verified[2*(i-1)]);
                        assert(d.shifted[2*(i-1)+1] == verified[2*(i-1)+1]);
                    }
                    assert(d.state[0] == verified[2*(commit-1)]);
                    assert(d.state[1] == verified[2*(commit-1)+1]);
                }
            }
        }
    }
}
"""

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    src = root / "resync.cpp"
    exe = root / "resync"
    src.write_text(cpp)
    flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror"]
    if os.environ.get("SANITIZE") == "1":
        flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-no-pie"]
    subprocess.run([os.environ.get("CXX", "g++"), *flags, str(src), "-o", str(exe)], check=True)
    # The native dispatcher reads its environment switch once per process.
    for mode in ("0", "1"):
        subprocess.run([str(exe), mode], env=dict(os.environ, B70_QWEN35_MTP_KV_ONLY_RESYNC=mode), check=True)
    print("108 CPU resync cases passed plus commit widths 1–5 (dispatch, positions, hidden rows)")
