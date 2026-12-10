#!/usr/bin/env python3
"""Run the exact Gemma layer dispatch and forward methods against CPU recording stubs."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from test_gemma4_kv_shared_suffix import DEFAULT_SOURCE, method


def harness(source):
    fields = []
    for name in ("skip_kv_shared_suffix", "stop_at_last_kv_write"):
        field = re.search(r"const bool " + name + r" = \[\] \{.*?\}\(\);", source, re.S)
        if not field:
            raise ValueError(f"Gemma opt-in {name} not found")
        fields.append(field.group())
    layers = method(source, "void run_layers(")
    start = layers.index("const bool write_only_tail =")
    head = layers[:layers.index("{")] + "{"
    return PREFIX + "\n".join(fields) + "\n" + method(source, "int32_t forward_chunk(") + "\n" + \
        method(source, "void forward_wide_batch(") + "\n" + head + r"""
        (void)tokens;
        (void)slots;
        (void)pos_arr;
        auto& q = dev.q;
        q.mark(Prelude);
        const size_t x_elems = static_cast<size_t>(M) * cfg.n_embd;
    """ + layers[start:] + "\n};\n" + CASES


PREFIX = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

enum { Prelude=1, Start=2, QMat=3, QNorm=4, QRot=5, WriteF16=6, WriteQ8=7,
       WideWrite=8, Other=9, Readback=10, Wait=11 };
float qid, layer_begin;

struct Queue {
    bool ordered = true;
    int writers_seen = 0, fail_on_write = 0;
    std::vector<int> trace;
    bool is_in_order() const { return ordered; }
    void mark(int op) {
        if ((op == WriteF16 || op == WriteQ8) && ++writers_seen == fail_on_write)
            throw std::runtime_error("injected synchronous writer enqueue failure");
        trace.push_back(op);
    }
    void memcpy(float*, const float*, size_t) { mark(Other); }
    void memcpy(int32_t* dst, const int32_t* src, size_t n) {
        mark(Readback);
        std::copy_n(src, n / sizeof(int32_t), dst);
    }
    void wait_and_throw() { mark(Wait); }
};
template<class... T> void launch_gemm(Queue& q, int type, T...) {
    q.mark(type == QMat ? QMat : Other);
}
template<class... T> void launch_rmsnorm(Queue& q, const float*, const float* weight, T...) {
    q.mark(weight == &layer_begin ? Start : Other);
}
template<class... T> void launch_head_rmsnorm(Queue& q, const float* dst, T...) {
    q.mark(dst == &qid ? QNorm : Other);
}
template<class... T> void launch_rope(Queue& q, const float* dst, T...) {
    q.mark(dst == &qid ? QRot : Other);
}
#define RECORD(fn, id) template<class... T> int fn(Queue& q, T...) { q.mark(id); return 0; }
RECORD(launch_rope_wide, Other)
RECORD(launch_kv_write_f16, WriteF16)
RECORD(launch_kv_write_q8, WriteQ8)
RECORD(launch_kv_write_wide_f16, WideWrite)
RECORD(launch_kv_write_wide_q8, WideWrite)
RECORD(launch_add_inplace, Other)
RECORD(launch_geglu, Other)
RECORD(launch_moe_route, Other)
RECORD(launch_moe_ffn, Other)
RECORD(launch_gemma4_ple_post_norm_add_scale, Other)
RECORD(launch_gemma4_shared_kv_rmsnorm, Other)
RECORD(launch_scale_by_dev_scalar, Other)
RECORD(launch_logit_softcap, Other)
RECORD(launch_argmax, Other)
RECORD(launch_argmax_batched, Other)
template<bool, class... T> void launch_gqa_attn_impl(Queue& q,T...) { q.mark(Other); }
template<bool, class... T> void launch_gqa_attn_wide_impl(Queue& q,T...) { q.mark(Other); }
void prof_emit(int) {}

struct Mock {
    static constexpr int MAX_PREFILL_CHUNK = 256, MAX_BATCH = 8, MAX_WIDE_BATCH = 8;
    struct Config {
        int n_layers = 5, n_embd = 2, vocab_size = 32, n_heads=8, swa_window=512;
        int n_embd_per_layer=2, expert_count=32, expert_used_count=4, expert_ff_len=16;
        float rms_eps = 0.01f, final_logit_softcap = 30;
    } cfg;
    struct W { int type = 0; const float* ptr = nullptr; } lm_head;
    struct Layer {
        bool has_kv=true, has_wv=true, is_swa=true, is_moe=false, fused_moe_gu=false;
        int kv_source=0, head_dim=256, n_kv_heads=2, rope_dim=256, n_ff=32;
        float rope_theta=10000.0f;
        W wq{QMat}, wk, wv, wo, wgate, wup, wdown, w_router, w_gate_exps, w_up_exps, w_down_exps;
        W ple_inp_gate, ple_proj;
        const float* attn_norm=&layer_begin;
        const float *q_norm=nullptr,*k_norm=nullptr,*post_attn_norm=nullptr,*ffn_norm=nullptr;
        const float *post_ffn_norm=nullptr,*post_ffw_norm_1=nullptr,*router_scale=nullptr,*down_exp_scale=nullptr;
        const float *pre_ffw_norm_2=nullptr,*post_ffw_norm_2=nullptr,*ple_post_norm=nullptr;
        const float *layer_output_scale=&layer_begin;
        float *k_f16=nullptr,*v_f16=nullptr,*k_q8=nullptr,*v_q8=nullptr,*k_sc=nullptr,*v_sc=nullptr;
    };
    struct Device { Queue q; } dev;
    std::vector<Layer> layers;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    int wide_slots=2, cur_pos=511, slot_ctx=8192;
    int n_layer_kv_from_start=3;
    bool has_ple=false, q8_kv=false, fuse_shared_kv_norm=false;
    float inv_sqrt_e=0.7f;
    float scratch[4096]{};
    float *d_x=scratch,*d_norm=scratch,*d_logits=scratch,*output_norm=scratch;
    float *d_q=&qid,*d_k=scratch,*d_v=scratch,*d_attn=scratch,*d_tmp=scratch;
    float *d_gate=scratch,*d_up=scratch,*d_act=scratch,*d_dense_out=scratch,*d_moe_out=scratch;
    float *d_router_logits=scratch,*d_exp_ids=scratch,*d_exp_wts=scratch,*d_moe_act=scratch;
    float *d_ple_all=scratch,*d_ple_act=scratch,*d_ple_tmp=scratch;
    const float* rope_freqs=nullptr;
    int32_t result[MAX_WIDE_BATCH]{17,18}, *d_argmax=result;
    int32_t *d_slots=nullptr,*d_pos=nullptr;
"""

CASES = r"""
int main() {
    int cases=0, optimized=0;
    for (bool suffix : {false,true})
    for (const char* env : {static_cast<const char*>(nullptr),"","0","1","10","true","1 "})
    for (bool ordered : {false,true}) for (bool tail : {false,true})
    for (bool q8 : {false,true}) for (bool has_v : {false,true})
    for (bool fuse_kv : {false,true})
    for (int shape : {0,1,2}) for (int mode : {0,1,2})
    for (int M : {1,3,256}) {
        setenv("B70_GEMMA4_SKIP_KV_SHARED_SUFFIX",suffix ? "1" : "0",1);
        const auto run = [&](const char* option, bool fail) {
            if (option) setenv("B70_GEMMA4_STOP_AT_LAST_KV_WRITE",option,1);
            else unsetenv("B70_GEMMA4_STOP_AT_LAST_KV_WRITE");
            Mock m;
            m.q8_kv=q8; m.dev.q.ordered=ordered; m.has_ple=shape==1;
            m.fuse_shared_kv_norm=fuse_kv && ordered;
            m.n_layer_kv_from_start=tail ? 3 : m.cfg.n_layers;
            m.dev.q.fail_on_write=fail ? m.n_layer_kv_from_start : 0;
            m.layers.resize(m.cfg.n_layers);
            for(int i=0;i<m.cfg.n_layers;i++) {
                auto& l=m.layers[i];
                l.has_kv=i<m.n_layer_kv_from_start;
                l.kv_source=l.has_kv?i:0;
                l.is_moe=shape==2;
                l.has_wv=has_v; l.is_swa=(i%2)==0;
            }
            int32_t tok[256]{}, slots[]{0,1}, pos[]{511,3}, out[2]{};
            try {
                if(mode==2) {
                    m.wide_slot_len[0]=511; m.wide_slot_len[1]=3;
                    m.forward_wide_batch(tok,slots,pos,2,out);
                    assert(out[0]==17&&out[1]==18);
                    assert(m.cur_pos==512&&m.wide_slot_len[1]==4);
                } else {
                    assert(m.forward_chunk(tok,M,mode==1)==(mode==1?17:-1));
                    assert(m.cur_pos==511+M&&m.wide_slot_len[0]==511+M);
                }
                assert(!fail);
            } catch (const std::runtime_error&) {
                assert(fail && mode==0 && m.cur_pos==511 && m.wide_slot_len[0]==0);
            }
            return m.dev.q.trace;
        };
        auto before=run("0",false);
        auto after=run(env,false);
        const bool cut=mode==0&&ordered&&tail&&suffix&&!(env&&std::string(env)=="0");
        if(cut) {
            auto start=std::find(before.rbegin(),before.rend(),Start).base();
            assert(start!=before.begin());
            const auto writer=std::find(start,before.end(),q8?WriteQ8:WriteF16);
            assert(writer!=before.end());
            auto wanted=std::vector<int>(before.begin(),start);
            for(auto it=start; it<=writer; ++it)
                if(*it!=QMat&&*it!=QNorm&&*it!=QRot) wanted.push_back(*it);
            assert(wanted==after && after.back()==(q8?WriteQ8:WriteF16));
            run(env,true);
            ++optimized;
        } else assert(before==after);
        assert(std::count(after.begin(),after.end(),mode==2?WideWrite:q8?WriteQ8:WriteF16)
               == (tail?3:5));
        ++cases;
    }
    std::cout << cases << " Gemma final-write dispatch cases passed (" << optimized
              << " optimized cases and synchronous writer-failure controls)\n";
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = Path(tmp) / "test.cpp", Path(tmp) / "test"
        cpp.write_text(harness(args.source.read_text(encoding="utf-8")), encoding="utf-8")
        flags = shlex.split(os.environ.get("CXXFLAGS", ""))
        cmd = shlex.split(os.environ.get("CXX", "c++")) + [
            "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
        ] + flags + [str(cpp), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
