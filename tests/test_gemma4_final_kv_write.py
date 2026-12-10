#!/usr/bin/env python3
"""Run the exact Gemma layer dispatch and forward methods against CPU recording stubs.

run_layers (whole body, TP / picture / PLE / MoE code included), forward_chunk, finish_chunk, forward_wide_batch and
post_fuse_launches_saved are compiled verbatim from gemma4_graph.hpp. Checks:
- B70_GEMMA4_STOP_AT_LAST_KV_WRITE: a no-logits suffix-skipping chunk stops right after the last KV writer and drops
  only that layer's query work; every other configuration records the same launches as the option off.
- the Wave-15I/15J fusion flags (B70_GEMMA4_PLE_FUSE, B70_GEMMA4_POST_FUSE) do not change that rule, and
  B70_GEMMA4_POST_FUSE=1 removes exactly post_fuse_launches_saved(layer) launches per layer of a full-trunk call
  (the count the startup log prints).
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from test_gemma4_kv_shared_suffix import (COMMON_STUBS, DEFAULT_SOURCE, MOCK_COMMON, flag_fields, forward_methods,
                                          method, run_layers_template)


def harness(source):
    flags = flag_fields(source, ("skip_kv_shared_suffix", "stop_at_last_kv_write", "trim_ple_token_staging",
                                 "ple_fuse", "post_fuse"))
    layers, _ = run_layers_template(source)
    if "const bool write_only_tail =" not in layers:
        raise ValueError("Gemma4 final-KV-write rule changed; review this test")
    saved = method(source, "int post_fuse_launches_saved(")
    return COMMON_STUBS + PREFIX + MOCK_COMMON + flags + forward_methods(source) + saved + "\n" + layers + \
        "\n};\n" + CASES


PREFIX = r"""
enum { Start=2, QMat=3, QNorm=4, QRot=5, WriteF16=6, WriteQ8=7,
       WideWrite=8, Other=9, Readback=10, Wait=11, Upload=12 };
float qid, layer_begin, out_scale;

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
    void wait() {}
    void wait_and_throw() { mark(Wait); }
};
namespace sycl { using queue = ::Queue; }   // run_layers' lambdas name the rank queue type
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
RECORD(launch_embed_lookup, Other)
RECORD(launch_zero_f32, Other)
RECORD(launch_rebase_expert_ids, Other)
RECORD(launch_gemma4_ple_post_norm_add_scale, Other)
RECORD(launch_gemma4_moe_merge_post_norm_add, Other)
// The fused PLE tail also computes the next layer's attn_norm: it is where that layer starts.
RECORD(launch_gemma4_ple_tail_attn_norm, Start)
RECORD(launch_gemma4_shared_kv_rmsnorm, Other)
RECORD(launch_scale_by_dev_scalar, Other)
RECORD(launch_logit_softcap, Other)
RECORD(launch_argmax, Other)
RECORD(launch_argmax_batched, Other)
template<bool = false, class... T> int launch_gemma4_ple_prepare_local(Queue& q, T...) { q.mark(Other); return 0; }
template<bool, class... T> void launch_gqa_attn_impl(Queue& q,T...) { q.mark(Other); }
template<bool, class... T> void launch_gqa_attn_wide_impl(Queue& q,T...) { q.mark(Other); }
template<class... T> void dequant_row(T...) {}
void prof_emit(int) {}
enum { GGML_Q8_0 = 8, GGML_BF16 = 30 };
namespace gemma4_moe_esimd {
inline bool enabled() { return false; }
template<class... T> void launch_m(Queue& q, T...) { q.mark(Other); }
template<class... T> void launch_bf16_m(Queue& q, T...) { q.mark(Other); }
}
struct TPAllReduce { enum { DIAG_OTHER = 0 }; };

struct Mock {
    static constexpr int MAX_PREFILL_CHUNK = 256, MAX_BATCH = 8, MAX_WIDE_BATCH = 8;
    struct Config {
        int n_layers = 5, n_embd = 2, vocab_size = 32, n_heads=8, swa_window=512;
        int n_embd_per_layer=2, expert_count=32, expert_used_count=4, expert_ff_len=16;
        float rms_eps = 0.01f, final_logit_softcap = 30;
    } cfg;
    struct W { int type = 0; const float* ptr = nullptr; } lm_head, tok_embd, ple_model_proj;
    struct Layer {
        bool has_kv=true, has_wv=true, is_swa=true, is_moe=false, fused_moe_gu=false, fused_gu=false, attn_skip=false;
        int kv_source=0, head_dim=256, n_kv_heads=2, n_heads=8, rope_dim=256, n_ff=32;
        float rope_theta=10000.0f;
        W wq{QMat}, wk, wv, wo, wgate, wup, wgu, wdown, w_router, w_gate_exps, w_up_exps, w_down_exps;
        W ple_inp_gate, ple_proj;
        const float* attn_norm=&layer_begin;
        const float *q_norm=nullptr,*k_norm=nullptr,*post_attn_norm=nullptr,*ffn_norm=nullptr;
        const float *post_ffn_norm=nullptr,*post_ffw_norm_1=nullptr,*router_scale=nullptr,*down_exp_scale=nullptr;
        const float *pre_ffw_norm_2=nullptr,*post_ffw_norm_2=nullptr,*ple_post_norm=nullptr;
        const float *layer_output_scale=&out_scale;
        float *k_f16=nullptr,*v_f16=nullptr,*k_q8=nullptr,*v_q8=nullptr,*k_sc=nullptr,*v_sc=nullptr;
    };
    struct Device { Queue q; } dev;
    struct P2pBuffer { uint32_t phase = 0; void flip() {} float* cur() const { return nullptr; } } p2p_partial;
    struct AllReduce {
        size_t p2p_cap = 0;
        template<class... T> float* allreduce_p2p_rank(T&&...) { throw std::logic_error("TP > 1"); }
        template<class... T> void sum_overwrite_rank(T&&...) { throw std::logic_error("TP > 1"); }
        template<class F> void run_parallel(F&&) { throw std::logic_error("TP > 1"); }
    } allreduce;
    bool tp_p2p_on = false;
    std::vector<Layer> layers;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    int wide_slots=2, cur_pos=511, slot_ctx=8192, exp_local=32;
    int n_layer_kv_from_start=3;
    bool has_ple=false, has_moe=false, q8_kv=false, fuse_shared_kv_norm=false;
    size_t partial_elems=0;
    uint32_t ple_emb_type=0;
    int ple_total_dim=10;
    int64_t ple_n_rows=32;
    const uint8_t* ple_table_ptr=nullptr;
    size_t ple_row_bytes=0;
    std::vector<float> h_ple_stage = std::vector<float>(size_t(MAX_PREFILL_CHUNK) * 10);
    std::array<float*, 1> picture_hidden_{};
    float scratch[4096]{};
    float *d_x=scratch,*d_norm=scratch,*d_logits=scratch,*output_norm=scratch;
    float *d_q=&qid,*d_k=scratch,*d_v=scratch,*d_attn=scratch,*d_tmp=scratch,*d_partial=scratch;
    float *d_gate=scratch,*d_up=scratch,*d_act=scratch,*d_dense_out=scratch,*d_moe_out=scratch;
    float *d_router_logits=scratch,*d_exp_wts=scratch,*d_moe_act=scratch;
    float *d_ple_all=scratch,*d_ple_act=scratch,*d_ple_tmp=scratch,*d_ple_tok=scratch,*d_ple_proj=scratch;
    const float *rope_freqs=nullptr,*ple_proj_norm=nullptr;
    int32_t result[MAX_WIDE_BATCH]{17,18}, *d_argmax=result;
    int32_t ids[256]{}, slot_buf[MAX_WIDE_BATCH]{}, pos_buf[MAX_WIDE_BATCH]{}, tok_buf[MAX_PREFILL_CHUNK]{};
    int32_t *d_exp_ids=ids, *d_exp_ids_loc=ids, *d_slots=slot_buf, *d_pos=pos_buf, *d_tokens=tok_buf;

    void ensure_vmm_kv(int, int) {}
    static bool gemma4_ple_can_decode_prefix(uint32_t, int) { return false; }
    template<class... T> void dense_gate_up_geglu(Queue& q, T...) const { q.mark(Other); }
    template<bool Q8, class... T> void picture_swa(Queue& q, T...) const { q.mark(Other); }
"""

CASES = r"""
static void set_env(const char* name, const char* value) {
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

int main() {
    int cases=0, optimized=0, counted=0;
    // Fusion flags: defaults (both on), Wave-15J post fusion off, both off.
    const std::array<std::array<const char*, 2>, 3> fusions{{{nullptr, nullptr}, {nullptr, "0"}, {"0", "0"}}};
    for (const auto& fusion : fusions)
    for (bool suffix : {false,true})
    for (const char* env : {static_cast<const char*>(nullptr),"","0","1","10","true","1 "})
    for (bool ordered : {false,true}) for (bool tail : {false,true})
    for (bool q8 : {false,true}) for (bool has_v : {false,true})
    for (bool fuse_kv : {false,true})
    for (int shape : {0,1,2}) for (int mode : {0,1,2})
    for (int M : {1,3,256}) {
        set_env("B70_GEMMA4_PLE_FUSE", fusion[0]);
        setenv("B70_GEMMA4_SKIP_KV_SHARED_SUFFIX",suffix ? "1" : "0",1);
        const auto run = [&](const char* option, bool fail, const char* post) {
            set_env("B70_GEMMA4_STOP_AT_LAST_KV_WRITE", option);
            set_env("B70_GEMMA4_POST_FUSE", post);
            Mock m;
            m.q8_kv=q8; m.dev.q.ordered=ordered; m.has_ple=shape==1; m.has_moe=shape==2;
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
                l.layer_output_scale=i==1 ? nullptr : &out_scale;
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
            int saved=0;
            for (const auto& l : m.layers) saved+=m.post_fuse_launches_saved(l);
            return std::make_pair(m.dev.q.trace, saved);
        };
        auto before=run("0",false,fusion[1]).first;
        auto after=run(env,false,fusion[1]).first;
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
            run(env,true,fusion[1]);
            ++optimized;
        } else assert(before==after);
        assert(std::count(after.begin(),after.end(),mode==2?WideWrite:q8?WriteQ8:WriteF16)
               == (tail?3:5));
        // A full-trunk call: the post fusion removes exactly the launches the startup log counts.
        if (mode!=0 && ordered && !fusion[1] && env==nullptr) {
            const auto off=run(env,false,"0");
            const auto on=run(env,false,nullptr);
            assert(on.first==after);
            assert(off.first.size()==on.first.size()+size_t(on.second));
            ++counted;
        }
        ++cases;
    }
    std::cout << cases << " Gemma final-write dispatch cases passed (" << optimized
              << " optimized cases and synchronous writer-failure controls, " << counted
              << " post-fusion launch counts)\n";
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
