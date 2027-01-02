"""CPU regression for LFM and MLA prompt lookup, commit state and allocations.

Mock queues run LFM functors and the shared sampler's TP orchestration.
MLA forward logits and cache transport are simulated. JSON parity is
checked separately from allocation counts.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
FLAGS = "-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DB70_SHARED_HOST_ONLY".split()


def section(source, start, stop):
    i = source.index(start)
    return source[i:source.index(stop, i)]


def method(source, signature):
    start = source.index(signature)
    level = 0
    for i in range(source.index("{", start), len(source)):
        level += (source[i] == "{") - (source[i] == "}")
        if not level:
            return source[start:i+1]
    raise ValueError(signature)


def fixture(tree):
    lfm = (tree / "src/models/lfm3_graph.hpp").read_text()
    mla = (tree / "src/models/mla_moe_graph.hpp").read_text()
    sampler = (tree / "include/kernels/sampling/xe2_sampler.hpp").read_text()
    cli = (tree / "tools/b70_engine.cpp").read_text()
    assert cli.count("step_toks.reserve(") == 2
    assert "configure_lookup(logits_capacity_ - 1);" in mla
    assert "init_conv_storage();" in lfm
    pieces = {
        "sampler": section(sampler, "struct RankLogits {", "#endif  // B70_SAMPLER_HAS_SYCL"),
        "conv": (method(lfm, "inline void require_in_order(") + "\n" +
                 section(lfm, "template <int LCache>\nstruct ShortconvKernel", "// Each (time, channel)") +
                 section(lfm, "struct CommitConvStatesKernel", "} // namespace lfm3_detail")),
        "lfm": "\n".join(method(lfm, sig) for sig in (
            "int d_conv()", "static size_t elems(", "void init_conv_storage()", "void reset()",
            "size_t hc_visit(", "static bool is_stop(", "void append_lookup_history(", "void commit_tokens(",
            "void decode_step_mtp(")).replace("size_t hc_visit(", "template<class Fn> size_t hc_visit("),
        "mla_fields": section(mla, "RuntimePromptLookup lookup_;", "    int speed_topk_"),
        "logits": next(line for line in mla.splitlines() if "rk.logits = d.alloc_dev" in line),
        "mla": (section(mla, "void reserve_sampling_history(", "    bool host_bf16_shape()") +
                section(mla, "bool set_runtime_option(", '        if (key == "decode_wire")') +
                "        return false;\n    }\n" +
                "\n".join(method(mla, sig) for sig in (
                    "void set_sampling(", "void set_serve_mode(", "void reset()", "void sample_logits(",
                    "static bool is_stop(", "void forward_verify_batch(", "void commit_tokens(",
                    "int32_t forward_chunk(", "void decode_step_mtp(", "int32_t prefill_tokens("))),
    }
    result = CPP
    for key, value in pieces.items():
        assert result.count("@"+key+"@") == 1
        result = result.replace("@"+key+"@", value)
    return re.sub(r"^ *#pragma unroll *$", "", result, flags=re.M)


CPP = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <utility>
#include <vector>
#include "dispatch_m.hpp"
#include "lfm3_swa_kv_ring.hpp"
#include "prompt_lookup.hpp"
#include "prof_step_stub.hpp"
#include "xe2_sampler.hpp"
#include "sampler_plan_config.hpp"

#ifndef B70_SHARED_HOST_ONLY
#error CPU-only fixture
#endif
#ifdef NDEBUG
#error assertions must be enabled
#endif

// Count C++ scalar, array, aligned and nothrow allocations, including STL
// containers. Fail on the first counted interval with any allocation.
static size_t heap_calls = 0, checks = 0, counted_calls = 0;
[[gnu::noinline]] void* operator new(size_t n) {
    ++heap_calls;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t n, std::align_val_t a) {
    ++heap_calls;
    void* p = nullptr;
    if (!posix_memalign(&p, size_t(a), n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) { return ::operator new(n); }
void* operator new[](size_t n, std::align_val_t a) { return ::operator new(n, a); }
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](size_t n, const std::nothrow_t& t) noexcept { return ::operator new(n, t); }
void* operator new(size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](size_t n, std::align_val_t a, const std::nothrow_t& t) noexcept {
    return ::operator new(n, a, t);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { ::operator delete(p); }

template<class F> void no_alloc(F f) {
    const size_t before = heap_calls;
    f();
    ++checks;
    counted_calls += heap_calls - before;
    assert(heap_calls == before);
}

namespace sycl {
using half = uint16_t;
namespace ext::oneapi::experimental { struct properties_tag {}; }
template<int D> struct nd_item {
    size_t index[D];
    size_t get_global_id(int i) const { return index[i]; }
};
template<int D> struct nd_range {
    std::array<size_t,D> global,local;
    nd_range(std::array<size_t,D> g,std::array<size_t,D> l): global(g),local(l) {}
};
struct queue {
    int id = 0, submits = 0, waits = 0;
    bool ordered = true, fail = false;
    size_t last_copy_bytes = 0;
    bool is_in_order() const { return ordered; }
    bool operator==(const queue& q) const { return id == q.id; }
    void wait() { ++waits; }
    void wait_and_throw() { wait(); if (fail) throw std::runtime_error("mock drain"); }
    void memcpy(void* dst, const void* src, size_t n) { last_copy_bytes = n; std::memcpy(dst, src, n); }
    void memset(void* dst, int value, size_t n) { std::memset(dst, value, n); }
    template<class K> int parallel_for(nd_range<2> r, K k) {
        ++submits;
        if (fail) throw std::runtime_error("mock submit");
        assert(r.local[0] == 1 && r.local[1] == 256 && r.global[1] % 256 == 0);
        for (size_t l = r.global[0]; l-- > 0;)
            for (size_t i = r.global[1]; i-- > 0;) k(nd_item<2>{l, i});
        return 0;
    }
};
// Fixed backing for the simulated device allocator. It is deliberately
// separate from host heap accounting. No device API or runtime is linked.
alignas(64) static std::byte arena[16 << 20];
static size_t cursor = 0;
template<class T> T* malloc_device(size_t n, queue&) {
    size_t pos = (cursor + 63) & ~size_t(63);
    cursor = pos + n * sizeof(T);
    assert(cursor <= sizeof arena);
    return ::new (arena + pos) T[n]{};
}
void free(void*, queue&) {}
void free(void* p, int) { ::operator delete(p); }
}

namespace b70::sampler {
struct MaskLaunch {
    size_t bytes;
    uint32_t stride, base, bits;
    bool operator==(const MaskLaunch&) const = default;
};
static std::vector<MaskLaunch>* mask_launches = nullptr;
void launch_apply_allowed_mask(sycl::queue& q, float* row, uint32_t M, uint32_t V, uint32_t off,
                               const uint32_t* mask, uint32_t stride, uint32_t base, uint32_t bits) {
    if (mask_launches) mask_launches->push_back({q.last_copy_bytes,stride,base,bits});
    for (uint32_t m=0; m<M; ++m)
        apply_allowed_mask_cpu(row + m*V, V, off, mask + m*stride, base, bits);
}
void launch_apply_rep_penalty_and_ban(sycl::queue&, float* row, uint32_t M, uint32_t V, uint32_t off,
        const int32_t* hist, uint32_t stride, const int32_t* hn, int last, const int32_t* anc, int,
        const int32_t*, const int32_t* ban, int nb, float rep) {
    assert(!anc);
    for (uint32_t m=0; m<M; ++m)
        apply_rep_penalty_and_ban_cpu(row+m*V,V,off,hist+m*stride,hn[m],last,nullptr,0,ban,nb,rep);
}
void launch_row_max(sycl::queue&, const float* x, uint32_t M, uint32_t V, uint32_t off, RowMax* rm) {
    for (uint32_t m=0; m<M; ++m) rm[m] = shard_row_max({x+m*V,V,off});
}
void launch_sample_stats_gumbel(sycl::queue&, const float* x, uint32_t M, uint32_t V, uint32_t off,
        const float* gm, float inv, float min_p, const uint64_t* cuts, uint64_t seed, const uint64_t* pos,
        bool gumbel, MassCount* mc, ScoredTok* best) {
    for (uint32_t m=0; m<M; ++m) {
        ShardView s{x+m*V,V,off};
        uint64_t cut = cuts ? cuts[m] : kNoCut;
        mc[m] = shard_mass_le(s,gm[m],inv,min_p,cut);
        if (gumbel) best[m] = shard_gumbel_best(s,gm[m],inv,min_p,cut,seed,pos[m]);
    }
}
void launch_local_topk(sycl::queue&, const float* x, uint32_t M, uint32_t V, uint32_t off,
                       uint32_t k, Cand* out, uint32_t* counts) {
    std::array<Cand,1024> local{};
    assert(V <= local.size());
    for (uint32_t m=0; m<M; ++m) {
        uint32_t n=0;
        for (uint32_t j=0; j<V; ++j) {
            auto v = canon_logit(x[m*V+j]);
            if (live_logit(v)) local[n++]={v,off+j};
        }
        std::sort(local.begin(),local.begin()+n,[](auto a, auto b){
            return order_key(a.logit,a.id)<order_key(b.logit,b.id);
        });
        counts[m] = std::min(n,k);
        std::copy_n(local.begin(), counts[m], out+m*k);
    }
}
@sampler@
} // namespace b70::sampler

// Only expose ModelGraph's real selection wrapper to the CPU queue types.
#define B70_SAMPLER_HAS_SYCL 1
#include "model_sampling.hpp"
#undef B70_SAMPLER_HAS_SYCL
using namespace b70;
using Tokens = std::vector<int32_t>;
struct Device {
    sycl::queue q;
    int ctx = 0;
    bool oom = false, low = false;
    std::vector<void*> allocs;
    size_t total_vram_bytes = 0;
    template<class T> T* alloc_dev(size_t n) {
        if (oom) throw std::bad_alloc();
        T* p = static_cast<T*>(::operator new(n*sizeof(T)));
        allocs.push_back(p);
        total_vram_bytes += n*sizeof(T);
        return p;
    }
    ~Device() { for (auto p : allocs) sycl::free(p,ctx); }
};
namespace hc_glue {
struct GraphHostCache {
    bool serve_mode = false;
    Tokens hist;
    void init(const char*,int) {}
    bool active(int) const { return serve_mode; }
    void on_reset() { hist.clear(); }
    void on_tokens(int, const int32_t* t, int n) {
        if (serve_mode) hist.insert(hist.end(),t,t+n);
    }
};
template<class Emit, class... Args>
void emit_kv(Emit f, bool, size_t, size_t, float* k, Args...) { f(k,sizeof(float),false); }
template<class G> int prefill(G& g, const int32_t* t, size_t n, int, int) {
    assert(g.in_prefill);
    const int restored = g.warm ? int(n)-2 : 0;
    if (restored) {
        g.hc.on_tokens(1,t,restored);
        g.cur_pos += restored;
    }
    g.commit_tokens(t+restored,int(n)-restored);
    return 42;
}
}
namespace lfm3_detail {
int kernel_properties() { return 0; }
void prof_emit(int) {}
@conv@
}

static const Tokens prefix{1,2,3,10,11,12,13,14,15,16,1,2};
static constexpr int vocab = 521;
static std::unique_ptr<json_schema::Engine> json_object() {
    std::vector<std::string> pieces(vocab);
    for (int i=0; i<256; ++i) pieces[i]=std::string(1,char(i));
    return std::make_unique<json_schema::Engine>(
        json_schema::Vocabulary(std::move(pieces),256),json_schema::Schema::json_object());
}

struct Lfm : ModelGraph {
    struct Layer {
        bool is_conv = false, kv_ring = false;
        float *conv_state = nullptr, *verify_window = nullptr;
        float key = 0, *k_f16 = nullptr, *v_f16 = nullptr;
        int8_t *k_q8 = nullptr, *v_q8 = nullptr;
        sycl::half *k_sc = nullptr, *v_sc = nullptr;
    };
    struct Config { int n_embd, swa_window = 256, vocab_size = vocab; std::vector<int> layer_kv_heads; } cfg;
    std::vector<Layer> layers;
    size_t conv_layers_=0;
    float *conv_states_=nullptr, *verify_windows_=nullptr;
    Device storage;
    Device* dev=&storage;
    int cur_pos=0, max_ctx=4096, lookup_draft_k_=7, l_cache, kv_dim=1;
    bool seq_had_picture_=false, vision_=false, in_prefill_=false, q8_kv=false;
    size_t last_cut_len_=7;
    RuntimePromptLookup lookup_;
    Tokens lookup_hist_;
    hc_glue::GraphHostCache hc;
    int reject=-1, verified=0;
    bool fail_sample=false;
    int prof_decode_ = 0;
    struct ProfStep {
        int tokens;
        ProfStep(Lfm&, int&, int n) : tokens(n) {}
    };
    Lfm(int count,int width,int D) : l_cache(D+1) {
        cfg.n_embd=width;
        for (int l=0; l<count; ++l) {
            if (!(l%3)) cfg.layer_kv_heads.push_back(2);
            cfg.layer_kv_heads.push_back(0);
        }
        cfg.layer_kv_heads.push_back(2);
        layers.resize(cfg.layer_kv_heads.size());
        init_conv_storage();
        assert(conv_layers_==size_t(count));
        assert(dev->allocs.size()==(count?2u:0u));
        size_t ordinal=0;
        for (size_t l=0; l<layers.size(); ++l) {
            auto& lw=layers[l];
            lw.is_conv = !cfg.layer_kv_heads[l];
            if (lw.is_conv) {
                assert(lw.conv_state==conv_states_+ordinal*D*width);
                assert(lw.verify_window==verify_windows_+ordinal*(D+8)*width);
                ++ordinal;
            } else {
                lw.key=float(-int(l)-1);
                lw.k_f16=&lw.key;
                assert(!lw.conv_state && !lw.verify_window);
            }
        }
        lookup_.configure(7);
        reset();
        assert(last_cut_len_==0);
        commit_tokens(prefix.data(),int(prefix.size()));
    }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return dev->total_vram_bytes; }
    bool supports_json_schema() const override { return true; }
    int32_t forward_chunk(const int32_t* t,int n,bool) override { commit_tokens(t,n); return 42; }
    // Known per-layer values distinguish stale, rejected and adjacent rows.
    void forward_verify_batch(const int32_t*, int M, int32_t* sampled,const Tokens*,
                              const JsonVerifyPlan* = nullptr) {
        verified=M;
        for (int i=0; i<M; ++i) sampled[i]=(i==reject?42:10+i);
        for (size_t l=0; l<conv_layers_; ++l) {
            auto* win=verify_windows_+l*(d_conv()+8)*cfg.n_embd;
            std::copy_n(conv_states_+l*d_conv()*cfg.n_embd,d_conv()*cfg.n_embd,win);
            for (int i=0; i<8*cfg.n_embd; ++i)
                win[d_conv()*cfg.n_embd+i]=i<M*cfg.n_embd?float(1+l*100000+i):-999.f;
        }
        if (fail_sample) throw std::runtime_error("sampling failed");
    }
    @lfm@
};

static void test_lfm_decode() {
    int cases=0;
    for (int d=2; d<=6; ++d) for (int count : {0,1,7,30}) {
        Lfm g(count,127,d);
        auto snapshot=[&](auto& bytes,bool restore) {
            size_t end=0;
            auto n=g.hc_visit(0,g.cur_pos,[&](void* p,size_t off,size_t len,bool vmm) {
                assert(!vmm && off==end);
                if (restore) std::memcpy(p,bytes.data()+off,len);
                else {
                    bytes.resize(off+len);
                    std::memcpy(bytes.data()+off,p,len);
                }
                end+=len;
            });
            assert(n==end && n==sizeof(float)*(count*d*127+g.layers.size()-count));
        };
        const size_t words=size_t(count)*d*127;
        for (size_t i=0;i<words;++i) g.conv_states_[i]=-float(i+1);
        std::vector<unsigned char> bytes;
        snapshot(bytes,false);
        for (int a=0; a<=7; ++a) for (int eos=0; eos<=1; ++eos) {
            g.last_cut_len_=7;
            g.reset();
            assert(g.last_cut_len_==0);
            for (size_t i=0;i<words;++i) assert(g.conv_states_[i]==0);
            snapshot(bytes,true);
            g.commit_tokens(prefix.data(),int(prefix.size()));
            g.reject=eos?-1:a;
            Tokens stops, out;
            if (eos) stops.push_back(10+a);
            int nd=-1,na=-1;
            auto& q=g.dev->q;
            q.submits=0;
            g.decode_step_mtp(3,8,out,&nd,&na,&stops);
            assert(nd==7 && na==a && g.verified==8 && out.size()==size_t(a+1));
            assert(out.back()==(eos?10+a:42) && q.submits==(count?1:0));
            assert(g.cur_pos==int(prefix.size())+a+1);
            assert(g.lookup_hist_.back()==(a?9+a:3));
            for (size_t i=0;i<words;++i) {
                size_t l=i/(d*127), j=i%(d*127)+(a+1)*127;
                float want=j<size_t(d*127)?-float(l*d*127+j+1):float(l*100000+j-d*127+1);
                assert(g.conv_states_[i]==want);
            }
            ++cases;
        }
        if (!count) continue;
        for (int fault=0;fault<3;++fault) {
            g.reset(); snapshot(bytes,true);
            g.commit_tokens(prefix.data(),int(prefix.size()));
            g.fail_sample=(fault==0);
            g.dev->q.ordered=(fault!=1);
            g.dev->q.fail=(fault==2);
            Tokens out;
            bool caught=false;
            try { g.decode_step_mtp(3,8,out,nullptr,nullptr,nullptr); }
            catch (const std::exception&) { caught=true; }
            assert(caught && g.lookup_hist_==prefix && g.cur_pos==int(prefix.size()));
            for (size_t i=0; i<words; ++i) assert(g.conv_states_[i]==-float(i+1));
        }
    }
    Lfm g(3,127,6);
    // The usual first draft (10) is legal JSON whitespace. Force an illegal first byte.
    g.lookup_hist_[3]='x';
    g.set_json_mode(json_object(),vocab);
    Tokens out;
    int nd=-1,na=-1;
    g.decode_step_mtp(3,8,out,&nd,&na,nullptr);
    assert(nd==0 && na==0 && g.verified==1 && g.dev->q.submits==1);
    g.dev->q.submits=0;
    g.decode_step_mtp(4,1,out,&nd,&na,nullptr);
    assert(nd==0 && na==0 && g.dev->q.submits==0);
    std::printf("PASS LFM decode / warm restore / EOS: %d cases, JSON truncation, no-match, errors\n",cases);
}

template<int K> void test_conv(size_t& layouts,size_t& words) {
    constexpr int D=K-1;
    std::mt19937 rnd(K);
    auto random=[&]() { return float(int(rnd()%10001)-5000)/3072.f; };
    for (int width : {127,2048}) for (int layers : {1,7,30}) {
        Lfm g(layers,width,D);
        const size_t state=D*width, window=(D+8)*width;
        std::vector<float> ref(layers*state), taps(K*width), in(9*3*width), y(9*width), expected(width);
        std::generate(ref.begin(),ref.end(),random);
        std::generate(taps.begin(),taps.end(),random);
        std::copy(ref.begin(),ref.end(),g.conv_states_);
        auto run=[&](float* state_ptr, float* win, float* out, int start,int n) {
            lfm3_detail::ShortconvKernel<K> kernel{in.data()+start*3*width,taps.data(),state_ptr,win,out,n,width};
            for (int e=0;e<width;++e) kernel(sycl::nd_item<1>{size_t(e)});
        };
        for (int M=1;M<=8;++M) for (int C=1;C<=M;++C) {
            std::fill_n(g.verify_windows_,window*layers,std::numeric_limits<float>::quiet_NaN());
            for (int l=0;l<layers;++l) {
                std::generate(in.begin(),in.end(),random);
                auto* live=g.conv_states_+state*l;
                auto* serial=ref.data()+state*l;
                auto* win=g.verify_windows_+window*l;
                run(live,win,y.data(),0,M);
                assert(!std::memcmp(live,serial,state*sizeof(float)));
                for (int i=0;i<C;++i) {
                    run(serial,nullptr,expected.data(),i,1);
                    assert(!std::memcmp(expected.data(),y.data()+i*width,width*sizeof(float)));
                }
                assert(!std::memcmp(serial,win+C*width,state*sizeof(float)));
                if (C<M) assert(std::memcmp(serial,win+(C+1)*width,state*sizeof(float)));
            }
            auto& q=g.dev->q;
            q.submits=0;
            lfm3_detail::launch_commit_conv_states(q,g.conv_states_,g.verify_windows_,layers,D,width,C);
            assert(q.submits==1);
            assert(!std::memcmp(g.conv_states_,ref.data(),ref.size()*sizeof(float)));
            ++layouts;
            words+=ref.size();
        }
        // Continue with one ordinary token after the final verifier.
        for (int l=0;l<layers;++l) {
            run(g.conv_states_+state*l,nullptr,y.data(),8,1);
            run(ref.data()+state*l,nullptr,expected.data(),8,1);
            assert(!std::memcmp(y.data(),expected.data(),width*sizeof(float)));
        }
        assert(!std::memcmp(g.conv_states_,ref.data(),ref.size()*sizeof(float)));
    }
}

static void test_lookup() {
    constexpr int cap=4096;
    Tokens hist(cap);
    std::mt19937 rnd(20261211);
    size_t comparisons=0;
    for (int gram=2;gram<=8;++gram) for (int depth : {0,1,5,7}) {
        RuntimePromptLookup fixed, original;
        fixed.configure(depth,gram,cap);
        original.configure(depth,gram);
        for (int epoch=0;epoch<3;++epoch) {
            // Shrink with a replaced prefix in epoch 1. Explicit reset in 2.
            if (epoch==2) { fixed.clear(); original.clear(); }
            for (int i=0;i<cap;++i) hist[i]=epoch==0?int(rnd()):epoch==1?int(rnd()%13):i%19;
            for (int n=0;n<=cap;++n) {
                const int cur=epoch==2?n%19:int(rnd()%13);
                const int budget=int(rnd()%12)-1;
                int32_t a[9]{},b[9]{};
                int na=-1;
                no_alloc([&]{na=fixed.propose(hist.data(),n,cur,budget,a+1);});
                const int nb=original.propose(hist.data(),n,cur,budget,b+1);
                assert(na==nb && !std::memcmp(a,b,sizeof a));
                ++comparisons;
            }
        }
    }
    RuntimePromptLookup fixed;
    fixed.configure(7,3,cap);
    int32_t out[8]{};
    // Longest match wins over a newer bigram. Bigram fallback is latest.
    Tokens t{4,1,2,11,12,8,1,2,33,34,4,1};
    assert(fixed.propose(t.data(),int(t.size()),2,2,out)==2 && out[0]==11 && out[1]==12);
    fixed.clear();
    t[t.size()-2]=7;
    assert(fixed.propose(t.data(),int(t.size()),2,2,out)==2 && out[0]==33 && out[1]==34);
    bool rejected=false;
    try { fixed.sync(hist.data(),cap+1); } catch (const std::length_error&) { rejected=true; }
    assert(rejected);
    // Positive control: an unreserved map must trip the counter.
    RuntimePromptLookup sparse;
    sparse.configure(7);
    const auto before=heap_calls;
    sparse.sync(hist.data(),cap);
    assert(heap_calls>before);
    std::printf("PASS lookup: %zu proposals vs sparse oracle, positive control %zu allocations\n",
                comparisons,heap_calls-before);
}

struct MlaMoeGraph : ModelGraph {
    static constexpr int TP_MAX_RANKS=4, chunk_limit=8, max_ctx=4096, wide_slots=1;
    struct Rank {
        struct { int N; } lm_head;
        float* logits=nullptr;
        struct {
            float current=0;
            int resets=0;
            void reset() { ++resets; }
            float* cur() { return &current; }
        } p2p_partial;
        float* partial=nullptr;
    };
    struct {
        bool p2p=false;
        int enqueued=0, cleared=0;
        std::array<sycl::queue*,TP_MAX_RANKS> queues{};
        std::array<int,TP_MAX_RANKS> before{};
        bool has_p2p() const { return p2p; }
        void enqueue_p2p_timeout(int r, sycl::queue& q) {
            assert(p2p && r==enqueued && r<TP_MAX_RANKS && q.id==r);
            for (int i=0;i<enqueued;++i) assert(queues[i]->waits==before[i]);
            queues[r]=&q;
            before[r]=q.waits;
            ++enqueued;
        }
        void reset_p2p_status() {
            assert(p2p && enqueued>0);
            for (int i=0;i<enqueued;++i) assert(queues[i]->waits==before[i]+1);
            cleared=enqueued;
            enqueued=0;
        }
        struct { bool aborted=false; void abort() { aborted=true; } } barrier;
    } tp_comm;
    int tp, cur_pos=0, reject=-1;
    bool in_prefill=false, warm=false, dead=false;
    GraphProf prof_{"mla_moe"};
    const uint8_t* restore_blob=nullptr;
    hc_glue::GraphHostCache hc;
    std::vector<Device> devs;
    std::vector<Rank> ranks;
    @mla_fields@
    MlaMoeGraph(int count) : tp(count), devs(count), ranks(count) {
        logits_capacity_=1;
        for (int i=0;i<tp;++i) {
            auto& rk=ranks[i];
            auto& d=devs[i];
            d.q.id=i;
            rk.lm_head.N=(i+1)*vocab/tp-i*vocab/tp;
            @logits@
        }
        configure_lookup(0);
    }
    static void check_reserve(const Device& d) {
        if (d.low) throw std::runtime_error("mock reserve");
    }
    int current_pos() const override { return cur_pos; }
    bool supports_json_schema() const override { return true; }
    size_t total_vram_bytes() const override {
        size_t n=0;
        for (auto& d : devs) n+=d.total_vram_bytes;
        return n;
    }
    void forward_rows(const int32_t*, int, int rows) {
        assert(rows<=logits_capacity_);
        int base=0;
        for (auto& rank : ranks) {
            const int n=rank.lm_head.N;
            for (int i=0;i<rows;++i) {
                auto* row=rank.logits+i*n;
                std::fill_n(row,n,-std::numeric_limits<float>::infinity());
                // Corrections on a different rank exercise global vocab offsets.
                const int tok=json_active()?'{':(i==reject?vocab-1:10+i);
                if (!dead && base<=tok && tok<base+n) row[tok-base]=1.f;
            }
            base+=n;
        }
    }
    @mla@
};

// TP reset ordering fixture from steveseguin, PR #349 (11425c122fb8).
static void test_mla_p2p_reset() {
    for (int tp : {2,4}) {
        MlaMoeGraph g(tp);
        g.tp_comm.p2p=true;
        g.cur_pos=4;
        g.lookup_hist_=prefix;
        g.hc.hist=prefix;
        g.reset();
        assert(g.cur_pos==0 && g.lookup_hist_.empty() && g.hc.hist.empty());
        assert(g.tp_comm.cleared==tp && g.tp_comm.enqueued==0);
        for (const auto& rk : g.ranks) {
            assert(rk.p2p_partial.resets==1);
            assert(rk.partial==&rk.p2p_partial.current);
        }
    }
    std::printf("PASS mocked MLA reset: all TP2/4 queues drained before P2P status clear\n");
}

static void test_mla() {
    for (int tp : {1,2,4}) {
        MlaMoeGraph g(tp);
        assert(g.total_vram_bytes()==sizeof(float)*vocab && !g.lookup_hist_.capacity());
        assert(!g.set_runtime_option("prompt_lookup",-1) && !g.set_runtime_option("prompt_lookup",8));
        auto& d=g.devs.back();
        auto* initial=g.ranks.front().logits;
        for (int fault=0;fault<3;++fault) {
            d.oom=fault==0; d.low=fault==1; d.q.fail=fault==2;
            bool caught=false;
            try { g.set_runtime_option("prompt_lookup",7); }
            catch (const std::exception&) { caught=true; }
            assert(caught && g.lookup_draft_k_==0 && g.logits_capacity_==1);
            assert(g.total_vram_bytes()==sizeof(float)*vocab && g.ranks.front().logits==initial);
            for (auto& dev:g.devs) assert(dev.allocs.size()==1);
        }
        d.q.fail=false;
        assert(g.set_runtime_option("prompt_lookup",7));
        assert(g.total_vram_bytes()==sizeof(float)*8*vocab);
        auto* grown=g.ranks.front().logits;
        for (int depth : {0,2,7}) {
            assert(g.set_runtime_option("prompt_lookup",depth));
            assert(g.ranks.front().logits==grown && g.logits_capacity_==8);
        }
        g.set_serve_mode(true);
        Tokens out;
        out.reserve(8);
        for (int mode=0;mode<3;++mode) {
            sampler::SamplingParams p;
            if (mode) p.repetition_penalty=1.2f;
            if (mode==2) { p.temperature=.7f; p.top_k=8; p.top_p=.9f; }
            g.set_sampling(p);
            for (int reject=0;reject<=7;++reject) {
                g.reset();
                g.reject=reject;
                g.warm=reject%2;
                g.sampling_history.clear();
                g.sampling_history_append(prefix.data(),prefix.size());
                const auto saved=g.sampling_history;
                int nd=-1, na=-1;
                no_alloc([&]{
                    g.prefill_tokens(prefix.data(),prefix.size(),8);
                    assert(g.lookup_hist_==prefix && g.hc.hist==prefix);
                    g.decode_step_mtp(3,8,out,&nd,&na,nullptr);
                });
                assert(!g.set_runtime_option("prompt_lookup",0));
                assert(nd==7 && na==reject && out.size()==size_t(na+1) && out.back()==vocab-1);
                for (int i=0;i<na;++i) assert(out[i]==10+i);
                assert(g.sampling_history==saved && g.lookup_hist_==g.hc.hist);
                assert(g.cur_pos==int(prefix.size())+na+1 && g.lookup_hist_.back()==(na?9+na:3));
            }
        }
        g.reset();
        g.set_sampling({});
        g.set_json_mode(json_object(),vocab);
        g.prefill_tokens(prefix.data(),prefix.size(),8);
        g.dead=true;
        bool caught=false;
        try { g.decode_step_mtp(3,8,out,nullptr,nullptr,nullptr); }
        catch (const sampler::JsonDeadEnd&) { caught=true; }
        assert(caught && g.tp_comm.barrier.aborted==(tp>1) && g.lookup_hist_==prefix);
        g.dead=false;
        g.decode_step_mtp(3,8,out,nullptr,nullptr,nullptr);
        assert(out==Tokens{'{'});
    }
    std::printf("PASS MLA lookup: 1/2/4 ranks, growth rollback, greedy and sampled rows, JSON masks\n");
}

static void test_mask_uploads(bool sliced) {
    using namespace sampler;
    constexpr uint32_t vocab = 130, stride = 7;
    auto check = [&](uint32_t tp, uint32_t rows, uint32_t bits,
                     std::initializer_list<MaskLaunch> expected) {
        std::array<sycl::queue,2> q{};
        std::array<std::vector<float>,2> logits;
        std::vector<RankLogits> ranks;
        std::vector<uint32_t> words(stride*rows);
        std::array<uint32_t,2> want{bits==64 ? 63u : 129u, 33u}, out{};
        for (uint32_t m=0;m<rows && bits;++m)
            words[m*stride+want[m]/32] |= 1u << (want[m]%32);
        for (uint32_t r=0;r<tp;++r) {
            const uint32_t n = vocab/tp;
            q[r].id=int(r);
            logits[r].resize(n*rows);
            for (uint32_t m=0;m<rows;++m)
                for (uint32_t i=0;i<n;++i) logits[r][m*n+i]=float(r*n+i);
            ranks.push_back({&q[r],logits[r].data(),n,r*n});
        }
        const std::array<uint64_t,2> positions{0,1};
        std::vector<std::vector<int32_t>> hist(rows);
        const AllowedMaskRows mask{words,stride,bits};
        std::vector<MaskLaunch> observed;
        mask_launches=&observed;
        SamplerPlan plan;
        plan.json_mask_rank_local = ::b70::json_mask_rank_local_enabled();
        sample_rows_tp(ranks,rows,{},positions.data(),hist,out.data(),nullptr,bits?&mask:nullptr,plan);
        mask_launches=nullptr;
        assert(observed==std::vector<MaskLaunch>(expected));
        for (uint32_t m=0;m<rows;++m) {
            assert(out[m]==want[m]);
            for (const auto& r:ranks)
                for (uint32_t i=0;i<r.local_V;++i) {
                    const uint32_t id = r.vocab_offset+i;
                    const float value = !bits || id==want[m] ? float(id) : -std::numeric_limits<float>::infinity();
                    assert(r.logits[m*r.local_V+i]==value);
                }
        }
    };
    const MaskLaunch full{28,7,0,130}, two_rows{56,7,0,130}, short_full{28,7,0,64};
    check(2,1,130,{sliced ? MaskLaunch{12,3,0,65} : full,
                    sliced ? MaskLaunch{12,3,64,66} : full});
    // Rank 1 starts at 65 and has no overlap with the 64-bit mask.
    check(2,1,64,{sliced ? MaskLaunch{8,2,0,64} : short_full, short_full});
    check(2,2,130,{two_rows,two_rows});
    check(1,1,130,{full});
    check(2,1,0,{});
    std::printf("PASS TP sampler mask transfers: flag=%d, sliced and fallback geometry\n",int(sliced));
}

int main(int argc, char**) {
    if (argc > 1) {
        test_mask_uploads(true);
        return 0;
    }
    test_mask_uploads(false);
    test_lookup();
    test_lfm_decode();
    size_t layouts=0, words=0;
    test_conv<3>(layouts,words);
    test_conv<4>(layouts,words);
    test_conv<5>(layouts,words);
    test_conv<6>(layouts,words);
    test_conv<7>(layouts,words);
    std::printf("PASS conv: %zu layouts, %zu state words\n",layouts,words);
    test_mla();
    test_mla_p2p_reset();
    assert(checks && !counted_calls);
    std::printf("PASS zero heap calls across %zu checks\n",checks);
}
"""


class LookupPolishCPU(unittest.TestCase):
    def test_lookup_and_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "lookup"
            includes = [f"-I{ARCANE / d}" for d in ("include/runtime", "include/kernels/sampling", "src/models", "tests")]
            subprocess.run(["g++", *FLAGS, *includes, "-x", "c++", "-", "-o", str(exe)],
                           input=fixture(ARCANE), text=True, check=True)
            env = dict(os.environ, ARCANE_JSON_MASK_RANK_LOCAL="0")
            subprocess.run([exe], check=True, timeout=120, cwd=tmp, env=env)
            env["ARCANE_JSON_MASK_RANK_LOCAL"] = "1"
            subprocess.run([exe, "rank-local"], check=True, timeout=120, cwd=tmp, env=env)


if __name__ == "__main__":
    unittest.main()
