#!/usr/bin/env python3
"""Exercise Qwen35 VMM growth and speculative commit with a fake Level Zero driver.

Real pool and graph methods run on the host with protected virtual pages,
deterministic operator responses and injected failures. No device is needed.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]

# The actual pool calls these host doubles through its real symbol table.
# Reserve PROT_NONE and change protection on exact pages. An illegal tail
# read/write fails the test. Anonymous pages keep this test sparse on Linux.
CPP = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include "sampler_params.hpp"
#include <set>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>
using namespace std;
constexpr size_t MiB = 1u << 20, page = 2 * MiB;
enum class Op { reserve, create, map, access, clear, unmap, destroy, free_va, wait };
map<Op, int> countdown;
bool trip(Op op) {
    auto it = countdown.find(op);
    if (it == countdown.end() || --it->second) return false;
    countdown.erase(it);
    return true;
}
template<class F> void fails(F f) {
    try { f(); } catch (const exception&) { return; }
    throw runtime_error("expected exception");
}
using ze_result_t=int;
using ze_context_handle_t=int;
using ze_device_handle_t=int;
struct Handle { int owner; };
using ze_physical_mem_handle_t=Handle*;
struct ze_physical_mem_desc_t { int stype, flags; size_t size; };
constexpr int ZE_RESULT_SUCCESS=0, ZE_RESULT_ERROR_INVALID_ARGUMENT=2,
    ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC=3, ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE=4,
    ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE=5;
map<void*,pair<int,size_t>> reservations;
map<void*,Handle*> mappings;
set<Handle*> allocated;
// Queue copies made by the pool share the device's pending work in this fixture.
// Deferring clears lets unmap detect premature rollback, and consumers see dirty
// recycled bytes if the successful growth path forgets to wait.
map<int,vector<pair<void*,size_t>>> pending_clears;
map<int,pair<uint32_t*,uint32_t>> pending_timeout_reads;
struct DeferredCopy { void* dst; const void* src; size_t bytes; };
map<int,DeferredCopy> pending_argmax_reads;
int fail_timeout_submit=-1;
size_t granularity=65536, available=32ULL<<30;
int zeVirtualMemQueryPageSize(int ctx,int dev,size_t,size_t* out) {
    assert(ctx==dev); *out=granularity; return 0;
}
int zeVirtualMemReserve(int ctx,void*,size_t n,void** p) {
    if (trip(Op::reserve)) return 1;
    *p=mmap(nullptr,n,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    if (*p==MAP_FAILED) throw runtime_error("test VA reservation failed");
    reservations[*p]={ctx,n};
    return 0;
}
int zeVirtualMemFree(int ctx,void* p,size_t n) {
    if (trip(Op::free_va)) return 1;
    assert(reservations.at(p)==make_pair(ctx,n));
    for (const auto& m:mappings) assert(uintptr_t(m.first)-uintptr_t(p)>=n);
    reservations.erase(p);
    return munmap(p,n);
}
int zePhysicalMemCreate(int ctx,int dev,ze_physical_mem_desc_t* desc,Handle** out) {
    assert(ctx==dev && desc->size>=page && desc->size%granularity==0);
    if (trip(Op::create)) return 1;
    *out=new Handle{ctx}; allocated.insert(*out); return 0;
}
int zePhysicalMemDestroy(int ctx,Handle* h) {
    assert(h->owner==ctx && allocated.contains(h));
    for (const auto& m:mappings) assert(m.second!=h);
    if (trip(Op::destroy)) return 1;
    allocated.erase(h); delete h; return 0;
}
int zeVirtualMemMap(int ctx,void* p,size_t n,Handle* h,size_t,int) {
    assert(ctx==h->owner && !mappings.contains(p));
    auto it=prev(reservations.upper_bound(p));
    assert(it->second.first==ctx && uintptr_t(p)-uintptr_t(it->first)+n<=it->second.second);
    assert(mprotect(p,n,PROT_READ|PROT_WRITE)==0);
    mappings[p]=h;
    return trip(Op::map); // late failure, like makeResident after registration
}
int zeVirtualMemUnmap(int ctx,void* p,size_t n) {
    assert(mappings.at(p)->owner==ctx);
    for (const auto& [dst,bytes] : pending_clears[ctx]) {
        const auto a=uintptr_t(dst), b=uintptr_t(p);
        assert(a+bytes<=b || b+n<=a);
    }
    if (trip(Op::unmap)) return 1;
    mappings.erase(p);
    return mprotect(p,n,PROT_NONE);
}
int zeVirtualMemSetAccessAttribute(int ctx,void* p,size_t,int) {
    assert(mappings.at(p)->owner==ctx); return trip(Op::access);
}
constexpr int RTLD_LAZY=0,RTLD_LOCAL=0;
void* dlopen(const char*,int) { return &allocated; }
int dlclose(void*) { return 0; }
void* dlsym(void*,const string& name) {
#define SYM(f) if (name==#f) return reinterpret_cast<void*>(&f)
    SYM(zeVirtualMemQueryPageSize); SYM(zeVirtualMemReserve); SYM(zeVirtualMemFree);
    SYM(zePhysicalMemCreate); SYM(zePhysicalMemDestroy); SYM(zeVirtualMemMap);
    SYM(zeVirtualMemUnmap); SYM(zeVirtualMemSetAccessAttribute);
#undef SYM
    throw logic_error("unexpected symbol");
}
namespace sycl {
using half=uint16_t;
enum class backend { ext_oneapi_level_zero };
enum class aspect { ext_intel_free_memory };
namespace ext::intel::experimental { template<int> constexpr int grf_size=0; }
namespace ext::intel::info::device { struct free_memory {}; }
namespace ext::oneapi::experimental {
struct properties_tag {};
struct properties { int a,b; };
template<int> constexpr int sub_group_size=0;
}
template<int> struct nd_item { size_t get_global_linear_id() const { return 0; } };
template<int> struct nd_range { size_t global, local; };
template<class T,int N> struct vec {
    explicit vec(int) {}
    void store(size_t,T*) const {}
};
struct device {
    int id=0;
    bool enabled=true;
    bool has(aspect) const { return enabled; }
    template<class T> size_t get_info() const { return available; }
};
template<backend> int get_native(device d) {return d.id;}
struct queue {
    device d;
    backend get_backend() const { return backend::ext_oneapi_level_zero; }
    bool is_in_order() const { return true; }
    device get_context() const { return d; }
    device get_device() const { return d; }
    void wait() const {
        auto& clears=pending_clears[d.id];
        for (auto [ptr,bytes] : clears)
            assert(madvise(ptr,bytes,MADV_DONTNEED)==0); // zero without populating RAM
        clears.clear();
        if (auto it=pending_argmax_reads.find(d.id); it!=pending_argmax_reads.end()) {
            std::memcpy(it->second.dst,it->second.src,it->second.bytes);
            pending_argmax_reads.erase(it);
        }
        if (auto it=pending_timeout_reads.find(d.id); it!=pending_timeout_reads.end()) {
            *it->second.first=it->second.second;
            pending_timeout_reads.erase(it);
        }
    }
    void wait_and_throw() const {
        wait();
        if (trip(Op::wait)) throw runtime_error("queue");
    }
    void memcpy(void* a,const void* b,size_t n) const { std::memcpy(a,b,n); }
    template<class T> void parallel_for(nd_range<1>,T obj) {
        if (trip(Op::clear)) throw runtime_error("clear");
        pending_clears[d.id].emplace_back(obj.ptr,obj.bytes);
    }
};
}
#include "xe2_vmm_kv.hpp"
#include "qwen35_kv_growth.hpp"
#define B70_HAS_L0_BCS_INTEROP 1
namespace b70 {
struct Device {
    sycl::device dev;
    sycl::queue q;
    size_t total_vram_bytes=0;
    size_t total_mem() const { return 32ULL<<30; }
    size_t vram_limit() const { return total_mem()-512*MiB; }
};
struct Qwen35Mtp {
    static constexpr int MAX_DRAFT=4;
    sycl::half *k_f16=nullptr,*v_f16=nullptr;
    int reject=4;
    void write(int p,int tok) { k_f16[p*1024]=tok; v_f16[p*1024]=tok+1; }
    void draft(sycl::queue&,int,const auto&,int tok,int p,int k,int* out,int) {
        for(int i=0;i<k;++i) {
            write(p+i,i ? out[i-1] : tok);
            out[i]=tok+i+1+(i>=reject ? 100:0);
        }
    }
    void resync_after_draft(sycl::queue&,int,int* toks,int,int n,int p,int) {
        for (int i=1;i<n;++i) write(p+i,toks[i]);
    }
};
struct Layer {
    bool is_recurrent=true;
    int conv_state=0, conv_alt=0, ssm_state=0, ssm_alt=0, rp_qkv=0;
};
struct Rank {
    struct Head { int type=0; bool dense_dpas_repacked=false; };
    Head lm_head;
    int d_x=0,output_norm=0,d_vnorm=0,d_vlogits=0,tok_embd=0;
    float *d_k=nullptr;
    vector<Layer> layers{Layer{}};
};
struct VerifyScope { VerifyScope() {} };
struct ProfStep { int tokens=0; ProfStep(void*,int,int) {} };
struct Qwen35ProfSpan { Qwen35ProfSpan(sycl::queue&,int,const char*){} void end() {} };
enum class GdnPass {Replay};
constexpr int GGML_Q8_0_P=888;
namespace ptq10 { bool is_prism_quant(int){return false;} }
namespace hc_glue {
int bounced=0;
void copy_slice(sycl::queue&,bool upload,void* dev,uint8_t* host,size_t n,bool vmm,uint8_t* scratch,size_t cap) {
    if(vmm) { assert(scratch && cap>=4); ++bounced; }
    if(upload) memcpy(dev,host,n); else memcpy(host,dev,n);
}
}
// Narrow mailbox boundary double: timeout readback only lands when the rank waits.
struct MockAllReduce {
    array<bool,4> p2p_gpu_pending{};
    array<uint32_t,4> timeout{}, device_timeout{};
    bool p2p_gpu_barrier_enabled=true;
    void enqueue_p2p_timeout(int r, sycl::queue& q) {
        if (!p2p_gpu_pending[r]) return;
        if (r==fail_timeout_submit) throw runtime_error("timeout readback submit failed");
        pending_timeout_reads[q.d.id]={&timeout[r],device_timeout[r]};
    }
    void check_p2p_timeout(int r) {
        if (timeout[r]) throw runtime_error("tp_p2p_gpu_mailbox_timeout");
        p2p_gpu_pending[r]=false;
    }
    void reset_p2p_status() {
        p2p_gpu_pending.fill(false);
        timeout.fill(0);
    }
};
struct Graph {
    MockAllReduce allreduce;
    struct Config {
        int n_embd=5120, n_heads=24, n_kv_heads=4, head_dim=256, full_attn_interval=4;
        float rms_eps=1e-6f;
        int vocab_size=2000,eos_id=1999,eot_id=1998;
        vector<bool> layer_is_recurrent;
    } cfg;
    int tp,max_ctx,cur_pos=0,kv_local,n_trunk=64,kv_pairs_=0;
    bool q8_kv=false,has_moe=false,kv_stats_=false;
    q35_kv::Growth<VmmKvPool> kv_growth_;
    vector<Device> devs;
    vector<Rank> ranks;
    unique_ptr<Qwen35Mtp> mtp_;
    bool mtp_h_valid_=false,dc_ready_=false,mtp_adaptive_=false;
    int mtp_probe_cd_=0,mtp_k_=4;
    double mtp_ewma_acc_=0.65;
    bool gpu_mtp_=true,prism_active=false,lm_shard=false;
    int prof_decode_=0,active_prof_=0,d_vnorm=0,d_vlogits=0,v_local=0,sampling_=0,sampler_scratch_=0;
    int d_vids[5]{};
    int mtp_req_steps_=0,mtp_req_tokens_=0,mtp_req_drafted_=0,mtp_req_accepted_=0;
    static constexpr int MAX_PREFILL_CHUNK=256;
    struct { int resets=0; void reset(){++resets;} } mrope_;
    struct { vector<int> hist; void on_tokens(int,int* p,int n) {hist.insert(hist.end(),p,p+n);} } hc;
    float scratch=0;
    Graph(int ranks_n,int limit,bool attach=true):tp(ranks_n),max_ctx(limit),kv_local(4/tp),devs(tp),ranks(tp) {
        for (int r=0;r<tp;++r) {
            devs[r].q.d.id=devs[r].dev.id=r;
            ranks[r].d_k=&scratch;
        }
        init_kv_growth();
        lm_shard=tp==2;
        if (attach && paged_kv()) {
            kv_growth_.add(0,2,2048,max_ctx,devs[0]);
            mtp_=make_unique<Qwen35Mtp>(); dc_ready_=true;
            mtp_->k_f16=ptr(tp,0); mtp_->v_f16=ptr(tp,1);
        }
    }
    sycl::half* ptr(int r,int s) {return static_cast<sycl::half*>(kv_growth_.pool(r).slot_ptr(s));}
    void require_valid_weight_layout(){}
    void validate_token_ids(int*,int,int){}
    int mtp_text_rope_delta(){return 0;}
    bool q8p_dpas_active(){return false;}
    struct JsonState {
        bool done=false;
        bool stopped() const {return done;}
    };
    optional<JsonState> json_engine_;
    struct JsonVerifyPlan { int n; int rows() const {return n;} };
    bool json_active() const {return json_engine_.has_value();}
    bool logits_selection_active() const {return json_active();}
    JsonVerifyPlan json_verify_plan(int*,int n) {return {n};}
    void sample_logits(int,int n,int* out,int*,const JsonVerifyPlan* plan) {
        assert(plan && plan->rows()==n);
        copy_n(d_vids,n,out);
        out[n-1]=-1; // dead end at the final accepted row
    }
    vector<int> sampling_row_history(int*,size_t){return {};}
    int shard_logits(bool){return 0;}
    void invalidate_rotation(Rank&){}
    template<class...T> void launch_rmsnorm(T&&...){}
    template<class...T> void launch_dense_gemm(T&&...){}
    template<class...T> void launch_prism_gemm(T&&...){}
    void launch_argmax_batched(sycl::queue&,int,int,int,int*){}
    void sharded_argmax(bool,int m,int* out){copy_n(d_vids,m,out);}
    void draft_with_graph_head(sycl::queue& q,Rank&,int* tokens,int p,int k,int delta) {
        mtp_->draft(q,0,0,*tokens,p,k,tokens+1,delta);
    }
    void run_gdn(int,Layer& lw,int,int n,GdnPass) {lw.conv_state=lw.ssm_state=cur_pos+n;}
    void run_trunk(const int* toks,int m,bool verify) {
        assert(kv_growth_.covered()>=cur_pos+m);
        for(int r=0;r<tp;++r) {
            for (int j=0;j<32;++j)
                for(int i=0;i<m;++i)
                    ptr(r,j)[size_t(cur_pos+i)*kv_local*cfg.head_dim]=toks[i]+j;
            auto& l=ranks[r].layers[0];
            l.conv_alt=l.ssm_alt=cur_pos+m;
            if(!verify) l.conv_state=l.ssm_state=cur_pos+m;
        }
        for(int i=0;i<m;++i) d_vids[i]=toks[i]+1;
    }
    int forward_chunk(int* toks,int n,bool) {
        prepare_kv_append(n); run_trunk(toks,n,false);
        if(mtp_) {mtp_->write(cur_pos,*toks); mtp_h_valid_=true;}
        hc.on_tokens(1,toks,n); cur_pos+=n;
        return *toks+1;
    }
    // Real methods from the graph, with interface-only override specifiers removed.
@METHODS@
};
"""
CPP += r"""
void usage(Graph& g,const char* event) {
    for (int i=0;i<g.tp+int(bool(g.mtp_));++i) {
        auto u=g.kv_growth_.usage(i,g.cur_pos);
        cout<<"TP"<<g.tp<<" ctx="<<g.max_ctx<<" "<<event<<" "<<(i==g.tp?"mtp":"trunk")
            <<" rank="<<(i==g.tp?0:i)<<" reserved="<<u.reserved<<" mapped="<<u.mapped
            <<" live="<<u.live<<" retained="<<u.retained<<" physical="<<u.physical()<<'\n';
    }
}
void capacity(int tp,int limit) {
    Graph g(tp,limit);
    assert(g.paged_kv() && g.kv_pairs_==16);
    auto& kv=g.kv_growth_;
    assert(kv.physical()==0);
    usage(g,"load");
    auto base=g.ptr(0,0);
    const int per=1024*tp;
    for(int n:{1023,1024,1025,per-1,per,per+1,8192}) {
        if (n <= g.cur_pos) continue;
        g.prepare_kv_append(n-g.cur_pos);
        g.cur_pos=n;
        for(int i=0;i<=tp;++i) {
            const size_t row=i==tp?2048:2048/tp;
            const int slots=i==tp?2:32;
            const size_t bytes=(n*row+page-1)/page*page;
            auto u=kv.usage(i,n);
            assert(u.reserved==size_t(limit)*row*slots && u.live==n*row*slots);
            assert(u.mapped==bytes*slots && u.retained==0);
            for(int s=0;s<slots;++s) {
                assert(kv.pool(i).committed_bytes(s)==bytes);
                g.ptr(i,s)[size_t(n)*row/2-1]=123;
            }
        }
        assert(base==g.ptr(0,0));
    }
    assert(kv.physical()==544*MiB);
    usage(g,"append");
    fails([&]{g.prepare_kv_append(size_t(-1));});
    fails([&]{g.prepare_kv_append(size_t(limit)-8192+1);});
    assert(g.cur_pos==8192 && kv.physical()==544*MiB);
    kv.reset(); g.cur_pos=0;
    assert(kv.physical()==0 && kv.covered()==0 && g.ptr(0,0)==base);
    usage(g,"reset");
    g.hc_before_restore(1025);
    for(int r=0;r<=tp;++r) {
        const int rank=r==tp?0:r;
        const size_t w=r==tp?2048:2048/tp;
        vector<uint8_t> blob(1025*w,static_cast<uint8_t>(r+1)),back(blob.size());
        assert(g.ptr(r,0)[1024*w/2-1]==0);
        const int before=hc_glue::bounced;
        g.hc_copy(rank,true,g.ptr(r,0),blob.data(),blob.size(),true);
        g.hc_copy(rank,false,g.ptr(r,0),back.data(),back.size(),true);
        assert(blob==back && hc_glue::bounced==before+2);
        g.hc_copy(rank,false,g.ptr(r,0),back.data(),16,false);
        assert(hc_glue::bounced==before+2);
    }
    g.hc_after_restore(1025);
    assert(!g.mtp_h_valid_ && g.cur_pos==1025);
    int tok=17; g.forward_chunk(&tok,1,true);
    assert(g.mtp_h_valid_ && g.cur_pos==1026);
    g.hc_before_restore(17); g.hc_after_restore(17);
    assert(g.cur_pos==17 && !g.mtp_h_valid_ && kv.usage(tp,17).live==17*4096);
}
void mailbox_waits() {
    auto timeout_error = [](auto f) {
        try { f(); }
        catch (const runtime_error& e) {
            assert(string(e.what())=="tp_p2p_gpu_mailbox_timeout");
            return;
        }
        throw runtime_error("expected mailbox timeout");
    };
    {
        Graph g(2,8192,false);
        array<uint8_t,4> dev{1,2,3,4},host{};
        g.allreduce.p2p_gpu_pending[1]=true;
        g.hc_copy(1,false,dev.data(),host.data(),host.size(),false);
        assert(host==dev && !g.allreduce.p2p_gpu_pending[1] && pending_timeout_reads.empty());
        g.allreduce.p2p_gpu_pending[1]=true;
        g.allreduce.device_timeout[1]=1;
        timeout_error([&]{g.hc_copy(1,false,dev.data(),host.data(),host.size(),false);});
        assert(!g.allreduce.p2p_gpu_barrier_enabled && pending_timeout_reads.empty());
    }
    for (bool inject_timeout:{false,true}) {
        Graph g(2,8192,false);
        g.allreduce.p2p_gpu_pending[0]=g.allreduce.p2p_gpu_pending[1]=true;
        g.allreduce.device_timeout[1]=inject_timeout;
        auto wait=[&]{g.wait_unsharded_argmax(g.devs[0].q);};
        if (inject_timeout) timeout_error(wait); else wait();
        assert(g.allreduce.p2p_gpu_barrier_enabled!=inject_timeout);
        assert(!g.allreduce.p2p_gpu_pending[0] && !g.allreduce.p2p_gpu_pending[1]);
        assert(pending_timeout_reads.empty());
    }
}
void mailbox_wait_submit_failures() {
    for (int tp:{2,4}) for (int fail_rank=0;fail_rank<tp;++fail_rank) {
        Graph g(tp,8192,false);
        int32_t device_pick=9, host_pick=-1;
        pending_argmax_reads[0]={&host_pick,&device_pick,sizeof(host_pick)};
        for (int r=0;r<tp;++r) g.allreduce.p2p_gpu_pending[r]=true;
        fail_timeout_submit=fail_rank;
        try {
            g.wait_unsharded_argmax(g.devs[0].q);
            throw logic_error("expected timeout readback submission failure");
        } catch (const runtime_error& e) {
            assert(string(e.what())=="timeout readback submit failed");
        }
        fail_timeout_submit=-1;
        assert(host_pick==device_pick && pending_argmax_reads.empty());
        assert(pending_timeout_reads.empty() && !g.allreduce.p2p_gpu_barrier_enabled);
        for (int r=0;r<tp;++r) assert(!g.allreduce.p2p_gpu_pending[r]);
    }
    cout<<"PASS: six TP2/TP4 mailbox submission failures drain pending argmax readback\n";
}
void verify(int tp) {
    const int p=1024*tp-1;
    for (bool gpu_path:{false,true}) for(int accepted=0;accepted<=4;++accepted) {
        Graph g(tp,8192); g.gpu_mtp_=gpu_path;
        g.prepare_kv_append(p); g.cur_pos=p; g.mtp_h_valid_=true;
        g.mtp_->reject=accepted;
        vector<int> emitted;
        int drafted=-1,kept=-1;
        g.decode_step_mtp(10,5,emitted,&drafted,&kept);
        const int n=accepted+1;
        assert(drafted==4 && kept==accepted && g.cur_pos==p+n && int(emitted.size())==n);
        assert(g.kv_growth_.covered()>=p+5 && int(g.hc.hist.size())==n);
        assert(g.kv_growth_.usage(tp,p+n).live==size_t(p+n)*4096);
        for(int i=0;i<n;++i) {
            assert(emitted[i]==11+i && g.hc.hist[i]==10+i);
            assert(g.ptr(tp,0)[(p+i)*1024]==10+i);
            for(int r=0;r<tp;++r) {
                assert(g.ptr(r,31)[(p+i)*1024/tp]==41+i);
                assert(g.ranks[r].layers[0].conv_state==p+n && g.ranks[r].layers[0].ssm_state==p+n);
            }
        }
        // A stale speculative tail is never read as committed. Re-feed
        // the correction and compare the overwritten row with eager data.
        int next=emitted.back();
        if(accepted<4) assert(g.ptr(0,0)[(p+n)*1024/tp]!=next);
        g.decode_step_mtp(next,1,emitted);
        assert(emitted.size()==1 && emitted[0]==next+1);
        assert(g.ptr(tp,0)[(p+n)*1024]==next);
        for(int r=0;r<tp;++r) assert(g.ptr(r,0)[(p+n)*1024/tp]==next);
    }
    Graph g(tp,8192);
    g.prepare_kv_append(p); g.cur_pos=p; g.mtp_h_valid_=true;
    vector<int> emitted,stops{11};
    g.json_engine_.emplace();
    g.json_engine_->done=true;
    g.decode_step_mtp(10,5,emitted);
    assert(emitted.empty() && g.cur_pos==p && g.kv_growth_.covered()==p+1);
    g.json_engine_->done=false;
    try {
        g.decode_step_mtp(10,5,emitted);
        assert(false);
    } catch (const sampler::JsonDeadEnd&) {}
    assert(emitted.empty() && g.cur_pos==p && g.hc.hist.empty());
    g.json_engine_.reset();
    g.decode_step_mtp(10,5,emitted,nullptr,nullptr,&stops);
    assert(emitted==vector<int>{11} && g.cur_pos==p+1 && g.kv_growth_.covered()>=p+5);
    g.mtp_k_=0;
    g.decode_step_mtp(11,5,emitted);
    assert(g.ptr(tp,0)[(p+1)*1024]==11 && g.cur_pos==p+2);
    g.mtp_k_=4;
    g.prepare_kv_append(8190-g.cur_pos); g.cur_pos=8190;
    g.decode_step_mtp(12,9,emitted);
    assert(emitted.size()==2 && g.cur_pos==8192);
    fails([&]{g.decode_step_mtp(13,1,emitted);});
    assert(g.cur_pos==8192 && emitted.empty());
}
void oom(int tp) {
    const int p=tp*1024;
    Graph g(tp,8192);
    g.prepare_kv_append(p); g.cur_pos=p; g.mtp_h_valid_=true;
    g.mtp_adaptive_=true; g.mtp_ewma_acc_=0.1;
    assert(g.draft_plan(5).k==1 && g.mtp_probe_cd_==0);
    auto& kv=g.kv_growth_;
    auto old=g.ptr(0,0);
    old[17]=0x7654; g.ptr(tp,1)[80]=0x4321;
    const size_t n=kv.physical(), h=allocated.size();
    auto intact=[&] {
        assert(kv.covered()==p && kv.physical()==n && allocated.size()==h && mappings.size()==h);
        assert(g.cur_pos==p && g.mtp_h_valid_ && g.hc.hist.empty());
        assert(g.mtp_probe_cd_==0 && g.mrope_.resets==0 && g.mtp_req_steps_==0);
        assert(g.ptr(0,0)==old && old[17]==0x7654 && g.ptr(tp,1)[80]==0x4321);
        for (int r=0;r<=tp;++r) for(int s=0;s<(r==tp?2:32);++s)
            assert(kv.pool(r).committed_bytes(s)==page*size_t(r==tp?tp:1));
    };
    vector<int> out;
    // All K/V slots, both ranks and the last draft V, including partial
    // creation within one slot on a long prefill, late mapping errors, and
    // errors reported after the queued clear executes.
    for(auto op:{Op::create,Op::map,Op::access,Op::clear,Op::wait}) {
        for(int at=1; at<=32*tp+2;++at) {
            countdown[op]=at;
            fails([&]{g.decode_step_mtp(23,5,out);});
            assert(out.empty() && countdown.empty()); intact();
        }
    }
    countdown[Op::create]=2;
    fails([&]{g.prepare_kv_append(4096);}); intact();
    countdown[Op::map]=32*tp+2;
    fails([&]{g.hc_before_restore(p+1);}); intact();
    available=512*MiB;
    fails([&]{g.prepare_kv_append(1);}); available=32ULL<<30; intact();
    // Static allocations and rank zero's full draft must share one cap.
    g.devs[0].total_vram_bytes=g.devs[0].vram_limit()-64*MiB;
    fails([&]{g.prepare_kv_append(1);}); g.devs[0].total_vram_bytes=0; intact();
    g.decode_step_mtp(23,5,out);
    assert((out==vector<int>{24,25}) && g.cur_pos==p+2 && old[17]==0x7654);
    assert(g.mtp_h_valid_ && g.ptr(tp,1)[80]==0x4321);
    cout<<"TP"<<tp<<" rollback sites="<<(32*tp+2)*5<<" plus prefill/restore/reserve PASS\n";
}
void recycled_clear() {
    sycl::queue q{};
    VmmKvPool p(q,1,page,page);
    p.ensure_committed(0,page);
    auto* words=static_cast<uint16_t*>(p.slot_ptr(0));
    words[0]=0x7e01; words[page/2-1]=0xffff;
    assert(p.release_slot(0)==page && p.free_pool_bytes()==page);
    // Re-map the same VA. The fake driver leaves its old bytes behind;
    // only the queued clear makes the page readable as zero again.
    p.ensure_committed(0,page);
    assert(words[0]==0 && words[page/2-1]==0);
    assert(pending_clears[q.d.id].empty());
}
void lifecycle() {
    sycl::queue q{};
    for(auto op:{Op::unmap,Op::free_va,Op::destroy,Op::wait}) {
        VmmKvPool p(q,2,3*page,8*page);
        p.ensure_committed(0,page*3); p.ensure_committed(1,page);
        countdown[op]=op==Op::unmap || op==Op::destroy ? 2:1;
        fails([&]{p.close();});
        assert(!allocated.empty()); fails([&]{p.slot_ptr(0);});
        p.close(); p.close();
        assert(allocated.empty() && reservations.empty() && mappings.empty());
    }
    {
        VmmKvPool p(q,1,page,page);
        p.ensure_committed(0,page);
        countdown[Op::unmap]=1; // destructor must retain owning queue
    }
    assert(mappings.size()==1 && allocated.size()==1 && reservations.size()==1);
    countdown[Op::free_va]=1;
    assert(!VmmKvPool::retry_pending_closes());
    assert(mappings.empty() && allocated.size()==1 && reservations.size()==1);
    assert(VmmKvPool::retry_pending_closes());
    {
        Graph g(2,8192);
        countdown[Op::map]=33; countdown[Op::unmap]=2;
        fails([&]{g.prepare_kv_append(1);});
        fails([&]{g.prepare_kv_append(1);}); // poisoned on rollback failure
        assert(g.cur_pos==0 && g.kv_growth_.physical()>0);
    }
    {
        Graph g(1,8192); g.prepare_kv_append(1);
        countdown[Op::unmap]=2;
        fails([&]{g.kv_growth_.reset();});
        fails([&]{g.prepare_kv_append(1);});
    }
    assert(countdown.empty() && allocated.empty() && reservations.empty() && mappings.empty());
}
} // namespace b70
int main() {
    using namespace b70;
    setenv("B70_VMM_KV","1",1);
    fails([]{q35_kv::product(size_t(-1),2);});
    assert(q35_kv::plan(1,32,5,4,true,true,0.1,3).cooldown==2);
    for(int tp:{1,2}) {
        capacity(tp,8192); capacity(tp,262144); verify(tp); oom(tp);
        Graph g(tp,8192,false);
        g.prepare_kv_append(1);
        assert(g.kv_growth_.count()==size_t(tp) && g.kv_growth_.physical()==size_t(tp)*32*page);
    }
    mailbox_waits();
    mailbox_wait_submit_failures();
    recycled_clear();
    lifecycle();
    countdown[Op::reserve]=2;
    fails([]{Graph g(2,8192);});
    setenv("B70_VMM_KV","auto",1);
    countdown[Op::reserve]=2;
    { Graph g(2,8192); assert(!g.paged_kv()); }
    { Graph g(1,8192); assert(g.paged_kv()); }
    { Graph g(4,8192); assert(!g.paged_kv()); }
    setenv("B70_VMM_KV","0",1);
    { Graph g(1,8192); assert(!g.paged_kv()); }
    assert(countdown.empty() && allocated.empty() && mappings.empty() && reservations.empty());
    for (const auto& entry : pending_clears) assert(entry.second.empty());
    cout<<"PASS CPU fake driver, protected pages, TP1/TP2, acceptance, reset, restore, atomic growth, checked close\n";
}
"""


def section(text, start, end):
    begin = text.index(start)
    return text[begin:text.index(end, begin)]


def host_source(arcane):
    models = arcane / "src/models"
    graph = (models / "qwen35_graph.hpp").read_text()
    engine = (arcane / "src/engine.hpp").read_text()
    mtp = (models / "qwen35_mtp.hpp").read_text()
    # Check admission order in the device code surrounding the host fixture.
    for method, end in (("int32_t prefill(", "struct PrefillFutureGuard"),
                        ("int32_t decode_step(", "void decode_step_mtp("),
                        ("void decode_step_mtp(", "void decode_wide(")):
        body = section(engine, method, end)
        assert body.index("prepare_kv_append(") < body.index("sampling_history_append(")
    prefill = section(graph, "int32_t prefill_tokens(", "void finish_request(")
    assert prefill.index("prepare_kv_append(n)") < prefill.index("mtp_h_valid_ = false")
    trunk = section(graph, "std::vector<int32_t> run_trunk(", "void attach_mtp(")
    assert trunk.index("prepare_kv_append(size_t(M))") < trunk.index("launch_kv_write_f16")
    reset = section(graph, "void reset() override", "static bool is_dense_dpas_eligible")
    assert reset.index("wait_and_throw()") < reset.index("kv_growth_.reset()")
    assert "kv_growth_.add(0, 2, row, max_ctx, devs[0])" in graph
    assert "if (!k_f16)" in mtp and "lw.v_f16 = static_cast<sycl::half*>(pool.slot_ptr(kv_slot + 1))" in graph
    methods = (section(graph, "    bool paged_kv()", "    std::vector<RankState> ranks;") +
               section(graph, "    void hc_copy(", "    size_t total_vram_bytes()") +
               section(graph, "    void decode_step_mtp(", "    // ---- Wave-14B pictures") +
               section(graph, "    struct DrainP2pRanksGuard", "    void sharded_argmax(")
                   .replace("Qwen35Graph*", "Graph*"))
    return CPP.replace("@METHODS@", methods.replace(" override", ""))


class VmmGrowthTests(unittest.TestCase):
    def test_qwen35_growth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stubs = root / "host-stubs"
            for name in ("dlfcn.h", "level_zero/ze_api.h", "sycl/sycl.hpp",
                         "sycl/ext/intel/experimental/grf_size_properties.hpp",
                         "sycl/ext/oneapi/backend/level_zero.hpp"):
                f = stubs / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.touch()
            (root / "cpu.cpp").write_text(host_source(ARCANE))
            cmd = ["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                   "-Ihost-stubs", f"-I{ARCANE}/src/models", f"-I{ARCANE}/include/runtime",
                   f"-I{ARCANE}/include/kernels/sampling", "cpu.cpp", "-o", "cpu"]
            subprocess.run(cmd, cwd=root, check=True)
            subprocess.run(["./cpu"], cwd=root, check=True)


if __name__ == "__main__":
    unittest.main()
