"""CPU-only TP sampler tests with queued device operations."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
INCLUDE = ARCANE / "include/kernels/sampling"

CPP = r"""
#include <cassert>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <deque>
#include <functional>
#include <cmath>
#include "xe2_sampler.hpp"
namespace sycl {
struct State { std::deque<std::function<void()>> ops; int throws=0; bool fail_submit=false, fail_wait=false; };
static unsigned topk_calls=0, topk_keep=0;
static int penalties=0, first=-1;
struct queue {
 std::shared_ptr<State> state=std::make_shared<State>();
 bool is_in_order() const {return true;}
 bool operator==(const queue& q) const {return state==q.state;}
 void add(std::function<void()> f){state->ops.push_back(std::move(f));}
 void wait(){while(!state->ops.empty()){auto f=std::move(state->ops.front());state->ops.pop_front();f();}}
 void wait_and_throw(){ if(first<0)first=penalties; ++state->throws; wait(); if(state->fail_wait)throw std::runtime_error("wait");}
 void memcpy(void* d,const void* s,size_t n){add([=]{std::memcpy(d,s,n);});}
 void memset(void* d,int c,size_t n){add([=]{std::memset(d,c,n);});}
};
template<class T> T* malloc_device(size_t n,queue&) {return static_cast<T*>(::operator new(sizeof(T)*n,std::nothrow));}
void free(void* p,queue&) {::operator delete(p);}
}
namespace b70::sampler {
void launch_apply_allowed_mask(sycl::queue& q, float* row, uint32_t M, uint32_t V, uint32_t off,
                               const uint32_t* mask, uint32_t stride, uint32_t base, uint32_t bits) {
    q.add([=] {
    for (uint32_t m=0; m<M; ++m)
        apply_allowed_mask_cpu(row + m*V, V, off, mask + m*stride, base, bits);
    });
}
void launch_apply_rep_penalty_and_ban(sycl::queue& q, float* row, uint32_t M, uint32_t V, uint32_t off,
        const int32_t* hist, uint32_t stride, const int32_t* hn, int last, const int32_t* anc, int,
        const int32_t*, const int32_t* ban, int nb, float rep) {
    if (q.state->fail_submit) throw std::runtime_error("submit");
    ++sycl::penalties;
    q.add([=] {
    assert(!anc);
    for (uint32_t m=0; m<M; ++m)
        apply_rep_penalty_and_ban_cpu(row+m*V,V,off,hist+m*stride,hn[m],last,nullptr,0,ban,nb,rep);
    });
}
void launch_row_max(sycl::queue& q, const float* x, uint32_t M, uint32_t V, uint32_t off, RowMax* rm) {
    q.add([=] {
    for (uint32_t m=0; m<M; ++m) rm[m] = shard_row_max({x+m*V,V,off});
    });
}
void launch_sample_stats_gumbel(sycl::queue& q, const float* x, uint32_t M, uint32_t V, uint32_t off,
        const float* gm, float inv, float min_p, const uint64_t* cuts, uint64_t seed, const uint64_t* pos,
        bool gumbel, MassCount* mc, ScoredTok* best) {
    q.add([=] {
    for (uint32_t m=0; m<M; ++m) {
        ShardView s{x+m*V,V,off};
        uint64_t cut = cuts ? cuts[m] : kNoCut;
        mc[m] = shard_mass_le(s,gm[m],inv,min_p,cut);
        if (gumbel) best[m] = shard_gumbel_best(s,gm[m],inv,min_p,cut,seed,pos[m]);
    }
    });
}
void launch_local_topk(sycl::queue& q, const float* x, uint32_t M, uint32_t V, uint32_t off,
                       uint32_t k, Cand* out, uint32_t* counts) {
    q.add([=] {
    ++sycl::topk_calls; sycl::topk_keep=k;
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
    });
}
@TP_SAMPLER@
}
int main(){
 using namespace b70::sampler;
 const char* value = std::getenv("ARCANE_TP_DEFER_PENALTY_WAIT");
 const bool opt = value && std::strcmp(value, "1") == 0;
 int rows=0;
 for(unsigned R:{1,2,4})for(unsigned M:{1,5})for(int flags=0;flags<16;++flags)for(int run=0;run<4;++run) {
  constexpr unsigned V=64; const unsigned local=V/R;
  std::vector<sycl::queue> qs(R); SamplerScratch scratch;
  std::vector<std::vector<int32_t>> hist(M); std::vector<uint64_t> pos(M);
  std::vector<uint32_t> out(M), mask(2*M,0xffffffffu);
  std::vector<std::vector<float>> data(R,std::vector<float>(M*local));
  std::vector<RankLogits> ranks; for(unsigned r=0;r<R;++r)ranks.push_back({&qs[r],data[r].data(),local,r*local});
  const int32_t bans[]={int32_t(local-1),int32_t(local),63};
  SamplingParams p{}; if(flags&1){p.repetition_penalty=1.2f;p.repetition_last_n=run%2?-1:3;}
  if(flags&2){p.banned_tokens=bans;p.n_banned=3;} if(flags&4){p.temperature=.8f;p.seed=42+run;}
  for(unsigned m=0;m<M;++m) {
   pos[m]=23+m; if(run!=0) hist[m]={0,1,1,int32_t(local),int32_t(local-1),61,60,61};
   if(flags&8) mask[2*m]=0xaaaabbffu;
   for(unsigned k=0;k<V;++k) {
    auto z=float(int((701*k+61*m+19*run)%101)-50)*.0625f;
    if(k%19==0) z=-std::numeric_limits<float>::infinity();
    data[k/local][m*local+k%local]=z;
   }
  }
  AllowedMaskRows mask_rows{mask,2,V};
  sycl::penalties=0;sycl::first=-1;
  sample_rows_tp(ranks,M,p,pos.data(),hist,out.data(),&scratch,(flags&8)?&mask_rows:nullptr);
  assert(sycl::first==((flags&3)? (opt ? int(R) : 1):0));
  int count=0; for(auto& q:qs){assert(q.state->ops.empty());count+=q.state->throws;}
  assert(count==int(R)*((flags&4?2:1)+((flags&3)&&(!opt||R==1)?1:0)));
  for(unsigned m=0;m<M;++m) {std::printf("%u ", out[m]);++rows; }
 }
 for(int code:{0,1}){
  constexpr unsigned R=4;std::vector<sycl::queue> qs(R); SamplerScratch scratch;
  std::array<std::array<float,2>,R> logits{};std::vector<RankLogits> ranks;
  for(unsigned r=0;r<R;++r)ranks.push_back({&qs[r],logits[r].data(),2,2*r});
  std::vector<std::vector<int32_t>> hist{{0,1}}; uint64_t pos=5;uint32_t out=123;
  SamplingParams p{};p.repetition_penalty=1.2f;
  if(code==0)qs[2].state->fail_submit=true;else qs[0].state->fail_wait=true;
  try{sample_rows_tp(ranks,1,p,&pos,hist,&out,&scratch);assert(false);}
  catch(const std::runtime_error& e){assert(std::string(e.what())==(code==0?"submit":"wait"));}
  assert(out==123); for(auto& q:qs)assert(q.state->ops.empty());
 }
 assert(rows == 1152);
 std::puts("\nPASS: mock rank sequencing and exception drains");
 const char* bound_value = std::getenv("ARCANE_TP_BOUND_TOPK_CANDIDATES");
 const bool bound = bound_value && std::strcmp(bound_value, "1") == 0;
 int topk_rows=0;
 for(unsigned R:{1,2,4,6})for(unsigned M:{1,8})
 for(int k:{0,1,32,40,256,300})for(float p_cut:{1.f,.01f,.95f})
 for(float min_cut:{0.f,.8f})for(int shape:{0,1,2}){
  if(!k && p_cut==1.f)continue;
  constexpr unsigned local=283; const unsigned V=R*local;
  std::vector<sycl::queue> qs(R); SamplerScratch scratch;
  std::vector<std::vector<int32_t>> hist(M);
  std::vector<uint64_t> pos(M,203);
  std::vector<uint32_t> out(M), mask(M*((V+31)/32),0xffffffffu);
  std::vector<std::vector<float>> data(R,std::vector<float>(M*local));
  std::vector<RankLogits> ranks;
  for(unsigned r=0;r<R;++r)ranks.push_back({&qs[r],data[r].data(),local,r*local});
  const auto stride=(V+31)/32;
  for(unsigned m=0;m<M;++m)for(unsigned id=0;id<V;++id){
   data[id/local][m*local+id%local]=shape==0?0.f:float(int((id*31+m*9)%19)-9)*.125f;
   if(shape==1 && id<local && R>1)mask[m*stride+id/32]&=~(1u<<(id%32));
   if(shape==2 && id%137!=0)mask[m*stride+id/32]&=~(1u<<(id%32));
  }
  SamplingParams p{};p.top_k=k;p.top_p=p_cut;p.min_p=min_cut;p.temperature=.8f;p.seed=184+unsigned(shape);
  AllowedMaskRows mask_rows{mask,stride,V};
  sycl::topk_calls=0;sycl::topk_keep=0;
  sample_rows_tp(ranks,M,p,pos.data(),hist,out.data(),&scratch,&mask_rows);
  const unsigned expected=(bound && k>0)?std::min(unsigned(k),kMaxCand):kMaxCand;
  assert(sycl::topk_calls==R && sycl::topk_keep==expected);
  for(auto id:out){assert(id<V);std::printf("%u ",id);++topk_rows;}
 }
 assert(topk_rows == 3672);
 std::puts("\nPASS: exact top-k cap dispatch and seeded parity");
}
"""


class PenaltyWaitCPU(unittest.TestCase):
    def test_deferred_rank_queues(self):
        original = (INCLUDE / "xe2_sampler.hpp").read_text()
        start = original.index("struct RankLogits {")
        end = original.index("#endif  // B70_SAMPLER_HAS_SYCL", start)
        source = CPP.replace("@TP_SAMPLER@", original[start:end])
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "penalty_wait"
            subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", "-I", str(INCLUDE),
                 "-x", "c++", "-", "-o", str(exe)],
                check=True, text=True, input=source,
            )
            results = []
            for wait, bound in ((None, None), ("0", "0"), ("1", "0"), ("1", "1"), ("0", "1")):
                env = os.environ.copy()
                for name, value in (("ARCANE_TP_DEFER_PENALTY_WAIT", wait),
                                    ("ARCANE_TP_BOUND_TOPK_CANDIDATES", bound)):
                    env.pop(name, None)
                    if value is not None:
                        env[name] = value
                results.append(subprocess.check_output([exe], env=env, timeout=30))
            for result in results[1:]:
                self.assertEqual(results[0], result)


if __name__ == "__main__":
    unittest.main()
