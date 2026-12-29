// Wave-22P Track A standalone Card-4 IQ3_S/IQ3_XXS decode/verify gate.
// Deliberately no xe2_gemv.hpp / xe2_iquant_moe_small_m.hpp include.
#include "iquant_lut_cache.hpp"
#include "kernel_plan_config.hpp"
#include "qwen4_lossless_iq3_hits_dec.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace dec = b70::qwen4_lossless_iq3_hits_dec;
constexpr int E = 2048, FF = 512, K = 2048, TOP_K = 8;
size_t checks = 0, exact_cases = 0;
void require(bool v, const char* s) { ++checks; if (!v) throw std::runtime_error(s); }

struct Bank {
    uint8_t* p = nullptr; size_t bytes = 0;
    Bank(DeviceContext& d, uint32_t t, int ne, int rows, int cols, uint32_t seed) {
        std::mt19937 rng(seed);
        const size_t rb = iquant_detail::row_bytes(t, cols), bs = iquant_detail::block_bytes(t);
        bytes = rb * size_t(rows) * ne;
        p = d.alloc_dev<uint8_t>(bytes);
        std::vector<uint8_t> h(bytes);
        for (auto& v : h) v = uint8_t(rng());
        for (size_t b = 0; b < bytes; b += bs) {
            const uint16_t scale = uint16_t(0x1800u + (rng() & 0x7ffu));
            h[b] = uint8_t(scale); h[b + 1] = uint8_t(scale >> 8);
        }
        d.q.memcpy(p, h.data(), bytes).wait_and_throw();
    }
};

void exact(DeviceContext& d, const char* label, const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    d.q.memcpy(x.data(), a, n * 4); d.q.memcpy(y.data(), b, n * 4).wait_and_throw();
    if (std::memcmp(x.data(), y.data(), n * 4)) {
        for (size_t i = 0; i < n; ++i) if (std::memcmp(&x[i], &y[i], 4)) {
            std::fprintf(stderr, "%s mismatch=%zu ref=%08x got=%08x\n", label, i,
                         std::bit_cast<uint32_t>(x[i]), std::bit_cast<uint32_t>(y[i])); break;
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
    ++checks; ++exact_cases;
}

struct Fixture {
    DeviceContext& d; uint32_t t; int M, ne, elo, ehi; bool fused;
    Bank g, u, dn;
    std::vector<int32_t> ids; std::vector<float> wts, base;
    float *x, *weights, *ar, *ag, *orr, *og, *os, *slots, *flush; int32_t* di;
    Fixture(DeviceContext& d_, uint32_t t_, int M_, int ne_, int elo_, int ehi_, bool fused_, uint32_t seed, bool all_oob = false)
        : d(d_), t(t_), M(M_), ne(ne_), elo(elo_), ehi(ehi_), fused(fused_),
          g(d,t,ne,fused?2*FF:FF,K,seed),
          u(d,t,fused?0:ne,fused?0:FF,fused?0:K,seed+1),
          dn(d,t,ne,E,FF,seed+2) {
        std::mt19937 rng(seed+3);
        ids.resize(size_t(M)*TOP_K); wts.resize(ids.size()); base.resize(size_t(M)*E);
        for (int m=0;m<M;++m) for(int k=0;k<TOP_K;++k) {
            const int i=m*TOP_K+k;
            if (all_oob) {
                ids[i] = (k & 1) ? -1 : ehi + (k & 3);
            } else {
                ids[i] = (k==0 && M>1) ? elo+1 : elo+int(rng()%uint32_t(ehi-elo));
                if ((m==0&&k==5)||(m==1&&k==6)) ids[i]=(k&1)?-1:ehi;
            }
            wts[i]=float(1+(rng()%19))/32.0f;
        }
        for(float& v:base) v=float(rng()>>8)*0x1p-24f-0.5f;
        std::vector<float> hx(size_t(M)*K); for(float& v:hx)v=float(rng()>>8)*0x1p-23f-1.0f;
        x=d.alloc_dev<float>(hx.size()); weights=d.alloc_dev<float>(wts.size());
        di=d.alloc_dev<int32_t>(ids.size()); ar=d.alloc_dev<float>(ids.size()*FF); ag=d.alloc_dev<float>(ids.size()*FF);
        orr=d.alloc_dev<float>(base.size()); og=d.alloc_dev<float>(base.size()); os=d.alloc_dev<float>(base.size());
        slots=d.alloc_dev<float>(ids.size()*E); flush=d.alloc_dev<float>((size_t(32)<<20)/4);
        d.q.memcpy(x,hx.data(),hx.size()*4); d.q.memcpy(weights,wts.data(),wts.size()*4);
        d.q.memcpy(di,ids.data(),ids.size()*4); d.q.wait_and_throw();
    }
    const uint8_t* up() const { return fused?nullptr:u.p; }
    void ref_gu() { require(try_launch_iquant_moe_gate_up_act(d.q,iquant_detail::device_lut(d.q),kernel_plan::iquant_moe_plan(),t,false,g.p,up(),x,di,ar,M,TOP_K,FF,K,elo,ehi),"ref gu"); }
    void ref_dn(float* out,bool add) { require(try_launch_iquant_moe_down_reduce(d.q,iquant_detail::device_lut(d.q),kernel_plan::iquant_moe_plan(),t,dn.p,ar,di,weights,out,M,TOP_K,E,FF,add,elo,ehi),"ref dn"); }
    void new_gu() { dec::launch_gate_up(d.q,t,g.p,up(),x,di,ag,M,TOP_K,FF,K,elo,ehi); }
    void new_dn(float* out,bool add,bool slot=false) { dec::launch_down(d.q,t,dn.p,ag,di,weights,out,M,TOP_K,E,FF,add,elo,ehi,slot,slots); }
    void init_out(bool add) {
        d.q.memcpy(orr,base.data(),base.size()*4); d.q.memcpy(og,base.data(),base.size()*4); d.q.memcpy(os,base.data(),base.size()*4);
        if(!add){d.q.memset(orr,0,base.size()*4);d.q.memset(og,0,base.size()*4);d.q.memset(os,0,base.size()*4);} d.q.wait_and_throw();
    }
    void parity() {
        ref_gu(); new_gu(); d.q.wait_and_throw(); exact(d,"act",ar,ag,ids.size()*FF);
        for(bool add:{false,true}) {
            init_out(add); ref_dn(orr,add); new_dn(og,add); new_dn(os,add,true); d.q.wait_and_throw();
            exact(d,"down_fused",orr,og,base.size()); exact(d,"down_slot",orr,os,base.size());
        }
    }
    void cold() { d.q.memset(flush,0x5a,(size_t(32)<<20)); d.q.wait_and_throw(); }
    template<class F> double timed(F&& f) { cold(); auto t0=std::chrono::steady_clock::now(); f(); d.q.wait_and_throw();
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count(); }
    template<class A,class B> void abba(const char* pass,A&& a,B&& b) {
        double at=0,bt=0; for(int rep=0;rep<2;++rep) {
            at+=timed(a); bt+=timed(b); bt+=timed(b); at+=timed(a);
        }
        at/=4;bt/=4; std::printf("ABBA wtype=%s pass=%s M=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx ring_MiB=%zu\n",
            t==GGML_IQ3_S?"IQ3_S":"IQ3_XXS",pass,M,at,bt,at/bt,(g.bytes+u.bytes+dn.bytes)>>20);
    }
};

void parity(DeviceContext& d) {
    for(uint32_t t:{GGML_IQ3_S,GGML_IQ3_XXS}) for(int M:{1,2,4,7,8}) {
        Fixture f(d,t,M,24,8,32,true,0x37300u+t*101+M); f.parity();
        std::printf("PARITY wtype=%s M=%d add=0/1 fused=1 slot=1 OOB=1 memcmp=0\n",t==GGML_IQ3_S?"IQ3_S":"IQ3_XXS",M);
    }
    // Separate gate/up bank (mixed OOB) and all-OOB shard edge, still production matrix dimensions.
    for(uint32_t t:{GGML_IQ3_S,GGML_IQ3_XXS}) {
        Fixture f_sep(d,t,2,8,16,24,false,0x77300u+t); f_sep.parity();
        Fixture f_oob(d,t,2,8,16,24,true,0x99300u+t,true); f_oob.parity();
    }
    std::printf("W22P_GPU_PARITY_PASS exact=%zu checks=%zu max_ulp_diff=0\n",exact_cases,checks);
}

void abba(DeviceContext& d,int run) {
    for(uint32_t t:{GGML_IQ3_S,GGML_IQ3_XXS}) for(int M:{1,2,4,8}) {
        Fixture f(d,t,M,256,0,256,true,0xabba00u+t*13+M+run*1000); f.ref_gu(); f.new_gu(); f.d.q.wait_and_throw(); exact(d,"warm act",f.ar,f.ag,f.ids.size()*FF);
        std::printf("ABBA_RUN=%d\n",run);
        f.abba("gate_up",[&]{f.ref_gu();},[&]{f.new_gu();});
        f.abba("down_fused",[&]{f.ref_dn(f.orr,false);},[&]{f.new_dn(f.og,false,false);});
        f.abba("down_slot",[&]{f.ref_dn(f.orr,false);},[&]{f.new_dn(f.os,false,true);});
        if(M==1) f.abba("m1_hybrid",[&]{f.ref_gu();f.ref_dn(f.orr,false);},[&]{f.new_gu();f.ref_dn(f.og,false);});
        else f.abba("both",[&]{f.ref_gu();f.ref_dn(f.orr,false);},[&]{f.new_gu();f.new_dn(f.og,false,false);});
        exact(d,"post act",f.ar,f.ag,f.ids.size()*FF);
    }
    std::printf("W22P_ABBA_PASS run=%d failures=0\n",run);
}
} // namespace

int main(int argc,char**argv) {
    const char* mask=std::getenv("ZE_AFFINITY_MASK");
    if(!mask||std::strcmp(mask,"4")){std::fprintf(stderr,"Refusing without ZE_AFFINITY_MASK=4\n");return 2;}
    try {
        DeviceContext d(sycl::device{sycl::gpu_selector_v},4);
        require(d.pci_bdf=="0000:a3:00.0","wrong Card-4 PCI");
        std::printf("DEVICE pci=%s affinity=4\n",d.pci_bdf.c_str());
        if(argc>1&&std::string(argv[1])=="--abba") abba(d,argc>2?std::atoi(argv[2]):1); else parity(d);
        return 0;
    } catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
