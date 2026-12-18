#include "xe2_dsv41_mxfp4_moe.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace b70;
namespace moe = b70::dsv41_mxfp4_moe;
namespace mx = b70::dsv41_mxfp4;

static void host_tests() {
    const int32_t e[] = {2,2,2,4,4,9};
    auto g = moe::build_mxfp4_moe_groups(e,6);
    if (g.size()!=3 || g[0].count!=3 || g[1].start!=3 || g[2].tile0!=2 ||
        moe::mxfp4_moe_group_tiles(g)!=3) throw std::runtime_error("group plan");
    bool threw=false; try { const int32_t bad[]={2,1}; (void)moe::build_mxfp4_moe_groups(bad,2); }
    catch(const std::invalid_argument&) { threw=true; }
    if(!threw) throw std::runtime_error("unsorted guard");
    if(mx::kTypeMxfp4!=39 || mx::kBlockBytes!=17 || mx::mxfp4_value(15)!=-12 ||
       mx::e8m0_to_fp32_half(0)!=std::bit_cast<float>(0x00200000u)) throw std::runtime_error("MXFP4 constants");
    std::puts("HOST_PASS checks=12 groups=3 sorted=1");
}

#ifndef B70_SHARED_HOST_ONLY
static uint32_t rng_state=1;
static uint32_t rnd(){ rng_state^=rng_state<<13; rng_state^=rng_state>>17; rng_state^=rng_state<<5; return rng_state; }
static void make_weights(std::vector<uint8_t>& w,size_t rows,int K,bool extreme=false){
    w.resize(rows*mx::row_bytes(K));
    for(size_t r=0;r<rows;++r) for(int b=0;b<K/32;++b){
        auto* p=w.data()+r*mx::row_bytes(K)+b*17;
        p[0]=extreme && (r+b)%17==0 ? uint8_t(254) : uint8_t(118+int(rnd()%15));
        for(int j=1;j<17;++j) p[j]=p[0]==254 ? 0 : uint8_t(rnd());
    }
}
static void make_hits(int M,std::vector<int32_t>& tok,std::vector<int32_t>& expert,std::vector<float>& wt){
    if(M<=1){ tok={0}; expert={0}; wt={0.125f}; return; }
    const int nh=std::min(M*2,6); tok.resize(nh); expert.resize(nh); wt.resize(nh);
    tok[0]=0; expert[0]=0; wt[0]=0.125f;
    tok[1]=0; expert[1]=1; wt[1]=0.1875f; // repeated token hits different expert (tests Down=act[h] vs act[tok[h]])
    for(int h=2;h<nh;++h){
        tok[h]=(M>6 && h==nh-1)?(M-1):std::min(M-1,(h*M)/nh);
        expert[h]=(h<4)?1:2;
        wt[h]=0.125f+0.0625f*h;
    }
}
static void refs(const std::vector<uint8_t>& wg,const std::vector<uint8_t>& wu,const std::vector<uint8_t>& wd,
                 const std::vector<float>& x,const std::vector<int32_t>& tok,const std::vector<int32_t>& expert,
                 const std::vector<float>& wt,int E,int FF,int K,int M,float clamp,
                 std::vector<float>& act,std::vector<float>& out){
    const int nh=int(tok.size()); (void)E; (void)M; act.resize(size_t(nh)*FF); out.resize(size_t(nh)*K);
    std::vector<float> g(FF),u(FF);
    for(int h=0;h<nh;++h){
        const int e=expert[h], t=tok[h];
        mx::matmul_mxfp4_cpu(wg.data()+size_t(e)*FF*mx::row_bytes(K),x.data()+size_t(t)*K,g.data(),FF,K,1);
        mx::matmul_mxfp4_cpu(wu.data()+size_t(e)*FF*mx::row_bytes(K),x.data()+size_t(t)*K,u.data(),FF,K,1);
        for(int n=0;n<FF;++n){ float gg=g[n],uu=u[n]; if(clamp>0){gg=std::min(gg,clamp);uu=std::max(-clamp,std::min(uu,clamp));}
            act[size_t(h)*FF+n]=(gg/(1.0f+sycl::exp(-gg)))*uu; }
        mx::matmul_mxfp4_cpu(wd.data()+size_t(e)*K*mx::row_bytes(FF),act.data()+size_t(h)*FF,out.data()+size_t(h)*K,K,FF,1);
        for(int n=0;n<K;++n) out[size_t(h)*K+n]*=wt[h];
    }
}
static double cosine(const std::vector<float>& a,const std::vector<float>& b){
    double aa=0,bb=0,ab=0; for(size_t i=0;i<a.size();++i){aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];}
    return ab/std::sqrt(aa*bb);
}
struct GpuCase {
    sycl::queue q; int E=4,FF=1152,K=5120;
    std::vector<uint8_t> wg,wu,wd; std::vector<float> x;
    uint8_t *dwg,*dwu,*dwd; float *dx,*da,*do_; int32_t *dt,*de; float *dwt; moe::Mxfp4MoeGroup* dg;
    GpuCase():q(sycl::gpu_selector_v,sycl::property::queue::in_order{}){
        make_weights(wg,size_t(E)*FF,K);make_weights(wu,size_t(E)*FF,K);make_weights(wd,size_t(E)*K,FF);
        // E8M0 zero/denormal encodings plus 0xFE on an all-zero block avoid inf*0.
        for(auto* bank:{&wg,&wu,&wd}){(*bank)[0]=0;(*bank)[mx::row_bytes(bank==&wd?FF:K)]=1;
            (*bank)[2*mx::row_bytes(bank==&wd?FF:K)]=254;std::memset(bank->data()+2*mx::row_bytes(bank==&wd?FF:K)+1,0,16);}
        for(size_t r=0;r<size_t(E)*FF;++r)for(int b=0;b<K/32;++b){auto* p=wg.data()+r*mx::row_bytes(K)+b*17;if(p[0]!=254)for(int j=1;j<17;++j)p[j]&=0x77;}
        x.resize(size_t(512)*K);for(float& v:x)v=int(rnd()%1001)/1000.0f;
        dwg=sycl::malloc_device<uint8_t>(wg.size(),q);dwu=sycl::malloc_device<uint8_t>(wu.size(),q);dwd=sycl::malloc_device<uint8_t>(wd.size(),q);
        dx=sycl::malloc_device<float>(x.size(),q);da=sycl::malloc_device<float>(size_t(512)*FF,q);do_=sycl::malloc_device<float>(size_t(512)*K,q);
        dt=sycl::malloc_device<int32_t>(512,q);de=sycl::malloc_device<int32_t>(512,q);dwt=sycl::malloc_device<float>(512,q);dg=sycl::malloc_device<moe::Mxfp4MoeGroup>(512,q);
        q.memcpy(dwg,wg.data(),wg.size());q.memcpy(dwu,wu.data(),wu.size());q.memcpy(dwd,wd.data(),wd.size());q.memcpy(dx,x.data(),x.size()*4);q.wait();
    }
    ~GpuCase(){sycl::free(dwg,q);sycl::free(dwu,q);sycl::free(dwd,q);sycl::free(dx,q);sycl::free(da,q);sycl::free(do_,q);sycl::free(dt,q);sycl::free(de,q);sycl::free(dwt,q);sycl::free(dg,q);}
    void upload(const std::vector<int32_t>& t,const std::vector<int32_t>& e,const std::vector<float>& w,const std::vector<moe::Mxfp4MoeGroup>& g){
        q.memcpy(dt,t.data(),t.size()*4);q.memcpy(de,e.data(),e.size()*4);q.memcpy(dwt,w.data(),w.size()*4);q.memcpy(dg,g.data(),g.size()*sizeof(g[0]));q.wait();
    }
    void run(int M,bool dpas,std::vector<float>& a,std::vector<float>& o){
        std::vector<int32_t> t,e;std::vector<float>w;make_hits(M,t,e,w);auto g=moe::build_mxfp4_moe_groups(e.data(),int(e.size()));upload(t,e,w,g);
        int nh=int(t.size()),ng=int(g.size()),nt=moe::mxfp4_moe_group_tiles(g);size_t gs=size_t(FF)*mx::row_bytes(K),ds=size_t(K)*mx::row_bytes(FF);
        if(dpas){moe::launch_mxfp4_moe_gate_up_dpas(q,dwg,gs,dwu,gs,dx,da,dt,de,dwt,nh,dg,ng,nt,E,FF,K,M,7.0f);
                 moe::launch_mxfp4_moe_down_dpas(q,dwd,ds,da,do_,dt,de,dwt,nh,dg,ng,nt,E,K,FF,M);}
        else{moe::launch_mxfp4_moe_gate_up_lossless(q,dwg,gs,dwu,gs,dx,da,dt,de,dwt,nh,dg,ng,nt,E,FF,K,M,7.0f);
             moe::launch_mxfp4_moe_down_lossless(q,dwd,ds,da,do_,dt,de,dwt,nh,dg,ng,nt,E,K,FF,M);}
        a.resize(size_t(nh)*FF);o.resize(size_t(nh)*K);q.memcpy(a.data(),da,a.size()*4);q.memcpy(o.data(),do_,o.size()*4);q.wait_and_throw();
    }
};
static void gpu_tests(){
    GpuCase c;size_t comparisons=0;double mincos=1;
    for(int M:{1,2,6,8,64,256}){
        std::vector<int32_t>t,e;std::vector<float>w;make_hits(M,t,e,w);std::vector<float>ra,ro,a,o;
        refs(c.wg,c.wu,c.wd,c.x,t,e,w,c.E,c.FF,c.K,M,7.0f,ra,ro);c.run(M,false,a,o);
        if(std::memcmp(a.data(),ra.data(),a.size()*4)||std::memcmp(o.data(),ro.data(),o.size()*4)){
            size_t ai=0,oi=0;while(ai<a.size()&&a[ai]==ra[ai])++ai;while(oi<o.size()&&o[oi]==ro[oi])++oi;
            std::fprintf(stderr,"LOSSLESS mismatch M=%d act=%zu/%zu %.9g %.9g down=%zu/%zu %.9g %.9g\n",M,ai,a.size(),ai<a.size()?a[ai]:0,ai<a.size()?ra[ai]:0,oi,o.size(),oi<o.size()?o[oi]:0,oi<o.size()?ro[oi]:0);
            throw std::runtime_error("lossless parity");}
        comparisons+=2;std::printf("LOSSLESS M=%d hits=%zu memcmp=0 max_ulp=0\n",M,t.size());
    }
    std::vector<std::pair<int,std::pair<std::vector<float>,std::vector<float>>>> singles;
    for(int M:{1,2,4,6,8,16}){
        std::vector<float>a,o;c.run(M,true,a,o);
        if(M==1)singles.emplace_back(M,std::make_pair(a,o));
        else {auto [sa,so]=singles.front().second;size_t n=sa.size();
            if(std::memcmp(a.data(),sa.data(),n*4)||std::memcmp(o.data(),so.data(),so.size()*4))throw std::runtime_error("DPAS M invariance");comparisons+=2;}
        std::vector<int32_t>t,e;std::vector<float>w;make_hits(M,t,e,w);std::vector<float>ra,ro;
        refs(c.wg,c.wu,c.wd,c.x,t,e,w,c.E,c.FF,c.K,M,7.0f,ra,ro);
        mincos=std::min({mincos,cosine(a,ra),cosine(o,ro)});
        if(mincos<0.9999)throw std::runtime_error("DPAS cosine");
        std::printf("DPAS M=%d cosine>=%.9f M_invariance=%s\n",M,mincos,M==1?"baseline":"memcmp=0");
    }
    for(int M:{64,256}){std::vector<float>a,o;c.run(M,true,a,o);std::vector<int32_t>t,e;std::vector<float>w;make_hits(M,t,e,w);std::vector<float>ra,ro;
        refs(c.wg,c.wu,c.wd,c.x,t,e,w,c.E,c.FF,c.K,M,7.0f,ra,ro);mincos=std::min({mincos,cosine(a,ra),cosine(o,ro)});
        if(mincos<0.9999)throw std::runtime_error("DPAS cosine large M");std::printf("DPAS M=%d cosine>=%.9f\n",M,mincos);}
    std::printf("GPU_PASS comparisons=%zu min_cosine=%.9f\n",comparisons,mincos);
}
static int bench(int M,bool dpas){
    GpuCase c;std::vector<int32_t>t(M),e(M);std::vector<float>w(M);
    for(int h=0;h<M;++h){t[h]=h;e[h]=(h*c.E)/M;w[h]=0.25f;}
    auto g=moe::build_mxfp4_moe_groups(e.data(),M);c.upload(t,e,w,g);int ng=int(g.size()),nt=moe::mxfp4_moe_group_tiles(g);
    size_t gs=size_t(c.FF)*mx::row_bytes(c.K),ds=size_t(c.K)*mx::row_bytes(c.FF);auto t0=std::chrono::steady_clock::now();
    if(dpas){moe::launch_mxfp4_moe_gate_up_dpas(c.q,c.dwg,gs,c.dwu,gs,c.dx,c.da,c.dt,c.de,c.dwt,M,c.dg,ng,nt,c.E,c.FF,c.K,M,7.0f);
             moe::launch_mxfp4_moe_down_dpas(c.q,c.dwd,ds,c.da,c.do_,c.dt,c.de,c.dwt,M,c.dg,ng,nt,c.E,c.K,c.FF,M);}
    else{moe::launch_mxfp4_moe_gate_up_lossless(c.q,c.dwg,gs,c.dwu,gs,c.dx,c.da,c.dt,c.de,c.dwt,M,c.dg,ng,nt,c.E,c.FF,c.K,M,7.0f);
         moe::launch_mxfp4_moe_down_lossless(c.q,c.dwd,ds,c.da,c.do_,c.dt,c.de,c.dwt,M,c.dg,ng,nt,c.E,c.K,c.FF,M);}
    c.q.wait_and_throw();double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
    std::printf("BENCH M=%d mode=%s us=%.3f cold_fresh=1\n",M,dpas?"balanced":"lossless",us);return 0;
}
#endif

int main(int argc,char**argv){
#ifdef B70_SHARED_HOST_ONLY
    (void)argc;(void)argv;host_tests();return 0;
#else
    host_tests();
    if(argc==4&&std::string(argv[1])=="--bench")return bench(std::stoi(argv[2]),std::string(argv[3])=="balanced");
    gpu_tests();return 0;
#endif
}
