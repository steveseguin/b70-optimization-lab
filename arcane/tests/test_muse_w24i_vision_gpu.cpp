// Wave-24I Track A: Muse native ViT host contracts, synthetic oracle and real Card-5 gate.
// Wave-2AI: --kernels, --transfer (weight formats, patchify, DMA) and --encoder DIR (whole encoder on
// complete synthetic INT4/Q8_0/BF16 files, best on a RAM disk).
#include "muse_glimmer_vision.hpp"
#include "prompt_lookup.hpp"
#include <bit>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

using namespace b70;
using namespace b70::muse::vision;
namespace {
int checks=0;
void require(bool ok,const std::string& what){++checks;if(!ok)throw std::runtime_error(what);}
// Host-only builds do not include SYCL; decode references below use this independent IEEE helper.
float half_ref(uint16_t h){
    const uint32_t sign=uint32_t(h&0x8000)<<16, exp=(h>>10)&31, mant=h&1023;
    if(!exp)return std::ldexp(float(mant),-24)*(h&0x8000?-1.f:1.f);
    if(exp==31)return std::numeric_limits<float>::quiet_NaN();
    uint32_t bits=sign|((exp+112)<<23)|(mant<<13);
    return std::bit_cast<float>(bits);
}
std::vector<float> decode_host(uint32_t type,const std::vector<uint8_t>& w,int rows,int cols){
    std::vector<float> out(size_t(rows)*cols);
    for(int r=0;r<rows;++r)for(int k=0;k<cols;++k){
        if(type==GGML_Q4_1){
            const uint8_t* p=w.data()+(size_t(r)*(cols/32)+k/32)*20;
            const uint16_t d=*reinterpret_cast<const uint16_t*>(p),m=*reinterpret_cast<const uint16_t*>(p+2);
            const int j=k%32,q=p[4+(j&15)],v=j<16?(q&15):(q>>4);
            out[size_t(r)*cols+k]=half_ref(d)*v+half_ref(m);
        }else if(type==GGML_Q8_0){
            const uint8_t* p=w.data()+(size_t(r)*(cols/32)+k/32)*34;
            out[size_t(r)*cols+k]=half_ref(*reinterpret_cast<const uint16_t*>(p))*
                                  reinterpret_cast<const int8_t*>(p+2)[k%32];
        }else if(type==GGML_BF16){
            const uint16_t v=*reinterpret_cast<const uint16_t*>(w.data()+(size_t(r)*cols+k)*2);
            out[size_t(r)*cols+k]=std::bit_cast<float>(uint32_t(v)<<16);
        }else std::copy_n(reinterpret_cast<const float*>(w.data()),out.size(),out.data());
    }
    return out;
}
void host_tests(){
    Sha256 sha;sha.update("abc",3);
    static constexpr uint8_t expected[32]={0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad};
    require(sha.digest()==std::to_array(expected),"Sha256 abc");
    require(sanitize_lookup_token(1<<29,true)==-1&&sanitize_lookup_token(42,false)==42,"picture history sentinel");
    const std::vector<int32_t> hist{4,5,-1,6,4};RuntimePromptLookup lookup;lookup.configure(2,3,16);
    int32_t proposal[2]={};const int proposed=lookup.propose(hist.data(),int(hist.size()),5,2,proposal);
    require(proposed>0&&proposal[0]==-1&&!valid_lookup_proposal(proposal,proposed,202048),"PromptLookup picture guard");
    const int n=32;std::vector<uint8_t> q4(20),q8(34);
    *reinterpret_cast<uint16_t*>(q4.data())=0x3400;*reinterpret_cast<uint16_t*>(q4.data()+2)=0x2e66;
    for(int j=0;j<16;++j)q4[4+j]=uint8_t(j|(15-j)<<4);
    *reinterpret_cast<uint16_t*>(q8.data())=0x1c00;for(int j=0;j<32;++j)q8[2+j]=uint8_t(int8_t(j-16));
    const auto a=decode_host(GGML_Q4_1,q4,1,n),b=decode_host(GGML_Q8_0,q8,1,n);
    for(int j=0;j<16;++j){require(a[j]==half_ref(0x3400)*j+half_ref(0x2e66),"Q4_1 low nibble");
        require(a[j+16]==half_ref(0x3400)*(15-j)+half_ref(0x2e66),"Q4_1 high nibble");}
    for(int j=0;j<32;++j)require(b[j]==half_ref(0x1c00)*(j-16),"Q8_0 signed values");
    const auto g=plan_geometry(896,896);require(g.patches==4096&&g.rows==1024,"896 geometry");
    const auto plan=build_grid_plan(4,4);
    std::vector<float> raster(16*1536);std::iota(raster.begin(),raster.end(),0.f);
    const auto shuffled=pixel_shuffle_ref(raster,plan);
    for(int o=0;o<4;++o)for(int c=0;c<1536;++c)for(int s=0;s<4;++s)
        require(shuffled[(o*1536+c)*4+s]==raster[size_t(plan.ds_perm[o*4+s])*1536+c],"channel-outer pixel shuffle");
    // 40x66 patches: six windows, of which two rows are partial.
    const auto wide=build_grid_plan(40,66);const auto tables=build_index_tables(wide);
    auto holds=[&](size_t at,const std::vector<int32_t>& v){
        return at+v.size()<=tables.data.size()&&std::equal(v.begin(),v.end(),tables.data.begin()+at);};
    require(wide.sp_window_lens==std::vector<int32_t>{1024,256,1024,256,64,16},"window lengths");
    require(holds(tables.sp,wide.sp_perm)&&holds(tables.inv,wide.inv_perm)&&holds(tables.pos_w,wide.pos_w)&&
            holds(tables.pos_h,wide.pos_h)&&holds(tables.ds,wide.ds_perm)&&holds(tables.offsets,wide.sp_window_offsets)&&
            holds(tables.lens,wide.sp_window_lens),"index table contents");
    require(holds(tables.qbases,{0,16,20,36,40,41,42})&&tables.query_groups==42,"query bases");
    require(holds(tables.global_offset,{0})&&holds(tables.global_len,{2640})&&holds(tables.global_qbase,{0}),"global segment");
    require(tables.data.size()==2640*5+6*3+3&&tables.data.size()<=metadata_ints(2640),"index table size");
    std::cout<<"HOST_W24I_VISION_PASS checks="<<checks<<"\n";
}

#ifndef B70_SHARED_HOST_ONLY
namespace vd=b70::muse::vision::detail;
struct Buf{
    sycl::queue& q;void* p=nullptr;size_t bytes;
    Buf(sycl::queue& q_,size_t n):q(q_),bytes(n){p=sycl::malloc_device(n?n:1,q);if(!p)throw std::runtime_error("USM allocation");}
    ~Buf(){q.wait();sycl::free(p,q);}
    template<class T>T* as() const{return static_cast<T*>(p);}
};
template<class T>void put(sycl::queue& q,Buf& b,const std::vector<T>& v){require(v.size()*sizeof(T)==b.bytes,"upload size");q.memcpy(b.p,v.data(),b.bytes);}
template<class T>std::vector<T> get(sycl::queue& q,const Buf& b,size_t n){std::vector<T> v(n);q.memcpy(v.data(),b.p,n*sizeof(T)).wait_and_throw();return v;}
uint32_t rng(uint32_t& s){s=s*1664525u+1013904223u;return s;}
float randomf(uint32_t& s,float scale=.05f){return (int(rng(s)>>16)-32768)*(scale/32768.f);}
struct Matrix{
    uint32_t type;int n,k;std::vector<uint8_t> raw;std::vector<float> ref,bias;
};
Matrix matrix(uint32_t type,int n,int k,uint32_t& seed,bool bias=true){
    Matrix m{type,n,k,{}, {},std::vector<float>(n)};size_t row=type==GGML_F32?k*4:type==GGML_BF16?k*2:type==GGML_Q4_1?k/32*20:k/32*34;
    m.raw.resize(size_t(n)*row);m.ref.resize(size_t(n)*k);
    for(int r=0;r<n;++r){
        for(int kb=0;kb<k/32;++kb){
            if(type==GGML_Q4_1){
                uint8_t* p=m.raw.data()+size_t(r)*row+kb*20;*reinterpret_cast<uint16_t*>(p)=0x1c00;*reinterpret_cast<uint16_t*>(p+2)=0;
                for(int j=0;j<16;++j)p[4+j]=kb==(r*17%(k/32))?uint8_t(rng(seed)>>24):0;
                for(int j=0;j<32;++j){int z=j<16?(p[4+j]&15):(p[4+(j-16)]>>4);m.ref[size_t(r)*k+kb*32+j]=half_ref(0x1c00)*z;}
            }else if(type==GGML_Q8_0){
                uint8_t* p=m.raw.data()+size_t(r)*row+kb*34;*reinterpret_cast<uint16_t*>(p)=0x1c00;
                for(int j=0;j<32;++j){int8_t z=kb==(r*17%(k/32))?int8_t(rng(seed)>>24):0;p[2+j]=uint8_t(z);m.ref[size_t(r)*k+kb*32+j]=half_ref(0x1c00)*z;}
            }else for(int j=0;j<32;++j){
                float v=randomf(seed);size_t at=size_t(r)*k+kb*32+j;
                if(type==GGML_F32)*reinterpret_cast<float*>(m.raw.data()+at*4)=v;
                else{uint16_t bits=uint16_t(std::bit_cast<uint32_t>(v)>>16);*reinterpret_cast<uint16_t*>(m.raw.data()+at*2)=bits;v=std::bit_cast<float>(uint32_t(bits)<<16);}
                m.ref[at]=v;
            }
        }
        m.bias[r]=bias?randomf(seed,.01f):0;
    }
    return m;
}
float bf16_rne(float v){uint32_t bits=std::bit_cast<uint32_t>(v);bits+=0x7fffu+((bits>>16)&1u);return std::bit_cast<float>(bits&0xffff0000u);}
bool one_plane_ref=false;
std::vector<float> gemm_ref(const Matrix& w,const std::vector<float>& x,int rows,bool add=false,bool gelu=false,const std::vector<float>* base=nullptr){
    std::vector<float> y(size_t(rows)*w.n);
    for(int m=0;m<rows;++m)for(int r=0;r<w.n;++r){
        double s=0;for(int k=0;k<w.k;++k){float xv=x[size_t(m)*w.k+k];if(one_plane_ref&&w.type!=GGML_F32)xv=bf16_rne(xv);s+=double(w.ref[size_t(r)*w.k+k])*xv;}
        float value=float(s)+w.bias[r];if(gelu)value=.5f*value*(1.f+std::erf(value*.7071067811865475f));
        y[size_t(m)*w.n+r]=value+(add?base->at(size_t(m)*w.n+r):0.f);
    }
    return y;
}
std::vector<float> ln_ref(const std::vector<float>& x,const std::vector<float>& w,const std::vector<float>& b,int n,int width){
    std::vector<float> y(x.size());
    for(int r=0;r<n;++r){float mean=0,var=0;for(int c=0;c<width;++c)mean+=x[size_t(r)*width+c];mean/=width;
        for(int c=0;c<width;++c){float d=x[size_t(r)*width+c]-mean;var+=d*d;}float inv=1.f/std::sqrt(var/width+1e-5f);
        for(int c=0;c<width;++c)y[size_t(r)*width+c]=(x[size_t(r)*width+c]-mean)*inv*w[c]+b[c];}
    return y;
}
std::vector<float> gather_ref(const std::vector<float>& x,const std::vector<int32_t>& p){std::vector<float> y(x.size());
    for(size_t t=0;t<p.size();++t)std::copy_n(x.data()+size_t(p[t])*1536,1536,y.data()+t*1536);return y;}
std::vector<float> attention_ref(const std::vector<float>& q,const std::vector<float>& k,const std::vector<float>& v,
                                 const std::vector<int32_t>& off,const std::vector<int32_t>& len){
    std::vector<float> out(q.size());const float scale=1.f/std::sqrt(96.f);
    for(size_t s=0;s<off.size();++s)for(int t=off[s];t<off[s]+len[s];++t)for(int h=0;h<16;++h){
        float mx=-INFINITY,sum=0,acc[96]={};
        for(int j=0;j<len[s];++j){float score=0;for(int d=0;d<96;++d)score+=q[(size_t(t)*16+h)*96+d]*k[(size_t(off[s]+j)*16+h)*96+d];
            score*=scale;const float next=std::max(mx,score),alpha=std::exp(mx-next),p=std::exp(score-next);
            for(int d=0;d<96;++d)acc[d]=acc[d]*alpha+p*v[(size_t(off[s]+j)*16+h)*96+d];sum=sum*alpha+p;mx=next;}
        for(int d=0;d<96;++d)out[(size_t(t)*16+h)*96+d]=acc[d]/sum;
    }
    return out;
}
struct Stats{double dot=0,aa=0,bb=0,mx=0;};
Stats stats(const std::vector<float>& a,const std::vector<float>& b){require(a.size()==b.size(),"compare size");Stats s;
    for(size_t i=0;i<a.size();++i){require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite compare");s.dot+=double(a[i])*b[i];s.aa+=double(a[i])*a[i];s.bb+=double(b[i])*b[i];s.mx=std::max(s.mx,std::abs(double(a[i])-b[i]));}return s;}
void compare(const char* mode,const char* stage,const std::vector<float>& got,const std::vector<float>& ref){auto s=stats(got,ref);
    double cos=s.dot/std::sqrt(s.aa*s.bb);std::cout<<"SYNTHETIC mode="<<mode<<" stage="<<stage<<" cosine="<<std::setprecision(10)<<cos<<" max_abs="<<s.mx<<"\n";
    require(cos>.99999,std::string("synthetic cosine ")+stage);}
struct Synthetic{
    static constexpr int n=32,C=1536,FF=8960;
    uint32_t seed=7;GridPlan plan=build_grid_plan(8,4);std::vector<float> planar,pos,pw,pb,postw,postb;
    Matrix patch,mm0,mm1,mm2;std::array<Matrix,2> wq,wk,wv,wo,up,down;std::array<std::vector<float>,2> ln1w,ln1b,ln2w,ln2b,qb,kb,vb,ob,upb,downb;
    std::vector<float> expected;
    Synthetic():planar(n*588),pos(n*C),pw(C),pb(C),postw(C),postb(C),patch(matrix(GGML_F32,C,588,seed,false)),
        mm0(matrix(GGML_BF16,4096,6144,seed,false)),mm1(matrix(GGML_BF16,4096,4096,seed,false)),mm2(matrix(GGML_BF16,6656,4096,seed,false)){
        for(float& v:planar)v=randomf(seed,1.f);for(float& v:pos)v=randomf(seed);for(float* p:{pw.data(),pb.data(),postw.data(),postb.data()})
            for(int i=0;i<C;++i)p[i]=randomf(seed,1.f)+(p==pw.data()||p==postw.data()?1.f:0.f);
        for(int l=0;l<2;++l){wq[l]=matrix(GGML_Q4_1,C,C,seed);wk[l]=matrix(GGML_Q4_1,C,C,seed);wv[l]=matrix(GGML_Q8_0,C,C,seed);
            wo[l]=matrix(GGML_Q4_1,C,C,seed);up[l]=matrix(GGML_Q4_1,FF,C,seed);down[l]=matrix(GGML_Q8_0,C,FF,seed);
            for(auto* v:{&ln1w[l],&ln1b[l],&ln2w[l],&ln2b[l]}){v->resize(C);for(float& z:*v)z=randomf(seed,1.f)+(v==&ln1w[l]||v==&ln2w[l]?1.f:0.f);}}
    }
    std::vector<float> upload_bias(const Matrix& m){return m.bias;}
};

void synthetic(sycl::queue& q,const char* mode){
    one_plane_ref=std::string_view(mode).find("balanced")!=std::string_view::npos;
    Synthetic s;constexpr int n=Synthetic::n,C=1536,FF=8960;
    Buf pix(q,n*588*4),planar(q,n*588*4),x(q,n*C*4),xn(q,n*C*4),qb(q,n*C*4),kb(q,n*C*4),vb(q,n*C*4),att(q,n*C*4),ff(q,n*FF*4),out(q,n*1664*4);
    Buf sp(q,n*4),inv(q,n*4),pw(q,n*4),ph(q,n*4),ds(q,n*4),off(q,2*4),lens(q,2*4),qg(q,3*4),goff(q,4),glen(q,4),gq(q,4);
    put(q,planar,s.planar);put(q,x,s.pos);put(q,sp,s.plan.sp_perm);put(q,inv,s.plan.inv_perm);put(q,pw,s.plan.pos_w);put(q,ph,s.plan.pos_h);put(q,ds,s.plan.ds_perm);
    std::vector<int32_t> so{0,16},sl{16,16},sq{0,1,2};put(q,off,so);put(q,lens,sl);put(q,qg,sq);
    int zero=0,one=1;q.memcpy(goff.p,&zero,4);q.memcpy(glen.p,&n,4);q.memcpy(gq.p,&zero,4);(void)one;
    compare(mode,"pos-emb",get<float>(q,x,s.pos.size()),s.pos);
    q.parallel_for(vd::flat(n*588),vd::PatchifyKernel{{},planar.as<float>(),pix.as<float>(),112,8,4});
    std::vector<float> rp(n*588);for(int t=0;t<n;++t)for(int k=0;k<588;++k){int c=k/196,p=k%196,py=p/14,px=p%14,xx=t%8,yy=t/8;
        rp[size_t(t)*588+k]=s.planar[size_t(c)*112*56+(yy*14+py)*112+xx*14+px];}
    compare(mode,"patchify",get<float>(q,pix,rp.size()),rp);
    // Explicit launcher avoids carrying row counts in buffers.
    auto launch=[&](const Matrix& w,const Buf& in,Buf& dst,int rows,bool add=false,bool gelu=false){Buf dw(q,w.raw.size()),db(q,w.bias.size()*4);put(q,dw,w.raw);put(q,db,w.bias);
        vd::gemm(q,w.type,dw.as<uint8_t>(),in.as<const float>(),dst.as<float>(),db.as<float>(),w.n,w.k,rows,add,gelu);};
    launch(s.patch,pix,x,n,true);auto expected=gemm_ref(s.patch,rp,n,true,false,&s.pos);compare(mode,"F32-patch-GEMM",get<float>(q,x,expected.size()),expected);
    auto norm=[&](const std::vector<float>& w,const std::vector<float>& b,const Buf& src,Buf& dst){Buf dw(q,C*4),db(q,C*4);put(q,dw,w);put(q,db,b);vd::layer_norm(q,src.as<const float>(),dw.as<float>(),db.as<float>(),dst.as<float>(),n);};
    norm(s.pw,s.pb,x,xn);expected=ln_ref(expected,s.pw,s.pb,n,C);compare(mode,"pre-LN",get<float>(q,xn,expected.size()),expected);
    q.parallel_for(vd::flat(n*C),vd::GatherKernel{{},xn.as<float>(),x.as<float>(),sp.as<int32_t>(),n,C});expected=gather_ref(expected,s.plan.sp_perm);
    for(int l=0;l<2;++l){
        const auto residual=expected;
        norm(l?s.ln1w[l]:s.ln1w[l],s.ln1b[l],x,xn);expected=ln_ref(expected,s.ln1w[l],s.ln1b[l],n,C);compare(mode,"block-LN1",get<float>(q,xn,expected.size()),expected);
        launch(s.wq[l],xn,qb,n);launch(s.wk[l],xn,kb,n);launch(s.wv[l],xn,vb,n);
        auto rq=gemm_ref(s.wq[l],expected,n),rk=gemm_ref(s.wk[l],expected,n),rv=gemm_ref(s.wv[l],expected,n);
        compare(mode,"Q4_1-Q-GEMM",get<float>(q,qb,rq.size()),rq);compare(mode,"Q4_1-K-GEMM",get<float>(q,kb,rk.size()),rk);compare(mode,"Q8_0-V-GEMM",get<float>(q,vb,rv.size()),rv);
        vd::rope2d(q,qb.as<float>(),pw.as<int32_t>(),ph.as<int32_t>(),n);vd::rope2d(q,kb.as<float>(),pw.as<int32_t>(),ph.as<int32_t>(),n);
        apply_rope_2d_ref(rq,s.plan.pos_w,s.plan.pos_h);apply_rope_2d_ref(rk,s.plan.pos_w,s.plan.pos_h);compare(mode,"2D-RoPE",get<float>(q,qb,rq.size()),rq);
        if(l){vd::attention(q,qb.as<float>(),kb.as<float>(),vb.as<float>(),att.as<float>(),n,goff.as<int32_t>(),glen.as<int32_t>(),gq.as<int32_t>(),1,1);}
        else vd::attention(q,qb.as<float>(),kb.as<float>(),vb.as<float>(),att.as<float>(),n,off.as<int32_t>(),lens.as<int32_t>(),qg.as<int32_t>(),2,2);
        auto ra=attention_ref(rq,rk,rv,l?std::vector<int32_t>{0}:so,l?std::vector<int32_t>{n}:sl);compare(mode,l?"global-attention":"sparse-attention",get<float>(q,att,ra.size()),ra);
        launch(s.wo[l],att,x,n,true,false);expected=gemm_ref(s.wo[l],ra,n,true,false,&residual);compare(mode,"attention-out",get<float>(q,x,expected.size()),expected);
        norm(s.ln2w[l],s.ln2b[l],x,xn);auto nx=ln_ref(expected,s.ln2w[l],s.ln2b[l],n,C);
        launch(s.up[l],xn,ff,n,false,true);auto ru=gemm_ref(s.up[l],nx,n,false,true);compare(mode,"erf-GELU-up",get<float>(q,ff,ru.size()),ru);
        launch(s.down[l],ff,x,n,true,false);expected=gemm_ref(s.down[l],ru,n,true,false,&expected);compare(mode,"Q8_0-down",get<float>(q,x,expected.size()),expected);
    }
    q.parallel_for(vd::flat(n*C),vd::GatherKernel{{},x.as<float>(),xn.as<float>(),inv.as<int32_t>(),n,C});expected=gather_ref(expected,s.plan.inv_perm);
    norm(s.postw,s.postb,xn,x);expected=ln_ref(expected,s.postw,s.postb,n,C);
    q.parallel_for(vd::flat(n*C),vd::PixelShuffleKernel{{},x.as<float>(),qb.as<float>(),ds.as<int32_t>(),n});auto sh=pixel_shuffle_ref(expected,s.plan);compare(mode,"pixel-shuffle",get<float>(q,qb,sh.size()),sh);
    launch(s.mm0,qb,ff,n/4,false,true);auto m0=gemm_ref(s.mm0,sh,n/4,false,true);compare(mode,"mm0-erf",get<float>(q,ff,m0.size()),m0);
    launch(s.mm1,ff,qb,n/4,false,true);auto m1=gemm_ref(s.mm1,m0,n/4,false,true);compare(mode,"mm1-erf",get<float>(q,qb,m1.size()),m1);
    launch(s.mm2,qb,out,n/4);auto m2=gemm_ref(s.mm2,m1,n/4);compare(mode,"mm2-raw",get<float>(q,out,m2.size()),m2);
    std::cout<<"SYNTHETIC_W24I_PASS mode="<<mode<<" blocks=2 checks="<<checks<<"\n";
}

void real(DeviceContext& dc,const std::string& path){
    MuseVisionEncoder enc(dc,path);std::cout<<"REAL identity=muse-glimmer-1.5 estimated="<<estimate_vram_bytes(path)<<" actual="<<enc.device_bytes()<<"\n";
    std::vector<std::vector<float>> lossless(3);const int sizes[3]={224,448,896};
    for(int pass=0;pass<3;++pass){
        if(pass<2)setenv("B70_VIT_XMX","1",1);else setenv("B70_VIT_XMX","0",1);set_vit_fast_fp16(pass==1);
        const char* mode=pass==0?"XMX-lossless-2plane":pass==1?"XMX-balanced-1plane":"SIMT";
        for(int z=0;z<3;++z){int n=sizes[z];std::vector<uint8_t> rgb(size_t(n)*n*3);for(size_t i=0;i<rgb.size();++i)rgb[i]=uint8_t(i*37+n);
            std::vector<float> out;int rows=enc.encode(rgb.data(),rgb.size(),n,n,out);require(rows==(n/28)*(n/28),"real rows");
            require(out.size()==size_t(rows)*6656,"real output size");double energy=0;for(float v:out){require(std::isfinite(v),"real finite");energy+=v*v;}require(energy>0,"real nonzero");
            if(!pass)lossless[z]=out;else{auto st=stats(out,lossless[z]);double cos=st.dot/std::sqrt(st.aa*st.bb);
                std::cout<<"REAL_PARITY mode="<<mode<<" size="<<n<<" cosine="<<cos<<" max_abs="<<st.mx<<"\n";
                if(pass==2)require(cos>.9999,"real Lossless XMX/SIMT cosine");
                else require(cos>.99,"real Balanced XMX/Lossless cosine");}
            std::cout<<"REAL_BENCH mode="<<mode<<" size="<<n<<" rows="<<rows<<" latency_ms="<<enc.last_seconds()*1000<<" values="<<out.size()<<"\n";
        }
        if(!pass){
            // Regression guard against d_planar/d_out scratch aliasing:
            // (a) distinct RGB inputs produce distinct embeddings;
            // (b) re-encoding 224x224 after 896x896 matches first 224x224 bit-for-bit.
            std::vector<uint8_t> rgb0(size_t(224)*224*3), rgb1(size_t(224)*224*3);
            for(size_t i=0;i<rgb0.size();++i){rgb0[i]=uint8_t(i*37+224);rgb1[i]=uint8_t(255-(i*19+11));}
            std::vector<float> out_alt, out_repeat;
            require(enc.encode(rgb1.data(),rgb1.size(),224,224,out_alt)==64,"real alt rows");
            auto alt_st=stats(out_alt,lossless[0]);
            double alt_cos=alt_st.dot/std::sqrt(alt_st.aa*alt_st.bb);
            std::cout<<"REAL_ALIAS_CHECK distinct_cosine="<<alt_cos<<"\n";
            require(alt_cos<.9999,"distinct images must produce distinct embeddings");
            require(enc.encode(rgb0.data(),rgb0.size(),224,224,out_repeat)==64,"real repeat rows");
            require(out_repeat==lossless[0],"repeat 224x224 after 896x896 must match bit-for-bit");
            std::cout<<"REAL_ALIAS_CHECK repeat_224_exact=1\n";
        }
    }
    std::cout<<"REAL_W24I_PASS checks="<<checks<<"\n";
}

// Wave-2AI. One set of 4-bit values q, each meaning (q-8)/256, is exact in Q4_1, Q8_0, BF16 and F32. The four
// files therefore describe the same weights, and Lossless output must not differ by a single bit.
std::vector<uint8_t> encode_q(uint32_t type,const std::vector<uint8_t>& q){
    const size_t unit=type==GGML_Q4_1?20:type==GGML_Q8_0?34:type==GGML_BF16?64:128;
    std::vector<uint8_t> out(q.size()/32*unit);
    for(size_t b=0;b<q.size()/32;++b){
        const uint8_t* s=q.data()+b*32;uint8_t* d=out.data()+b*unit;const uint16_t scale=0x1c00,low=0xa800; // 2^-8, -2^-5
        if(type==GGML_Q4_1){std::memcpy(d,&scale,2);std::memcpy(d+2,&low,2);for(int j=0;j<16;++j)d[4+j]=uint8_t(s[j]|s[j+16]<<4);}
        else if(type==GGML_Q8_0){std::memcpy(d,&scale,2);for(int j=0;j<32;++j)d[2+j]=uint8_t(int(s[j])-8);}
        else for(int j=0;j<32;++j){const float v=float(int(s[j])-8)/256.f;
            if(type==GGML_BF16)std::memcpy(d+j*2,reinterpret_cast<const uint8_t*>(&v)+2,2);else std::memcpy(d+j*4,&v,4);}
    }
    return out;
}
std::vector<uint8_t> random_q(size_t n,uint32_t& seed){std::vector<uint8_t> q(n);for(auto& v:q)v=uint8_t(rng(seed)>>28);return q;}
template<class T>bool same(const std::vector<T>& a,const std::vector<T>& b){
    return a.size()==b.size()&&(a.empty()||!std::memcmp(a.data(),b.data(),a.size()*sizeof(T)));} // an empty data() may be null
double ms_since(std::chrono::steady_clock::time_point t){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();}
double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
// Alternate the arm order on every repetition (ABBA) and drop the first two. Returns the median of each arm.
std::vector<double> abba(int arms,int reps,const std::function<double(int)>& run){
    std::vector<std::vector<double>> t(arms);
    for(int i=0;i<reps+2;++i)for(int j=0;j<arms;++j){const int a=i&1?arms-1-j:j;const double v=run(a);if(i>1)t[a].push_back(v);}
    std::vector<double> out;for(auto& v:t)out.push_back(median(v));return out;
}

void patchify_parity(sycl::queue& q){
    const int first=checks;
    for(auto [gw,gh]:{std::pair{1,1},{2,2},{1,7},{7,1},{3,5},{9,2},{17,31},{34,66},{64,64},{33,127}}){
        const int rw=gw*14,rh=gh*14;const size_t n=size_t(rw)*rh*3;constexpr size_t guard=256;
        std::vector<uint32_t> hwc(n),chw(n),ref(n+guard,0xdeadbeefu);uint32_t seed=gw*1000+gh;
        static constexpr uint32_t special[]={0,0x80000000u,1,0x80000001u,0x007fffffu,0x00800000u,0x7f7fffffu,0xff7fffffu,
                                            0x7f800000u,0xff800000u,0x7fc12345u,0xffc00001u,0x7f800001u};
        for(size_t i=0;i<n;++i)hwc[i]=i%3==size_t(gw%3)?special[rng(seed)%std::size(special)]:(rng(seed)^rng(seed)>>16);
        for(size_t i=0;i<n/3;++i)for(int c=0;c<3;++c)chw[size_t(c)*(n/3)+i]=hwc[i*3+c];
        for(int t=0;t<gw*gh;++t)for(int c=0;c<3;++c)for(int y=0;y<14;++y)for(int x=0;x<14;++x)
            ref[size_t(t)*588+c*196+y*14+x]=hwc[(size_t(t/gw*14+y)*rw+t%gw*14+x)*3+c];
        Buf in(q,n*4),out(q,(n+guard)*4);
        for(bool interleaved:{false,true}){
            put(q,in,interleaved?hwc:chw);q.fill(out.p,0xdeadbeefu,n+guard);
            q.parallel_for(vd::flat(n),vd::PatchifyKernel{{},in.as<float>(),out.as<float>(),rw,gw,gh,interleaved});
            require(same(get<uint32_t>(q,out,n+guard),ref),"patchify bits "+std::to_string(gw)+"x"+std::to_string(gh));
        }
    }
    // What the host no longer does: allocate a planar copy of the resized picture and transpose into it.
    for(int side:{896,1792}){
        const size_t n=size_t(side)*side*3;std::vector<float> rgb(n,.25f);Buf in(q,n*4),out(q,n*4);
        const auto t=abba(2,8,[&](int a){const auto t0=std::chrono::steady_clock::now();std::vector<float> planar;
            if(!a){planar.resize(n);for(size_t i=0;i<n/3;++i)for(int c=0;c<3;++c)planar[size_t(c)*(n/3)+i]=rgb[i*3+c];}
            q.memcpy(in.p,a?rgb.data():planar.data(),n*4);
            q.parallel_for(vd::flat(n),vd::PatchifyKernel{{},in.as<float>(),out.as<float>(),side,side/14,side/14,a==1});
            q.wait_and_throw();return ms_since(t0);});
        std::cout<<"PATCHIFY_BENCH side="<<side<<" planar_ms="<<t[0]<<" interleaved_ms="<<t[1]<<"\n";
    }
    std::cout<<"PATCHIFY_PASS checks="<<checks-first<<"\n";
}

void weight_parity(sycl::queue& q){
    const int first=checks;uint32_t seed=99;
    struct Shape{int rows,cols;bool gelu,add;};
    for(const auto& [rows,cols,gelu,add]:{Shape{1536,1536,false,true},{8960,1536,true,false},{1536,8960,false,true},
                                          {4096,6144,true,false},{6656,4096,false,false}}){
        const auto vals=random_q(size_t(rows)*cols,seed);
        const auto rf=encode_q(GGML_F32,vals),rb=encode_q(GGML_BF16,vals),r8=encode_q(GGML_Q8_0,vals),r4=encode_q(GGML_Q4_1,vals);
        std::vector<uint8_t> p8,p4;vd::pack_vnni_tile16(GGML_Q8_0,r8.data(),rows,cols,p8);vd::pack_vnni_tile16(GGML_Q4_1,r4.data(),rows,cols,p4);
        Buf wf(q,rf.size()),wb(q,rb.size()),w8(q,r8.size()),wp8(q,p8.size()),wp4(q,p4.size());
        put(q,wf,rf);put(q,wb,rb);put(q,w8,r8);put(q,wp8,p8);put(q,wp4,p4);
        std::vector<float> bias(rows);for(float& v:bias)v=randomf(seed,.01f);Buf db(q,bias.size()*4);put(q,db,bias);
        for(int n:{1,7,9,16,33,200}){
            std::vector<float> x(size_t(n)*cols),base(size_t(n)*rows);
            for(float& v:x)v=randomf(seed,1.f);for(float& v:base)v=randomf(seed,.1f);
            for(size_t i=0;i<x.size();i+=97)x[i]=i&1?-0.f:std::bit_cast<float>(0x80000001u); // signed zero, denormal
            Buf dx(q,x.size()*4),dy(q,base.size()*4);put(q,dx,x);
            auto run=[&](uint32_t type,const Buf& w,bool packed){put(q,dy,base);
                if(packed)vd::gemm_packed(q,type,w.as<uint8_t>(),dx.as<float>(),dy.as<float>(),db.as<float>(),rows,cols,n,add,gelu);
                else vd::gemm(q,type,w.as<uint8_t>(),dx.as<float>(),dy.as<float>(),db.as<float>(),rows,cols,n,add,gelu);
                return get<float>(q,dy,base.size());};
            for(int mode=0;mode<3;++mode){
                if(mode==2&&n>9)continue; // SIMT is only the fallback, and slow
                setenv("B70_VIT_XMX",mode<2?"1":"0",1);set_vit_fast_fp16(mode==1);
                const std::string at=" "+std::to_string(rows)+"x"+std::to_string(cols)+" n="+std::to_string(n)+" mode="+std::to_string(mode);
                const auto f=run(GGML_F32,wf,false),b=run(GGML_BF16,wb,false);
                if(mode!=1)require(same(b,f),"BF16 vs FP32 bits"+at); // Balanced rounds x to one BF16 plane, F32 never does
                require(same(run(GGML_BF16,wb,true),b),"BF16 through gemm_packed"+at);
                require(same(run(GGML_Q8_0,wp8,true),b),"Q8_0 packed vs BF16 bits"+at);
                require(same(run(GGML_Q8_0,w8,false),b),"Q8_0 GGUF order vs BF16 bits"+at);
                require(same(run(GGML_Q4_1,wp4,true),b),"Q4_1 packed vs BF16 bits"+at);
                if(n==9&&mode<2){ // independent double-precision reference
                    Matrix m{GGML_BF16,rows,cols,{},std::vector<float>(vals.size()),bias};std::memcpy(m.ref.data(),rf.data(),rf.size());
                    one_plane_ref=mode==1;const auto st=stats(b,gemm_ref(m,x,n,add,gelu,&base));
                    require(st.dot/std::sqrt(st.aa*st.bb)>.9999999,"GEMM vs CPU double"+at);
                    std::cout<<"WEIGHT_REF"<<at<<" max_abs="<<st.mx<<"\n";
                }
            }
        }
    }
    setenv("B70_VIT_XMX","1",1);set_vit_fast_fp16(false);
    // mm.* keeps GGUF block order. Price that against VNNI tiles at 1024 output rows (an 896x896 picture).
    double raw=0,packed=0,bf=0;
    for(auto [rows,cols]:{std::pair{4096,6144},{4096,4096},{6656,4096}}){
        const auto vals=random_q(size_t(rows)*cols,seed);const auto r8=encode_q(GGML_Q8_0,vals),rb=encode_q(GGML_BF16,vals);
        std::vector<uint8_t> p8;vd::pack_vnni_tile16(GGML_Q8_0,r8.data(),rows,cols,p8);
        Buf w8(q,r8.size()),wp(q,p8.size()),wb(q,rb.size()),x(q,1024ull*cols*4),y(q,1024ull*rows*4);put(q,w8,r8);put(q,wp,p8);put(q,wb,rb);
        std::vector<float> xs(1024ull*cols);for(float& v:xs)v=randomf(seed,1.f);put(q,x,xs);
        const auto t=abba(3,8,[&](int a){q.wait();const auto t0=std::chrono::steady_clock::now();
            if(a==0)vd::gemm(q,GGML_Q8_0,w8.as<uint8_t>(),x.as<float>(),y.as<float>(),nullptr,rows,cols,1024);
            else if(a==1)vd::gemm_packed(q,GGML_Q8_0,wp.as<uint8_t>(),x.as<float>(),y.as<float>(),nullptr,rows,cols,1024);
            else vd::gemm(q,GGML_BF16,wb.as<uint8_t>(),x.as<float>(),y.as<float>(),nullptr,rows,cols,1024);
            q.wait_and_throw();return ms_since(t0);});
        raw+=t[0];packed+=t[1];bf+=t[2];
    }
    std::cout<<"MM_BENCH rows=1024 q8_gguf_ms="<<raw<<" q8_packed_ms="<<packed<<" bf16_ms="<<bf<<"\n";
    std::cout<<"WEIGHT_PASS checks="<<checks-first<<"\n";
}

// A ring that cannot be allocated must not be retried, and reads must still work. Other errors must escape.
void ring_failure(sycl::queue& q){
    const int first=checks;std::vector<float> src(5000);uint32_t seed=3;for(float& v:src)v=randomf(seed,1.f);
    Buf dev(q,src.size()*4);put(q,dev,src);q.wait();
    const std::function<float*()> failures[]={[]()->float*{return nullptr;},[]()->float*{throw std::bad_alloc();},
        []()->float*{throw sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation),"injected");}};
    for(const auto& fail:failures){
        vd::PinnedRing ring(q.get_context());int calls=0;
        for(int i=0;i<3;++i)require(!ring.get_with([&]{++calls;return fail();}),"failed ring returns null");
        require(calls==1&&ring.failed&&!ring.get(q)&&!ring.data,"failed ring must not allocate again");
        for(size_t n:{size_t(0),size_t(1),src.size()}){std::vector<float> out(9,9.f);vd::read_rows(q,dev.as<float>(),n,out,&ring);
            require(same(out,std::vector<float>(src.begin(),src.begin()+n)),"readback after a failed ring");}
    }
    vd::PinnedRing ring(q.get_context());bool escaped=false;
    try{ring.get_with([]()->float*{throw sycl::exception(sycl::make_error_code(sycl::errc::runtime),"injected");});}
    catch(const sycl::exception& e){escaped=e.code()==sycl::errc::runtime;}
    require(escaped&&!ring.failed&&!ring.data,"unrelated SYCL errors must escape");
    require(ring.get(q),"ring usable after an unrelated error");
    std::cout<<"RING_FAILURE_PASS checks="<<checks-first<<"\n";
}

void transfer(sycl::queue& q){
    ring_failure(q);
    vd::PinnedRing ring(q.get_context());require(ring.get(q),"ring arm needs a real pinned ring");Buf work(q,size_t(512)<<20);
    for(size_t rows:{64,600,1024,4096}){
        const size_t n=rows*6656,bytes=n*4;uint32_t seed=uint32_t(rows);std::vector<float> src(n);for(float& v:src)v=randomf(seed,1.f);
        Buf dev(q,bytes);put(q,dev,src);q.wait();
        float* whole=sycl::malloc_host<float>(n,q);require(whole,"pinned bench buffer");
        std::vector<float> warm(n,1.f);
        // Idle: the copy alone. Busy: about 60 ms of GPU work is still queued, as at the end of encode(), so host
        // work done before the wait is free. The busy figure is the time added beyond that GPU work.
        for(bool busy:{true,false})for(bool fresh:{true,false}){
            if(busy&&!fresh)continue;
            const auto t=abba(busy?4:3,busy?8:14,[&](int a){std::vector<float> cold;auto& out=fresh?cold:warm;const auto t0=std::chrono::steady_clock::now();
                if(busy)for(int i=0;i<120;++i)q.memcpy(work.as<uint8_t>()+(work.bytes/2),work.p,work.bytes/2);
                if(a==3){q.wait_and_throw();return ms_since(t0);}
                if(a<2)vd::read_rows(q,dev.as<float>(),n,out,a?&ring:nullptr);
                else{q.memcpy(whole,dev.p,bytes).wait_and_throw();out.assign(whole,whole+n);}
                const double ms=ms_since(t0);require(same(out,src),"readback bits");return ms;});
            std::cout<<"D2H_BENCH MiB="<<bytes/1048576.<<" gpu="<<(busy?"busy":"idle")<<" dest="<<(fresh?"fresh":"reused");
            const char* arm[]={"pageable","ring","whole_pinned"};
            for(int a=0;a<3;++a){const double ms=t[a]-(busy?t[3]:0);std::cout<<" "<<arm[a]<<"_ms="<<ms<<" "<<arm[a]<<"_GBps="<<bytes/ms*1e-6;}
            std::cout<<"\n";
        }
        sycl::free(whole,q);
    }
    // Lengths around the slot size, one or two slots, an empty read and no ring.
    const size_t slot=vd::PinnedRing::slot;std::vector<float> src(3*slot+7);uint32_t seed=5;for(float& v:src)v=randomf(seed,1.f);
    Buf dev(q,src.size()*4);put(q,dev,src);
    for(size_t n:{size_t(0),size_t(1),slot-1,slot,slot+1,2*slot-1,2*slot,2*slot+1,3*slot,src.size()})
        for(auto* r:{&ring,(vd::PinnedRing*)nullptr}){std::vector<float> out(n/2+3,9.f);vd::read_rows(q,dev.as<float>(),n,out,r);
            require(same(out,std::vector<float>(src.begin(),src.begin()+n)),"readback length "+std::to_string(n));}

    for(int side:{8,64,128}){ // patches per edge: 112, 896 and 1792 pixel pictures
        const auto plan=build_grid_plan(side,side);const auto tables=build_index_tables(plan); // as encode() uploads them
        const auto& expect=tables.data;const int32_t zero=0,count=plan.n_tok;
        const std::vector<int32_t> qbases(expect.begin()+tables.qbases,expect.begin()+tables.global_offset);
        const std::vector<const std::vector<int32_t>*> parts={&plan.sp_perm,&plan.inv_perm,&plan.pos_w,&plan.pos_h,&plan.ds_perm,
            &plan.sp_window_offsets,&plan.sp_window_lens,&qbases};
        // separate13 predates the shared builder: 8 tables, 3 scalars and, in encode(), pixels and positions.
        Buf dst(q,(expect.size()+1)*4);int32_t* d=dst.as<int32_t>();
        int32_t* pinned=sycl::malloc_host<int32_t>(expect.size(),q);require(pinned,"pinned table buffer");
        auto upload=[&](int a){const auto t0=std::chrono::steady_clock::now();IndexTables all;size_t at=0;
            if(!a){for(auto* p:parts){q.memcpy(d+at,p->data(),p->size()*4);at+=p->size();}
                for(const int32_t* v:{&zero,&count})q.memcpy(d+at++,v,4);q.memcpy(d+at,&zero,4);}
            else{all=build_index_tables(plan);
                if(a==2)std::memcpy(pinned,all.data.data(),all.data.size()*4);q.memcpy(d,a==2?pinned:all.data.data(),all.data.size()*4);}
            q.wait_and_throw();return ms_since(t0);};
        const char* arm[]={"separate13","one_pageable","one_pinned"};
        for(int a=0;a<3;++a){q.fill(dst.p,int32_t(-7),expect.size()+1).wait();upload(a);
            require(same(get<int32_t>(q,dst,expect.size()),expect),std::string("index table bits ")+arm[a]);}
        const auto t=abba(3,60,upload);sycl::free(pinned,q);
        std::cout<<"H2D_TABLES patches="<<count<<" KiB="<<expect.size()/256.;
        for(int a=0;a<3;++a)std::cout<<" "<<arm[a]<<"_us="<<t[a]*1e3;
        std::cout<<" exact=3/3\n";
    }
    std::cout<<"TRANSFER_PASS checks="<<checks<<"\n";
}

// Whole encoder on complete synthetic projectors. dir should be a RAM disk: the BF16 file is 3.8 GB.
struct ProjectorFile{
    std::filesystem::path path;
    ~ProjectorFile(){std::error_code ec;std::filesystem::remove(path,ec);}
    ProjectorFile(std::filesystem::path p,uint32_t file_type,const std::function<uint32_t(const std::string&)>& pick):path(std::move(p)){
        struct T{std::string name;std::vector<uint64_t> ne;uint32_t type;std::shared_ptr<std::vector<uint8_t>> data;};
        std::vector<T> ts;uint32_t seed=2026;std::unordered_map<std::string,std::vector<uint8_t>> values;
        std::unordered_map<std::string,std::shared_ptr<std::vector<uint8_t>>> encoded; // the 50 blocks share contents
        auto f32=[&](const std::string& n,std::vector<uint64_t> ne,float mid,float amp){size_t c=1;for(auto d:ne)c*=d;
            auto v=std::make_shared<std::vector<uint8_t>>(c*4);for(size_t i=0;i<c;++i){const float x=mid+randomf(seed,amp);std::memcpy(v->data()+i*4,&x,4);}
            ts.push_back({n,std::move(ne),GGML_F32,v});};
        auto weight=[&](const std::string& n,const std::string& role,uint64_t in,uint64_t out){
            auto& q=values[role];if(q.empty()){uint32_t s=0;for(char c:role)s=s*131+uint8_t(c);q=random_q(in*out,s);}
            const uint32_t t=pick(n);auto& e=encoded[role+"/"+std::to_string(t)];if(!e)e=std::make_shared<std::vector<uint8_t>>(encode_q(t,q));
            ts.push_back({n,{in,out},t,e});};
        auto norm=[&](const std::string& n){f32(n+".weight",{1536},1.f,.2f);f32(n+".bias",{1536},0.f,.05f);};
        f32("v.patch_embd.weight",{14,14,3,1536},0.f,.05f);f32("v.patch_embd.weight.1",{14,14,3,1536},0.f,.05f);
        f32("v.position_embd.weight",{1536,1024},0.f,.5f);norm("v.pre_ln");norm("v.post_ln");
        for(int l=0;l<50;++l){const auto b="v.blk."+std::to_string(l)+".";norm(b+"ln1");norm(b+"ln2");
            for(auto [n,in,out]:{std::tuple{"attn_q",1536,1536},{"attn_k",1536,1536},{"attn_v",1536,1536},{"attn_out",1536,1536},
                                 {"ffn_up",1536,8960},{"ffn_down",8960,1536}}){
                weight(b+n+".weight",n,in,out);f32(b+n+".bias",{uint64_t(out)},0.f,.02f);}}
        weight("mm.0.weight","mm0",6144,4096);weight("mm.1.weight","mm1",4096,4096);weight("mm.2.weight","mm2",4096,6656);
        std::string h;auto raw=[&](auto v){h.append(reinterpret_cast<const char*>(&v),sizeof(v));};
        auto text=[&](std::string_view v){raw(uint64_t(v.size()));h+=v;};
        auto str=[&](const char* k,const char* v){text(k);raw(8u);text(v);};auto u32=[&](const char* k,uint32_t v){text(k);raw(4u);raw(v);};
        raw(0x46554747u);raw(3u);raw(uint64_t(ts.size()));raw(uint64_t(20));
        str("general.architecture","clip");str("general.type","mmproj");str("general.size_label","1.9B");
        str("general.name","Muse Glimmer 1.5 30B vision projector (for INT4)");str("clip.vision.projector_type","muse-glimmer-1.5");
        u32("general.file_type",file_type);u32("general.quantization_version",2);u32("clip.vision.projection_dim",6656);
        u32("clip.vision.image_size",896);u32("clip.vision.patch_size",14);u32("clip.vision.embedding_length",1536);
        u32("clip.vision.feed_forward_length",8960);u32("clip.vision.block_count",50);u32("clip.vision.attention.head_count",16);
        u32("clip.vision.spatial_merge_size",2);text("clip.vision.attention.layer_norm_epsilon");raw(6u);raw(1e-5f);
        for(auto k:{"clip.has_vision_encoder","clip.use_gelu"}){text(k);raw(7u);raw(uint8_t(1));}
        for(auto k:{"clip.vision.image_mean","clip.vision.image_std"}){text(k);raw(9u);raw(6u);raw(uint64_t(3));for(int i=0;i<3;++i)raw(.5f);}
        uint64_t off=0;for(auto& t:ts){text(t.name);raw(uint32_t(t.ne.size()));for(auto d:t.ne)raw(d);raw(t.type);raw(off);off+=(t.data->size()+31)/32*32;}
        h.resize((h.size()+31)/32*32);std::ofstream f(path,std::ios::binary);f<<h;
        for(auto& t:ts){f.write(reinterpret_cast<const char*>(t.data->data()),std::streamsize(t.data->size()));f.write("\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",(32-t.data->size()%32)%32);}
        f.close();require(bool(f),"write "+path.string());
    }
};
void encoder(DeviceContext& dc,const std::filesystem::path& dir){
    struct Picture{int w,h;};const Picture pics[]={{224,224},{630,420},{896,896}};
    std::unordered_map<std::string,std::vector<float>> golden;
    auto int4=[](const std::string& n)->uint32_t{if(n.starts_with("mm."))return GGML_BF16;
        return n.find("attn_v")!=n.npos||n.find("ffn_down")!=n.npos?GGML_Q8_0:GGML_Q4_1;};
    int turn=0;
    const std::tuple<const char*,uint32_t,std::function<uint32_t(const std::string&)>> files[]={
        {"INT4",3,int4},{"Q8_0",7,[](const std::string&){return GGML_Q8_0;}},{"BF16",32,[](const std::string&){return GGML_BF16;}},
        {"mixed",7,[&](const std::string&){return ++turn%2?GGML_BF16:GGML_Q8_0;}}};
    for(const auto& [label,file_type,pick]:files){
        const auto t0=std::chrono::steady_clock::now();
        ProjectorFile file(dir/("w24i_"+std::to_string(uintptr_t(&golden))+"_"+label+".gguf"),file_type,pick);const double wrote=ms_since(t0);
        for(int variant=0;variant<4;++variant){ // 0: shipped defaults, bit 0: pinned D2H ring, bit 1: planar pixels
            if(variant&&file_type==7)continue; // both switches are independent of the weight format
            if(variant&1)setenv("B70_MUSE_VIT_PINNED_D2H","1",1);else unsetenv("B70_MUSE_VIT_PINNED_D2H");
            if(variant&2)setenv("B70_MUSE_VIT_INTERLEAVED","0",1);else unsetenv("B70_MUSE_VIT_INTERLEAVED");
            DeviceContext own(dc.dev,dc.card_idx);const auto t1=std::chrono::steady_clock::now();
            MuseVisionEncoder enc(own,file.path.string());const double load=ms_since(t1);
            require(enc.device_bytes()==estimate_vram_bytes(file.path.string())&&own.total_vram_bytes==enc.device_bytes(),"VRAM estimate");
            for(int mode=0;mode<3;++mode)for(const auto& p:pics){
                if(mode==2&&(p.w!=224||variant))continue; // SIMT fallback
                setenv("B70_VIT_XMX",mode<2?"1":"0",1);set_vit_fast_fp16(mode==1);
                std::vector<uint8_t> rgb(size_t(p.w)*p.h*3);uint32_t seed=p.w;for(auto& v:rgb)v=uint8_t(rng(seed)>>24);
                std::vector<float> out;std::vector<double> times;
                for(int rep=0;rep<(variant||mode==2?1:4);++rep){std::vector<float> fresh;const int rows=enc.encode(rgb.data(),rgb.size(),p.w,p.h,fresh);
                    require(size_t(rows)*6656==fresh.size()&&(out.empty()||same(out,fresh)),"repeat bits");out.swap(fresh);times.push_back(enc.last_seconds()*1e3);}
                double energy=0;for(float v:out)energy+=double(v)*v; // NaN or Inf anywhere carries through
                require(std::isfinite(energy)&&energy>0,"encoder output finite and nonzero");
                const auto key=std::to_string(mode)+"/"+std::to_string(p.w);auto [it,created]=golden.try_emplace(key,out);
                if(!created)require(same(out,it->second),std::string("encoder bits ")+label+" "+key+" variant="+std::to_string(variant));
                Sha256 sha;sha.update(out.data(),out.size()*4);const auto dg=sha.digest();
                std::cout<<"ENCODER file="<<label<<" variant="<<variant<<" mode="<<mode<<" picture="<<p.w<<"x"<<p.h<<" rows="<<out.size()/6656
                         <<" ms="<<median(times)<<" sha="<<std::hex<<std::setfill('0')<<std::setw(2)<<int(dg[0])<<std::setw(2)<<int(dg[1])
                         <<std::setw(2)<<int(dg[2])<<std::setw(2)<<int(dg[3])<<std::dec<<"\n";
            }
            std::cout<<"ENCODER_LOAD file="<<label<<" variant="<<variant<<" write_ms="<<wrote<<" load_ms="<<load<<" vram="<<enc.device_bytes()<<"\n";
        }
    }
    // Lossless and Balanced must be told apart, or equal hashes above would prove nothing.
    require(!same(golden.at("0/224"),golden.at("1/224"))&&!same(golden.at("0/224"),golden.at("0/630")),"distinct encoder outputs");
    std::cout<<"ENCODER_PASS checks="<<checks<<"\n";
}
#endif
} // namespace

int main(int argc,char** argv)try{
    host_tests();if(argc==1)return 0;
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    throw std::invalid_argument("GPU mode in host-only build");
#else
    const auto gpus=enumerate_intel_gpus();
    if(gpus.empty())throw std::runtime_error("no Intel GPU");
    DeviceContext dc(gpus[0],5);
    if(std::string_view(argv[1])=="--kernels"){patchify_parity(dc.q);weight_parity(dc.q);return 0;}
    if(std::string_view(argv[1])=="--transfer"){transfer(dc.q);return 0;}
    if(std::string_view(argv[1])=="--encoder"&&argc==3){encoder(dc,argv[2]);return 0;}
    if(std::string_view(argv[1])=="--synthetic"){
        for(int pass=0;pass<3;++pass){if(pass<2)setenv("B70_VIT_XMX","1",1);else setenv("B70_VIT_XMX","0",1);set_vit_fast_fp16(pass==1);
            synthetic(dc.q,pass==0?"XMX-lossless-2plane":pass==1?"XMX-balanced-1plane":"SIMT");}
    }else if(std::string_view(argv[1])=="--real"&&argc==3)real(dc,argv[2]);else throw std::invalid_argument("usage: --synthetic | --real mmproj.gguf | --kernels | --transfer | --encoder dir");
    return 0;
#endif
}catch(const std::exception& e){std::cerr<<"W24I_ERROR "<<e.what()<<"\n";return 1;}
