// Wave-24I Track A: Muse native ViT host contracts, synthetic oracle and real Card-5 gate.
#include "muse_glimmer_vision.hpp"
#include "prompt_lookup.hpp"
#include <bit>
#include <filesystem>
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
    if(std::string_view(argv[1])=="--synthetic"){
        for(int pass=0;pass<3;++pass){if(pass<2)setenv("B70_VIT_XMX","1",1);else setenv("B70_VIT_XMX","0",1);set_vit_fast_fp16(pass==1);
            synthetic(dc.q,pass==0?"XMX-lossless-2plane":pass==1?"XMX-balanced-1plane":"SIMT");}
    }else if(std::string_view(argv[1])=="--real"&&argc==3)real(dc,argv[2]);else throw std::invalid_argument("usage: --synthetic | --real mmproj.gguf");
    return 0;
#endif
}catch(const std::exception& e){std::cerr<<"W24I_ERROR "<<e.what()<<"\n";return 1;}
