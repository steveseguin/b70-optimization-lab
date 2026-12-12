"""Run the PTQ1_0 (#336) dispatcher on host SG16 and DPAS shims.

Synthetic checks always run. Set ARCANE_PTQ1_GGUF to test a local
Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf checkpoint as well.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .test_ptq1_fast_cpu import HOST_SYCL, HOST_ESIMD, TESTS
else:
    from test_ptq1_fast_cpu import HOST_SYCL, HOST_ESIMD, TESTS

ARCANE = Path(__file__).resolve().parents[1]
MODEL = Path(os.getenv("ARCANE_PTQ1_GGUF",
                       "/media/steve/extended-ssd/llm-models/canary-bench-p2/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"))
GRAPH = "src/models/qwen35_graph.hpp"
KERNEL = "include/kernels/quant/xe2_ptq1.hpp"

DRIVER = r"""
#include <iostream>
#include <map>
#include <unordered_set>
namespace sycl::ext::oneapi { using bfloat16 = uint16_t; }
namespace sycl { using std::clamp; }
namespace b70 {
using Vec = std::vector<float>;
static std::mt19937 rng(336017);
static size_t exact_checked = 0, xmx_checked = 0, guards = 0;
static int packs = 0, splits = 0;

void same(const Vec& out, const Vec& ref, int n, const std::string& tag, bool reduced=false) {
    assert(out.size() == ref.size() && out.size() == size_t(n + 8));
    for (size_t i = 0; i < ref.size(); ++i) {
        const auto a = std::bit_cast<uint32_t>(out[i]), b = std::bit_cast<uint32_t>(ref[i]);
        if (a != b) throw std::runtime_error(tag + " bit mismatch at " + std::to_string(i)
              + " got " + std::to_string(a) + " expected " + std::to_string(b));
    }
    (reduced ? xmx_checked : exact_checked) += n;
    guards += 8;
}
Vec empty(int n) { return Vec(n + 8, -123456.75f); }
Vec random_x(int n) {
    Vec x(n);
    for (auto& v : x) v=std::ldexp(std::uniform_real_distribution<float>(-1,1)(rng),int(rng()%21)-12);
    for (int i=0; i<n; i+=19) x[i]=-0.0f;
    return x;
}
struct Weight {
    std::vector<uint32_t> words;
    Weight(int n, int k) : words(size_t(n)*(k/128)*7) {
        for (auto& w : words) w=rng();
        constexpr uint16_t scales[] = {0x30a5,0x8000,0xb911,0x0001,0x83ff,0x0400,0x3c00,0x1ede,0x0000};
        for (size_t i=6; i<words.size(); i+=7)
            words[i]=(words[i]&0xffffu)|(uint32_t(scales[(i/7)%std::size(scales)])<<16);
    }
    const uint8_t* ptr() const { return reinterpret_cast<const uint8_t*>(words.data()); }
};

// Independent scalar dot using the original byte codec. Model SG16 exactly
// as the lab's host harness does. Compare bits, including negative zero.
float dot(const uint8_t* W, const float* x, int row, int K) {
    float lane[16]{};
    for (int b=0; b<K/128; ++b) {
        const auto* blk=W+(size_t(row)*(K/128)+b)*28;
        const float d=ptq10::block_scale<true>(blk);
        for (int l=0; l<16; ++l) {
            float p=0.0f;
            for (int t=0; t<8; ++t) {
                int j=8*l+t;
                p=std::fma(float(ptq10::trit_at(blk,j)),x[128*b+j],p);
            }
            lane[l]=std::fma(d,p,lane[l]);
        }
    }
    for (int s=8; s; s/=2)
        for (int i=0; i<s; ++i) lane[i]+=lane[i+s];
    return lane[0];
}

// Retain the production PARTS=1 stores. CPU loops replace only the SYCL
// dispatch and cover every padded lane. The independent control repacks
// separately for each reader.
template<int Parts>
void launch_xmx_split_x(sycl::queue&, const float* x, sycl::ext::oneapi::bfloat16* P,
                        float*, int m, int pad, int k) {
    static_assert(Parts == 1);
    assert(pad == (m+31)/32*32);
    ++packs;
    for (int i=0; i<pad; ++i) for (int b=0; b<k; b+=32) for (int l=0; l<16; ++l) {
        const size_t off = size_t(i)*k+b+l;
        float v0 = i<m ? x[off] : 0.0f, v1 = i<m ? x[off+16] : 0.0f;
        // INSERT_PACK
    }
}
void launch_split_q_gate(sycl::queue&, const float* src, float* q, float* gate, int m, int h, int d) {
    ++splits;
    for (int i=0; i<m*h; ++i) {
        std::copy_n(src+i*2*d,d,q+i*d);
        std::copy_n(src+(i*2+1)*d,d,gate+i*d);
    }
}
struct DenseWeight {
    const uint8_t* ptr=nullptr;
    int N=0, K=0;
    uint32_t type=GGML_PTQ1_0;
    bool dense_dpas_repacked=false;
};
struct LayerShard {
    bool is_recurrent=false;
    DenseWeight wq,wk,wv,wqkv,wgate_attn;
};
struct RankState {
    std::unordered_set<const uint8_t*> prism_forward;
    float *d_rot,*d_norm,*d_z,*d_q,*d_qgate,*d_qfull,*d_k,*d_v,*d_gate;
};
struct Graph {
    static constexpr int MAX_PREFILL_CHUNK=256;
    struct { int n_embd, head_dim; } cfg;
    int h_local,kv_local,conv_dim_loc,v_dim_loc,gate_ff=2048;
    int tp=1,rotations=0;
    bool prism_active=true,allow=false;
    bool allow_ptq1_xmx() const { return allow && !verify_mode_on(); }
    // FWHT itself is unchanged and covered by the lab regression. Distinct,
    // precomputed vectors make wrong routing observable.
    const float* rotated_input(sycl::queue&, RankState& r, const float* x,int m,int k,bool grouped) {
        assert(x==r.d_norm && m>0 && k==cfg.n_embd && !grouped);
        ++rotations;
        return r.d_rot;
    }
    // INSERT_GRAPH
};

void attention(sycl::queue& q, int m, bool rec, bool rotate, bool allow, bool verify) {
    VerifyScope scope(verify);
    constexpr int K=384, hd=3, nh=3, nk=7;
    const int A=rec?19:2*nh*hd, B=rec?17:nk*hd, C=rec?0:B;
    const int n=rec?A:A/2, pad=(m+31)/32*32;
    Weight a(A,K), b(B,K), c(C,K);
    Graph graph{{K,hd},nh,nk,A,B};
    graph.allow=allow;
    LayerShard lw;
    lw.is_recurrent=rec;
    (rec?lw.wqkv:lw.wq)=DenseWeight{a.ptr(),A,K};
    (rec?lw.wgate_attn:lw.wk)=DenseWeight{b.ptr(),B,K};
    lw.wv={c.ptr(),C,K};
    Vec norm=random_x(m*K), rot=random_x(m*K);
    auto out=empty(n*m), gate=empty(n*m), fout=empty(A*m), yb=empty(B*m), yc=empty(C*m);
    auto qa=out, qg=gate, qb=yb, qc=yc;
    alignas(64) std::array<float,64*K/2+16> scratch;
    scratch.fill(-777.75f);
    assert(pad<=64);
    RankState r{{},rot.data(),norm.data(),rec?yb.data():nullptr,rec?nullptr:out.data(),
                rec?nullptr:gate.data(),fout.data(),rec?nullptr:yb.data(),yc.data(),scratch.data()};
    if (rotate) {
        r.prism_forward={a.ptr(),b.ptr()};
        if (!rec) r.prism_forward.insert(c.ptr());
    }
    auto dispatch=[&]() {return graph.launch_ptq1_attention_336(q,r,lw,m,rec?out.data():nullptr);};
    const bool reduced = allow && !verify && m>=16;
    const int before=packs, before_split=splits, before_sg=q.paired, before_xmx=q.xmx_tiles;
    if (!rec && rotate) {
        r.prism_forward.erase(c.ptr());
        assert(!dispatch());
        r.prism_forward.insert(c.ptr());
        lw.wk.type=GGML_PQ2_0;
        assert(!dispatch());
        lw.wk.type=GGML_PTQ1_0;
        ++lw.wv.K;
        assert(!dispatch());
        --lw.wv.K;
        graph.tp=2;
        assert(!dispatch());
        graph.tp=1;
        q.ordered=false;
        assert(!dispatch());
        q.ordered=true;
        ++lw.wk.ptr;
        assert(!dispatch());
        --lw.wk.ptr;
        if (reduced) {
            graph.gate_ff=1;
            assert(!dispatch());
            graph.gate_ff=2048;
            ++r.d_gate;
            assert(!dispatch());
            --r.d_gate;
        }
    }
    if (rec) assert(!graph.launch_ptq1_attention_336(q,r,lw,m,nullptr));
    assert(!graph.rotations && packs==before && q.paired==before_sg && q.xmx_tiles==before_xmx);
    assert(dispatch());
    assert(graph.rotations==int(rotate) && packs==before+int(reduced));
    assert(splits==before_split+int(!rec && reduced) && q.paired==before_sg+int(!reduced));
    assert((q.xmx_tiles!=before_xmx)==reduced);
    const auto& x=rotate?rot:norm;
    auto control=[&](const Weight& w, int rows) {
        auto ref=empty(m*rows);
        if (!reduced) {
            for (int i=0;i<m;++i) for (int j=0;j<rows;++j)
                ref[i*rows+j]=dot(w.ptr(),x.data()+i*K,j,K);
        } else {
            std::vector<sycl::half> p(pad*K,0);
            for (int i=0;i<m*K;++i) p[i]=sycl::half(std::clamp(x[i],-65504.0f,65504.0f));
            assert(std::memcmp(p.data(),scratch.data(),p.size()*sizeof(p[0]))==0);
            ptq1::launch_xmx(q,w.ptr(),p.data(),ref.data(),rows,K,m,nullptr,false);
        }
        return ref;
    };
    const auto src=control(a,A);
    if (rec) qa=src;
    else {
        for (int i=0;i<m*n;++i) {
            const int ix=(i/hd)*2*hd+i%hd;
            qa[i]=src[ix]; qg[i]=src[ix+hd];
        }
        qc=control(c,C);
    }
    qb=control(b,B);
    same(out,qa,m*n,rec?"QKV":"Q",reduced);
    if (!rec) { same(gate,qg,m*n,"Q gate",reduced); same(yc,qc,m*C,"V",reduced); }
    same(yb,qb,m*B,rec?"Z":"K",reduced);
    if (!reduced || rec) assert(fout==empty(A*m));
    for (size_t i=reduced?pad*K/2:0; i<scratch.size(); ++i) assert(scratch[i]==-777.75f);
}

void residual_gu(sycl::queue& q, const uint8_t* w, const uint8_t* up, int n, int k, int m, bool bias) {
    auto x=random_x(k*m), b=random_x(n), out=random_x(n*m+8), ref=out;
    auto act=empty(n*m), act_ref=act;
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        const float g=dot(w,x.data()+i*k,j,k), u=dot(up,x.data()+i*k,j,k);
        float val=g;
        if (bias) val+=b[j];
        ref[i*n+j]=val+ref[i*n+j];
        act_ref[i*n+j]=(g/(1.0f+std::exp(-g)))*u;
    }
    const int before=q.paired;
    assert(ptq1::try_launch_gemm(q,w,x.data(),out.data(),n,k,m,bias?b.data():nullptr,true,GGML_PTQ1_0));
    assert(ptq1::launch_ptq1_gate_up_swiglu(q,w,up,x.data(),act.data(),n,k,m));
    assert(q.paired==before+2);
    same(out,ref,m*n,"residual"); same(act,act_ref,m*n,"gate/up");
}

// Full K from the real GGUF with a compact set of rows. Exercise all row
// outputs from odd-sized segments, including the last rows of each matrix.
void checkpoint(sycl::queue& q, const char* path) {
    GGUFFile file(path);
    assert(file.cfg.arch=="qwen35" && file.cfg.n_trunk_layers()==64 && file.cfg.head_dim==256);
    auto& rotated=file.meta_sa.at("prism.hadamard.weight_names");
    std::map<std::string,const TensorInfo*> sample;
    int rec=0;
    for (int i=0;i<64;++i) {
        const std::string pre="blk."+std::to_string(i)+".";
        auto check=[&](const std::string& name,int k,int n) {
            auto& t=file.require(pre+name+".weight");
            assert(t.type==GGML_PTQ1_0 && t.ne[0]==uint64_t(k) && t.ne[1]==uint64_t(n));
            assert(std::find(rotated.begin(),rotated.end(),t.name)!=rotated.end());
            sample.try_emplace(name,&t);
        };
        if (file.cfg.layer_is_recurrent.at(i)) {
            ++rec;
            check("attn_qkv",5120,10240); check("attn_gate",5120,6144); check("ssm_out",6144,5120);
        } else {
            check("attn_q",5120,12288); check("attn_k",5120,1024); check("attn_v",5120,1024);
            check("attn_output",6144,5120);
        }
        check("ffn_gate",5120,17408); check("ffn_up",5120,17408); check("ffn_down",17408,5120);
    }
    assert(rec==48);
    std::cout<<"GGUF "<<file.file.size<<" bytes, 64 trunk layers, 400 rotated PTQ1_0 matrices"
             <<", 48 QKV/Z + 16 Q/K/V, 80 redundant XMX packs per eligible chunk\n";
    constexpr int n=5;
    auto tail=[&](const std::string& name) {
        const auto& t=*sample.at(name);
        return t.host_ptr+(t.ne[1]-n)*(t.ne[0]/128)*28;
    };
    for (int m:{1,4}) {
        VerifyScope scope(m>1);
        constexpr int K=5120;
        Vec x=random_x(K*m);
        for (bool recurrent:{true,false}) {
            const auto* a=tail(recurrent?"attn_qkv":"attn_q");
            const auto* b=tail(recurrent?"attn_gate":"attn_k");
            const auto* c=recurrent?nullptr:tail("attn_v");
            auto ya=empty(m*n),yb=ya,yc=ya;
            ptq1::launch_packed_336<false>(q,x.data(),m,K,{a,ya.data(),n},{b,yb.data(),n},
                                           {c,yc.data(),c?n:0});
            auto check=[&](const uint8_t* w,const Vec& y) {
                auto ref=empty(n*m);
                for (int i=0;i<m;++i) for (int j=0;j<n;++j)
                    ref[i*n+j]=dot(w,x.data()+i*K,j,K);
                same(y,ref,n*m,"GGUF attention");
            };
            check(a,ya); check(b,yb); if(c) check(c,yc);
        }
        residual_gu(q,tail("ffn_gate"),tail("ffn_up"),n,5120,m,false);
        for (auto name:{"attn_output","ssm_out","ffn_down"}) {
            const int k=int(sample.at(name)->ne[0]);
            auto in=random_x(k*m),y=random_x(n*m+8),ref=y;
            for (int i=0;i<m;++i) for (int j=0;j<n;++j)
                ref[i*n+j]=dot(tail(name),in.data()+i*k,j,k)+ref[i*n+j];
            assert(ptq1::try_launch_gemm(q,tail(name),in.data(),y.data(),n,k,m,nullptr,true,GGML_PTQ1_0));
            same(y,ref,m*n,std::string("GGUF ")+name);
        }
    }
    std::cout<<"GGUF last 5 rows from each of 10 tensor families, full K, M=1/4 PASS\n";
}
} // namespace b70
int main(int argc,char** argv) {
    using namespace b70;
    std::cout << std::unitbuf;
    if (!ptq1::attention_336_enabled()) {
        assert(!ptq1::attention_336_enabled() && !ptq1::pair_336_enabled());
        regression();
        std::cout<<"Default-off Arcane regression (codec, FWHT, SIMT, fused GU, verify, XMX) PASS\n";
        return 0;
    }
    assert(ptq1::attention_336_enabled() && ptq1::pair_336_enabled());
    sycl::queue q;
    for (int m:{1,2,3,4,5,7,8,9,16,17,33}) {
        attention(q,m,false,true,false,false);
        attention(q,m,true,false,false,false);
        if (m==4 || m>=16) {
            attention(q,m,false,true,true,true);
            attention(q,m,true,true,true,true);
        }
        if (m==16 || m==17 || m==33) {
            attention(q,m,false,true,true,false);
            attention(q,m,true,true,true,false);
        }
        Weight a(19,384), b(19,384);
        residual_gu(q,a.ptr(),b.ptr(),19,384,m,m%2);
    }
    std::cout<<"Synthetic tails, routing, rejected shapes, verify isolation, bias + residual, SwiGLU PASS\n";
    if (argc==2) checkpoint(q,argv[1]);
    else std::cout<<"SKIPPED optional GGUF (set ARCANE_PTQ1_GGUF to a local checkpoint)\n";
    std::cout<<"PASS CPU 0 ULP: "<<exact_checked<<" FP32 outputs, "<<xmx_checked
             <<" existing XMX-path outputs vs separate packs, "<<guards<<" canaries, "
             <<q.paired<<" packed launches, "<<packs<<" shared XMX packs\n";
}
"""


def text_after(source, start, end):
    lo = source.index(start)
    return source[lo:source.index(end, lo)]


def cpu_source(a):
    sycl = HOST_SYCL.replace("struct handler {", "struct handler { int paired=0; bool ordered=true;")
    sycl = sycl.replace("bool is_in_order() const { return true;", "bool is_in_order() const { return ordered;")
    sycl = sycl.replace("assert(range.local %", "if constexpr (requires {kernel.second_tiles;}) ++paired;\n"
                        "        assert(range.local %")
    code = sycl + HOST_ESIMD
    for src in (a / "src/models/ptq10_ops.hpp", a / KERNEL):
        code += f'\n#line 1 "{src}"\n' + "\n".join(
            "" if line.startswith(("#include <sycl/", "#pragma once", "#pragma unroll")) else line
            for line in src.read_text().splitlines())
    graph = text_after((a / GRAPH).read_text(), "    bool launch_ptq1_attention_336(",
                       "    // Paired PTQ1 projections")
    pack = text_after((a / "include/kernels/dpas/xe2_gemv.hpp").read_text().split("inline void launch_xmx_split_x(", 1)[1],
                      "sycl::half* Ph =", "} else if constexpr (PARTS == 3)")
    regression = TESTS.replace("int main() {", "void regression() {")
    return (code + '\n#line 1 "test336.cpp"\n' + regression +
            DRIVER.replace("// INSERT_GRAPH", graph).replace("// INSERT_PACK", pack))


class Ptq10DispatchCPU(unittest.TestCase):
    def test_dispatch(self):
        with tempfile.TemporaryDirectory(prefix="cpu336-") as work:
            exe = Path(work) / "cpu336"
            subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                            "-Werror", "-fno-strict-aliasing", "-pthread", "-DB70_SHARED_HOST_ONLY",
                            "-I", str(ARCANE / "include/loaders"), "-I", str(ARCANE / "include/runtime"),
                            "-x", "c++", "-", "-o", str(exe)], text=True, input=cpu_source(ARCANE), check=True)
            env = dict(os.environ, B70_PTQ1_FAST="1", B70_PTQ1_XMX="1",
                       B70_PTQ1_FUSE_GU="1", B70_PTQ1_FAST_FWHT="1")
            for name in ("B70_PTQ1_ATTN_336", "B70_PTQ1_PAIR_336"):
                env.pop(name, None)
            subprocess.run([exe], check=True, env=env, timeout=120)
            env.update(B70_PTQ1_ATTN_336="1", B70_PTQ1_PAIR_336="1")
            subprocess.run([exe, MODEL] if MODEL.is_file() else [exe], check=True, env=env, timeout=120)


if __name__ == "__main__":
    unittest.main()
