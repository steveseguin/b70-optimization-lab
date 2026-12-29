// Wave-20Q Track A. Standalone JIT operator gates on Card 4.
#include "deepseek41_dspark_core.hpp"
#include "deepseek41_prefill_fast.hpp"
#include "gemv_plan_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <bit>
#include <random>
#include <string>
#include <limits>
#include <vector>

namespace {
using namespace b70;
namespace pf = b70::dsv41_prefill_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

namespace ds = b70::dsv41_dspark;
using Bf = std::vector<uint16_t>;

uint16_t bf(float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); }

// Independent scalar oracle. Each wo_a group has its own scale plane.
Bytes planar(const Bf& w, int groups) {
    const size_t n = w.size()/groups;
    Bytes out(w.size()/32*34);
    for (int g=0; g<groups; ++g) {
        auto* dst = out.data()+size_t(g)*n/32*34;
        for (size_t i=0; i<n; i+=32) {
            float values[32], a=0;
            for (int j=0; j<32; ++j) {
                values[j]=std::bit_cast<float>(uint32_t(w[g*n+i+j])<<16);
                a=std::max(a,std::abs(values[j]));
            }
            const _Float16 d = _Float16(a/127.f);
            std::memcpy(dst+n+i/16,&d,2);
            const float inv = float(d) ? 1.f/float(d) : 0.f;
            for (int j=0; j<32; ++j)
                dst[i+j]=uint8_t(int8_t(std::clamp(std::nearbyint(values[j]*inv),-127.f,127.f)));
        }
    }
    return out;
}

Bf edge_blocks() {
    Bf w(96);
    const float x[] = {127.f,-127.f,0.5f,1.5f,-2.5f,-3.5f};
    for (size_t j=0; j<std::size(x); ++j) w[j]=bf(x[j]);
    w[64]=bf(1.e-9f);
    return w;
}

#ifndef TEST_GPU_MODE
void cpu_tests() {
    auto addr = [](uintptr_t u){return reinterpret_cast<void*>(u);};
    const auto w=addr(0x10000000), x=addr(0x40000000), y=addr(0x80000000);
    for (auto [n,k] : {std::pair{129280,5120}, {25600,6144}}) {
        const size_t wb = size_t(n/16)*(k/256)*pf::kQ5KTileBytes;
        check(k/256 == (n==129280 ? 20 : 24), "Q5_K block count");
        for (bool exact : {false,true}) {
            const auto c=pf::q5k_decode_cfg(n,k,exact);
            check(c.wg_n>0 && c.wg_k>0 && (k/256)%c.wg_k==0,"valid K split");
            if (exact) check(c.wg_k==(n==129280 ? 5 : 4),"exact K split");
            if (exact && n==129280)
                check(!pf::can_dsv41_q5k_decode(GGML_Q5_K,w,5,n,k,true),"non-verify exact fallback");
            VerifyScope scope;
            for (int m=0; m<=9; ++m) {
                const bool ok=m>=1 && m<=8;
                const bool eligible=ok && !(exact && n==25600 && m==1);
                check(pf::can_dsv41_q5k_decode(GGML_Q5_K,w,m,n,k,exact)==eligible,"decode gate");
                check(pf::valid_q5k_decode_io(w,wb,x,y,m,n,k,k,n)==ok,"decode geometry");
            }
            check(!pf::can_dsv41_q5k_decode(GGML_Q6_K,w,5,n,k,exact),"wrong quant");
            check(!pf::can_dsv41_q5k_decode(GGML_Q5_K,nullptr,5,n,k,exact),"null W");
        }
        check(!pf::valid_q5k_decode_io(w,wb-1,x,y,5,n,k,k,n),"short weight");
        check(!pf::valid_q5k_decode_io(w,wb,addr(0x40000020),y,5,n,k,k,n),"head_in alignment");
        check(!pf::valid_q5k_decode_io(w,wb,x,addr(0x80000020),5,n,k,k,n),"base_logits alignment");
        check(!pf::valid_q5k_decode_io(w,wb,x,x,5,n,k,k,n),"aliased output");
    }
    check(pf::q5k_v2_woa_rp(512)==4 && pf::q5k_v2_woa_rp(256)==2,"wo_a RP");
    const auto p=planar(edge_blocks(),1);
    Bytes expected(102);
    const int8_t q[]={127,-127,0,2,-2,-4};
    std::memcpy(expected.data(),q,sizeof(q));
    expected[97]=0x3c;
    check(p==expected,"Q8P scale, zero, underflow and nearest-even");
    const float inf=std::numeric_limits<float>::infinity();
    for (auto [f,idx] : {std::pair{3.f,3}, {-inf,2}, {inf,-1}, {std::nanf(""),-1}}) {
        float row[]={3.f,-inf,3.f,f};
        check(ds::argmax_markov_proposal(row,4)==idx,"Markov tie or poison");
    }
    float masked[]={-inf,-inf};
    check(ds::argmax_markov_proposal(masked,2)==ds::kInvalidProposal,"Markov masked");
    std::printf("CPU checks=%d failures=0\n",checks);
}
#endif

[[maybe_unused]] Bytes weights(int N, int K, std::mt19937& rng) {
    const size_t block = ggml_block_bytes(GGML_Q5_K);
    Bytes w(size_t(N) * ggml_row_bytes(GGML_Q5_K, K));
    for (auto& v : w) v = uint8_t(rng());
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = (4u << 10) | (rng() & 1023u), dm = (8u << 10) | (rng() & 1023u);
        std::memcpy(w.data() + i, &d, 2);
        std::memcpy(w.data() + i + 2, &dm, 2);
    }
    return w;
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;


template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)), n(count) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count, size_t off = 0) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p + off, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

template<class Launch>
double bench(sycl::queue& q, Launch launch) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < 5; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 5;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

// A B B A; each arm is a median of five 5-launch means.
template<class Fa, class Fb>
std::pair<double, double> abba(sycl::queue& q, Fa a, Fb b) {
    const double a1 = bench(q, a), b1 = bench(q, b), b2 = bench(q, b), a2 = bench(q, a);
    return {(a1 + a2) / 2, (b1 + b2) / 2};
}

struct Acc {
    double cos = 1, max_abs = 0;
    bool exact = true;
};

Acc compare(const Floats& a, const Floats& b) {
    Acc r;
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += double(a[i]) * b[i];
        aa += double(a[i]) * a[i];
        bb += double(b[i]) * b[i];
        r.max_abs = std::max(r.max_abs, double(std::abs(a[i] - b[i])));
    }
    r.cos = ab / std::sqrt(aa * bb);
    r.exact = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    return r;
}

Floats inputs(size_t n, std::mt19937& rng) {
    Floats v(n);
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    for (auto& f : v) f = d(rng);
    return v;
}

template<class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), sizeof(T) * a.size());
}

int invariant_rows = 0;

void decode(sycl::queue& q, std::mt19937& rng, int N, int K) {
    Buffer<uint8_t> w(q, weights(N, K, rng));
    check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p, N, K), "repack");
    Buffer<float> x(q, inputs(8*K, rng)), ref(q, 8*N), y(q, 8*N);
    auto base = [&](int m) {
        if (!dp::launch_dense_dpas_m8(q, GGML_Q5_K, w.p, x.p, ref.p, N, K, m, nullptr, false, nullptr, 0,
                                      ::b70::kernel_plan::dense_dpas_plan(m), ::b70::prof_emit))
            throw std::runtime_error("Q5_K reference");
    };
    VerifyScope scope;
    auto candidate = [&]<int WN, int WK>() {
        auto run = [&](int m, int r = 0) {
            pf::launch_dsv41_q5k_decode_cfg<WN, WK>(q, w.p, x.p+r*K, y.p, m, N, K, 1, K, N);
        };
        Floats serial;
        for (int r = 0; r < 6; ++r) {
            run(1, r);
            const auto row = y.read(N);
            serial.insert(serial.end(), row.begin(), row.end());
        }
        for (int m = 1; m <= 6; ++m) {
            run(m);
            const auto rows = y.read(m*N);
            for (int r = 0; r < m; ++r) {
                check(!std::memcmp(rows.data()+r*N, serial.data()+r*N, N*sizeof(float)), "Q5_K M-invariance");
                ++invariant_rows;
            }
            if (m > 1 && m < 5) continue;
            base(m);
            const Acc acc = compare(rows, ref.read(m*N));
            check(acc.cos >= 0.999999, "Q5_K cosine");
            if (dp::select_cfg(GGML_Q5_K, N, K, m, verify_mode_on()).wg_k == WK) check(acc.exact, "Q5_K exact split");
            const auto [a,b] = abba(q, [&]{base(m);}, [&]{run(m);});
            std::printf("ABBA N=%d K=%d WG=%d,%d M=%d %.3f -> %.3f us %.4fx exact=%d cos=%.10f max_abs=%.8g\n",
                        N,K,WN,WK,m,a,b,a/b,acc.exact,acc.cos,acc.max_abs);
        }
    };
    candidate.template operator()<1,4>();
    candidate.template operator()<2,4>();
    if (K == 5120) {
        candidate.template operator()<1,5>();
        candidate.template operator()<1,10>();
    } else {
        candidate.template operator()<1,6>();
        candidate.template operator()<1,8>();
    }
    for (bool exact : {true,false}) {
        for (int m=1; m<=8; ++m) {
            base(m);
            const bool ran=pf::try_launch_dsv41_q5k_decode(q,w.p,x.p,y.p,m,N,K,exact);
            check(ran==!(exact && N==25600 && m==1),"nd dispatch");
            if (!ran) {
                check(dp::launch_dense_dpas_m8(q,GGML_Q5_K,w.p,x.p,y.p,N,K,m,nullptr,false,nullptr,0,
                                               ::b70::kernel_plan::dense_dpas_plan(m), ::b70::prof_emit),"exact engram fallback");
            }
            const auto a=compare(y.read(m*N),ref.read(m*N));
            check(exact ? a.exact : a.cos>=0.999999,"nd parity");
        }
        check(!pf::try_launch_dsv41_q5k_decode(q,w.p,x.p+1,y.p,5,N,K,exact),"nd unaligned fallback");
    }
}

void woa(sycl::queue& q, std::mt19937& rng) {
    constexpr int N=1024, K=4096, G=8, M=512, X=K*G, Y=N*G;
    Buffer<uint8_t> w(q, weights(N*G,K,rng));
    for (int g=0; g<G; ++g)
        check(dp::repack_dense_to_xmx_gpu_inplace(q, GGML_Q5_K, w.p+g*(w.n/G), N,K), "wo_a repack");
    Buffer<float> x(q, inputs(M*X,rng)), sx(q,M*X/32), sy(q,M*Y/32);
    Buffer<sycl::half> h(q,M*X), y(q,M*Y);
    pf::launch_pack_f32_to_fp16_sum(q,x.p,h.p,sx.p,M,X);
    auto a = [&]{pf::launch_dsv41_q5k_wg1<4,4,2,true,true>(q,w.p,h.p,sx.p,nullptr,y.p,sy.p,M,N,K,G,X,Y);};
    auto b = [&]{pf::launch_dsv41_q5k_wg1<4,2,4,true,true,true>(q,w.p,h.p,sx.p,nullptr,y.p,sy.p,M,N,K,G,X,Y);};
    a();
    const auto ref=y.read(y.n);
    const auto sums=sy.read(sy.n);
    q.memset(y.p,0,y.n*2);
    q.memset(sy.p,0,sy.n*4);
    b();
    check(same(ref,y.read(y.n)) && same(sums,sy.read(sy.n)), "wo_a RP4");
    const auto [ta,tb]=abba(q,a,b);
    std::printf("ABBA wo_a M=512 RP2 -> RP4 %.3f -> %.3f us %.4fx exact=1\n",ta,tb,ta/tb);
}

void dual(sycl::queue& q, std::mt19937& rng) {
    constexpr int N=2304, K=5120, rows=512;
    constexpr float limit=10.0f;
    Buffer<uint8_t> gate(q,weights(N,K,rng)), up(q,weights(N,K,rng));
    for (auto* w : {gate.p,up.p})
        check(dp::repack_dense_to_xmx_gpu_inplace(q,GGML_Q5_K,w,N,K),"dual repack");
    Buffer<float> x(q,inputs(rows*K,rng)), sx(q,rows*K/32), g(q,rows*N), u(q,rows*N),
                  ref_s(q,rows*N/32), act_s(q,rows*N/32);
    Buffer<sycl::half> h(q,rows*K), ref(q,rows*N), act(q,rows*N);
    pf::launch_pack_f32_to_fp16_sum(q,x.p,h.p,sx.p,rows,K);
    auto fused = [&](int m) {
        if (!pf::try_launch_dsv41_q5k_dual_shexp_prefill_fp16(q,gate.p,up.p,h.p,sx.p,act.p,act_s.p,limit,m,N,K))
            throw std::runtime_error("dual launch");
    };
    fused(rows);
    auto full=act.read(rows*N);
    auto sums=act_s.read(rows*N/32);
    check(!pf::try_launch_dsv41_q5k_dual_shexp_prefill_fp16(q,gate.p,up.p,h.p,sx.p,h.p,act_s.p,limit,16,N,K),
          "dual overlap");
    for (int m : {16,64,256,512}) {
        auto separate = [&] {
            auto project = [&](const uint8_t* w, float* y) {
                if (m==16)
                    pf::launch_dsv41_q5k_wg1<4,4,1>(q,w,h.p,sx.p,y,nullptr,nullptr,m,N,K,1,K,N);
                else if (!pf::try_launch_dsv41_q5k_prefill_fp16(q,w,h.p,sx.p,y,m,N,K))
                    throw std::runtime_error("dual reference");
            };
            project(gate.p,g.p);
            project(up.p,u.p);
            pf::launch_swiglu_clamp_f16_sum(q,g.p,u.p,limit,ref.p,ref_s.p,m,N);
        };
        separate();
        q.memset(act.p,0,m*N*2);
        q.memset(act_s.p,0,m*N/32*4);
        fused(m);
        auto actual=act.read(m*N), expect=ref.read(m*N);
        auto actual_s=act_s.read(m*N/32);
        for (int r=0; r<m; ++r) {
            check(!std::memcmp(actual.data()+r*N,full.data()+r*N,N*2) &&
                  !std::memcmp(actual_s.data()+r*N/32,sums.data()+r*N/32,N/32*4),"dual M-invariance");
            ++invariant_rows;
        }
        auto a=compare(Floats(actual.begin(),actual.end()),Floats(expect.begin(),expect.end()));
        auto b=compare(actual_s,ref_s.read(m*N/32));
        std::printf("dual M=%d hf cos=%.10f max_abs=%.9g sx cos=%.10f max_abs=%.9g\n",m,a.cos,a.max_abs,b.cos,b.max_abs);
        if (a.cos<0.999999 || b.cos<0.999999) {
            for (int i=0; i<32; ++i) std::fprintf(stderr,"[%d] %g vs %g\n",i,float(actual[i]),float(expect[i]));
        }
        check(a.cos>=0.999999 && b.cos>=0.999999,"dual parity");
        if (m>=64) {
            auto [ta,tb]=abba(q,separate,[&]{fused(m);});
            std::printf("ABBA dual M=%d %.3f -> %.3f us %.4fx\n",m,ta,tb,ta/tb);
        }
    }
}

Bf random_bf(size_t n, std::mt19937& rng) {
    Bf v(n);
    std::uniform_real_distribution<float> dist(-0.125f,0.125f);
    for (auto& x:v) x=bf(dist(rng));
    return v;
}

void grouped(sycl::queue& q, std::mt19937& rng) {
    constexpr int N=1024, K=4096, G=8, X=G*K, Y=G*N, bytes=N*(K+K/16);
    const auto edges=edge_blocks();
    Buffer<uint16_t> tiny(q,edges);
    Buffer<uint8_t> packed(q,102);
    pf::launch_bf16_to_q8p(q,tiny.p,packed.p,1,96);
    check(packed.read(102)==planar(edges,1),"edge quantization");
    const auto raw=random_bf(G*N*K,rng);
    Buffer<uint16_t> w(q,raw);
    Buffer<uint8_t> p(q,G*bytes);
    for (int g=0; g<G; ++g) pf::launch_bf16_to_q8p(q,w.p+g*N*K,p.p+g*bytes,N,K);
    const auto actual=p.read(p.n), expected=planar(raw,G);
    const bool quant_ok=actual==expected;
    if (!quant_ok) {
        size_t mismatch=0;
        for (size_t i=0;i<p.n;++i) if (actual[i]!=expected[i] && ++mismatch<=8) {
            const size_t g=i/bytes, j=i%bytes, b=j<N*K ? j/32 : (j-N*K)/2, so=g*bytes+N*K+b*2;
            std::fprintf(stderr,"Q8P g=%zu offset=%zu got=%d expected=%d scale=%02x%02x vs %02x%02x\n",
                         g,j,actual[i],expected[i],actual[so+1],actual[so],expected[so+1],expected[so]);
        }
        std::fprintf(stderr,"Q8P mismatches=%zu/%zu\n",mismatch,p.n);
    }
    Buffer<float> x(q,inputs(8*X,rng)), y(q,8*Y), ref(q,8*Y), gx(q,8*K), gy(q,8*N);
    check(!pf::try_launch_q8p_grouped_wo_a(q,p.p,x.p,x.p,5),"grouped alias");
    check(!pf::try_launch_q8p_grouped_wo_a(q,p.p,x.p,y.p,9),"grouped M>8");
    VerifyScope scope;
    auto test = [&]<int M>() {
        auto separate = [&](bool bf16) {
            for (int g=0; g<G; ++g) {
                const float* in=M==1 ? x.p+g*K : gx.p;
                float* out=M==1 ? ref.p+g*N : gy.p;
                if (M>1) dsv41_attn::extract_wo_a_group_in(q,x.p,gx.p,M,g);
                if (bf16) {
                    // Same BF16 family that launch_gemm selects for these VerifyScope rows.
                    dispatch_gemv_mr<GGML_BF16,M>(q,reinterpret_cast<const uint8_t*>(w.p+g*N*K),in,out,N,K,
                                                   nullptr,false,b70::kernel_plan::gemv_runtime_plan());
                } else if (!q8p_dpas::launch_q8p_dpas_m8(q,GGML_Q8_0_P,p.p+g*bytes,in,out,N,K,M,nullptr,false,N, ::b70::prof_emit))
                    throw std::runtime_error("Q8P reference");
                if (M>1) dsv41_attn::insert_wo_a_group_out(q,gy.p,ref.p,M,g);
            }
        };
        auto run = [&] {
            if (!pf::try_launch_q8p_grouped_wo_a(q,p.p,x.p,y.p,M)) throw std::runtime_error("Q8P grouped");
        };
        run();
        const auto result=y.read(M*Y);
        separate(false);
        check(same(result,ref.read(M*Y)),"grouped Q8P vs separate");
        separate(true);
        const auto a=compare(result,ref.read(M*Y));
        std::printf("grouped M=%d Q8P exact=1 BF16 cos=%.9f max_abs=%.8g\n",M,a.cos,a.max_abs);
        check(a.cos>=0.9999,"grouped BF16 cosine");
        if constexpr (M==5) {
            for (bool raw_ref : {true,false}) {
                const auto [ta,tb]=abba(q,[&]{separate(raw_ref);},run);
                std::printf("ABBA grouped M=5 vs 8x%s %.3f -> %.3f us %.4fx\n",raw_ref?"BF16":"Q8P",ta,tb,ta/tb);
            }
        }
    };
    test.template operator()<1>();
    test.template operator()<4>();
    test.template operator()<5>();
    test.template operator()<6>();
    test.template operator()<8>();
    check(quant_ok,"all Q8P bytes vs oracle");
}

void markov(sycl::queue& q, std::mt19937& rng) {
    constexpr int V=ds::kVocab, M=5, R=ds::kMarkovRank;
    const int chunks=ds::markov_argmax_chunks(V);
    Buffer<uint16_t> w1(q,random_bf(V*R,rng)), w2(q,random_bf(V*R,rng));
    Buffer<float> col(q,M*V), base(q,inputs(M*V,rng)), pv(q,chunks);
    Buffer<int32_t> tok(q,M+1), pi(q,chunks);
    ds::MarkovDeviceArgs a;
    a.anchor=17; a.M=M; a.V=V;
    a.base=base.p; a.w1=w1.p; a.w2=w2.p; a.col=col.p;
    a.tok=tok.p; a.part_val=pv.p; a.part_idx=pi.p;
    auto legacy=[&]{ds::launch_markov_head(q,a,false);};
    auto fused=[&]{ds::launch_markov_head(q,a,true);};
    auto parity=[&] {
        legacy();
        auto ref=tok.read(M+1);
        const auto logits=col.read(M*V);
        q.memset(tok.p,0,(M+1)*4);
        q.memset(col.p,0,M*V*4);
        fused();
        check(same(ref,tok.read(M+1)),"Markov proposals");
        check(same(logits,col.read(M*V)),"Markov logits");
        return ref;
    };
    auto normal=parity();
    check(normal[0]==17 && *std::min_element(normal.begin(),normal.end())>=0,"valid proposals");
    auto [ta,tb]=abba(q,legacy,fused);
    std::printf("ABBA Markov M=5 V=%d %.3f -> %.3f us %.4fx\n",V,ta,tb,ta/tb);
    q.memset(w2.p,0,w2.n*2);
    q.memset(base.p,0,M*V*4);
    auto ties=parity();
    check(std::all_of(ties.begin()+1,ties.end(),[](int t){return t==V-1;}),"last index wins");
    const float inf=std::numeric_limits<float>::infinity();
    for (float poison : {-inf,inf,std::nanf("")}) {
        q.memset(base.p,0,M*V*4);
        if (poison==-inf) q.fill(base.p+V,poison,V);
        else q.fill(base.p+V+1037,poison,1);
        auto invalid=parity();
        check(invalid[1]==V-1 && std::all_of(invalid.begin()+2,invalid.end(),
              [](int t){return t==ds::kInvalidProposal;}),"poison propagation");
    }
}

void gpu_tests() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    std::printf("device=%s pci=%s selector=%s\n",dev.get_info<sycl::info::device::name>().c_str(),
        dev.get_info<sycl::ext::intel::info::device::pci_address>().c_str(),std::getenv("ONEAPI_DEVICE_SELECTOR"));
    check(dev.get_info<sycl::ext::intel::info::device::free_memory>() > (2ull<<30), "insufficient VRAM");
    std::mt19937 rng(0x20a4);
    decode(q,rng,129280,5120);
    decode(q,rng,25600,6144);
    woa(q,rng);
    int failures=0;
    for (auto run : {grouped,markov,dual}) {
        try { run(q,rng); }
        catch (const sycl::exception&) { throw; }
        catch (const std::runtime_error& e) {
            std::fprintf(stderr,"FAIL: %s\n",e.what());
            ++failures;
        }
    }
    if (failures) throw std::runtime_error("operator parity");
    std::printf("M-invariance rows memcmp==0: %d\nGPU checks=%d failures=0\n",invariant_rows,checks);
}
#endif
}

int main() {
    std::setbuf(stdout,nullptr);
    try {
#ifdef TEST_GPU_MODE
        gpu_tests();
#else
        cpu_tests();
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr,"FAILED: %s\n",e.what());
        return 1;
    }
}
