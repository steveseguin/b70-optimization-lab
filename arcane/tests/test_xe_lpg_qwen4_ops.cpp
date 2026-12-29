// Windows Xe1, one slot. Use the Xe-LPG worker flags, per-kernel splitting,
// check_xe_lpg_images.py --qwen4-ops, then pass the first UD-Q4_K_XL shard.
// These are isolated numerical checks with deterministic synthetic activations.
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Build for Windows Xe-LPG"
#endif
#include "gguf.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace b70;
using Vec = std::vector<float>;
constexpr int M = 9;  // an eight-token tile and a tail
constexpr int HK = 16, HV = 32, S = 128, E = HK*S, V = HV*S;
constexpr float eps = 1.e-6f;

template<class T = float>
struct Buffer {
    sycl::queue& q;
    const size_t n;
    T* p;
    Buffer(sycl::queue& q, size_t n) : q(q), n(n), p(sycl::malloc_device<T>(n, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& q, const std::vector<T>& v) : Buffer(q, v.size()) { write(v.data()); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void write(const T* x) { q.memcpy(p, x, n*sizeof(T)).wait_and_throw(); }
    std::vector<T> read() const {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n*sizeof(T)).wait_and_throw();
        return v;
    }
};

void check(const char* name, const Vec& expected, const Vec& actual, float atol = 0.f) {
    if (expected.size() != actual.size()) throw std::runtime_error("Comparison shape");
    float worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float d = std::abs(expected[i] - actual[i]);
        if (!std::isfinite(d) || (atol == 0 ? std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0
                                          : d > atol + 2.e-5f*std::abs(expected[i]))) {
            std::fprintf(stderr, "%s[%zu] ref=%.9g actual=%.9g\n", name, i, expected[i], actual[i]);
            throw std::runtime_error("Numerical mismatch");
        }
        worst = std::max(worst, d);
    }
    std::printf("PASS %s count=%zu max_abs=%.9g %s\n", name, actual.size(), worst, atol ? "CPU" : "bitwise");
}

Vec samples(size_t n, float scale) {
    static std::mt19937 gen(71209);
    Vec x(n);
    for (auto& v : x) v = (float(gen() >> 8) / 8388608.f - 1.f) * scale;
    return x;
}

Vec project(sycl::queue& q, const TensorInfo& w, uint32_t type, int n, const Vec& x) {
    const size_t stride = ggml_row_bytes(type, E);
    if (w.type != type || w.n_dims != 2 || w.ne[0] != E || w.ne[1] < uint64_t(n) ||
        w.nbytes != stride*w.ne[1] || !w.host_ptr) throw std::runtime_error("Unexpected " + w.name);
    Buffer<uint8_t> d_w(q, n*stride);
    d_w.write(w.host_ptr);
    Buffer<> d_x(q, x), y(q, M*n), single(q, M*n);
    launch_gemm(q, type, d_w.p, d_x.p, y.p, n, E, M);
    for (int m = 0; m < M; ++m)
        launch_gemm(q, type, d_w.p, d_x.p+m*E, single.p+m*n, n, E, 1);
    Vec result = y.read(), ref(M*n), row(E);
    for (int i = 0; i < n; ++i) {
        dequant_row(type, w.host_ptr+i*stride, row.data(), E);
        for (int m = 0; m < M; ++m) {
            double sum = 0;
            for (int j = 0; j < E; ++j) sum += double(row[j])*x[m*E+j];
            ref[m*n+i] = static_cast<float>(sum);
        }
    }
    check(w.name.c_str(), ref, result, 4.e-6f);
    check("projection M=9 vs M=1", result, single.read());
    return result;
}

void recurrent(sycl::queue& q, const GGUFFile& gg) {
    const Vec x = samples(M*E, .25f);
    // Include a BF16 indexer projection and a slice of the Q6_K output head.
    project(q, gg.require("blk.3.indexer.k_proj.weight"), GGML_BF16, 128, x);
    project(q, gg.require("output.weight"), GGML_Q6_K, 257, x);
    const Vec ba = project(q, gg.require("blk.0.ssm_beta_alpha.weight"), GGML_Q8_0, 2*HV, x);
    const Vec qkvz = project(q, gg.require("blk.0.attn_qkv_gate.weight"), GGML_Q8_0, 3*V, x);
    auto f32 = [&](const char* name, int n) {
        const auto& t = gg.require(name);
        if (t.type != GGML_F32 || t.nbytes != n*sizeof(float) || !t.host_ptr) throw std::runtime_error(name);
        Vec v(n);
        std::memcpy(v.data(), t.host_ptr, t.nbytes);
        return v;
    };
    const Vec a = f32("blk.0.ssm_a", HV), bias = f32("blk.0.ssm_dt.bias", HV), norm = f32("blk.0.ssm_norm.weight", S);
    Buffer<> d_ba(q,ba), d_z(q,qkvz), d_a(q,a), d_bias(q,bias), d_norm(q,norm), beta(q,M*HV), g(q,M*HV);
    launch_gdn_beta_g_merged(q, d_ba.p, d_bias.p, d_a.p, beta.p, g.p, M, HV);
    Vec beta_ref(M*HV), g_ref(M*HV);
    for (int i = 0; i < M*HV; ++i) {
        const int offset = (i/HV)*2*HV+i%HV;
        beta_ref[i] = 1.f/(1.f+std::exp(-ba[offset]));
        const double v = double(ba[offset+HV])+bias[i%HV];
        g_ref[i] = float((v > 20. ? v : std::log1p(std::exp(v)))*a[i%HV]);
    }
    check("GDN beta", beta_ref, beta.read(), 2.e-7f);
    check("GDN log decay", g_ref, g.read(), 2.e-6f);

    // Test the recurrence in isolation, supplying deterministic post-convolution
    // Q/K/V and a nonzero incoming state. Qwen GGUF maps v head h to h % HK.
    const Vec query = samples(M*E,.15f), key = samples(M*E,.15f), value = samples(M*V,.5f);
    const Vec initial = samples(V*S,.1f);
    Vec state = initial, result(M*V), gated(M*V);
    for (int i = 0; i < M*HV; ++i) {
        const int m = i/HV, h = i%HV, k0 = m*E+(h%HK)*S;
        double squares = 0;
        for (int j = 0; j < S; ++j) {
            float* r = state.data() + (h*S+j)*S;
            double pred = 0, sum = 0;
            const double decay = std::exp(double(g_ref[i]));
            for (int t = 0; t < S; ++t) pred += decay*r[t]*key[k0+t];
            const double delta = (value[i*S+j]-pred)*beta_ref[i];
            for (int t = 0; t < S; ++t) {
                r[t] = float(r[t]*decay+delta*key[k0+t]);
                sum += double(r[t])*query[k0+t];
            }
            result[i*S+j] = float(sum/std::sqrt(double(S)));
            squares += sum*sum/S;
        }
        for (int j = 0; j < S; ++j) {
            const float z = qkvz[m*3*V+2*V+h*S+j];
            gated[i*S+j] = float(result[i*S+j]/std::sqrt(squares/S+eps)*norm[j]/(1.+std::exp(-double(z))));
        }
    }
    Buffer<> d_q(q,query), d_k(q,key), d_v(q,value), d_state(q,initial), raw(q,M*V), out(q,M*V);
    GdnXmxWorkspace gdn_ws;
    launch_gdn_step_qwen4_impl<S>(q,d_q.p,d_k.p,d_v.p,g.p,beta.p,d_state.p,raw.p,M,HK,HV,0,nullptr,0,0,0,nullptr,0,0u,&gdn_ws);
    launch_gated_rmsnorm_sigmoid_strided(q,raw.p,d_z.p,3*V,2*V,d_norm.p,out.p,M,HV,S,eps);
    const Vec step = out.read(), final_state = d_state.read();
    check("GDN recurrent output", result, raw.read(), 5.e-7f);
    check("GDN final state", state, final_state, 2.e-6f);
    check("GDN gated RMSNorm", gated, step, 1.e-5f);
    for (int batch : {8, 1}) {
        d_state.write(initial.data());
        for (int m = 0; m < M; m += batch)
            launch_gdn_step_norm_sig_qwen4_impl<S>(q, d_q.p+m*E, d_k.p+m*E, d_v.p+m*V, g.p+m*HV,
                beta.p+m*HV, d_z.p+m*3*V, 3*V, 2*V, d_norm.p, d_state.p, out.p+m*V,
                std::min(batch,M-m), HK, HV, 0, eps);
        check("GDN fused state", final_state, d_state.read());
        check("GDN fused output", step, out.read());
    }
}

void attention(sycl::queue& q) {
    constexpr int heads = 16, kv = 2, hd = 256, width = heads*hd, cache = kv*hd;
    constexpr float scale = 1.f/16.f;
    const Vec query = samples(M*width,1.5f);
    auto fp16 = [] {
        const Vec src = samples(512*cache, 1.5f);
        return std::vector<sycl::half>(src.begin(), src.end());
    };
    const auto key = fp16(), value = fp16();
    Buffer<> d_q(q,query), out(q,M*width), serial(q,M*width);
    Buffer<sycl::half> d_k(q,key), d_v(q,value);
    for (int pos : {0, 512-M}) {
        auto run = [&](int offset, int n, float* dst) {
            launch_gqa_attn_impl<false>(q,d_q.p+offset*width,d_k.p,d_v.p,nullptr,nullptr,nullptr,nullptr,
                                        dst+offset*width,n,pos+offset,heads,kv,hd,scale);
        };
        run(0,M,out.p);
        for (int i = 0; i < M; ++i) run(i,1,serial.p);
        Vec ref(M*width);
        for (int m = 0; m < M; ++m) for (int h = 0; h < heads; ++h) {
            const int off = m*width+h*hd, head = (h/(heads/kv))*hd;
            std::vector<double> scores(pos+m+1);
            for (int t = 0; t <= pos+m; ++t) {
                for (int j = 0; j < hd; ++j)
                    scores[t] += double(query[off+j])*float(key[t*cache+head+j]);
                scores[t] *= scale;
            }
            double max = *std::max_element(scores.begin(),scores.end()), sum = 0;
            for (double& v : scores) { v = std::exp(v-max); sum += v; }
            for (int j = 0; j < hd; ++j) {
                double num = 0;
                for (int t = 0; t <= pos+m; ++t) num += scores[t]*float(value[t*cache+head+j]);
                ref[off+j] = float(num/sum);
            }
        }
        const auto got = out.read();
        check(pos ? "GQA prefix 503" : "GQA prefix 0", ref, got, 1.e-6f);
        check("GQA serial", got, serial.read());
    }
}
// Mix dense rows, the first sparse row, incomplete pools, and the final
// 8192nd pool. Exactly representable scores deliberately tie at the cutoff.
void sparse_attention(sycl::queue& q) {
    constexpr int ctx = 32768, pool = 4, keep = 512, d = 128, groups = 4;
    constexpr int heads = 16, kv = 2, hd = 256, width = heads*hd, cache = kv*hd;
    constexpr int rows = 17;
    for (const char* name : {"B70_XMX_SPARSE_ATTN", "B70_QSA_SCORE_FAST", "B70_QSA_SPARSE_FAST"})
        _putenv_s(name, "0");
    std::vector<sycl::half> pooled(ctx/pool*d), k(ctx*cache), v(ctx*cache);
    for (int i = 0; i < ctx/pool; ++i) pooled[i*d] = float((i*73)%257 - 128);
    for (int i = 0; i < ctx; ++i) for (int h = 0; h < kv; ++h) {
        const int base = i*cache+h*hd;
        k[base] = float((i*31+h)%53-26)/8.f;
        for (int j = 0; j < hd; ++j) v[base+j] = float((i*113+j*17+h*43)%509-254)/128.f;
    }
    Vec idx(rows*groups*d), query(rows*width);
    for (int r = 0; r < rows; ++r) {
        idx[r*groups*d] = float(r%3-1);
        for (int h = 0; h < heads; ++h) query[r*width+h*hd] = float(h-8);
    }
    Buffer<sycl::half> dp(q,pooled), dk(q,k), dv(q,v);
    Buffer<> di(q,idx), dq(q,query), out(q,rows*width);
    for (int pos : {2046, ctx-rows}) {
        const int stride = (pos+rows)/pool;
        Buffer<> scores(q,rows*stride);
        Buffer<int32_t> top(q,std::vector<int32_t>(rows*keep,-1));
        const b70::QsaPlan qsa_off{false, false};
        b70::OpsDispatchPlan ops_off{};
        ops_off.xmx_sparse_attn = false;
        ops_off.qsa = qsa_off;
        launch_qsa_score_128(q,di.p,dp.p,scores.p,rows,pos,pool,keep,stride,groups,qsa_off);
        launch_qsa_topk_blocks(q,scores.p,top.p,rows,pos,pool,keep,stride);
        const auto selected = top.read();
        Vec ref(rows*width);
        for (int r = 0; r < rows; ++r) {
            const int n = pos+r+1, blocks = n/pool;
            auto score = [&](int b) { return std::max(0.f, float(pooled[b*d])*idx[r*groups*d]); };
            std::vector<int> ids;
            for (int b = 0; b < blocks; ++b) ids.push_back(b);
            if (blocks > keep) {
                std::stable_sort(ids.begin(),ids.end(),[&](int a,int b) { return score(a)>score(b); });
                ids.resize(keep);
                std::sort(ids.begin(),ids.end());
                if (!std::equal(ids.begin(),ids.end(),selected.begin()+r*keep))
                    throw std::runtime_error("QSA selected different blocks");
            }
            std::vector<int> tokens;
            for (int b : ids) for (int j = 0; j < pool; ++j) tokens.push_back(b*pool+j);
            for (int t = blocks*pool; t < n; ++t) tokens.push_back(t);
            for (int h = 0; h < heads; ++h) {
                const int off = r*width+h*hd;
                double sum = 0, weighted[hd]{};
                for (int t : tokens) {
                    const int base = t*cache+(h/(heads/kv))*hd;
                    const double weight = std::exp(double(query[off])*float(k[base])/16.);
                    sum += weight;
                    for (int j = 0; j < hd; ++j) weighted[j] += weight*float(v[base+j]);
                }
                for (int j = 0; j < hd; ++j) ref[off+j] = float(weighted[j]/sum);
            }
        }
        for (int batch : {rows, 1}) {
            for (int r = 0; r < rows; r += batch)
                launch_qsa_sparse_attn_256<false>(q,dq.p+r*width,dk.p,dv.p,nullptr,nullptr,nullptr,nullptr,
                    top.p+r*keep,out.p+r*width,batch,pos+r,pool,keep,heads,kv,1.f/16.f,b70::DdTreePlan{},ops_off);
            check(batch==1 ? "QSA single" : "QSA grouped",ref,out.read(),1.e-6f);
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("Pass the Qwen4 UD-Q4_K_XL first GGUF shard");
    b70::GGUFFile gg(argv[1], b70::GGUFFile::SingleFileOnly{});
    if (gg.meta_s.at("general.architecture") != "qwen4exp") throw std::invalid_argument("Expected qwen4exp");
    if (!b70::env_flag("B70_XE_LPG_FULL_TILES", true) || !b70::env_flag("B70_XE_LPG_Q8_R4", true))
        throw std::runtime_error("Clear Xe-LPG optimization overrides");
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (const auto& error : errors) std::rethrow_exception(error);
    }, sycl::property::queue::in_order{});
    std::printf("device=%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    recurrent(q, gg);
    attention(q);
    sparse_attention(q);
    std::puts("PASS Xe-LPG Qwen4 operators");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
