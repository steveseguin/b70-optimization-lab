// Wave-8L Workstream B: chunkwise WY XMX GDN prefill (S=128) vs GdnPrefillSlm128Kernel / GdnPrefill128EsimdKernel.
// Build: icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off \
//   -I /home/steve/b70-optimization-lab/experiments/own-xpu-runtime/shared bench_w8l_gdn_xmx.cpp -o bench_w8l_gdn_xmx
// Run:   ZE_AFFINITY_MASK=5 ./bench_w8l_gdn_xmx [acc|perf|all]
#include "xe2_ops.hpp"
#include "xe2_gdn_xmx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int S = 128;

struct Inputs {
    int M, H_k, H_v, hv_off, hf;
    std::vector<float> Q, K, V, g, beta, S0;
};

Inputs make_inputs(int M, int H_k, int H_v, int hv_off, int hf, float g_lo, float g_hi, uint64_t seed) {
    Inputs in{M, H_k, H_v, hv_off, hf, {}, {}, {}, {}, {}, {}};
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ug(g_lo, g_hi);
    auto l2rows = [&](std::vector<float>& x, size_t rows) {
        for (size_t r = 0; r < rows; ++r) {
            double ss = 0;
            for (int d = 0; d < S; ++d) ss += double(x[r * S + d]) * x[r * S + d];
            float inv = float(1.0 / std::sqrt(ss + 1e-6));
            for (int d = 0; d < S; ++d) x[r * S + d] *= inv;
        }
    };
    in.Q.resize(size_t(M) * H_k * S); in.K.resize(in.Q.size());
    in.V.resize(size_t(M) * H_v * S);
    in.g.resize(size_t(M) * H_v); in.beta.resize(in.g.size());
    in.S0.resize(size_t(H_v) * S * S);
    for (auto& x : in.Q) x = nd(rng);
    for (auto& x : in.K) x = nd(rng);
    l2rows(in.Q, size_t(M) * H_k);
    l2rows(in.K, size_t(M) * H_k);
    for (auto& x : in.V) x = nd(rng);
    for (auto& x : in.g) x = ug(rng);
    for (auto& x : in.beta) x = 1.0f / (1.0f + std::exp(-nd(rng)));
    for (auto& x : in.S0) x = 0.5f * nd(rng);
    return in;
}

// FP64 ground truth of the exact recurrence.
void cpu_ref(const Inputs& in, std::vector<double>& out, std::vector<double>& st) {
    const int M = in.M, H_k = in.H_k, H_v = in.H_v;
    out.assign(size_t(M) * H_v * S, 0.0);
    st.assign(size_t(H_v) * S * S, 0.0);
    const double qsc = 1.0 / std::sqrt(double(S));
    auto work = [&](int h0, int h1) {
        std::vector<double> Sm(S * S), pred(S), dl(S);
        for (int h = h0; h < h1; ++h) {
            const int hk = in.hf > 0 ? (((in.hv_off + h) / in.hf) % H_k) : ((in.hv_off + h) % H_k);
            for (int i = 0; i < S * S; ++i) Sm[i] = in.S0[size_t(h) * S * S + i];
            for (int m = 0; m < M; ++m) {
                const double dec = std::exp(double(in.g[size_t(m) * H_v + h]));
                const double b = in.beta[size_t(m) * H_v + h];
                const float* k = &in.K[(size_t(m) * H_k + hk) * S];
                const float* q = &in.Q[(size_t(m) * H_k + hk) * S];
                const float* v = &in.V[(size_t(m) * H_v + h) * S];
                for (int j = 0; j < S; ++j) {
                    double a = 0;
                    double* row = &Sm[j * S];
                    for (int d = 0; d < S; ++d) { row[d] *= dec; a += row[d] * k[d]; }
                    dl[j] = (v[j] - a) * b;
                }
                for (int j = 0; j < S; ++j) {
                    double a = 0;
                    double* row = &Sm[j * S];
                    for (int d = 0; d < S; ++d) { row[d] += dl[j] * k[d]; a += row[d] * q[d]; }
                    out[(size_t(m) * H_v + h) * S + j] = a * qsc;
                }
            }
            for (int i = 0; i < S * S; ++i) st[size_t(h) * S * S + i] = Sm[i];
        }
    };
    const int nt = std::min(H_v, 8);
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back(work, H_v * t / nt, H_v * (t + 1) / nt);
    for (auto& t : th) t.join();
}

struct Err { double max_abs = 0, rel_l2 = 0, cosine = 1; bool finite = true; };
template <typename A, typename B>
Err cmp(const std::vector<A>& x, const std::vector<B>& r) {
    Err e; double num = 0, den = 0, xx = 0, rr = 0, xr = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double a = double(x[i]), b = double(r[i]);
        if (!std::isfinite(a)) { e.finite = false; continue; }
        const double d = a - b;
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        num += d * d; den += b * b; xx += a * a; rr += b * b; xr += a * b;
    }
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
    e.cosine = xr / std::sqrt(std::max(xx * rr, 1e-300));
    return e;
}

// ---- kernel launchers (explicit, no env routing) ----
enum Kern { K_SLM = 0, K_ESIMD = 1, K_X_F16 = 2, K_X_F16X3 = 3, K_X_BF16 = 4, K_X_BF16X3 = 5 };
const char* kname(int k) {
    static const char* n[] = {"SLM-ref(fp32)", "ESIMD-base(fp32)", "XMX fp16", "XMX fp16x3", "XMX bf16", "XMX bf16x3"};
    return n[k];
}

sycl::event launch(sycl::queue& q, int kern, const float* Q, const float* K, const float* V, const float* g, const float* beta,
                   float* st, float* out, int M, int H_k, int H_v, int hv_off, int hf, int npair = 0) {
    const float qs = 1.0f / std::sqrt(float(S));
    if (kern == K_SLM) {
        using KT = b70::GdnPrefillSlm128Kernel;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> K_slm(KT::T * KT::S, h), Q_slm(KT::T * KT::S, h), V_slm(KT::T * KT::ROWS_WG, h),
                D_slm(KT::T, h), B_slm(KT::T, h);
            h.parallel_for(sycl::nd_range<1>(size_t(H_v) * 4 * KT::WG_SG * KT::SG, KT::WG_SG * KT::SG),
                           KT{Q, K, V, g, beta, st, out, M, H_k, H_v, hv_off, hf, qs, K_slm, Q_slm, V_slm, D_slm, B_slm});
        });
    }
    if (kern == K_ESIMD) {
        using KT = b70::GdnPrefill128EsimdKernel;
        return q.parallel_for(sycl::nd_range<1>(size_t(H_v) * 4 * KT::WG_TH, KT::WG_TH),
                              KT{Q, K, V, g, beta, st, out, M, H_k, H_v, hv_off, hf, qs});
    }
    const int prec = kern == K_X_F16 ? b70::GDN_XMX_F16 : kern == K_X_F16X3 ? b70::GDN_XMX_F16X3
                   : kern == K_X_BF16 ? b70::GDN_XMX_BF16 : b70::GDN_XMX_BF16X3;
    return b70::launch_gdn_xmx_prefill_128(q, Q, K, V, g, beta, st, st, out, M, H_k, H_v, hv_off, hf, npair, prec);
}

struct DevSet {
    float *Q = nullptr, *K = nullptr, *V = nullptr, *g = nullptr, *beta = nullptr, *st = nullptr, *out = nullptr;
};
DevSet dev_alloc(sycl::queue& q, size_t M, int H_k, int H_v) {
    DevSet d;
    d.Q = sycl::malloc_device<float>(M * H_k * S, q);
    d.K = sycl::malloc_device<float>(M * H_k * S, q);
    d.V = sycl::malloc_device<float>(M * H_v * S, q);
    d.out = sycl::malloc_device<float>(M * H_v * S, q);
    d.g = sycl::malloc_device<float>(M * H_v, q);
    d.beta = sycl::malloc_device<float>(M * H_v, q);
    d.st = sycl::malloc_device<float>(size_t(H_v) * S * S, q);
    return d;
}
void dev_free(sycl::queue& q, DevSet& d) {
    for (float* p : {d.Q, d.K, d.V, d.out, d.g, d.beta, d.st}) sycl::free(p, q);
    d = DevSet{};
}

struct AccRow { std::string cfg; int kern; Err o_ref, s_ref, o_64, s_64; };

void run_accuracy(sycl::queue& q, std::vector<AccRow>& rows) {
    const int Ms[] = {64, 73, 256, 512, 2048};
    const int Hvs[] = {32, 16, 8};
    const int hfs[] = {0, 2};
    struct GR { const char* name; float lo, hi; } grs[] = {{"g[-0.5,-5e-4]", -0.5f, -5e-4f}, {"g[-10,-1e-3]", -10.0f, -1e-3f}};
    uint64_t seed = 1234;
    for (const auto& gr : grs)
    for (int M : Ms)
    for (int H_v : Hvs)
    for (int hf : hfs) {
        const int H_k = 16;
        const int hv_off = (H_v == 32) ? 0 : H_v;   // rank-1 slice for TP=2/4
        Inputs in = make_inputs(M, H_k, H_v, hv_off, hf, gr.lo, gr.hi, seed++);
        std::vector<double> o64, s64;
        cpu_ref(in, o64, s64);
        DevSet d = dev_alloc(q, M, H_k, H_v);
        q.memcpy(d.Q, in.Q.data(), in.Q.size() * 4);
        q.memcpy(d.K, in.K.data(), in.K.size() * 4);
        q.memcpy(d.V, in.V.data(), in.V.size() * 4);
        q.memcpy(d.g, in.g.data(), in.g.size() * 4);
        q.memcpy(d.beta, in.beta.data(), in.beta.size() * 4).wait();
        std::vector<float> o_ref, s_ref;
        char cfg[160];
        std::snprintf(cfg, sizeof cfg, "M=%-4d H_v=%-2d hf=%d %s", M, H_v, hf, gr.name);
        for (int kern = K_SLM; kern <= K_X_BF16X3; ++kern) {
            q.memcpy(d.st, in.S0.data(), in.S0.size() * 4);
            q.memset(d.out, 0xFF, size_t(M) * H_v * S * 4).wait();   // NaN fill: catches unwritten rows
            launch(q, kern, d.Q, d.K, d.V, d.g, d.beta, d.st, d.out, M, H_k, H_v, hv_off, hf).wait();
            std::vector<float> o(size_t(M) * H_v * S), s(in.S0.size());
            q.memcpy(o.data(), d.out, o.size() * 4);
            q.memcpy(s.data(), d.st, s.size() * 4).wait();
            if (kern == K_SLM) { o_ref = o; s_ref = s; }
            rows.push_back({cfg, kern, cmp(o, o_ref), cmp(s, s_ref), cmp(o, o64), cmp(s, s64)});
        }
        dev_free(q, d);
    }
}

// 30-layer equivalent latency: 30 distinct layer buffer sets, launched back to back (as in a prefill).
void run_bw(sycl::queue& q) {
    // DRAM floor: Q,K (M*16*128*4 each) + V + out (M*H_v*128*4 each) + state in/out, 30 layers. Buffers hold random bits:
    // zero / untouched buffers compress on this card and read ~2x faster than real data.
    {
        const size_t n = size_t(64) << 20;   // 256 MiB of floats
        uint32_t* a = sycl::malloc_device<uint32_t>(n, q);
        uint32_t* b = sycl::malloc_device<uint32_t>(n, q);
        float* sink = sycl::malloc_device<float>(1 << 20, q);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { uint32_t x = uint32_t(i[0]) * 2654435761u; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; a[i] = x; b[i] = x ^ 0x5bd1e995u; }).wait();
        auto t_of = [](const sycl::event& e) { return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()); };
        double best_cp = 1e30, best_rd = 1e30;
        for (int r = 0; r < 5; ++r) {
            best_cp = std::min(best_cp, t_of(q.memcpy(b, a, n * 4)));
            sycl::event e = q.parallel_for(sycl::nd_range<1>(n / 16, 256), [=](sycl::nd_item<1> it) {
                const size_t gid = it.get_global_id(0); uint32_t acc = 0;
                #pragma unroll
                for (int k = 0; k < 16; ++k) acc ^= a[gid + k * (n / 16)];
                if (acc == 0x12345678u) sink[gid & 1023] = 1.0f; });
            e.wait(); best_rd = std::min(best_rd, t_of(e));
        }
        const double cp = 2.0 * n * 4 / best_cp, rd = 1.0 * n * 4 / best_rd;
        const double io = 2048.0 * (2 * 16 + 2 * 32) * 128 * 4 + 2.0 * 32 * 128 * 128 * 4;   // P2048, H_v=32
        std::printf("DRAM (random data): copy %.0f GB/s, read %.0f GB/s -> P2048 H_v=32 fp32 I/O floor %.2f ms (30 layers, at read rate)\n",
                    cp, rd, 30.0 * io / rd * 1e-6);
        sycl::free(a, q); sycl::free(b, q); sycl::free(sink, q);
    }
}

void run_perf(sycl::queue& q) {
    constexpr int NL = 30;
    const int H_k = 16;
    const int Ms[] = {256, 512, 1024, 2048};
    const int Hvs[] = {32, 16, 8};
    std::printf("\n== 30-layer latency on Card 5 (30 distinct layer buffers, ms; best of 5 sweeps) ==\n");
    std::printf("%-6s %-5s", "M", "H_v");
    const int kerns[] = {K_SLM, K_ESIMD, K_X_F16, K_X_F16X3, K_X_BF16, K_X_BF16X3};
    for (int k : kerns) std::printf(" %16s", kname(k));
    std::printf("  speedup(fp16x3 vs SLM / vs ESIMD)\n");
    for (int H_v : Hvs) {
        const int Mmax = 2048;
        Inputs in = make_inputs(Mmax, H_k, H_v, H_v == 32 ? 0 : H_v, 2, -0.5f, -5e-4f, 99);
        std::vector<DevSet> ds(NL);
        for (int l = 0; l < NL; ++l) {
            ds[l] = dev_alloc(q, Mmax, H_k, H_v);
            q.memcpy(ds[l].Q, in.Q.data(), in.Q.size() * 4);
            q.memcpy(ds[l].K, in.K.data(), in.K.size() * 4);
            q.memcpy(ds[l].V, in.V.data(), in.V.size() * 4);
            q.memcpy(ds[l].g, in.g.data(), in.g.size() * 4);
            q.memcpy(ds[l].beta, in.beta.data(), in.beta.size() * 4);
            q.memcpy(ds[l].st, in.S0.data(), in.S0.size() * 4);
        }
        q.wait();
        for (int M : Ms) {
            std::printf("%-6d %-5d", M, H_v);
            double t[8] = {};
            for (int k : kerns) {
                double best = 1e30;
                for (int rep = 0; rep < 6; ++rep) {
                    std::vector<sycl::event> ev;
                    for (int l = 0; l < NL; ++l)
                        ev.push_back(launch(q, k, ds[l].Q, ds[l].K, ds[l].V, ds[l].g, ds[l].beta, ds[l].st, ds[l].out,
                                            M, H_k, H_v, H_v == 32 ? 0 : H_v, 2));
                    q.wait();
                    if (rep == 0) continue;  // warm-up (JIT-free AOT, but first-touch / clocks)
                    const double t0 = double(ev.front().get_profiling_info<sycl::info::event_profiling::command_start>());
                    const double t1 = double(ev.back().get_profiling_info<sycl::info::event_profiling::command_end>());
                    best = std::min(best, (t1 - t0) * 1e-6);
                    // keep states bounded between sweeps
                    for (int l = 0; l < NL; ++l) q.memcpy(ds[l].st, in.S0.data(), in.S0.size() * 4);
                    q.wait();
                }
                t[k] = best;
                std::printf(" %16.3f", best);
            }
            std::printf("  %5.2fx / %5.2fx\n", t[K_SLM] / t[K_X_F16X3], t[K_ESIMD] / t[K_X_F16X3]);
        }
        for (auto& d : ds) dev_free(q, d);
    }
    run_bw(q);
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    sycl::device dev{sycl::gpu_selector_v};
    sycl::context ctx{dev};
    sycl::queue q{ctx, dev, sycl::property_list{sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}}};
    std::printf("Device: %s (%u EUs)\n", dev.get_info<sycl::info::device::name>().c_str(),
                dev.get_info<sycl::info::device::max_compute_units>());

    if (mode == "bw") { run_bw(q); return 0; }
    if (mode == "acc" || mode == "all") {
        std::vector<AccRow> rows;
        run_accuracy(q, rows);
        std::printf("\n== Accuracy (out / final ssm_state) vs SLM-ref GPU FP32 and vs FP64 CPU truth ==\n");
        std::printf("%-34s %-17s | %9s %9s %10s | %9s %9s %10s | %9s %9s | %9s %9s\n", "config", "kernel",
                    "o.maxabs", "o.relL2", "o.cos-1", "s.maxabs", "s.relL2", "s.cos-1", "o64.max", "o64.rL2", "s64.max", "s64.rL2");
        for (const auto& r : rows) {
            std::printf("%-34s %-17s | %9.2e %9.2e %10.2e | %9.2e %9.2e %10.2e | %9.2e %9.2e | %9.2e %9.2e%s\n",
                        r.cfg.c_str(), kname(r.kern), r.o_ref.max_abs, r.o_ref.rel_l2, r.o_ref.cosine - 1.0,
                        r.s_ref.max_abs, r.s_ref.rel_l2, r.s_ref.cosine - 1.0, r.o_64.max_abs, r.o_64.rel_l2,
                        r.s_64.max_abs, r.s_64.rel_l2, (r.o_ref.finite && r.s_ref.finite) ? "" : "  NON-FINITE!");
        }
        std::printf("\n== Worst case per kernel over all %zu configs ==\n", rows.size() / 6);
        std::printf("%-17s | %9s %9s %10s | %9s %9s %10s | %9s %9s | %9s %9s\n", "kernel", "o.maxabs", "o.relL2", "o.cos-1",
                    "s.maxabs", "s.relL2", "s.cos-1", "o64.max", "o64.rL2", "s64.max", "s64.rL2");
        for (int k = K_SLM; k <= K_X_BF16X3; ++k) {
            Err a, b, c, d; bool fin = true;
            a.cosine = b.cosine = 1;
            for (const auto& r : rows) if (r.kern == k) {
                a.max_abs = std::max(a.max_abs, r.o_ref.max_abs); a.rel_l2 = std::max(a.rel_l2, r.o_ref.rel_l2); a.cosine = std::min(a.cosine, r.o_ref.cosine);
                b.max_abs = std::max(b.max_abs, r.s_ref.max_abs); b.rel_l2 = std::max(b.rel_l2, r.s_ref.rel_l2); b.cosine = std::min(b.cosine, r.s_ref.cosine);
                c.max_abs = std::max(c.max_abs, r.o_64.max_abs); c.rel_l2 = std::max(c.rel_l2, r.o_64.rel_l2);
                d.max_abs = std::max(d.max_abs, r.s_64.max_abs); d.rel_l2 = std::max(d.rel_l2, r.s_64.rel_l2);
                fin = fin && r.o_ref.finite && r.s_ref.finite;
            }
            std::printf("%-17s | %9.2e %9.2e %10.2e | %9.2e %9.2e %10.2e | %9.2e %9.2e | %9.2e %9.2e%s\n", kname(k),
                        a.max_abs, a.rel_l2, a.cosine - 1.0, b.max_abs, b.rel_l2, b.cosine - 1.0,
                        c.max_abs, c.rel_l2, d.max_abs, d.rel_l2, fin ? "" : "  NON-FINITE!");
        }
    }
    if (mode == "perf" || mode == "all") run_perf(q);

    // env gate check
    {
        const bool on = b70::env_flag("B70_GDN_XMX", true);
        std::printf("\nB70_GDN_XMX=%s -> try_launch_gdn_xmx_prefill_128 would %s\n", on ? "1" : "0", on ? "launch" : "return false");
    }
    return 0;
}
