// Wave-30F Track A (#638), Card 4 only: the DSpark drafter's 0-ULP kernels, against the kernels they replace.
//
//   mxfp4   routed-hit gate/up/SwiGLU and down on ESIMD vs the byte-gather kernels: every code, e = 0..127, clamped rows
//   q8_0    fc [15360 -> 5120], wo_b, sh_down, wq_b and wo_a, M = 1..8, vs one-row reference kernels in GemvMRKernel's
//           operation order (written out here; xe2_gemv.hpp costs minutes of AOT); wkv [5120 -> 512] must be refused
//   attend  ring read in place vs the copied window, over the ring's wrap
//   wqb     Q8_0_P wq_b + RoPE fused vs the two launches
//
// Any argument "bench" adds cold-DRAM ABBA timings. Results compare as raw bits, canaries included.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::printf("W30F_DSV41_DSPARK_FAST_SKIPPED (B70_XE_LPG or host-only)\n");
    return 0;
}
#else
#include "deepseek41_dspark_core.hpp"
#include "xe2_dsv41_lossless_q8_0.hpp"
#ifdef W30F_WQB
#include "deepseek41_unsloth_bal_decode.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
namespace mx = b70::dsv41_mxfp4;
namespace ds = b70::dsv41_dspark;
namespace q8 = b70::dsv41_lossless_q8_0;
using Plan = b70::dsv41_ep::Dsv41Ep6GpuRankPlan36;

sycl::queue q;
int fails = 0, cases = 0;
uint64_t total_diff = 0;
std::vector<void*> mem;

uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(uint32_t i, uint32_t seed) {
    const uint32_t r = mix(i * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}
template <class T> T* dev(size_t n) {
    T* p = sycl::aligned_alloc_device<T>(64, n, q);
    if (!p) throw std::bad_alloc();
    mem.push_back(p);
    return p;
}
template <class T> T* up(const std::vector<T>& h) {
    T* p = dev<T>(h.size());
    q.memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw();
    return p;
}
std::vector<uint32_t> bits(const void* p, size_t words) {
    q.wait_and_throw();
    std::vector<uint32_t> h(words);
    q.memcpy(h.data(), p, words * 4).wait_and_throw();
    return h;
}
void check(const std::string& what, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, bool ok = true) {
    uint64_t d = 0;
    size_t words = 0;
    for (size_t i = 0; i < a.size(); ++i) d += uint64_t(std::popcount(a[i] ^ b[i])), words += a[i] != b[i];
    ++cases;
    total_diff += d;
    if (d || !ok) {
        ++fails;
        std::printf("FAIL %s: launched=%d diff_bits=%llu in %zu of %zu words\n", what.c_str(), int(ok),
                    (unsigned long long)d, words, a.size());
    }
}

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
struct ColdRead : Props {   // reads 96 MiB and writes nothing, so no dirty line is billed to the next kernel
    const uint32_t* x;
    uint32_t* sink;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        uint32_t s = 0;
        for (size_t i = it.get_global_linear_id() * 16; i < n; i += it.get_global_range(0) * 16) s += x[i];
        if (s == 0xFFFFFFFFu) *sink = s;
    }
};
constexpr size_t kFlush = 24u << 20;
uint32_t *flush_buf = nullptr, *flush_sink = nullptr;
void cold() { q.parallel_for(sycl::nd_range<1>{16384, 256}, ColdRead{{}, flush_buf, flush_sink, kFlush}); }

// Device time from the first kernel's start to the last one's end, between two barriers; medians of an ABBA series.
double span(const std::function<void()>& f, bool is_cold) {
    if (is_cold) cold();
    auto a = q.ext_oneapi_submit_barrier();
    f();
    auto b = q.ext_oneapi_submit_barrier();
    q.wait_and_throw();
    return double(b.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  a.get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-3;
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
void abba(const std::string& what, const std::function<void()>& a, const std::function<void()>& b, bool is_cold = true) {
    std::vector<double> ta, tb;
    for (int i = 0; i < 42; ++i) {
        const bool ab = (i % 4 == 0) || (i % 4 == 3);
        const double x = span(ab ? a : b, is_cold), y = span(ab ? b : a, is_cold);
        if (i >= 2) ta.push_back(ab ? x : y), tb.push_back(ab ? y : x);
    }
    const double ma = median(ta), mb = median(tb);
    std::printf("BENCH %-46s base %8.1f us  new %8.1f us  %.3fx\n", what.c_str(), ma, mb, ma / mb);
}

// ---- MXFP4 routed hits ----------------------------------------------------------------------------------------------
constexpr int E = 5120, FF = 2304, X = 22, MM = 5, HITS = 15;
struct Moe {
    size_t gb = size_t(FF) * mx::row_bytes(E), db = size_t(E) * mx::row_bytes(FF);
    uint8_t *gate, *upw, *down;
    float *x, *act[2], *out[2];
    Plan* plan;
    static std::vector<uint8_t> bank(size_t bytes, uint32_t seed, bool wide) {
        std::vector<uint8_t> h(bytes);
        for (size_t i = 0; i < bytes; ++i) h[i] = uint8_t(mix(uint32_t(i) ^ seed) >> 8);
        for (size_t b = 0; b < bytes / 17; ++b) {
            const uint32_t r = mix(uint32_t(b) * 7u ^ seed);
            h[b * 17] = uint8_t(118 + r % 8);                                     // about the published range
            if (wide && r % 97 == 0) {
                static constexpr uint8_t kEdge[6] = {240, 241, 242, 243, 253, 254};
                h[b * 17] = (b % 31 == 0) ? kEdge[(b / 31) % 6] : uint8_t((r >> 8) % 128);
            }
        }
        return h;
    }
    Moe() {
        gate = up(bank(X * gb, 1, true));
        upw = up(bank(X * gb, 2, true));
        down = up(bank(X * db, 3, true));
        std::vector<float> h(size_t(MM) * E);
        for (size_t i = 0; i < h.size(); ++i) h[i] = uni(uint32_t(i), 5) * (i / E == 1 ? 12.f : 0.7f);   // row 1 clamps
        x = up(h);
        for (int v = 0; v < 2; ++v) act[v] = dev<float>(size_t(HITS + 1) * FF), out[v] = dev<float>(size_t(HITS + 1) * E);
        plan = dev<Plan>(1);
    }
    void set(int n) {
        Plan p{};
        p.n_hits = n;
        for (int i = 0; i < b70::dsv41_ep::kGpuRouteMaxSlots; ++i) {
            p.hit_expert[i] = uint16_t((i * 7 + 3) % X);
            p.hit_tok[i] = uint16_t((i * 3 + 1) % MM);
            p.hit_weight[i] = 0.1f + 0.07f * float(i);
        }
        q.memcpy(plan, &p, sizeof p).wait_and_throw();
    }
    void gu(float* a, bool fast) const {
        mx::launch_mxfp4_routed_hits_gate_up_clamp_gpu_plan(q, gate, gb, upw, gb, x, a, plan, HITS, X, FF, E, MM, 10.f, fast);
    }
    void dn(const float* a, float* o, bool fast) const {
        mx::launch_mxfp4_routed_hits_down_scale_gpu_plan(q, down, db, a, o, plan, HITS, X, E, FF, fast);
    }
};
void test_mxfp4(bool bench) {
    Moe m;
    for (int n : {0, 1, 2, 3, 5, 9, 15}) {
        m.set(n);
        for (int v = 0; v < 2; ++v) {
            q.fill(m.act[v], -7.25f, size_t(HITS + 1) * FF);
            q.fill(m.out[v], -7.25f, size_t(HITS + 1) * E);
            m.gu(m.act[v], v == 1);
            m.dn(m.act[0], m.out[v], v == 1);
        }
        check("mxfp4 gate_up n=" + std::to_string(n), bits(m.act[0], size_t(HITS + 1) * FF), bits(m.act[1], size_t(HITS + 1) * FF));
        check("mxfp4 down n=" + std::to_string(n), bits(m.out[0], size_t(HITS + 1) * E), bits(m.out[1], size_t(HITS + 1) * E));
    }
    if (!bench) return;
    for (int n : {0, 1, 3, 5, 15}) {
        m.set(n);
        const std::string t = " n_hits=" + std::to_string(n);
        abba("mxfp4 gate_up" + t, [&] { m.gu(m.act[0], false); }, [&] { m.gu(m.act[1], true); });
        abba("mxfp4 down" + t, [&] { m.dn(m.act[0], m.out[0], false); }, [&] { m.dn(m.act[0], m.out[1], true); });
#ifdef W30F_ARMS
        const auto arm_gu = [&]<int R>(int wave) {
            abba("  arm gu R=" + std::to_string(R) + " wave=" + std::to_string(wave) + t, [&] { m.gu(m.act[0], false); }, [&] {
                mx::detail::launch_hits_fast<2, R>(q, {{m.gate, m.upw}, {m.gb, m.gb}, m.x, m.act[1], m.plan, FF, E, 0,
                                                       mx::row_bytes(E), 10.f}, HITS, wave); });
        };
        const auto arm_dn = [&]<int R>(int wave) {
            abba("  arm dn R=" + std::to_string(R) + " wave=" + std::to_string(wave) + t, [&] { m.dn(m.act[0], m.out[0], false); }, [&] {
                mx::detail::launch_hits_fast<1, R>(q, {{m.down}, {m.db}, m.act[0], m.out[1], m.plan, E, FF, 0,
                                                       mx::row_bytes(FF), 0.f}, HITS, wave); });
        };
        if (n == 1 || n == 3 || n == 5)
            for (int wave : {2048, 4096, 1 << 20}) {
                arm_gu.template operator()<1>(wave); arm_gu.template operator()<2>(wave); arm_gu.template operator()<4>(wave);
                arm_dn.template operator()<2>(wave); arm_dn.template operator()<4>(wave);
            }
#endif
    }
}

// ---- raw GGUF Q8_0 --------------------------------------------------------------------------------------------------
// GemvMRKernel<GGML_Q8_0>'s row, one token: lane l owns k = 32 b + 2 l, 2 l + 1, blocks in increasing order.
struct RefMr : Props {
    const uint8_t* w; const float* x; float* y; int N, K, M;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), id = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
        const int n = id % N, m = id / N;
        if (m >= M) return;
        float acc = 0.f;
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t* blk = w + size_t(n) * size_t(K / 32 * 34) + size_t(b) * 34;
            const float d = b70::f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const auto* c = reinterpret_cast<const int8_t*>(blk + 2 + lane * 2);
            const float* xb = x + size_t(m) * K + b * 32 + lane * 2;
            acc = b70::mac(acc, d, float(c[0]) * xb[0] + float(c[1]) * xb[1]);
        }
        const float t = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[size_t(m) * N + n] = t + 0.0f;
    }
};
// launch_gemv_kpar_typed<GGML_Q8_0, 8, 1>: one row per work-group, sub-group s owns blocks s, s + 8, ...
struct RefKpar : Props {
    const uint8_t* w; const float* x; float* y; int N, K;
    sycl::local_accessor<float, 1> part;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), s = sg.get_group_linear_id(), id = it.get_group(0), n = id % N, m = id / N;
        float acc = 0.f;
        for (int b = s; b < K / 32; b += 8) {
            const uint8_t* blk = w + size_t(n) * size_t(K / 32 * 34) + size_t(b) * 34;
            const float d = b70::f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
            const auto* c = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + size_t(m) * K + b * 32 + lane;
            acc = b70::mac(acc, d, float(c[lane]) * xb[0] + float(c[lane + 16]) * xb[16]);
        }
        const float p = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) part[s] = p;
        it.barrier(sycl::access::fence_space::local_space);
        if (s) return;
        const float t = sycl::reduce_over_group(sg, lane < 8 ? part[lane] : 0.0f, sycl::plus<float>());
        if (lane == 0) y[size_t(m) * N + n] = t + 0.0f;
    }
};
void ref_mr(const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    q.parallel_for(sycl::nd_range<1>{size_t(M) * N * 16, 128}, RefMr{{}, w, x, y, N, K, M});
}
void ref_kpar(const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(8, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * N * 128, 128}, RefKpar{{}, w, x, y, N, K, part});
    });
}
uint8_t* q8_weights(int N, int K, uint32_t seed) {
    std::vector<uint8_t> h(size_t(N) * size_t(K / 32 * 34));
    for (size_t i = 0; i < h.size(); ++i) h[i] = uint8_t(mix(uint32_t(i) ^ seed) >> 8);
    for (size_t b = 0; b < h.size() / 34; ++b) {
        const uint16_t d = uint16_t(0x0800 + mix(uint32_t(b) ^ seed) % 0x0A00);   // 1e-4 .. 1e-3, some FP16 denormal-near
        std::memcpy(&h[b * 34], &d, 2);
    }
    return up(h);
}
void test_q8(bool bench) {
    struct Shape { const char* name; int N, K; } shapes[] = {
        {"fc", q8::detail::nfc, q8::detail::kfc}, {"wo_b", q8::detail::no_b, q8::detail::ko_b},
        {"sh_down", q8::detail::nsh, q8::detail::ksh}, {"wq_b", q8::detail::nq_b, q8::detail::kq_b},
        {"wkv", q8::detail::nkv, q8::detail::kqkv}};
    for (const Shape& s : shapes) {
        const bool kv = s.N == q8::detail::nkv;
        const uint8_t* w = q8_weights(s.N, s.K, uint32_t(s.K));
        std::vector<float> h(size_t(8) * s.K);
        for (size_t i = 0; i < h.size(); ++i) h[i] = uni(uint32_t(i), 11) * 3.f;
        const float* x = up(h);
        const size_t n = size_t(9) * s.N;
        float *a = dev<float>(n), *b = dev<float>(n);
        const auto run = [&](int M, int R) {
            return q8::try_launch_dsv41_lossless_multirow_q8_0(q, w, x, b, M, s.N, s.K, R);
        };
        for (int M = 1; M <= 8; ++M) {
            q.fill(a, -7.25f, n);
            q.fill(b, -7.25f, n);
            kv ? ref_kpar(w, x, a, M, s.N, s.K) : ref_mr(w, x, a, M, s.N, s.K);
            const bool ok = run(M, 0);
            if (!kv) {
                check(std::string(s.name) + " M=" + std::to_string(M), bits(a, n), bits(b, n), ok);
                continue;
            }
            // wkv: the launcher must refuse the shape, because the multi-row order gives other bits than the live kernel.
            check("wkv refused M=" + std::to_string(M), {}, {}, !ok);
            ref_mr(w, x, b, M, s.N, s.K);
            const auto u = bits(a, n), v = bits(b, n);
            size_t d = 0;
            for (size_t i = 0; i < n; ++i) d += u[i] != v[i];
            check("wkv orders differ M=" + std::to_string(M), {}, {}, d != 0);
            if (M == 5) std::printf("INFO wkv M=5: multi-row order differs from the live kpar order in %zu of %d words\n", d, 5 * s.N);
        }
        if (!bench) continue;
        if (s.N == s.K / 3 || s.K == q8::detail::ko_b) {
            // launch_gemm runs GemvMRKernel with two rows per sub-group below M = 5, one from M = 5; same work shape here.
            // wo_b already runs the two-row kernel.
            for (int M = 1; M <= 6; ++M) {
                const int R = s.K == q8::detail::ko_b || M < 5 ? 2 : 1;
                abba(std::string(s.name) + " M=" + std::to_string(M) + " vs R=" + std::to_string(R),
                     [&] { (void)run(M, R); }, [&] { (void)run(M, 0); });
#ifdef W30F_ARMS
                const auto arm = [&]<int m, int r, int wg>() {
                    if (m != M) return;
                    abba("  arm r=" + std::to_string(r) + " wg=" + std::to_string(wg), [&] { (void)run(M, R); }, [&] {
                        q8::detail::submit_w22k_slm<0, m, r, wg>(q, {w, nullptr, x, b, nullptr, s.N, s.K, s.K, s.N, 0.f}); });
                };
                arm.template operator()<1, 2, 16>(); arm.template operator()<2, 2, 16>(); arm.template operator()<3, 2, 16>();
                arm.template operator()<4, 2, 16>(); arm.template operator()<5, 2, 16>(); arm.template operator()<5, 1, 32>();
                arm.template operator()<5, 2, 32>(); arm.template operator()<6, 2, 16>();
#endif
            }
        }
    }
    {   // wo_a: group g is [4096 -> 1024] on columns g * 4096 of x
        const uint8_t* w = q8_weights(q8::detail::woa_y_pitch, q8::detail::woa_k, 78);
        std::vector<float> h(size_t(8) * q8::detail::woa_x_pitch);
        for (size_t i = 0; i < h.size(); ++i) h[i] = uni(uint32_t(i), 13);
        const float* x = up(h);
        const size_t n = size_t(9) * q8::detail::woa_y_pitch;
        float *a = dev<float>(n), *b = dev<float>(n);
        for (int M = 1; M <= 8; ++M) {
            q.fill(a, -7.25f, n);
            q.fill(b, -7.25f, n);
            for (int m = 0; m < M; ++m)
                for (int g = 0; g < q8::detail::groups; ++g)
                    ref_mr(w + size_t(g) * q8::detail::woa_n * q8::detail::row_bytes(q8::detail::woa_k),
                           x + size_t(m) * q8::detail::woa_x_pitch + g * q8::detail::woa_k,
                           a + size_t(m) * q8::detail::woa_y_pitch + g * q8::detail::woa_n, 1, q8::detail::woa_n, q8::detail::woa_k);
            const bool ok = q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, x, b, M);
            check("wo_a M=" + std::to_string(M), bits(a, n), bits(b, n), ok);
        }
        if (bench)
            abba("wo_a M=5 vs one-launch R=2", [&] {
                using Kn = q8::detail::Dsv41LosslessQ8WoA1LaunchKernel<5>;
                q.parallel_for(sycl::nd_range<1>(size_t(q8::detail::woa_y_pitch / Kn::R) * 16, 128), Kn{w, x, a}); },
                [&] { (void)q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, x, b, 5); });
    }
#ifdef W30F_ARMS
    {   // wo_a, dual qkv at M = 5
        const uint8_t* w = q8_weights(q8::detail::woa_y_pitch, q8::detail::woa_k, 77);
        std::vector<float> h(size_t(5) * q8::detail::woa_x_pitch);
        for (size_t i = 0; i < h.size(); ++i) h[i] = uni(uint32_t(i), 12);
        const float* x = up(h);
        const size_t n = size_t(5) * q8::detail::woa_y_pitch;
        float *a = dev<float>(n), *b = dev<float>(n);
        const auto base = [&] { (void)q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, x, a, 5); };
        const auto arm = [&]<int r, int wg>() {
            const auto f = [&] { q8::detail::submit_w22k_slm<3, 5, r, wg>(q, {w, nullptr, x, b, nullptr, q8::detail::woa_y_pitch,
                q8::detail::woa_k, q8::detail::woa_x_pitch, q8::detail::woa_y_pitch, 0.f}); };
            base(); f();
            check("woa M=5 arm", bits(a, n), bits(b, n));
            abba("woa M=5 r=" + std::to_string(r) + " wg=" + std::to_string(wg), base, f);
        };
        arm.template operator()<2, 32>(); arm.template operator()<4, 32>();
        const uint8_t *wa = q8_weights(q8::detail::nq, q8::detail::kqkv, 5), *wk = q8_weights(q8::detail::nkv, q8::detail::kqkv, 6);
        const auto dual = [&] { (void)q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, wa, wk, x, a, a + 8192, 5); };
        const auto dual_new = [&] { q8::detail::submit_w22k_slm<1, 5, 1, 32>(q, {wa, wk, x, b, b + 8192, q8::detail::nq,
            q8::detail::kqkv, q8::detail::kqkv, q8::detail::nq, 0.f}); };
        dual(); dual_new();
        check("dual M=5 arm", bits(a, 8192 + 2560), bits(b, 8192 + 2560));
        abba("dual qkv M=5 r=1 wg=32", dual, dual_new);
    }
#endif
}

// ---- block attention ------------------------------------------------------------------------------------------------
void test_attend(bool bench) {
    constexpr int D = ds::kHeadDim, S = ds::kSwa;
    std::vector<float> hq(size_t(5) * ds::kQDim), hk(size_t(5) * D), hs(ds::kHeads);
    std::vector<sycl::half> hr(size_t(S) * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = uni(uint32_t(i), 21);
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = uni(uint32_t(i), 22);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = uni(uint32_t(i), 23) * 2.f;
    for (size_t i = 0; i < hr.size(); ++i) hr[i] = sycl::half(uni(uint32_t(i), 24));
    const float *query = up(hq), *kv = up(hk), *sinks = up(hs);
    const auto* ring = up(hr);
    auto* scratch = dev<sycl::half>(size_t(S + 5) * D);
    const size_t n = size_t(6) * ds::kQDim;
    float *a = dev<float>(n), *b = dev<float>(n);
    const auto run = [&](float* o, int pos, int B, bool fuse, bool direct) {
        ds::attend_dspark_block(q, ring, query, kv, sinks, pos, B, scratch, o, fuse, direct);
    };
    for (int B = 1; B <= 5; ++B)
        for (int pos : {0, 1, 5, 64, 123, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 255, 256, 257, 1024, 65531}) {
            if (B != 5 && pos % 5) continue;
            q.fill(a, -7.25f, n);
            q.fill(b, -7.25f, n);
            q.fill(scratch, sycl::half(3.f), size_t(S + 5) * D);
            run(b, pos, B, pos % 3 != 0, true);
            const auto clean = bits(scratch, size_t(S + 5) * D / 2);
            const uint32_t three = std::bit_cast<uint32_t>(std::array<sycl::half, 2>{sycl::half(3.f), sycl::half(3.f)});
            run(a, pos, B, pos % 3 != 0, false);
            check("attend pos=" + std::to_string(pos) + " B=" + std::to_string(B), bits(a, n), bits(b, n),
                  std::all_of(clean.begin(), clean.end(), [&](uint32_t v) { return v == three; }));
        }
    if (bench)
        for (int pos : {64, 131, 1024})
            abba("attend B=5 pos=" + std::to_string(pos), [&] { run(a, pos, 5, true, false); }, [&] { run(b, pos, 5, true, true); });
}

#ifdef W30F_WQB
void test_wqb(bool bench) {
    namespace bal = b70::dsv41_unsloth_bal;
    constexpr int N = bal::kQDim, K = bal::kQLora, M = 5;
    std::vector<uint8_t> h(bal::detail::q8p_plane_bytes(N, K));
    for (size_t i = 0; i < size_t(N) * K; ++i) h[i] = uint8_t(mix(uint32_t(i)) >> 8);
    for (size_t i = size_t(N) * K; i + 1 < h.size(); i += 2) {
        const uint16_t d = uint16_t(0x0800 + mix(uint32_t(i)) % 0x0A00);
        std::memcpy(&h[i], &d, 2);
    }
    const uint8_t* w = up(h);
    std::vector<float> hx(size_t(M) * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = uni(uint32_t(i), 31) * 2.f;
    const float* x = up(hx);
    const size_t n = size_t(M + 1) * N;
    float *a = dev<float>(n), *b = dev<float>(n), *cs = dev<float>(size_t(8) * 64);
    const auto base = [&](int pos) {
        b70::q8p_dpas::launch_q8p_dpas_slice<8, 1, 20, false>(q, w, reinterpret_cast<const uint32_t*>(w + size_t(N) * K), x, a, N, K, M,
                                                              nullptr, false);
        b70::dsv41_attn::rope_last64_inplace_f32(q, a, pos, nullptr, M, ds::kHeads, ds::kHeadDim, 0, true);
    };
    const auto tile = [&] {
        q.parallel_for(bal::detail::tile_range<20>(size_t(N / 16)),
                       bal::detail::EsimdQ8PWqbRopeKernel<8, 20>{{}, w, x, b, cs, N, K, M});
    };
    for (int pos : {0, 7, 127, 1024, 100000}) {
        q.fill(a, -7.25f, n);
        q.fill(b, -7.25f, n);
        base(pos);
        const bool ok = bal::try_launch_rope_cs_table(q, cs, pos, M, 0);
        tile();
        check("wqb_rope pos=" + std::to_string(pos), bits(a, n), bits(b, n), ok);
    }
    if (!bench) return;
    abba("wqb+rope, table each stage", [&] { base(1024); }, [&] { (void)bal::try_launch_rope_cs_table(q, cs, 1024, M, 0); tile(); });
    abba("wqb+rope, table made once", [&] { base(1024); }, tile);
    abba("3x wqb+rope, one table", [&] { for (int i = 0; i < 3; ++i) base(1024); },
         [&] { (void)bal::try_launch_rope_cs_table(q, cs, 1024, M, 0); for (int i = 0; i < 3; ++i) tile(); });
}
#endif
}  // namespace

int main(int argc, char** argv) try {
    bool bench = false;
    std::string only;
    for (int i = 1; i < argc; ++i) (std::string(argv[i]) == "bench") ? void(bench = true) : void(only = argv[i]);
    q = sycl::queue(sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    flush_buf = dev<uint32_t>(kFlush);
    flush_sink = dev<uint32_t>(1);
    q.fill(flush_buf, 1u, kFlush).wait_and_throw();
    const auto on = [&](const char* s) { return only.empty() || only == s; };
    if (on("mxfp4")) test_mxfp4(bench);
    if (on("q8")) test_q8(bench);
    if (on("attend")) test_attend(bench);
#ifdef W30F_WQB
    if (on("wqb")) test_wqb(bench);
#endif
    q.wait_and_throw();
    for (void* p : mem) sycl::free(p, q);
    std::printf("W30F_DSV41_DSPARK_FAST %s cases=%d fails=%d diff_bits=%llu\n", (fails || cases == 0) ? "FAIL" : "PASS",
                cases, fails, (unsigned long long)total_diff);
    return (fails || cases == 0) ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("EXCEPTION %s\n", e.what());
    return 2;
}
#endif
