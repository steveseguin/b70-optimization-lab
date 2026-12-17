// Wave-21T Track B. Local Q8_0 oracles plus lossless Unsloth routed-hit gates.
// xe2_gemv.hpp is deliberately absent: RawGemvQ8 below is the independent baseline.
#include "xe2_dsv41_lossless_q8_0.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_lossless_hits_mr.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace q8 = b70::dsv41_lossless_q8_0;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
constexpr std::array ms{1, 2, 4, 6, 8};
#ifndef B70_SHARED_HOST_ONLY
uint64_t max_ulp_diff = 0;
#endif

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

Bytes q8_weights(int rows, int K, std::mt19937& rng) {
    Bytes w(q8::detail::weight_bytes(rows, K));
    for (size_t b = 0; b < w.size(); b += 34) {
        const uint16_t d = uint16_t(0x1800 + (rng() & 0x7ff));
        std::memcpy(w.data() + b, &d, sizeof(d));
        for (int i = 2; i < 34; ++i) w[b + i] = uint8_t(rng());
    }
    return w;
}

Floats inputs(int pattern, int K, std::mt19937& rng) {
    Floats x(8 * K);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        if (pattern == 0) x[i] = dist(rng);
        else if (pattern == 1) x[i] = -std::abs(dist(rng));
        else if (pattern == 2) x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu));
        else x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i & 3];
    }
    return x;
}

#ifndef B70_SHARED_HOST_ONLY
void compare(const Floats& ref, const Floats& got, const char* family, int M, int pattern) {
    require(ref.size() == got.size(), "comparison size");
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
        size_t bad = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const uint32_t a = std::bit_cast<uint32_t>(ref[i]), b = std::bit_cast<uint32_t>(got[i]);
            if (a != b && ++bad == 1)
                std::fprintf(stderr, "%s M=%d pattern=%d i=%zu ref=%08x got=%08x ref_f=%a got_f=%a\n",
                             family, M, pattern, i, a, b, ref[i], got[i]);
        }
        max_ulp_diff = std::max<uint64_t>(max_ulp_diff, bad);
        std::fprintf(stderr, "failing_floats=%zu max_ulp_diff=%llu\n", bad,
                     static_cast<unsigned long long>(max_ulp_diff));
        throw std::runtime_error("0-ULP parity failed");
    }
}
#endif

#ifdef B70_SHARED_HOST_ONLY
float reference_lane(const uint8_t* w, const float* x, int K, int lane) {
    float acc = 0.0f;
    for (int b = 0; b < K / 32; ++b) {
        const uint8_t* blk = w + size_t(b) * 34;
        const float d = b70::f16_bits_to_f32(q8::detail::rd_u16(blk));
        const uint16_t q = q8::detail::rd_u16(blk + 2 + lane * 2);
        const float w0 = float(int8_t(q & 255u)), w1 = float(int8_t(q >> 8));
        acc = b70::mac(acc, d, w0 * x[b * 32 + lane * 2] + w1 * x[b * 32 + lane * 2 + 1]);
    }
    return acc;
}

template<int M, int R>
size_t check_rows(const Bytes& w, const Floats& x, int K) {
    const size_t rb = q8::detail::row_bytes(K);
    for (int lane = 0; lane < 16; ++lane) {
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = w.data() + r * rb;
        float acc[R][M]{};
        q8::detail::accumulate_rows(rows, x.data(), K, lane, acc);
        for (int r = 0; r < R; ++r) for (int m = 0; m < M; ++m) {
            const float ref = reference_lane(rows[r], x.data() + m * K, K, lane);
            require(std::memcmp(&ref, &acc[r][m], sizeof(float)) == 0, "CPU Q8_0 lane mismatch");
        }
    }
    return 16 * R * M;
}

template<int R, int M = 1>
size_t check_m(const Bytes& w, const Floats& x, int K) {
    size_t n = check_rows<M, R>(w, x, K);
    if constexpr (M < 8) n += check_m<R, M + 1>(w, x, K);
    return n;
}

void cpu_tests() {
    std::mt19937 rng(0x21c8);
    size_t checked = 0;
    for (int K : {q8::detail::kq_b, q8::detail::ksh, q8::detail::woa_k,
                  q8::detail::kqkv, q8::detail::ko_b}) {
        const auto w = q8_weights(4, K, rng);
        for (int p = 0; p < 4; ++p) {
            const auto x = inputs(p, K, rng);
            checked += check_m<2>(w, x, K);
            checked += check_m<4>(w, x, K);
        }
    }
    std::printf("CPU validation=PASS lane_floats=%zu max_ulp_diff=0 failures=0\n", checked);
}
#else
using namespace b70;
constexpr int layers = 27, passes = 1;
int parity_cases = 0, q8_parity_cases = 0, hits_parity_cases = 0;

template<class T>
T* alloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, count * sizeof(T), q));
    require(p, "device allocation");
    return p;
}

template<int M, int R>
struct RawGemvQ8 {
    static constexpr int WG_SG = 8;
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace oneapi = sycl::ext::oneapi::experimental;
        return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * WG_SG + sg.get_group_linear_id()) * R;
        if (row0 >= N) return;
        const int active = sycl::min(R, N - row0);
        const size_t rb = q8::detail::row_bytes(K);
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = W + size_t(row0 + (r < active ? r : 0)) * rb;
        float acc[R][M]{};
        for (int b = 0; b < K / 32; ++b) {
            const int k0 = b * 32 + lane * 2;
            const size_t boff = size_t(b) * 34;
            sycl::float2 xv[M];
            for (int m = 0; m < M; ++m) xv[m] = *reinterpret_cast<const sycl::float2*>(X + size_t(m) * K + k0);
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = rows[r] + boff;
                const float d = f16_bits_to_f32(q8::detail::rd_u16(blk));
                const uint16_t q = q8::detail::rd_u16(blk + 2 + lane * 2);
                const float w0 = float(int8_t(q & 255u)), w1 = float(int8_t(q >> 8));
                for (int m = 0; m < M; ++m)
                    acc[r][m] = mac(acc[r][m], d, w0 * xv[m].x() + w1 * xv[m].y());
            }
        }
        for (int r = 0; r < R; ++r) for (int m = 0; m < M; ++m) {
            const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
            if (lane == 0 && r < active) Y[size_t(m) * N + row0 + r] = total;
        }
    }
};

template<int M, int R>
void raw_r(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K) {
    const int wgs = (N + 8 * R - 1) / (8 * R);
    q.parallel_for(sycl::nd_range<1>(size_t(wgs) * 128, 128), RawGemvQ8<M, R>{w, x, y, N, K});
}

void raw(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    q8::detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        if constexpr (m <= 4) {
            if (N >= 4096) raw_r<m, 2>(q, w, x, y, N, K);
            else raw_r<m, 1>(q, w, x, y, N, K);
        } else raw_r<m, 1>(q, w, x, y, N, K);
    });
}

template<int MB>
void raw_kpar_m(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K) {
    constexpr int WG_SG = 8;
    const size_t rb = size_t(K / 32) * 34;
    const int n_blocks = K / 32;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(MB * WG_SG, h);
        h.parallel_for(sycl::nd_range<1>(size_t(N) * WG_SG * 16, WG_SG * 16),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_group(0));
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const uint8_t* wrow = W + size_t(row) * rb;
            float acc[MB];
#pragma unroll
            for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
            for (int b = sg_id; b < n_blocks; b += WG_SG) {
                const uint8_t* blk = wrow + size_t(b) * 34;
                const float d = f16_bits_to_f32(q8::detail::rd_u16(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float w0 = static_cast<float>(qs[lane]);
                const float w1 = static_cast<float>(qs[lane + 16]);
                const int k0 = b * 32 + lane;
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float* xm = X + size_t(m) * K + k0;
                    acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                const float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float v = (lane < WG_SG) ? s_acc[m * WG_SG + lane] : 0.0f;
                    const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (lane == 0) Y[size_t(m) * N + row] = tot + 0.0f;
                }
            }
        });
    });
}

void raw_kpar(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    q8::detail::with_rows(M, [&](auto rows) { raw_kpar_m<decltype(rows)::value>(q, w, x, y, N, K); });
}

struct RawSwiglu {
    const float *g, *u;
    float* out;
    float limit;
    void operator()(sycl::id<1> id) const {
        const float gg = sycl::fmin(g[id[0]], limit);
        const float uu = sycl::fmax(-limit, sycl::fmin(u[id[0]], limit));
        out[id[0]] = (gg / (1.0f + sycl::exp(-gg))) * uu;
    }
};

template<class Launch>
long long sample(sycl::queue& q, Launch launch) {
    q.wait_and_throw();
    const auto begin = std::chrono::steady_clock::now();
    for (int p = 0; p < passes; ++p) for (int i = 0; i < layers; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - begin).count();
}

struct Slot { uint8_t* w = nullptr; float* x = nullptr; };
void free_slots(sycl::queue& q, std::array<Slot, layers>& slots) {
    for (auto& s : slots) if (s.w) { sycl::free(s.w, q); sycl::free(s.x, q); }
}

struct MultiFamily {
    sycl::queue q;
    const char* name;
    int N, K;
    uint8_t *w, *x_dummy;
    float *x, *ref, *got;
    std::array<Slot, layers> slots{};
    MultiFamily(sycl::queue queue, const char* n, int rows, int cols, std::mt19937& rng)
        : q(queue), name(n), N(rows), K(cols) {
        const auto host = q8_weights(N, K, rng);
        w = alloc<uint8_t>(q, host.size()); x = alloc<float>(q, 8 * K);
        ref = alloc<float>(q, 8 * N + 16); got = alloc<float>(q, 8 * N + 16);
        q.memcpy(w, host.data(), host.size()).wait_and_throw();
        x_dummy = nullptr;
    }
    ~MultiFamily() {
        sycl::free(w, q); sycl::free(x, q); sycl::free(ref, q); sycl::free(got, q);
        free_slots(q, slots);
    }
    void parity(std::mt19937& rng) {
        for (int p = 0; p < 4; ++p) {
            const auto hx = inputs(p, K, rng);
            q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int M : ms) {
                const int R = q8::detail::q8_mr_cfg(N, K, M);
                auto capture = [&](float* out, bool fast) {
                    Floats host(8 * N + 16);
                    q.memset(out, 0xff, host.size() * sizeof(float));
                    if (fast) require(q8::try_launch_dsv41_lossless_multirow_q8_0(q, w, x, out, M, N, K, R),
                                      "Q8 multi launch declined");
                    else raw(q, w, x, out, N, K, M);
                    q.memcpy(host.data(), out, host.size() * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * N; i < host.size(); ++i)
                        require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "Q8 multi tail");
                    host.resize(size_t(M) * N);
                    return host;
                };
                const auto a = capture(ref, false), b = capture(got, true);
                compare(a, b, name, M, p);
                ++parity_cases; ++q8_parity_cases;
                std::printf("PARITY family=%s M=%d pattern=%d R=%d floats=%zu max_ulp_diff=0\n",
                            name, M, p, R, a.size());
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& s : slots) {
            const auto hw = q8_weights(N, K, rng);
            s = {alloc<uint8_t>(q, hw.size()), alloc<float>(q, 8 * K)};
            q.memcpy(s.w, hw.data(), hw.size());
            const auto hx = inputs(0, K, rng);
            q.memcpy(s.x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        }
        q.wait_and_throw();
        for (int M : ms) {
            const int R = q8::detail::q8_mr_cfg(N, K, M);
            const size_t stride = size_t(M) * N, count = layers * stride;
            float* a = alloc<float>(q, count); float* b = alloc<float>(q, count);
            auto original = [&](int i) { raw(q, slots[i].w, slots[i].x, a + i * stride, N, K, M); };
            auto candidate = [&](int i) {
                require(q8::try_launch_dsv41_lossless_multirow_q8_0(
                    q, slots[i].w, slots[i].x, b + i * stride, M, N, K, R), "Q8 multi ABBA declined");
            };
            const auto a1 = sample(q, original), b1 = sample(q, candidate);
            const auto b2 = sample(q, candidate), a2 = sample(q, original);
            Floats ha(count), hb(count);
            q.memcpy(ha.data(), a, count * sizeof(float));
            q.memcpy(hb.data(), b, count * sizeof(float)).wait_and_throw();
            compare(ha, hb, name, M, -1);
            std::printf("ABBA family=%s M=%d R=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld max_ulp_diff=0\n",
                        name, M, R, layers, passes, a1, b1, b2, a2);
            sycl::free(a, q); sycl::free(b, q);
        }
    }
};

struct DualFamily {
    sycl::queue q;
    uint8_t *wq, *wkv;
    float *x, *rq, *rk, *gq, *gk;
    std::array<Slot, layers> qs{}, ks{};
    explicit DualFamily(sycl::queue queue) : q(queue) {
        wq = alloc<uint8_t>(q, q8::detail::weight_bytes(q8::detail::nq, q8::detail::kqkv));
        wkv = alloc<uint8_t>(q, q8::detail::weight_bytes(q8::detail::nkv, q8::detail::kqkv));
        x = alloc<float>(q, 8 * q8::detail::kqkv);
        rq = alloc<float>(q, 8 * q8::detail::nq + 16); gq = alloc<float>(q, 8 * q8::detail::nq + 16);
        rk = alloc<float>(q, 8 * q8::detail::nkv + 16); gk = alloc<float>(q, 8 * q8::detail::nkv + 16);
    }
    void init(std::mt19937& rng) {
        const auto a = q8_weights(q8::detail::nq, q8::detail::kqkv, rng);
        const auto b = q8_weights(q8::detail::nkv, q8::detail::kqkv, rng);
        q.memcpy(wq, a.data(), a.size()); q.memcpy(wkv, b.data(), b.size()).wait_and_throw();
    }
    ~DualFamily() {
        for (void* p : {static_cast<void*>(wq), static_cast<void*>(wkv), static_cast<void*>(x),
                        static_cast<void*>(rq), static_cast<void*>(rk), static_cast<void*>(gq), static_cast<void*>(gk)})
            sycl::free(p, q);
        free_slots(q, qs);
        for (auto& s : ks) if (s.w) sycl::free(s.w, q);
    }
    void parity(std::mt19937& rng) {
        for (int p = 0; p < 4; ++p) {
            const auto hx = inputs(p, q8::detail::kqkv, rng);
            q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int M : ms) {
                auto capture = [&](float* oq, float* ok, bool fast) {
                    Floats a(8 * q8::detail::nq + 16), b(8 * q8::detail::nkv + 16);
                    q.memset(oq, 0xff, a.size() * sizeof(float)); q.memset(ok, 0xff, b.size() * sizeof(float));
                    if (fast) require(q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, wq, wkv, x, oq, ok, M, 1),
                                      "Q8 dual launch declined");
                    else {
                        raw(q, wq, x, oq, q8::detail::nq, q8::detail::kqkv, M);
                        raw_kpar(q, wkv, x, ok, q8::detail::nkv, q8::detail::kqkv, M);
                    }
                    q.memcpy(a.data(), oq, a.size() * sizeof(float));
                    q.memcpy(b.data(), ok, b.size() * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q8::detail::nq; i < a.size(); ++i)
                        require(std::bit_cast<uint32_t>(a[i]) == UINT32_MAX, "Q8 dual q tail");
                    for (size_t i = size_t(M) * q8::detail::nkv; i < b.size(); ++i)
                        require(std::bit_cast<uint32_t>(b[i]) == UINT32_MAX, "Q8 dual kv tail");
                    a.resize(size_t(M) * q8::detail::nq); b.resize(size_t(M) * q8::detail::nkv);
                    a.insert(a.end(), b.begin(), b.end()); return a;
                };
                const auto a = capture(rq, rk, false), b = capture(gq, gk, true);
                compare(a, b, "dual_qkv", M, p); ++parity_cases; ++q8_parity_cases;
                std::printf("PARITY family=dual_qkv M=%d pattern=%d R=1 floats=%zu max_ulp_diff=0\n",
                            M, p, a.size());
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (int i = 0; i < layers; ++i) {
            const auto a = q8_weights(q8::detail::nq, q8::detail::kqkv, rng);
            const auto b = q8_weights(q8::detail::nkv, q8::detail::kqkv, rng);
            qs[i] = {alloc<uint8_t>(q, a.size()), alloc<float>(q, 8 * q8::detail::kqkv)};
            ks[i] = {alloc<uint8_t>(q, b.size()), qs[i].x};
            q.memcpy(qs[i].w, a.data(), a.size()); q.memcpy(ks[i].w, b.data(), b.size());
            const auto hx = inputs(0, q8::detail::kqkv, rng);
            q.memcpy(qs[i].x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        }
        q.wait_and_throw();
        for (int M : ms) {
            const size_t qn = size_t(M) * q8::detail::nq, kn = size_t(M) * q8::detail::nkv;
            float *aq = alloc<float>(q, layers * qn), *bq = alloc<float>(q, layers * qn);
            float *ak = alloc<float>(q, layers * kn), *bk = alloc<float>(q, layers * kn);
            auto original = [&](int i) {
                raw(q, qs[i].w, qs[i].x, aq + i * qn, q8::detail::nq, q8::detail::kqkv, M);
                raw_kpar(q, ks[i].w, ks[i].x, ak + i * kn, q8::detail::nkv, q8::detail::kqkv, M);
            };
            auto candidate = [&](int i) {
                require(q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, qs[i].w, ks[i].w, qs[i].x,
                    bq + i * qn, bk + i * kn, M, 1), "Q8 dual ABBA declined");
            };
            const auto a1 = sample(q, original), b1 = sample(q, candidate);
            const auto b2 = sample(q, candidate), a2 = sample(q, original);
            Floats ha(layers * (qn + kn)), hb(ha.size());
            for (int i = 0; i < layers; ++i) {
                q.memcpy(ha.data() + i * (qn + kn), aq + i * qn, qn * sizeof(float));
                q.memcpy(ha.data() + i * (qn + kn) + qn, ak + i * kn, kn * sizeof(float));
                q.memcpy(hb.data() + i * (qn + kn), bq + i * qn, qn * sizeof(float));
                q.memcpy(hb.data() + i * (qn + kn) + qn, bk + i * kn, kn * sizeof(float));
            }
            q.wait_and_throw(); compare(ha, hb, "dual_qkv", M, -1);
            std::printf("ABBA family=dual_qkv M=%d R=1 slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld max_ulp_diff=0\n",
                        M, layers, passes, a1, b1, b2, a2);
            sycl::free(aq, q); sycl::free(bq, q); sycl::free(ak, q); sycl::free(bk, q);
        }
    }
};

struct ShexpFamily {
    sycl::queue q;
    uint8_t *gate, *up;
    float *x, *g, *u, *ref, *got;
    std::array<Slot, layers> gs{}, us{};
    explicit ShexpFamily(sycl::queue queue) : q(queue) {
        constexpr size_t wb = q8::detail::weight_bytes(q8::detail::ff, q8::detail::kqkv);
        gate = alloc<uint8_t>(q, wb); up = alloc<uint8_t>(q, wb); x = alloc<float>(q, 8 * q8::detail::kqkv);
        g = alloc<float>(q, 8 * q8::detail::ff); u = alloc<float>(q, 8 * q8::detail::ff);
        ref = alloc<float>(q, 8 * q8::detail::ff + 16); got = alloc<float>(q, 8 * q8::detail::ff + 16);
    }
    void init(std::mt19937& rng) {
        const auto a = q8_weights(q8::detail::ff, q8::detail::kqkv, rng);
        const auto b = q8_weights(q8::detail::ff, q8::detail::kqkv, rng);
        q.memcpy(gate, a.data(), a.size()); q.memcpy(up, b.data(), b.size()).wait_and_throw();
    }
    ~ShexpFamily() {
        for (void* p : {static_cast<void*>(gate), static_cast<void*>(up), static_cast<void*>(x),
                        static_cast<void*>(g), static_cast<void*>(u), static_cast<void*>(ref), static_cast<void*>(got)})
            sycl::free(p, q);
        free_slots(q, gs);
        for (auto& s : us) if (s.w) sycl::free(s.w, q);
    }
    void original(const uint8_t* gw, const uint8_t* uw, const float* xv, float* out, int M) {
        raw(q, gw, xv, g, q8::detail::ff, q8::detail::kqkv, M);
        raw(q, uw, xv, u, q8::detail::ff, q8::detail::kqkv, M);
        q.parallel_for(sycl::range<1>(size_t(M) * q8::detail::ff), RawSwiglu{g, u, out, 30.0f});
    }
    void parity(std::mt19937& rng) {
        for (int p = 0; p < 4; ++p) {
            const auto hx = inputs(p, q8::detail::kqkv, rng);
            q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int M : ms) {
                auto capture = [&](float* out, bool fast) {
                    Floats h(8 * q8::detail::ff + 16); q.memset(out, 0xff, h.size() * sizeof(float));
                    if (fast) require(q8::try_launch_dsv41_lossless_dual_shexp_q8_0(
                        q, gate, up, x, out, 30.0f, M, q8::detail::ff, q8::detail::kqkv), "Q8 shexp declined");
                    else original(gate, up, x, out, M);
                    q.memcpy(h.data(), out, h.size() * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q8::detail::ff; i < h.size(); ++i)
                        require(std::bit_cast<uint32_t>(h[i]) == UINT32_MAX, "Q8 shexp tail");
                    h.resize(size_t(M) * q8::detail::ff); return h;
                };
                const auto a = capture(ref, false), b = capture(got, true);
                compare(a, b, "shexp", M, p); ++parity_cases; ++q8_parity_cases;
                std::printf("PARITY family=shexp M=%d pattern=%d R=1 floats=%zu max_ulp_diff=0\n", M, p, a.size());
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (int i = 0; i < layers; ++i) {
            const auto a = q8_weights(q8::detail::ff, q8::detail::kqkv, rng);
            const auto b = q8_weights(q8::detail::ff, q8::detail::kqkv, rng);
            gs[i] = {alloc<uint8_t>(q, a.size()), alloc<float>(q, 8 * q8::detail::kqkv)};
            us[i] = {alloc<uint8_t>(q, b.size()), gs[i].x};
            q.memcpy(gs[i].w, a.data(), a.size()); q.memcpy(us[i].w, b.data(), b.size());
            const auto hx = inputs(0, q8::detail::kqkv, rng); q.memcpy(gs[i].x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        }
        q.wait_and_throw();
        for (int M : ms) {
            const size_t stride = size_t(M) * q8::detail::ff, count = layers * stride;
            float* a = alloc<float>(q, count); float* b = alloc<float>(q, count);
            auto original = [&](int i) { this->original(gs[i].w, us[i].w, gs[i].x, a + i * stride, M); };
            auto candidate = [&](int i) {
                require(q8::try_launch_dsv41_lossless_dual_shexp_q8_0(q, gs[i].w, us[i].w, gs[i].x,
                    b + i * stride, 30.0f, M, q8::detail::ff, q8::detail::kqkv), "Q8 shexp ABBA declined");
            };
            const auto a1 = sample(q, original), b1 = sample(q, candidate);
            const auto b2 = sample(q, candidate), a2 = sample(q, original);
            Floats ha(count), hb(count); q.memcpy(ha.data(), a, count * sizeof(float));
            q.memcpy(hb.data(), b, count * sizeof(float)).wait_and_throw(); compare(ha, hb, "shexp", M, -1);
            std::printf("ABBA family=shexp M=%d R=1 slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld max_ulp_diff=0\n",
                        M, layers, passes, a1, b1, b2, a2);
            sycl::free(a, q); sycl::free(b, q);
        }
    }
};

struct WoAFamily {
    sycl::queue q;
    uint8_t* w;
    float *x, *ref, *got, *tx, *ty;
    std::array<Slot, layers> slots{};
    explicit WoAFamily(sycl::queue queue) : q(queue) {
        w = alloc<uint8_t>(q, q8::detail::weight_bytes(q8::detail::woa_y_pitch, q8::detail::woa_k));
        x = alloc<float>(q, 8 * q8::detail::woa_x_pitch);
        ref = alloc<float>(q, 8 * q8::detail::woa_y_pitch + 16); got = alloc<float>(q, 8 * q8::detail::woa_y_pitch + 16);
        tx = alloc<float>(q, 8 * q8::detail::woa_k); ty = alloc<float>(q, 8 * q8::detail::woa_n);
    }
    void init(std::mt19937& rng) {
        const auto h = q8_weights(q8::detail::woa_y_pitch, q8::detail::woa_k, rng);
        q.memcpy(w, h.data(), h.size()).wait_and_throw();
    }
    ~WoAFamily() {
        for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(ref),
                        static_cast<void*>(got), static_cast<void*>(tx), static_cast<void*>(ty)}) sycl::free(p, q);
        free_slots(q, slots);
    }
    void original(const uint8_t* weights, const float* attn, float* cat, int M) {
        float* const tx_p = tx;
        float* const ty_p = ty;
        for (int g = 0; g < q8::detail::groups; ++g) {
            const uint8_t* gw = weights + size_t(g) * q8::detail::woa_n * q8::detail::row_bytes(q8::detail::woa_k);
            if (M == 1) {
                raw(q, gw, attn + size_t(g) * q8::detail::woa_k, cat + size_t(g) * q8::detail::woa_n,
                    q8::detail::woa_n, q8::detail::woa_k, M);
                continue;
            }
            q.parallel_for(sycl::range<1>(size_t(M) * q8::detail::woa_k), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / q8::detail::woa_k, k = i % q8::detail::woa_k;
                tx_p[i] = attn[size_t(m) * q8::detail::woa_x_pitch + g * q8::detail::woa_k + k];
            });
            raw(q, gw, tx, ty, q8::detail::woa_n, q8::detail::woa_k, M);
            q.parallel_for(sycl::range<1>(size_t(M) * q8::detail::woa_n), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / q8::detail::woa_n, n = i % q8::detail::woa_n;
                cat[size_t(m) * q8::detail::woa_y_pitch + g * q8::detail::woa_n + n] = ty_p[i];
            });
        }
    }
    void parity(std::mt19937& rng) {
        for (int p = 0; p < 4; ++p) {
            const auto hx = inputs(p, q8::detail::woa_x_pitch, rng);
            q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int M : ms) {
                auto capture = [&](float* out, bool fast) {
                    Floats h(8 * q8::detail::woa_y_pitch + 16); q.memset(out, 0xff, h.size() * sizeof(float));
                    if (fast) require(q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w, x, out, M), "Q8 wo_a declined");
                    else original(w, x, out, M);
                    q.memcpy(h.data(), out, h.size() * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q8::detail::woa_y_pitch; i < h.size(); ++i)
                        require(std::bit_cast<uint32_t>(h[i]) == UINT32_MAX, "Q8 wo_a tail");
                    h.resize(size_t(M) * q8::detail::woa_y_pitch); return h;
                };
                const auto a = capture(ref, false), b = capture(got, true);
                compare(a, b, "wo_a", M, p); ++parity_cases; ++q8_parity_cases;
                std::printf("PARITY family=wo_a M=%d pattern=%d R=2 floats=%zu max_ulp_diff=0\n", M, p, a.size());
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& s : slots) {
            const auto h = q8_weights(q8::detail::woa_y_pitch, q8::detail::woa_k, rng);
            s = {alloc<uint8_t>(q, h.size()), alloc<float>(q, 8 * q8::detail::woa_x_pitch)};
            q.memcpy(s.w, h.data(), h.size()); const auto hx = inputs(0, q8::detail::woa_x_pitch, rng);
            q.memcpy(s.x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        }
        q.wait_and_throw();
        for (int M : ms) {
            const size_t stride = size_t(M) * q8::detail::woa_y_pitch, count = layers * stride;
            float* a = alloc<float>(q, count); float* b = alloc<float>(q, count);
            auto base = [&](int i) { original(slots[i].w, slots[i].x, a + i * stride, M); };
            auto fast = [&](int i) { require(q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(
                q, slots[i].w, slots[i].x, b + i * stride, M), "Q8 wo_a ABBA declined"); };
            const auto a1 = sample(q, base), b1 = sample(q, fast);
            const auto b2 = sample(q, fast), a2 = sample(q, base);
            Floats ha(count), hb(count); q.memcpy(ha.data(), a, count * sizeof(float));
            q.memcpy(hb.data(), b, count * sizeof(float)).wait_and_throw(); compare(ha, hb, "wo_a", M, -1);
            std::printf("ABBA family=wo_a M=%d R=2 slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld max_ulp_diff=0\n",
                        M, layers, passes, a1, b1, b2, a2);
            sycl::free(a, q); sycl::free(b, q);
        }
    }
};

namespace fast = b70::dsv41_lossless_hits_mr;
constexpr int E = 5120, FF = 2304, K = 5120, EXPERTS = 64;
constexpr std::array<uint32_t, 3> hit_types{GGML_IQ2_XXS, GGML_IQ2_S, GGML_IQ3_XXS};
static_assert(fast::supported_format(GGML_IQ2_S) && fast::supported_format(GGML_IQ3_XXS));
static_assert(fast::eligible(GGML_IQ2_S, fast::Pass::gate_up, 1.05));
static_assert(!fast::eligible(GGML_IQ3_XXS, fast::Pass::down, 1.0499));

struct Bank { const uint8_t* p; size_t stride; };
Bank make_bank(sycl::queue& q, uint32_t type, int rows, int cols, uint32_t seed, Bytes& host) {
    const size_t rb = iquant_detail::row_bytes(type, cols), stride = rows * rb;
    host.resize(EXPERTS * stride); std::mt19937 rng(seed);
    for (auto& v : host) v = uint8_t(rng());
    const size_t block = iquant_detail::block_bytes(type);
    for (size_t off = 0; off < stride; off += block) {
        const uint16_t scale = uint16_t(0x1800 + (rng() & 0x7ff));
        host[off] = uint8_t(scale); host[off + 1] = uint8_t(scale >> 8);
    }
    auto* p = alloc<uint8_t>(q, host.size()); q.memcpy(p, host.data(), host.size()).wait_and_throw();
    return {p, stride};
}

Dsv41HitPack36 make_pack(int n, int M, int mode, uint32_t seed) {
    Dsv41HitPack36 p{}; std::mt19937 rng(seed);
    for (int h = 0; h < n; ++h) {
        p.token_idx[h] = uint16_t((h * 5 + h / 3) % M);
        p.local_expert[h] = uint16_t(rng() & 63u);
        p.weight[h] = float(int(h % 7) - 3) * 0.03125f + 0.375f;
    }
    if (mode == 1) for (int h = 0; h < n; ++h) p.local_expert[h] = p.local_expert[0];
    else if (mode == 2) for (int h = 0; h < n; ++h) p.local_expert[h] = uint16_t(h < 3 ? 7 : 11);
    else if (mode == 3) for (int h = 0; h < n; ++h) p.local_expert[h] = uint16_t(h < 2 ? 13 : (h < 4 ? 17 : 19));
    return p;
}

void hit_launch(sycl::queue& q, bool use_fast, fast::Pass pass, uint32_t type,
                Bank gate, Bank up, Bank down, const float* x, float* act, float* out,
                const Dsv41HitPack36& p, int hits, int M, bool group = true, bool uniform = true,
                const uint16_t* slots = nullptr, int out_rows = 0) {
    if (pass == fast::Pass::gate_up) {
        if (use_fast) require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(q, type, gate.p, gate.stride,
            up.p, up.stride, x, act, p, hits, M, EXPERTS, FF, K, 30.0f, group, uniform), "fast gate declined");
        else launch_dsv41_routed_hits_gate_up_clamp(q, type, gate.p, gate.stride, up.p, up.stride,
            x, act, p, hits, M, EXPERTS, FF, K, 30.0f, group, uniform);
    } else {
        if (use_fast) require(fast::try_launch_dsv41_routed_hits_down_scale(q, type, down.p, down.stride,
            act, out, p, hits, EXPERTS, E, FF, group, uniform, slots, out_rows), "fast down declined");
        else launch_dsv41_routed_hits_down_scale(q, type, down.p, down.stride, act, out, p, hits,
            EXPERTS, E, FF, group, uniform, slots, out_rows);
    }
}

void read_exact(sycl::queue& q, const float* ref, const float* got, size_t n, const char* family, int M, int pattern) {
    Floats a(n), b(n); q.memcpy(a.data(), ref, n * sizeof(float)); q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    compare(a, b, family, M, pattern);
}

struct HitTimes { double base, fast; };
HitTimes hit_abba(sycl::queue& q, fast::Pass pass, uint32_t type, Bank gate, Bank up, Bank down,
                  const float* x, float* ref_act, float* got_act, float* ref_out, float* got_out,
                  int hits, int M, uint32_t seed) {
    if (pass == fast::Pass::down) q.memcpy(got_act, ref_act, 36 * FF * sizeof(float)).wait_and_throw();
    const auto probe = make_pack(hits, M, 0, seed);
    hit_launch(q, false, pass, type, gate, up, down, x, ref_act, ref_out, probe, hits, M);
    hit_launch(q, true, pass, type, gate, up, down, x, got_act, got_out, probe, hits, M);
    const bool gu = pass == fast::Pass::gate_up;
    read_exact(q, gu ? ref_act : ref_out, gu ? got_act : got_out, size_t(hits) * (gu ? FF : E), "hits_abba", M, hits);
    auto run = [&](bool use_fast, int segment) {
        constexpr int iterations = 8; q.wait_and_throw(); const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            auto p = make_pack(hits, M, 0, seed + uint32_t(segment * iterations + i + 1) * 97u);
            hit_launch(q, use_fast, pass, type, gate, up, down, x, use_fast ? got_act : ref_act,
                       use_fast ? got_out : ref_out, p, hits, M);
        }
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / iterations;
    };
    const double a1 = run(false, 0), b1 = run(true, 1), b2 = run(true, 2), a2 = run(false, 3);
    const double base = (a1 + a2) / 2, fast_us = (b1 + b2) / 2;
    std::printf("HIT_ABBA type=%s pass=%s hits=%d M=%d A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f base_us=%.3f fast_us=%.3f speedup=%.4fx max_ulp_diff=0\n",
        ggml_type_name(type), gu ? "gate_up" : "down", hits, M, a1, b1, b2, a2, base, fast_us, base / fast_us);
    return {base, fast_us};
}

void hits_tests(sycl::queue& q, bool do_parity, std::mt19937& rng) {
    float* x = alloc<float>(q, 8 * K); float* ref_act = alloc<float>(q, 36 * FF); float* got_act = alloc<float>(q, 36 * FF);
    float* ref_out = alloc<float>(q, 40 * E); float* got_out = alloc<float>(q, 40 * E);
    Bytes host;
    for (int ti = 0; ti < int(hit_types.size()); ++ti) {
        const uint32_t type = hit_types[ti];
        Bank gate = make_bank(q, type, FF, K, 0x7100 + ti, host);
        Bank up = make_bank(q, type, FF, K, 0x7200 + ti, host);
        Bank down = make_bank(q, type, E, FF, 0x7300 + ti, host);
        const auto hx = inputs(0, K, rng); q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        if (do_parity) for (int M : ms) for (int mode = 0; mode < 4; ++mode) {
            auto p = make_pack(6, M, mode, 0x2100 + M * 31 + mode);
            for (bool group : {false, true}) for (bool uniform : {false, true}) {
                std::vector<uint16_t> slots(6); for (int h = 0; h < 6; ++h) slots[h] = uint16_t(6 - h);
                q.memset(ref_act, 0xff, 36 * FF * sizeof(float)); q.memset(got_act, 0xff, 36 * FF * sizeof(float));
                q.memset(ref_out, 0xff, 40 * E * sizeof(float)); q.memset(got_out, 0xff, 40 * E * sizeof(float));
                hit_launch(q, false, fast::Pass::gate_up, type, gate, up, down, x, ref_act, ref_out, p, 6, M, group, uniform);
                hit_launch(q, true, fast::Pass::gate_up, type, gate, up, down, x, got_act, got_out, p, 6, M, group, uniform);
                read_exact(q, ref_act, got_act, 36 * FF, "hit_gate_up", M, mode); ++parity_cases; ++hits_parity_cases;
                hit_launch(q, false, fast::Pass::down, type, gate, up, down, x, ref_act, ref_out, p, 6, M,
                           group, uniform, slots.data(), 9);
                hit_launch(q, true, fast::Pass::down, type, gate, up, down, x, got_act, got_out, p, 6, M,
                           group, uniform, slots.data(), 9);
                read_exact(q, ref_out, got_out, 40 * E, "hit_down", M, mode); ++parity_cases; ++hits_parity_cases;
            }
        }
        for (auto pass : {fast::Pass::gate_up, fast::Pass::down}) {
            double a = 0, b = 0;
            for (int hits = 1; hits <= 6; ++hits) {
                const int M = hits < 4 ? hits : (hits == 4 ? 4 : (hits == 5 ? 6 : 8));
                const auto t = hit_abba(q, pass, type, gate, up, down, x, ref_act, got_act, ref_out, got_out,
                                        hits, M, 0x5100 + ti * 1000 + (pass == fast::Pass::down ? 100 : 0) + hits * 10);
                a += t.base; b += t.fast;
            }
            std::printf("HIT_ELIGIBILITY type=%s pass=%s base_sum_us=%.3f fast_sum_us=%.3f speedup=%.4fx enabled=%d\n",
                ggml_type_name(type), pass == fast::Pass::gate_up ? "gate_up" : "down", a, b, a / b,
                int(fast::eligible(type, pass, a / b)));
        }
        sycl::free(const_cast<uint8_t*>(gate.p), q); sycl::free(const_cast<uint8_t*>(up.p), q);
        sycl::free(const_cast<uint8_t*>(down.p), q);
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(ref_act), static_cast<void*>(got_act),
                    static_cast<void*>(ref_out), static_cast<void*>(got_out)}) sycl::free(p, q);
}

void gpu_tests(bool do_parity) {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
        device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
        device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (5ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0 W21T=1");
    sycl::queue q(device, sycl::property::queue::in_order{});
    std::mt19937 rng(0x21c80);
    {
        MultiFamily wq(q, "wq_b", q8::detail::nq_b, q8::detail::kq_b, rng);
        MultiFamily wo(q, "wo_b", q8::detail::no_b, q8::detail::ko_b, rng);
        MultiFamily down(q, "sh_down", q8::detail::nsh, q8::detail::ksh, rng);
        DualFamily dual(q); dual.init(rng);
        ShexpFamily shexp(q); shexp.init(rng);
        WoAFamily woa(q); woa.init(rng);
        if (do_parity) {
            wq.parity(rng); wo.parity(rng); down.parity(rng); dual.parity(rng); shexp.parity(rng); woa.parity(rng);
        }
        wq.abba(rng); wo.abba(rng); down.abba(rng); dual.abba(rng); shexp.abba(rng); woa.abba(rng);
    }
    hits_tests(q, do_parity, rng);
    std::printf("GPU 0-ULP max_ulp_diff=%llu parity_cases=%d q8_cases=%d hits_cases=%d failures=0\n",
        static_cast<unsigned long long>(max_ulp_diff), parity_cases, q8_parity_cases, hits_parity_cases);
    require(max_ulp_diff == 0, "nonzero ULP diff");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv; require(argc == 1, "CPU build takes no arguments"); cpu_tests();
#else
    require(argc == 2 && (std::strcmp(argv[1], "--gpu") == 0 || std::strcmp(argv[1], "--gpu-abba") == 0),
            "device execution requires --gpu or --gpu-abba");
    gpu_tests(std::strcmp(argv[1], "--gpu") == 0);
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
}
