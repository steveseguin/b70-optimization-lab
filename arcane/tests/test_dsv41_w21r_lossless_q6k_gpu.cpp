// Wave-21R Track B. Host lane oracle and opt-in physical Card-5 Q6_K gate.
// The golden RawGemvQ6K below is local: xe2_gemv.hpp is intentionally absent.
#include "xe2_dsv41_lossless_q6k.hpp"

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
namespace q6 = b70::dsv41_lossless_q6k;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

Bytes weights(int rows, int K, std::mt19937& rng) {
    Bytes w(q6::detail::weight_bytes(rows, K));
    for (size_t b = 0; b < w.size(); b += 210) {
        for (int i = 0; i < 208; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w.data() + b + i, &v, sizeof(v));
        }
        const uint16_t d = uint16_t(rng());
        std::memcpy(w.data() + b + 208, &d, sizeof(d));
        w[b + 209] = 0x04 + (w[b + 209] & 7);
    }
    return w;
}

enum Pattern { Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped };
constexpr std::array patterns{Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped};
Floats inputs(Pattern pattern, int K, std::mt19937& rng) {
    Floats x(8 * K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case Random: x[i] = dist(rng); break;
            case Negative: x[i] = -std::abs(dist(rng)); break;
            case Subnormal: x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu)); break;
            case NegativeZero: x[i] = -0.0f; break;
            case Cancellation: x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i % 4]; break;
            case Clamped: x[i] = 1024.0f * dist(rng); break;
        }
    }
    return x;
}

#ifdef B70_SHARED_HOST_ONLY
float reference_lane(const uint8_t* w, const float* x, int K, int lane) {
    float acc = 0.0f;
    const int q_sel = lane >> 3;
    const int l4 = (lane & 7) * 4;
    const int is = (lane >> 2) & 1;
    const int qh_sh_lo = q_sel * 2;
    const int qh_sh_hi = 4 + q_sel * 2;
    const int sc_idx_lo = q_sel * 2 + is;
    const int sc_idx_hi = 4 + q_sel * 2 + is;
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t* blk = w + size_t(b) * 210u;
        const float d = b70::f16_bits_to_f32(q6::detail::rd_u16_a2(blk + 208));
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int x_off = b * 256 + half_i * 128 + q_sel * 32 + l4;
            const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
            const float sc_lo = d * static_cast<float>(sc_h[sc_idx_lo]);
            const float sc_hi = d * static_cast<float>(sc_h[sc_idx_hi]);
            const uint32_t qlv = q6::detail::rd_u32_a2(blk + half_i * 64 + lane * 4);
            const uint32_t qhv = q6::detail::rd_u32_a2(blk + 128 + half_i * 32 + l4);
            const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
            const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
            const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
            const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
            const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
            const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
            const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
            const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
            const float* xl = x + x_off;
            const float* xh = xl + 64;
            const float dl = b70::mac(b70::mac(b70::mac(wl0 * xl[0], wl1, xl[1]), wl2, xl[2]), wl3, xl[3]);
            const float dh = b70::mac(b70::mac(b70::mac(wh0 * xh[0], wh1, xh[1]), wh2, xh[2]), wh3, xh[3]);
            acc = b70::mac(b70::mac(acc, sc_lo, dl), sc_hi, dh);
        }
    }
    return acc;
}

template<int M, int R>
size_t check_rows(const Bytes& w, const Floats& x, int K) {
    const size_t rb = q6::detail::row_bytes(K);
    for (int lane = 0; lane < 16; ++lane) {
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = w.data() + r * rb;
        float acc[R][M]{};
        q6::detail::accumulate_rows(rows, x.data(), K, lane, acc);
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m) {
                const float ref = reference_lane(rows[r], x.data() + m * K, K, lane);
                require(std::memcmp(&ref, &acc[r][m], sizeof(float)) == 0, "Q6_K lane mismatch");
            }
    }
    return 16 * R * M;
}

template<int R, int M = 1>
size_t check_m(const Bytes& w, const Floats& x, int K) {
    size_t count = check_rows<M, R>(w, x, K);
    if constexpr (M < 8) count += check_m<R, M + 1>(w, x, K);
    return count;
}

void validation() {
    constexpr uintptr_t w = 0x10000000, w2 = 0x12000000, x = 0x30000000;
    constexpr uintptr_t y = 0x40000000, y2 = 0x41000000;
    auto multi = [&](bool ordered, int M, int N, int K, int R) {
        return q6::detail::valid_multi_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                          reinterpret_cast<void*>(y), M, N, K, R);
    };
    require(multi(true, 8, q6::detail::nq_b, q6::detail::kq_b, 4), "valid multi");
    require(!multi(false, 1, q6::detail::nq_b, q6::detail::kq_b, 2), "unordered multi");
    for (int m : {-1, 0, 9}) require(!multi(true, m, q6::detail::nq_b, q6::detail::kq_b, 2), "bad M");
    for (int r : {-1, 0, 1, 3, 5}) require(!multi(true, 1, q6::detail::nq_b, q6::detail::kq_b, r), "bad R");
    require(!multi(true, 1, 512, 5120, 2), "unsupported shape");
    require(!q6::detail::valid_multi_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w),
                                        reinterpret_cast<void*>(y), 1, q6::detail::nq_b, q6::detail::kq_b, 2),
            "aliased multi");
    auto dual = [&](bool ordered, int M, int R) {
        return q6::detail::valid_dual_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
            reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), reinterpret_cast<void*>(y2), M, R);
    };
    require(dual(true, 8, 1) && dual(true, 8, 2), "valid dual");
    require(!dual(false, 1, 2) && !dual(true, 0, 2) && !dual(true, 1, 4), "invalid dual accepted");
    require(q6::detail::valid_woa_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                     reinterpret_cast<void*>(y), 8), "valid wo_a");
    require(!q6::detail::valid_woa_io(false, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                      reinterpret_cast<void*>(y), 8), "unordered wo_a");
    require(q6::detail::weight_bytes(q6::detail::nq_b, q6::detail::kq_b) == 34406400, "wq_b bytes");
    require(q6::detail::weight_bytes(q6::detail::no_b, q6::detail::ko_b) == 34406400, "wo_b bytes");
    for (int m = 1; m <= 8; ++m) {
        require(q6::detail::q6k_dual_cfg(m) == 1 || q6::detail::q6k_dual_cfg(m) == 2, "dual config");
        const int r = q6::detail::q6k_mr_cfg(q6::detail::nq_b, q6::detail::kq_b, m);
        require(r == 0 || r == 2 || r == 4, "multi config");
    }
}

void cpu_tests() {
    validation();
    std::mt19937 rng(0x21c16b);
    constexpr std::array<int, 4> ks{q6::detail::kq_b, q6::detail::ko_b,
                                    q6::detail::kqkv, q6::detail::woa_k};
    size_t checked = 0;
    for (int K : ks) {
        const auto w = weights(4, K, rng);
        for (Pattern p : patterns) {
            const auto x = inputs(p, K, rng);
            checked += check_m<2>(w, x, K);
            checked += check_m<4>(w, x, K);
        }
    }
    std::printf("CPU validation=PASS lane_floats=%zu memcmp=0 failures=0\n", checked);
}
#else
using namespace b70;
constexpr int layers = 40, passes = 2;
size_t parity_cases = 0;

struct Shape { const char* name; int N, K; };
constexpr std::array shapes{Shape{"wq_b", q6::detail::nq_b, q6::detail::kq_b},
                            Shape{"wo_b", q6::detail::no_b, q6::detail::ko_b}};

// Independent transcription of the shipped GemvMRKernel<GGML_Q6_K, M, R> body (xe2_gemv.hpp:968-1048).
template<int M, int R>
struct RawGemvQ6K {
    static constexpr int WG_SG = 16 / R;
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
        const size_t rb = q6::detail::row_bytes(K);
        const uint8_t* wr[R];
        for (int r = 0; r < R; ++r) wr[r] = W + size_t(row0 + r) * rb;
        float acc[R][M]{};
        const int q_sel = lane >> 3;
        const int l4 = (lane & 7) * 4;
        const int is = (lane >> 2) & 1;
        const int qh_sh_lo = q_sel * 2;
        const int qh_sh_hi = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is;
        const int sc_idx_hi = 4 + q_sel * 2 + is;
        for (int b = 0; b < K / 256; ++b) {
            const size_t boff = size_t(b) * 210u;
            const int k_base = b * 256;
            float d_r[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int r = 0; r < R; ++r) d_r[r] = f16_bits_to_f32(q6::detail::rd_u16_a2(wr[r] + boff + 208));
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
                sycl::float4 xl[M], xh[M];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int m = 0; m < M; ++m) {
                    const float* xm = X + size_t(m) * K + x_off;
                    xl[m] = *reinterpret_cast<const sycl::float4*>(xm);
                    xh[m] = *reinterpret_cast<const sycl::float4*>(xm + 64);
                }
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = wr[r] + boff;
                    const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                    const float sc_lo = d_r[r] * static_cast<float>(sc_h[sc_idx_lo]);
                    const float sc_hi = d_r[r] * static_cast<float>(sc_h[sc_idx_hi]);
                    const uint32_t qlv = q6::detail::rd_u32_a2(blk + half_i * 64 + lane * 4);
                    const uint32_t qhv = q6::detail::rd_u32_a2(blk + 128 + half_i * 32 + l4);
                    const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                    for (int m = 0; m < M; ++m) {
                        const float dl = mac(mac(mac(wl0 * xl[m].x(), wl1, xl[m].y()), wl2, xl[m].z()), wl3, xl[m].w());
                        const float dh = mac(mac(mac(wh0 * xh[m].x(), wh1, xh[m].y()), wh2, xh[m].z()), wh3, xh[m].w());
                        acc[r][m] = mac(mac(acc[r][m], sc_lo, dl), sc_hi, dh);
                    }
                }
            }
        }
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) Y[size_t(m) * N + row0 + r] = total;
            }
    }
};

template<int M, int R>
void baseline_r(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K) {
    constexpr int wg_sg = RawGemvQ6K<M, R>::WG_SG;
    q.parallel_for(sycl::nd_range<1>(size_t(N / R) * q6::q6k_sg, size_t(wg_sg) * q6::q6k_sg),
                   RawGemvQ6K<M, R>{w, x, y, N, K});
}
void baseline(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    q6::detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        // Match shipped dispatch_gemv_mr<GGML_Q6_K, M> in xe2_gemv.hpp:2124-2141.
        if constexpr (m >= 5) baseline_r<m, 1>(q, w, x, y, N, K);
        else if (N >= 16384 && (m == 2 || m == 3)) baseline_r<m, 4>(q, w, x, y, N, K);
        else if (N >= 4096) baseline_r<m, 2>(q, w, x, y, N, K);
        else baseline_r<m, 1>(q, w, x, y, N, K);
    });
}

template<class T>
T* alloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, count * sizeof(T), q));
    require(p, "device allocation");
    return p;
}

void compare(const Floats& ref, const Floats& got, const char* family, int M, int pattern, int R) {
    require(ref.size() == got.size(), "output lengths");
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
        size_t failures = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const auto a = std::bit_cast<uint32_t>(ref[i]), b = std::bit_cast<uint32_t>(got[i]);
            if (a != b && ++failures == 1)
                std::fprintf(stderr, "%s M=%d pattern=%d R=%d i=%zu ref=%08x got=%08x\n",
                             family, M, pattern, R, i, a, b);
        }
        std::fprintf(stderr, "failing_floats=%zu\n", failures);
        throw std::runtime_error("0-ULP parity failed");
    }
    for (float v : ref) require(std::isfinite(v), "missing or nonfinite output");
}

template<class Launch>
long long sample(sycl::queue& q, Launch launch) {
    q.wait_and_throw();
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < passes; ++pass)
        for (int i = 0; i < layers; ++i) launch(i);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

struct Slot { uint8_t* w; float* x; };
struct MultiFamily {
    sycl::queue q;
    Shape shape;
    Slot probe;
    float *ref, *got;
    std::array<Slot, layers> slots{};
    size_t capacity;

    MultiFamily(sycl::queue queue, Shape s, std::mt19937& rng) : q(queue), shape(s), capacity(8 * s.N + 16) {
        const auto host = weights(shape.N, shape.K, rng);
        probe = {alloc<uint8_t>(q, host.size()), alloc<float>(q, 8 * shape.K)};
        q.memcpy(probe.w, host.data(), host.size()).wait_and_throw();
        ref = alloc<float>(q, capacity);
        got = alloc<float>(q, capacity);
    }
    ~MultiFamily() {
        sycl::free(probe.w, q); sycl::free(probe.x, q); sycl::free(ref, q); sycl::free(got, q);
        for (auto& s : slots) if (s.w) { sycl::free(s.w, q); sycl::free(s.x, q); }
    }
    void parity(std::mt19937& rng) {
        for (Pattern p : patterns) {
            const auto x = inputs(p, shape.K, rng);
            q.memcpy(probe.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                auto capture = [&](float* out, int R) {
                    Floats host(capacity);
                    q.memset(out, 0xff, capacity * sizeof(float));
                    if (R == 0) baseline(q, probe.w, probe.x, out, shape.N, shape.K, M);
                    else require(q6::try_launch_dsv41_lossless_multirow_q6k(
                                     q, probe.w, probe.x, out, M, shape.N, shape.K, R), "multi launch declined");
                    q.memcpy(host.data(), out, capacity * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * shape.N; i < capacity; ++i)
                        require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "multi tail overwritten");
                    host.resize(size_t(M) * shape.N);
                    return host;
                };
                const auto expected = capture(ref, 0);
                // Verify M=1..8 row invariance against independent M=1 serial evaluation.
                for (int m = 0; m < M; ++m) {
                    Floats row_host(capacity);
                    q.memset(ref, 0xff, capacity * sizeof(float));
                    baseline(q, probe.w, probe.x + size_t(m) * shape.K, ref, shape.N, shape.K, 1);
                    q.memcpy(row_host.data(), ref, size_t(shape.N) * sizeof(float)).wait_and_throw();
                    require(std::memcmp(row_host.data(), expected.data() + size_t(m) * shape.N,
                                        size_t(shape.N) * sizeof(float)) == 0,
                            "Q6_K M=1 row invariance failed");
                }
                for (int R : {2, 4}) {
                    const auto actual = capture(got, R);
                    compare(expected, actual, shape.name, M, p, R);
                    ++parity_cases;
                    std::printf("PARITY family=%s M=%d pattern=%d R=%d floats=%zu memcmp=0 failures=0\n",
                                shape.name, M, int(p), R, actual.size());
                }
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& s : slots) {
            const auto host = weights(shape.N, shape.K, rng);
            s = {alloc<uint8_t>(q, host.size()), alloc<float>(q, 8 * shape.K)};
            q.memcpy(s.w, host.data(), host.size()).wait_and_throw();
            const auto x = inputs(Random, shape.K, rng);
            q.memcpy(s.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
        }
        for (int M = 1; M <= 8; ++M) {
            const size_t stride = size_t(M) * shape.N, count = layers * stride;
            auto* a = alloc<float>(q, count);
            auto* b = alloc<float>(q, count);
            auto original = [&](int i) { baseline(q, slots[i].w, slots[i].x, a + i * stride, shape.N, shape.K, M); };
            for (int R : {2, 4}) {
                auto candidate = [&](int i) {
                    require(q6::try_launch_dsv41_lossless_multirow_q6k(
                        q, slots[i].w, slots[i].x, b + i * stride, M, shape.N, shape.K, R), "multi ABBA declined");
                };
                const auto a1 = sample(q, original), b1 = sample(q, candidate);
                const auto b2 = sample(q, candidate), a2 = sample(q, original);
                Floats expected(count), actual(count);
                q.memcpy(expected.data(), a, count * sizeof(float)).wait_and_throw();
                q.memcpy(actual.data(), b, count * sizeof(float)).wait_and_throw();
                compare(expected, actual, shape.name, M, -1, R);
                std::printf("ABBA family=%s R=%d M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                            shape.name, R, M, layers, passes, a1, b1, b2, a2);
            }
            sycl::free(a, q); sycl::free(b, q);
        }
    }
};

struct DualFamily {
    sycl::queue q;
    uint8_t *wq = nullptr, *wkv = nullptr;
    float* x = nullptr;
    float *rq = nullptr, *rk = nullptr, *gq = nullptr, *gk = nullptr;
    struct DualSlot { uint8_t *q, *k; float* x; };
    std::array<DualSlot, layers> slots{};
    static constexpr size_t qcap = 8 * q6::detail::nq + 16, kcap = 8 * q6::detail::nkv + 16;

    explicit DualFamily(sycl::queue queue) : q(queue) {
        rq = alloc<float>(q, qcap); gq = alloc<float>(q, qcap);
        rk = alloc<float>(q, kcap); gk = alloc<float>(q, kcap);
        x = alloc<float>(q, 8 * q6::detail::kqkv);
    }
    void init(std::mt19937& rng) {
        const auto aq = weights(q6::detail::nq, q6::detail::kqkv, rng);
        const auto ak = weights(q6::detail::nkv, q6::detail::kqkv, rng);
        wq = alloc<uint8_t>(q, aq.size()); wkv = alloc<uint8_t>(q, ak.size());
        q.memcpy(wq, aq.data(), aq.size()).wait_and_throw();
        q.memcpy(wkv, ak.data(), ak.size()).wait_and_throw();
    }
    ~DualFamily() {
        for (void* p : {static_cast<void*>(wq), static_cast<void*>(wkv), static_cast<void*>(x),
                        static_cast<void*>(rq), static_cast<void*>(rk), static_cast<void*>(gq), static_cast<void*>(gk)})
            if (p) sycl::free(p, q);
        for (auto& s : slots) if (s.q) { sycl::free(s.q, q); sycl::free(s.k, q); sycl::free(s.x, q); }
    }
    void parity(std::mt19937& rng) {
        for (Pattern p : patterns) {
            const auto host_x = inputs(p, q6::detail::kqkv, rng);
            q.memcpy(x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                auto capture = [&](float* oq, float* ok, int R) {
                    Floats hq(qcap), hk(kcap);
                    q.memset(oq, 0xff, qcap * sizeof(float)); q.memset(ok, 0xff, kcap * sizeof(float));
                    if (R == 0) {
                        baseline(q, wq, x, oq, q6::detail::nq, q6::detail::kqkv, M);
                        baseline(q, wkv, x, ok, q6::detail::nkv, q6::detail::kqkv, M);
                    } else require(q6::try_launch_dsv41_lossless_dual_qkv_q6k(q, wq, wkv, x, oq, ok, M, R),
                                   "dual launch declined");
                    q.memcpy(hq.data(), oq, qcap * sizeof(float)).wait_and_throw();
                    q.memcpy(hk.data(), ok, kcap * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q6::detail::nq; i < qcap; ++i)
                        require(std::bit_cast<uint32_t>(hq[i]) == UINT32_MAX, "dual q tail overwritten");
                    for (size_t i = size_t(M) * q6::detail::nkv; i < kcap; ++i)
                        require(std::bit_cast<uint32_t>(hk[i]) == UINT32_MAX, "dual kv tail overwritten");
                    hq.resize(size_t(M) * q6::detail::nq); hk.resize(size_t(M) * q6::detail::nkv);
                    hq.insert(hq.end(), hk.begin(), hk.end());
                    return hq;
                };
                const auto expected = capture(rq, rk, 0);
                for (int R : {1, 2}) {
                    const auto actual = capture(gq, gk, R);
                    compare(expected, actual, "dual_qkv", M, p, R);
                    ++parity_cases;
                    std::printf("PARITY family=dual_qkv M=%d pattern=%d R=%d floats=%zu memcmp=0 failures=0\n",
                                M, int(p), R, actual.size());
                }
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& s : slots) {
            const auto aq = weights(q6::detail::nq, q6::detail::kqkv, rng);
            const auto ak = weights(q6::detail::nkv, q6::detail::kqkv, rng);
            s = {alloc<uint8_t>(q, aq.size()), alloc<uint8_t>(q, ak.size()), alloc<float>(q, 8 * q6::detail::kqkv)};
            q.memcpy(s.q, aq.data(), aq.size()).wait_and_throw();
            q.memcpy(s.k, ak.data(), ak.size()).wait_and_throw();
            const auto host_x = inputs(Random, q6::detail::kqkv, rng);
            q.memcpy(s.x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
        }
        for (int M = 1; M <= 8; ++M) {
            const size_t qs = size_t(M) * q6::detail::nq, ks = size_t(M) * q6::detail::nkv;
            auto* aq = alloc<float>(q, layers * qs); auto* bq = alloc<float>(q, layers * qs);
            auto* ak = alloc<float>(q, layers * ks); auto* bk = alloc<float>(q, layers * ks);
            auto original = [&](int i) {
                baseline(q, slots[i].q, slots[i].x, aq + i * qs, q6::detail::nq, q6::detail::kqkv, M);
                baseline(q, slots[i].k, slots[i].x, ak + i * ks, q6::detail::nkv, q6::detail::kqkv, M);
            };
            for (int R : {1, 2}) {
                auto candidate = [&](int i) {
                    require(q6::try_launch_dsv41_lossless_dual_qkv_q6k(q, slots[i].q, slots[i].k, slots[i].x,
                        bq + i * qs, bk + i * ks, M, R), "dual ABBA declined");
                };
                const auto a1 = sample(q, original), b1 = sample(q, candidate);
                const auto b2 = sample(q, candidate), a2 = sample(q, original);
                Floats eq(layers * qs), gqv(layers * qs), ek(layers * ks), gkv(layers * ks);
                q.memcpy(eq.data(), aq, eq.size() * sizeof(float)).wait_and_throw();
                q.memcpy(gqv.data(), bq, gqv.size() * sizeof(float)).wait_and_throw();
                q.memcpy(ek.data(), ak, ek.size() * sizeof(float)).wait_and_throw();
                q.memcpy(gkv.data(), bk, gkv.size() * sizeof(float)).wait_and_throw();
                eq.insert(eq.end(), ek.begin(), ek.end()); gqv.insert(gqv.end(), gkv.begin(), gkv.end());
                compare(eq, gqv, "dual_qkv", M, -1, R);
                std::printf("ABBA family=dual_qkv R=%d M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                            R, M, layers, passes, a1, b1, b2, a2);
            }
            sycl::free(aq, q); sycl::free(bq, q); sycl::free(ak, q); sycl::free(bk, q);
        }
    }
};

struct WoAFamily {
    sycl::queue q;
    uint8_t* w;
    float *x, *ref, *got, *tx, *ty;
    std::array<Slot, layers> slots{};
    static constexpr size_t cap = 8 * q6::detail::woa_y_pitch + 16;

    WoAFamily(sycl::queue queue, std::mt19937& rng) : q(queue) {
        const auto host = weights(q6::detail::woa_y_pitch, q6::detail::woa_k, rng);
        w = alloc<uint8_t>(q, host.size()); x = alloc<float>(q, 8 * q6::detail::woa_x_pitch);
        ref = alloc<float>(q, cap); got = alloc<float>(q, cap);
        tx = alloc<float>(q, 8 * q6::detail::woa_k); ty = alloc<float>(q, 8 * q6::detail::woa_n);
        q.memcpy(w, host.data(), host.size()).wait_and_throw();
    }
    ~WoAFamily() {
        for (void* p : {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(ref),
                        static_cast<void*>(got), static_cast<void*>(tx), static_cast<void*>(ty)}) sycl::free(p, q);
        for (auto& s : slots) if (s.w) { sycl::free(s.w, q); sycl::free(s.x, q); }
    }
    void original(const uint8_t* weights_p, const float* attn, float* cat, int M) {
        float* const tx_p = tx;
        float* const ty_p = ty;
        for (int g = 0; g < q6::detail::groups; ++g) {
            q.parallel_for(sycl::range<1>(size_t(M) * q6::detail::woa_k), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / q6::detail::woa_k, k = i % q6::detail::woa_k;
                tx_p[i] = attn[size_t(m) * q6::detail::woa_x_pitch + g * q6::detail::woa_k + k];
            });
            baseline(q, weights_p + size_t(g) * q6::detail::woa_n * q6::detail::row_bytes(q6::detail::woa_k),
                     tx_p, ty_p, q6::detail::woa_n, q6::detail::woa_k, M);
            q.parallel_for(sycl::range<1>(size_t(M) * q6::detail::woa_n), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / q6::detail::woa_n, n = i % q6::detail::woa_n;
                cat[size_t(m) * q6::detail::woa_y_pitch + g * q6::detail::woa_n + n] = ty_p[i];
            });
        }
    }
    void parity(std::mt19937& rng) {
        for (Pattern p : patterns) {
            const auto host_x = inputs(p, q6::detail::woa_x_pitch, rng);
            q.memcpy(x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                auto capture = [&](float* out, bool candidate) {
                    Floats host(cap);
                    q.memset(out, 0xff, cap * sizeof(float));
                    if (candidate) require(q6::launch_dsv41_lossless_strided_woa_1launch_q6k(q, w, x, out, M),
                                           "wo_a launch declined");
                    else original(w, x, out, M);
                    q.memcpy(host.data(), out, cap * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q6::detail::woa_y_pitch; i < cap; ++i)
                        require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "wo_a tail overwritten");
                    host.resize(size_t(M) * q6::detail::woa_y_pitch);
                    return host;
                };
                const auto expected = capture(ref, false), actual = capture(got, true);
                compare(expected, actual, "wo_a", M, p, 1);
                ++parity_cases;
                std::printf("PARITY family=wo_a M=%d pattern=%d R=1 floats=%zu memcmp=0 failures=0\n",
                            M, int(p), actual.size());
            }
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& s : slots) {
            const auto host = weights(q6::detail::woa_y_pitch, q6::detail::woa_k, rng);
            s = {alloc<uint8_t>(q, host.size()), alloc<float>(q, 8 * q6::detail::woa_x_pitch)};
            q.memcpy(s.w, host.data(), host.size()).wait_and_throw();
            const auto host_x = inputs(Random, q6::detail::woa_x_pitch, rng);
            q.memcpy(s.x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
        }
        for (int M = 1; M <= 8; ++M) {
            const size_t stride = size_t(M) * q6::detail::woa_y_pitch, count = layers * stride;
            auto* a = alloc<float>(q, count); auto* b = alloc<float>(q, count);
            auto base = [&](int i) { original(slots[i].w, slots[i].x, a + i * stride, M); };
            auto candidate = [&](int i) {
                require(q6::launch_dsv41_lossless_strided_woa_1launch_q6k(
                    q, slots[i].w, slots[i].x, b + i * stride, M), "wo_a ABBA declined");
            };
            const auto a1 = sample(q, base), b1 = sample(q, candidate);
            const auto b2 = sample(q, candidate), a2 = sample(q, base);
            Floats expected(count), actual(count);
            q.memcpy(expected.data(), a, count * sizeof(float)).wait_and_throw();
            q.memcpy(actual.data(), b, count * sizeof(float)).wait_and_throw();
            compare(expected, actual, "wo_a", M, -1, 1);
            std::printf("ABBA family=wo_a R=1 M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                        M, layers, passes, a1, b1, b2, a2);
            sycl::free(a, q); sycl::free(b, q);
        }
    }
};

void gpu_tests(bool do_parity) {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (5ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    sycl::queue q(device, sycl::property::queue::in_order{});
    std::mt19937 rng(0x21c16b);
    for (int M = 1; M <= 8; ++M) {
        std::printf("CONFIG family=dual_qkv M=%d R=%d\n", M, q6::detail::q6k_dual_cfg(M));
        for (Shape shape : shapes)
            std::printf("CONFIG family=%s M=%d R=%d\n", shape.name, M,
                        q6::detail::q6k_mr_cfg(shape.N, shape.K, M));
    }
    {
        DualFamily family(q); family.init(rng);
        if (do_parity) family.parity(rng);
        family.abba(rng);
    }
    for (Shape shape : shapes) {
        MultiFamily family(q, shape, rng);
        if (do_parity) family.parity(rng);
        family.abba(rng);
    }
    {
        WoAFamily family(q, rng);
        if (do_parity) family.parity(rng);
        family.abba(rng);
    }
    q.wait_and_throw();
    std::printf("GPU 0-ULP failures=0 parity_cases=%zu\n", parity_cases);
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-abba")),
            "device execution requires --gpu or --gpu-abba");
    gpu_tests(!std::strcmp(argv[1], "--gpu"));
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
