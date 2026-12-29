// Wave-21L Track B (Z160). CPU lane oracle and opt-in Card 5 reference gate.
#include "xe2_dsv41_lossless_q5k.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_moe.hpp"
#endif

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace q5 = b70::dsv41_lossless_q5k;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

Bytes weights(int rows, int K, std::mt19937& rng) {
    Bytes w(q5::detail::weight_bytes(rows, K));
    for (size_t b = 0; b < w.size(); b += 176) {
        for (int i = 0; i < 176; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w.data() + b + i, &v, sizeof(v));
        }
        w[b + 1] = 0x04 + (w[b + 1] & 7);
        w[b + 3] = 0x14 + (w[b + 3] & 7);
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
    for (int b = 0; b < K / 256; ++b) {
        const auto* p = w + b * 176;
        const float d = b70::f16_bits_to_f32(p[0] | (p[1] << 8));
        const float dm = b70::f16_bits_to_f32(p[2] | (p[3] << 8));
        for (int j = 0; j < 8; ++j) {
            if ((j / 2) % 2 != lane / 8) continue;
            uint8_t sc, mn;
            b70::get_scale_min_k4(j, p + 4, sc, mn);
            const int start = (lane % 8) * 4;
            auto quant = [&](int i) {
                const int lo = p[48 + (j / 2) * 32 + start + i] >> (4 * (j % 2));
                const int hi = p[16 + start + i] >> j;
                return float((lo & 15) + (hi & 1) * 16);
            };
            const float* v = x + b * 256 + j * 32 + start;
            float dot = quant(0) * v[0];
            for (int i = 1; i < 4; ++i) dot = std::fma(quant(i), v[i], dot);
            acc = std::fma(d * sc, dot, acc);
            acc = std::fma(-(dm * mn), v[0] + v[1] + v[2] + v[3], acc);
        }
    }
    return acc;
}

template<int M, int R>
size_t check_rows(const Bytes& w, const Floats& x, int K) {
    const size_t rb = q5::detail::row_bytes(K);
    for (int lane = 0; lane < 16; ++lane) {
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = w.data() + r * rb;
        float acc[R][M]{};
        q5::detail::accumulate_rows(rows, x.data(), K, lane, acc);
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m) {
                const float ref = reference_lane(rows[r], x.data() + m * K, K, lane);
                require(std::memcmp(&ref, &acc[r][m], sizeof(float)) == 0, "Q5_K lane mismatch");
            }
    }
    return 16 * R * M;
}

template<int R, int M = 1>
size_t check_m(const Bytes& w, const Floats& x, int K) {
    size_t count = check_rows<M, R>(w, x, K);
    if constexpr (M < (R == 4 ? 6 : 8)) count += check_m<R, M + 1>(w, x, K);
    return count;
}

void validation() {
    constexpr uintptr_t w = 0x10000000, x = 0x30000000, y = 0x40000000;
    auto multi = [&](bool ordered, int M, int N, int K, int R) {
        return q5::detail::valid_multi_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                          reinterpret_cast<void*>(y), M, N, K, R);
    };
    require(multi(true, 1, q5::detail::nq_b, q5::detail::kq_b, 2), "valid multi");
    require(!multi(false, 1, q5::detail::nq_b, q5::detail::kq_b, 2), "unordered multi");
    for (int m : {-1, 0, 9}) require(!multi(true, m, q5::detail::nq_b, q5::detail::kq_b, 2), "bad M");
    for (int r : {-1, 0, 1, 3, 5}) require(!multi(true, 1, q5::detail::nq_b, q5::detail::kq_b, r), "bad R");
    require(!multi(true, 7, q5::detail::nq_b, q5::detail::kq_b, 4), "R4 register scope");
    require(!multi(true, 1, 512, 5120, 2), "unsupported shape");
    require(!q5::detail::valid_multi_io(true, nullptr, reinterpret_cast<void*>(x), reinterpret_cast<void*>(y),
                                        1, q5::detail::nq_b, q5::detail::kq_b, 2), "null multi");
    require(!q5::detail::valid_multi_io(true, reinterpret_cast<void*>(w + 8), reinterpret_cast<void*>(x),
                                        reinterpret_cast<void*>(y), 1, q5::detail::nq_b, q5::detail::kq_b, 2),
            "misaligned weight");
    require(!q5::detail::valid_multi_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w),
                                        reinterpret_cast<void*>(y), 1, q5::detail::nq_b, q5::detail::kq_b, 2),
            "aliased multi");

    auto dual = [&](bool ordered, int M, int R) {
        return q5::detail::valid_dual_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w + 0x1000000),
            reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), reinterpret_cast<void*>(y + 0x1000000),
            M, q5::detail::nq, q5::detail::nkv, q5::detail::kqkv, R);
    };
    require(dual(true, 8, 1) && dual(true, 8, 2), "valid dual");
    require(!dual(false, 1, 2), "bad dual queue");
    require(!dual(true, 0, 2), "bad dual M");
    require(!dual(true, 1, 4), "bad dual R");
    require(q5::detail::weight_bytes(q5::detail::nq_b, q5::detail::kq_b) == 28835840, "wq_b bytes");
    require(q5::detail::weight_bytes(q5::detail::no_b, q5::detail::ko_b) == 28835840, "wo_b bytes");
    require(q5::detail::weight_bytes(q5::detail::nsh, q5::detail::ksh) == 8110080, "sh_down bytes");
}

void cpu_tests() {
    validation();
    std::mt19937 rng(0x21c160);
    constexpr std::array<int, 4> ks{q5::detail::kq_b, q5::detail::ko_b, q5::detail::ksh, q5::detail::kqkv};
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

struct Shape { const char* name; int N, K; };
constexpr std::array shapes{Shape{"wq_b", q5::detail::nq_b, q5::detail::kq_b},
                            Shape{"wo_b", q5::detail::no_b, q5::detail::ko_b},
                            Shape{"sh_down", q5::detail::nsh, q5::detail::ksh}};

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

template<int M>
void baseline(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K) {
    dispatch_gemv_mr<GGML_Q5_K, M>(q, w, x, y, N, K);
}

void baseline(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    with_rows_1to8(M, [&](auto rows) { baseline<decltype(rows)::value>(q, w, x, y, N, K); });
}

struct Slot { uint8_t* w; float* x; };

struct MultiFamily {
    DeviceContext& dev;
    sycl::queue& q;
    Shape shape;
    Slot probe;
    float* ref;
    float* got;
    static constexpr size_t capacity = 8 * q5::detail::nq_b + 16;

    MultiFamily(DeviceContext& d, Shape s, std::mt19937& rng) : dev(d), q(d.q), shape(s) {
        auto host = weights(shape.N, shape.K, rng);
        probe = {dev.alloc_dev<uint8_t>(host.size()), dev.alloc_dev<float>(8 * shape.K)};
        q.memcpy(probe.w, host.data(), host.size()).wait_and_throw();
        ref = dev.alloc_dev<float>(capacity);
        got = dev.alloc_dev<float>(capacity);
    }

    void parity(std::mt19937& rng) {
        const size_t bytes = capacity * sizeof(float);
        for (Pattern p : patterns) {
            const auto x = inputs(p, shape.K, rng);
            q.memcpy(probe.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                auto capture = [&](float* out, int R) {
                    Floats host(capacity);
                    q.memset(out, 0xff, bytes);
                    if (R == 0) baseline(q, probe.w, probe.x, out, shape.N, shape.K, M);
                    else require(q5::try_launch_dsv41_lossless_q5k_multi_row(
                                     q, probe.w, probe.x, out, M, shape.N, shape.K, R,
                                     b70::kernel_plan::dsv41_plan()), "multi launch declined");
                    q.memcpy(host.data(), out, bytes).wait_and_throw();
                    for (size_t i = size_t(M) * shape.N; i < capacity; ++i)
                        require(std::bit_cast<uint32_t>(host[i]) == UINT32_MAX, "multi output tail overwritten");
                    host.resize(size_t(M) * shape.N);
                    return host;
                };
                const auto expected = capture(ref, 0);
                for (int R : {2, 4}) {
                    if (R == 4 && M > 6) continue;
                    const auto actual = capture(got, R);
                    compare(expected, actual, shape.name, M, p, R);
                    std::printf("PARITY family=%s M=%d pattern=%d R=%d floats=%zu memcmp=0 failures=0\n",
                                shape.name, M, int(p), R, actual.size());
                }
            }
        }
    }

    void abba(std::mt19937& rng) {
        std::array<Slot, layers> slots;
        for (auto& s : slots) {
            const auto host = weights(shape.N, shape.K, rng);
            s = {dev.alloc_dev<uint8_t>(host.size()), dev.alloc_dev<float>(8 * shape.K)};
            q.memcpy(s.w, host.data(), host.size()).wait_and_throw();
            const auto x = inputs(Random, shape.K, rng);
            q.memcpy(s.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
        }
        for (int M = 1; M <= 6; ++M) {
            const size_t stride = size_t(M) * shape.N, out_bytes = layers * stride * sizeof(float);
            auto* a = dev.alloc_dev<float>(layers * stride);
            auto* b = dev.alloc_dev<float>(layers * stride);
            auto original = [&](int i) { baseline(q, slots[i].w, slots[i].x, a + i * stride, shape.N, shape.K, M); };
            for (int R : {2, 4}) {
                auto candidate = [&](int i) {
                    require(q5::try_launch_dsv41_lossless_q5k_multi_row(
                        q, slots[i].w, slots[i].x, b + i * stride, M, shape.N, shape.K, R,
                        b70::kernel_plan::dsv41_plan()), "multi ABBA launch declined");
                };
                q.memset(a, 0xff, out_bytes);
                q.memset(b, 0xff, out_bytes);
                const auto a1 = sample(q, original);
                const auto b1 = sample(q, candidate);
                const auto b2 = sample(q, candidate);
                const auto a2 = sample(q, original);
                Floats expected(layers * stride), actual(layers * stride);
                q.memcpy(expected.data(), a, out_bytes).wait_and_throw();
                q.memcpy(actual.data(), b, out_bytes).wait_and_throw();
                compare(expected, actual, shape.name, M, -1, R);
                std::printf("ABBA family=%s R=%d M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                            shape.name, R, M, layers, passes, a1, b1, b2, a2);
            }
        }
    }
};

struct DualFamily {
    DeviceContext& dev;
    sycl::queue& q;
    uint8_t *wq, *wkv;
    float* x;
    float *rq, *rk, *gq, *gk;
    static constexpr size_t qcap = 8 * q5::detail::nq + 16, kcap = 8 * q5::detail::nkv + 16;

    DualFamily(DeviceContext& d, std::mt19937& rng) : dev(d), q(d.q) {
        const auto aq = weights(q5::detail::nq, q5::detail::kqkv, rng);
        const auto ak = weights(q5::detail::nkv, q5::detail::kqkv, rng);
        wq = dev.alloc_dev<uint8_t>(aq.size());
        wkv = dev.alloc_dev<uint8_t>(ak.size());
        x = dev.alloc_dev<float>(8 * q5::detail::kqkv);
        q.memcpy(wq, aq.data(), aq.size()).wait_and_throw();
        q.memcpy(wkv, ak.data(), ak.size()).wait_and_throw();
        rq = dev.alloc_dev<float>(qcap); gq = dev.alloc_dev<float>(qcap);
        rk = dev.alloc_dev<float>(kcap); gk = dev.alloc_dev<float>(kcap);
    }

    void parity(std::mt19937& rng) {
        for (Pattern p : patterns) {
            const auto host_x = inputs(p, q5::detail::kqkv, rng);
            q.memcpy(x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                auto capture = [&](float* oq, float* ok, int R) {
                    Floats hq(qcap), hk(kcap);
                    q.memset(oq, 0xff, qcap * sizeof(float));
                    q.memset(ok, 0xff, kcap * sizeof(float));
                    if (R == 0) {
                        baseline(q, wq, x, oq, q5::detail::nq, q5::detail::kqkv, M);
                        baseline(q, wkv, x, ok, q5::detail::nkv, q5::detail::kqkv, M);
                    } else {
                        require(q5::try_launch_dsv41_lossless_dual_qkv(q, wq, wkv, x, oq, ok, M,
                            q5::detail::nq, q5::detail::nkv, q5::detail::kqkv, R), "dual launch declined");
                    }
                    q.memcpy(hq.data(), oq, qcap * sizeof(float)).wait_and_throw();
                    q.memcpy(hk.data(), ok, kcap * sizeof(float)).wait_and_throw();
                    for (size_t i = size_t(M) * q5::detail::nq; i < qcap; ++i)
                        require(std::bit_cast<uint32_t>(hq[i]) == UINT32_MAX, "dual q tail overwritten");
                    for (size_t i = size_t(M) * q5::detail::nkv; i < kcap; ++i)
                        require(std::bit_cast<uint32_t>(hk[i]) == UINT32_MAX, "dual kv tail overwritten");
                    hq.resize(size_t(M) * q5::detail::nq);
                    hk.resize(size_t(M) * q5::detail::nkv);
                    hq.insert(hq.end(), hk.begin(), hk.end());
                    return hq;
                };
                const auto expected = capture(rq, rk, 0);
                for (int R : {1, 2}) {
                    const auto actual = capture(gq, gk, R);
                    compare(expected, actual, "dual_qkv", M, p, R);
                    std::printf("PARITY family=dual_qkv M=%d pattern=%d R=%d floats=%zu memcmp=0 failures=0\n",
                                M, int(p), R, actual.size());
                }
            }
        }
    }

    void abba(std::mt19937& rng) {
        struct DualSlot { uint8_t *q, *k; float* x; };
        std::array<DualSlot, layers> slots;
        for (auto& s : slots) {
            const auto aq = weights(q5::detail::nq, q5::detail::kqkv, rng);
            const auto ak = weights(q5::detail::nkv, q5::detail::kqkv, rng);
            s = {dev.alloc_dev<uint8_t>(aq.size()), dev.alloc_dev<uint8_t>(ak.size()),
                 dev.alloc_dev<float>(8 * q5::detail::kqkv)};
            q.memcpy(s.q, aq.data(), aq.size()).wait_and_throw();
            q.memcpy(s.k, ak.data(), ak.size()).wait_and_throw();
            const auto host_x = inputs(Random, q5::detail::kqkv, rng);
            q.memcpy(s.x, host_x.data(), host_x.size() * sizeof(float)).wait_and_throw();
        }
        for (int M = 1; M <= 6; ++M) {
            const size_t qstride = size_t(M) * q5::detail::nq, kstride = size_t(M) * q5::detail::nkv;
            auto* aq = dev.alloc_dev<float>(layers * qstride); auto* bq = dev.alloc_dev<float>(layers * qstride);
            auto* ak = dev.alloc_dev<float>(layers * kstride); auto* bk = dev.alloc_dev<float>(layers * kstride);
            auto original = [&](int i) {
                baseline(q, slots[i].q, slots[i].x, aq + i * qstride, q5::detail::nq, q5::detail::kqkv, M);
                baseline(q, slots[i].k, slots[i].x, ak + i * kstride, q5::detail::nkv, q5::detail::kqkv, M);
            };
            for (int R : {1, 2}) {
                auto candidate = [&](int i) {
                    require(q5::try_launch_dsv41_lossless_dual_qkv(q, slots[i].q, slots[i].k, slots[i].x,
                        bq + i * qstride, bk + i * kstride, M, q5::detail::nq, q5::detail::nkv,
                        q5::detail::kqkv, R), "dual ABBA launch declined");
                };
                q.memset(aq, 0xff, layers * qstride * sizeof(float));
                q.memset(bq, 0xff, layers * qstride * sizeof(float));
                q.memset(ak, 0xff, layers * kstride * sizeof(float));
                q.memset(bk, 0xff, layers * kstride * sizeof(float));
                const auto a1 = sample(q, original);
                const auto b1 = sample(q, candidate);
                const auto b2 = sample(q, candidate);
                const auto a2 = sample(q, original);
                Floats eq(layers * qstride), gq_(layers * qstride), ek(layers * kstride), gk_(layers * kstride);
                q.memcpy(eq.data(), aq, eq.size() * sizeof(float)).wait_and_throw();
                q.memcpy(gq_.data(), bq, gq_.size() * sizeof(float)).wait_and_throw();
                q.memcpy(ek.data(), ak, ek.size() * sizeof(float)).wait_and_throw();
                q.memcpy(gk_.data(), bk, gk_.size() * sizeof(float)).wait_and_throw();
                eq.insert(eq.end(), ek.begin(), ek.end()); gq_.insert(gq_.end(), gk_.begin(), gk_.end());
                compare(eq, gq_, "dual_qkv", M, -1, R);
                std::printf("ABBA family=dual_qkv R=%d M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld memcmp=0\n",
                            R, M, layers, passes, a1, b1, b2, a2);
            }
        }
    }
};

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (6ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    DeviceContext dev(device, 5);
    auto& q = dev.q;
    std::mt19937 rng(0x21c160);
    VerifyScope scope;
    require(verify_chunk_width() == 8, "expected full-width lossless reference");

    {
        DualFamily dual(dev, rng);
        dual.parity(rng);
        dual.abba(rng);
    }
    for (Shape shape : shapes) {
        MultiFamily family(dev, shape, rng);
        family.parity(rng);
        family.abba(rng);
    }
    q.wait_and_throw();
    std::puts("GPU 0-ULP failures=0");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && std::strcmp(argv[1], "--gpu") == 0, "device execution requires --gpu");
    gpu_tests();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
