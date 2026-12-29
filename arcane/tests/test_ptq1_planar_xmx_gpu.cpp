// Wave-17W standalone Card 5 gate. Run with ZE_AFFINITY_MASK=5 or ONEAPI_DEVICE_SELECTOR=level_zero:5.
#include "device.hpp"
#include "models/ptq10_ops.hpp"
#include "../src/models/xe2_ptq1.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70 {

// Supply only the separate gate/up activation used by the XMX dispatcher.
struct Ptq1TestSwiGLU {
    const float *g, *u;
    float* out;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < count) out[i] = (g[i] / (1.0f + sycl::exp(-g[i]))) * u[i];
    }
};

inline void launch_swiglu(sycl::queue& q, const float* g, const float* u, float* out,
                          int m, int n, bool interleaved) {
    if (interleaved) throw std::invalid_argument("expected separate gate/up");
    const size_t count = size_t(m) * n;
    q.parallel_for(sycl::nd_range<1>((count + 127) / 128 * 128, 128), Ptq1TestSwiGLU{g, u, out, count});
}

} // namespace b70

namespace {
using namespace b70;
using Vec = std::vector<float>;
std::mt19937 rng(17023);

struct SplitXF16 {
    const float* x;
    sycl::half* p;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        p[i] = sycl::half(i < count ? std::clamp(x[i], -65504.0f, 65504.0f) : 0.0f);
    }
};

void split_x_f16(sycl::queue& q, const float* x, sycl::half* p, int m, int k) {
    const size_t total = size_t(ptq1::xmx_pad_rows(m)) * k;
    q.parallel_for(sycl::nd_range<1>(total, 128), SplitXF16{x, p, size_t(m) * k});
}

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

template<class T>
std::vector<T> readback(sycl::queue& q, const T* src, size_t count) {
    std::vector<T> v(count);
    q.memcpy(v.data(), src, count * sizeof(T));
    q.wait_and_throw();
    return v;
}

float* upload(DeviceContext& d, const Vec& v) {
    float* dst = d.alloc_dev<float>(v.size());
    d.q.memcpy(dst, v.data(), v.size() * sizeof(float));
    d.q.wait_and_throw();
    return dst;
}

float* random_floats(DeviceContext& d, size_t count) {
    Vec v(count);
    for (auto& f : v) f = std::uniform_real_distribution<float>(-0.25f, 0.25f)(rng);
    return upload(d, v);
}

struct Weight {
    uint8_t* raw;
    ptq1::PlanarSurf surf;
    std::vector<uint8_t> host;

    Weight(DeviceContext& d, int n, int k, bool dyadic = false)
        : raw(d.alloc_dev<uint8_t>(size_t(n) * (k / 128) * 28)),
          surf{d.alloc_dev<uint32_t>(ptq1::planar_trit_bytes(n, k) / 4),
               d.alloc_dev<uint32_t>(ptq1::planar_scale_bytes(n, k) / 4), n, k},
          host(size_t(n) * (k / 128) * 28) {
        // Exercise odd final pairs, signed zero, subnormals and both scale signs.
        constexpr uint16_t scales[] = {0x3400, 0xbc00, 0x3e00, 0xb800, 0x3000,
                                       0x8000, 0x0001, 0x83ff, 0x3555, 0xb911};
        for (auto& b : host) b = uint8_t(rng());
        for (size_t i = 0; i < host.size(); i += 28) {
            const uint16_t bits = scales[rng() % (dyadic ? 5 : std::size(scales))];
            host[i + 26] = uint8_t(bits);
            host[i + 27] = uint8_t(bits >> 8);
        }
        d.q.memcpy(raw, host.data(), host.size());
        ptq1::launch_repack_planar(d.q, raw, surf, n, k);
        d.q.wait_and_throw();
        require(ptq1::planar_ok(&surf, n, k), "invalid planar surface");
    }

    // Independent byte codec, including the unused half of an odd tail.
    void check_repack(sycl::queue& q) const {
        const int blocks = surf.K / 128;
        const size_t count = size_t((surf.N + 1) / 2) * blocks;
        const auto trits = readback(q, surf.trits, count * 16);
        const auto scales = readback(q, surf.scales, count);
        for (size_t i = 0; i < count; ++i) for (int h = 0; h < 2; ++h) {
            const int row = std::min(2 * int(i / blocks) + h, surf.N - 1);
            const uint8_t* w = host.data() + (row * blocks + i % blocks) * 28;
            if (uint16_t(scales[i] >> (16 * h)) != rd_u16(w + 26))
                throw std::runtime_error("scale bits at pair-block " + std::to_string(i));
            for (int j = 0; j < 128; ++j) {
                const uint32_t word = trits[i * 16 + j / 8];
                const int enc = (word >> (16 * h + 2 * (j % 8))) & 3u;
                if (enc != ptq10::trit_at(w, j) + 1)
                    throw std::runtime_error("trit bits at pair-block " + std::to_string(i));
            }
        }
    }
};

constexpr int guard = 16;
constexpr float canary = -123456.75f;

void reset(sycl::queue& q, float* dst, int count) {
    q.fill(dst, 0.375f, count);
    q.fill(dst + count, canary, guard);
}

Vec result(sycl::queue& q, float* dst, int count) {
    auto v = readback(q, dst, count + guard);
    for (int i = count; i < count + guard; ++i) require(v[i] == canary, "output tail overwritten");
    v.resize(count);
    return v;
}

void exact(const Vec& got, const Vec& ref, const std::string& label) {
    require(got.size() == ref.size(), "size mismatch");
    for (size_t i = 0; i < ref.size(); ++i) {
        const uint32_t a = std::bit_cast<uint32_t>(got[i]), b = std::bit_cast<uint32_t>(ref[i]);
        if (a != b || !std::isfinite(got[i]))
            throw std::runtime_error(label + " output " + std::to_string(i) + " bits " +
                                     std::to_string(a) + " expected " + std::to_string(b));
    }
}

void gate1(DeviceContext& d, int n, int k) {
    auto& q = d.q;
    Weight a(d, n, k), b(d, n, k), c(d, n, k);
    a.check_repack(q);
    auto* x = random_floats(d, 256 * k);
    auto* bias = random_floats(d, n);
    auto buffer = [&] { return d.alloc_dev<float>(256 * n + guard); };
    float *ya = buffer(), *yb = buffer(), *yc = buffer(), *yg = buffer(), *ref = buffer();
    for (int m : {1, 2, 4, 7, 8, 15, 16, 17, 31, 32, 33, 256}) {
        const std::string shape = " N=" + std::to_string(n) + " K=" + std::to_string(k) + " M=" + std::to_string(m);
        auto raw = [&](const Weight& w, int rows, const float* offset = nullptr, bool add = false) {
            reset(q, ref, rows * m);
            require(ptq1::try_launch_gemm(q, w.raw, x, ref, rows, k, m, offset, add, GGML_PTQ1_0), "raw SIMT");
            return result(q, ref, rows * m);
        };
        for (int rows : {n, n == 512 ? 256 : 0, n >= 33 ? n - 5 : 0}) {
            if (!rows) continue;
            for (bool add : {false, true}) for (bool use_bias : {false, true}) {
                const float* offset = use_bias ? bias : nullptr;
                reset(q, ya, rows * m);
                // Use a different valid raw matrix as a tripwire for accidental fallback.
                require(ptq1::try_launch_gemm(q, c.raw, x, ya, rows, k, m, offset, add, GGML_PTQ1_0,
                                               false, nullptr, &a.surf), "planar SIMT");
                exact(result(q, ya, rows * m), raw(a, rows, offset, add),
                      "GEMM" + shape + " rows=" + std::to_string(rows));
            }
        }
        for (bool planar : {false, true}) {
            float* dst = planar ? ya : ref;
            reset(q, dst, n * m);
            require(ptq1::launch_ptq1_gate_up_swiglu(q, planar ? c.raw : a.raw, planar ? c.raw : b.raw,
                                                     x, dst, n, k, m, false, nullptr, nullptr, nullptr,
                                                     planar ? &a.surf : nullptr, planar ? &b.surf : nullptr),
                    "SIMT GU");
        }
        exact(result(q, ya, n * m), result(q, ref, n * m), "SwiGLU" + shape);

        const int kv = n - 1;
        reset(q, ya, n * m);
        reset(q, yb, kv * m);
        ptq1::launch_planar_packed_336<false>(q, x, m, k, {&a.surf, ya, n}, {&b.surf, yb, kv});
        exact(result(q, ya, n * m), raw(a, n), "QKV" + shape);
        const auto expected_k = raw(b, kv);
        exact(result(q, yb, kv * m), expected_k, "Z" + shape);

        const int width = n / 2, hd = width % 4 == 0 ? 4 : 1;
        reset(q, ya, width * m);
        reset(q, yg, width * m);
        reset(q, yb, kv * m);
        reset(q, yc, kv * m);
        ptq1::launch_planar_packed_336<false>(q, x, m, k, {&a.surf, ya, width * 2},
                                              {&b.surf, yb, kv}, {&c.surf, yc, kv}, yg, hd);
        const auto full = raw(a, width * 2);
        Vec query(m * width), gate(m * width);
        for (int i = 0; i < m * width; ++i) {
            const int j = (i / hd) * (2 * hd) + i % hd;
            query[i] = full[j];
            gate[i] = full[j + hd];
        }
        exact(result(q, ya, width * m), query, "Q" + shape);
        exact(result(q, yg, width * m), gate, "Q gate" + shape);
        exact(result(q, yb, kv * m), expected_k, "K" + shape);
        exact(result(q, yc, kv * m), raw(c, kv), "V" + shape);
    }
}

void gate2(DeviceContext& d, int n) {
    constexpr int k = 256;
    auto& q = d.q;
    Weight small_m(d, n, k, true), large_m(d, n, k);
    Vec x(64 * k), bias(n);
    // FP16 rounding is observable. For the scalar oracle every product and
    // intermediate sum is exactly representable regardless of DPAS grouping.
    for (auto& v : x) v = (rng() & 1 ? 1.f : -1.f) * (1.f + (rng() % 32) / 8.f) + 0x1p-14f;
    for (auto& v : bias) v = (int(rng() % 63) - 31) / 16.f;
    auto *dx = upload(d, x), *db = upload(d, bias);
    auto* packed = d.alloc_dev<sycl::half>(64 * k);
    auto *out = d.alloc_dev<float>(64 * n + guard), *ref = d.alloc_dev<float>(64 * n + guard);
    Vec scalar(15 * n);
    for (int m = 0; m < 15; ++m) for (int row = 0; row < n; ++row) {
        float sum = 0;
        for (int j = 0; j < k; ++j) {
            const auto* block = small_m.host.data() + (row * (k / 128) + j / 128) * 28;
            const float w = ptq10::trit_at(block, j % 128) * ptq10::block_scale<true>(block);
            sum += float(sycl::half(x[m * k + j])) * w;
        }
        scalar[m * n + row] = sum;
    }
    Vec first;
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 33, 64}) {
        VerifyScope verify(m <= 8);
        const auto& w = m < 16 ? small_m : large_m;
        const int tm = m <= 8 ? 8 : m < 16 ? 16 : 32;
        require(ptq1::xmx_eligible(true, n, k, m) && ptq1::xmx_tile_m(m) == tm &&
                ptq1::xmx_pad_rows(m) == ((m + tm - 1) / tm) * tm, "XMX dispatch");
        split_x_f16(q, dx, packed, m, k);
        for (int rows : {n, n >= 21 ? n - 5 : 0}) {
            if (!rows) continue;
            for (bool add : {false, true}) for (bool use_bias : {false, true}) {
                const float* offset = use_bias ? db : nullptr;
                reset(q, out, m * rows);
                const auto* alternate = m < 16 ? large_m.raw : small_m.raw;
                ptq1::launch_xmx(q, alternate, packed, out, rows, k, m, offset, add, &w.surf);
                const auto got = result(q, out, m * rows);
                Vec expected;
                if (m >= 16) {
                    reset(q, ref, m * rows);
                    ptq1::launch_xmx(q, w.raw, packed, ref, rows, k, m, offset, add);
                    expected = result(q, ref, m * rows);
                } else {
                    expected.resize(static_cast<size_t>(m) * rows);
                    for (int mi = 0; mi < m; ++mi) for (int r = 0; r < rows; ++r) {
                        float val = scalar[static_cast<size_t>(mi) * n + r];
                        if (use_bias) val += bias[r];
                        if (add) val += 0.375f;
                        expected[static_cast<size_t>(mi) * rows + r] = val;
                    }
                    if (!use_bias && !add && rows == n) {
                        if (m == 1) first = got;
                        else exact(Vec(got.begin(), got.begin() + n), first, "XMX row 0");
                    }
                    // Also check raw fallback with 8/16-row packed tiles.
                    reset(q, ref, m * rows);
                    ptq1::launch_xmx(q, w.raw, packed, ref, rows, k, m, offset, add, nullptr);
                    exact(result(q, ref, m * rows), expected,
                          "Raw XMX fallback M=" + std::to_string(m) + " rows=" + std::to_string(rows));
                }
                exact(got, expected, "XMX M=" + std::to_string(m) + " rows=" + std::to_string(rows));
            }
        }
    }
    // Check launch_ptq1_gate_up_swiglu XMX path (allow_xmx = true) at m=4 and m=17.
    {
        auto *dg = d.alloc_dev<float>(32 * n + guard), *du = d.alloc_dev<float>(32 * n + guard);
        auto *dact = d.alloc_dev<float>(32 * n + guard), *dact_ref = d.alloc_dev<float>(32 * n + guard);
        for (int m : {4, 17}) {
            VerifyScope verify(m <= 8);
            split_x_f16(q, dx, packed, m, k);
            reset(q, dg, m * n); reset(q, du, m * n); reset(q, dact, m * n); reset(q, dact_ref, m * n);
            require(ptq1::launch_ptq1_gate_up_swiglu(q, small_m.raw, large_m.raw, dx, dact, n, k, m,
                                                     true, packed, dg, du, &small_m.surf, &large_m.surf),
                    "XMX GU planar");
            reset(q, dg, m * n); reset(q, du, m * n);
            ptq1::launch_xmx(q, small_m.raw, packed, dg, n, k, m, nullptr, false, &small_m.surf);
            ptq1::launch_xmx(q, large_m.raw, packed, du, n, k, m, nullptr, false, &large_m.surf);
            b70::launch_swiglu(q, dg, du, dact_ref, m, n, false);
            exact(result(q, dact, m * n), result(q, dact_ref, m * n), "XMX GU SwiGLU M=" + std::to_string(m));
        }
    }
}

void benchmark(DeviceContext& d, const char* name, int k, int n, bool gu) {
    constexpr int copies = 8, reps = 40;
    auto& q = d.q;
    // Rotate independent buffers so even QKV sweeps more than the L2 capacity.
    std::vector<Weight> weights;
    for (int i = 0; i < copies * (gu ? 2 : 1); ++i) {
        weights.emplace_back(d, n, k);
        std::vector<uint8_t>().swap(weights.back().host);
    }
    auto* x = random_floats(d, 256 * k);
    auto* packed = d.alloc_dev<sycl::half>(256 * k);
    auto* y = d.alloc_dev<float>(256 * n);
    auto* gate = gu ? d.alloc_dev<float>(256 * n) : nullptr;
    auto* up = gu ? d.alloc_dev<float>(256 * n) : nullptr;
    for (int m : {1, 4, 32, 256}) for (int mode : {0, 1, 2}) {
        const bool planar = mode != 0, xmx = mode == 2;
        require(!xmx || ptq1::xmx_eligible(true, n, k, m), "XMX benchmark unavailable");
        auto run = [&](int i) {
            const auto& a = weights[i % copies];
            const auto* pa = planar ? &a.surf : nullptr;
            if (xmx) split_x_f16(q, x, packed, m, k);
            if (gu) {
                const auto& b = weights[i % copies + copies];
                if (!ptq1::launch_ptq1_gate_up_swiglu(q, a.raw, b.raw, x, y, n, k, m, xmx, packed,
                                                       gate, up, pa, planar ? &b.surf : nullptr))
                    throw std::runtime_error("GU benchmark dispatch failed");
            } else if (!ptq1::try_launch_gemm(q, a.raw, x, y, n, k, m, nullptr, false,
                                               GGML_PTQ1_0, xmx, packed, pa)) {
                throw std::runtime_error("GEMM benchmark dispatch failed");
            }
        };
        for (int i = 0; i < copies; ++i) run(i);
        q.wait_and_throw();
        const double start = now_s();
        for (int i = 0; i < reps; ++i) run(i);
        q.wait_and_throw();
        const double us = (now_s() - start) * 1e6 / reps;
        // Effective weight bytes once per call. Include packing and SwiGLU in elapsed time.
        const size_t bytes = planar ? ptq1::planar_trit_bytes(n, k) + ptq1::planar_scale_bytes(n, k)
                                    : size_t(n) * (k / 128) * 28;
        std::printf("%s K=%d N=%d M=%d %s reps=%d mean_us=%.2f weight_GB/s=%.2f\n", name, k, n, m,
                    xmx ? "planar_XMX" : planar ? "planar_SIMT" : "raw_SIMT", reps, us,
                    bytes * (gu ? 2.0 : 1.0) / (us * 1000.0));
    }
}
} // namespace

int main() try {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require(mask ? std::string(mask) == "5" : selector && std::string(selector) == "level_zero:5",
            "select Card 5 with ZE_AFFINITY_MASK=5 or ONEAPI_DEVICE_SELECTOR=level_zero:5");
    for (const char* flag : {"B70_PTQ1_FAST", "B70_PTQ1_PLANAR", "B70_PTQ1_FUSE_GU",
                             "B70_PTQ1_XMX", "B70_PTQ1_XMX_M8", "B70_PTQ1_PLANAR_XMX"})
        require(setenv(flag, "1", 1) == 0, flag);
    require(setenv("B70_PTQ1_PAIR_336", "0", 1) == 0, "raw SIMT control");
    const auto gpus = b70::enumerate_intel_gpus();
    require(gpus.size() == 1 && gpus[0].get_backend() == sycl::backend::ext_oneapi_level_zero,
            "expected one Level Zero device");
    b70::DeviceContext d(gpus[0], 5);
    for (int n : {16, 17, 18, 33, 512, 1024, 5120}) for (int k : {128, 256, 5120}) gate1(d, n, k);
    std::puts("GATE 1 PASS 0-ULP repack, SIMT, shortlist, GU, QKV+Z, split Q+K+V");
    for (int n : {16, 17, 33}) gate2(d, n);
    std::puts("GATE 2 PASS 0-ULP XMX MT=1/2 scalar FP16 and MT=4 raw XMX");
    benchmark(d, "GU", 5120, 17408, true);
    benchmark(d, "down", 17408, 5120, false);
    benchmark(d, "QKV", 5120, 10240, false);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
