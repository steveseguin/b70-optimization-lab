// Wave-NC7 Track B GPU tests for hyperconnection V2 in models/nemochonk_ops.hpp (Track A's xetile16 excluded):
//   - launch_hc_write(..., hc_v2=true): float4-vectorized HcWriteV2Kernel (D%4==0 & 16B alignment) + scalar fallback
//   - launch_hc_read_norm(..., hc_v2=true), launch_hc_read2_norm(..., hc_v2=true): SLM v-staging + unroll-4 variants
//   - launch_hc_write_read_norm(..., hc_v2=true): fused write+read SLM v-staging variant
//   - launch_hc_write_read2_norm (NEW: fused hc_write + next hc_read2_norm in 1 launch, hc_v2=true, and unfused
//     hc_v2=false path), including u == out1 / u == out2 exact in-place aliasing and 28-block production-chain parity.
// Strict null / invalid-argument / overlap rejection tests + 64 MiB L2-flushed cold 28-block ABBA benchmarks.
//
// Kernel budget: B70_NEMOCHONK_CORE_ONLY and only HC launchers referenced -> 9 distinct kernel types total
// (HcWriteKernel, HcWriteV2Kernel, HcReadNormKernel, HcReadNormV2Kernel, HcRead2NormKernel, HcRead2NormV2Kernel,
// HcWriteReadNormKernel, HcWriteReadNormV2Kernel, HcWriteRead2NormV2Kernel). The test itself submits zero custom
// parallel_for/memset kernels (L2 flushes use q.memcpy). Every parity check is std::memcmp == 0 (0 ULP).
//
// Build from arcane/ (Neon runs on solo Card 0 after Track B finishes):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel -std=c++20 -O2 -Wall -Wextra -Werror
//        -Wno-overriding-option -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        -Isrc -Iinclude tests/test_nemochonk_nc7_ops_gpu.cpp -o /tmp/test_nemochonk_nc7_ops_gpu
//   python3 -B tests/arcane_zeinfo.py /tmp/test_nemochonk_nc7_ops_gpu   # expect grf=128 spills=0 priv=0 tb=0
//   timeout 300 /tmp/test_nemochonk_nc7_ops_gpu --card 0
#ifndef B70_NEMOCHONK_CORE_ONLY
#define B70_NEMOCHONK_CORE_ONLY 1
#endif

#include <sycl/sycl.hpp>

#include "models/nemochonk_ops.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nc = b70::nemochonk;

namespace {

constexpr uint32_t kFillBits = 0x3C3C7A7Au;
constexpr uint32_t kGuardBits = 0x5BD1E995u;

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    if (failures <= 60) std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

void expect_bits(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    ++checks;
    if (got.size() == want.size() &&
        (got.empty() || std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0))
        return;
    ++failures;
    if (failures <= 60)
        std::fprintf(stderr, "FAIL %s (sizes %zu vs %zu)\n", what.c_str(), got.size(), want.size());
}

struct DevF {
    sycl::queue& q;
    float* alloc = nullptr;
    float* data = nullptr;
    size_t n = 0;
    static constexpr size_t G = 32;

    DevF(sycl::queue& q_, size_t n_, bool sentinel = false) : q(q_), n(n_) {
        std::vector<uint32_t> tmp(n + 2 * G, kGuardBits);
        for (size_t i = 0; i < n; ++i) tmp[G + i] = sentinel ? kFillBits : 0u;
        alloc = sycl::malloc_device<float>(n + 2 * G, q);
        if (!alloc) throw std::runtime_error("sycl::malloc_device failed");
        try {
            q.memcpy(alloc, tmp.data(), tmp.size() * sizeof(uint32_t)).wait_and_throw();
        } catch (...) {
            sycl::free(alloc, q);
            alloc = nullptr;
            data = nullptr;
            throw;
        }
        data = alloc + G;
    }
    ~DevF() {
        if (alloc) {
            q.wait();
            sycl::free(alloc, q);
        }
    }
    DevF(const DevF&) = delete;
    DevF& operator=(const DevF&) = delete;

    void put(const std::vector<float>& v) {
        if (!v.empty()) q.memcpy(data, v.data(), v.size() * sizeof(float)).wait_and_throw();
    }
    std::vector<float> get(size_t count) const {
        std::vector<float> v(count);
        if (count) q.memcpy(v.data(), data, count * sizeof(float)).wait_and_throw();
        return v;
    }
    bool all_sentinel() const {
        std::vector<uint32_t> got(n);
        if (n) q.memcpy(got.data(), data, n * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : got) if (x != kFillBits) return false;
        return true;
    }
    void fill_sentinel() {
        std::vector<uint32_t> tmp(n, kFillBits);
        q.memcpy(data, tmp.data(), n * sizeof(uint32_t)).wait_and_throw();
    }
    bool guards_ok() const {
        std::vector<uint32_t> h(G), t(G);
        q.memcpy(h.data(), alloc, G * sizeof(uint32_t)).wait_and_throw();
        q.memcpy(t.data(), alloc + G + n, G * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : h) if (x != kGuardBits) return false;
        for (uint32_t x : t) if (x != kGuardBits) return false;
        return true;
    }
};

template <class Fn>
bool throws_ia(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <class Fn>
bool no_throw(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
    return true;
}

float fbits(uint32_t u) { return std::bit_cast<float>(u); }

void fill_vals(std::vector<float>& v, int mode, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        const size_t k = (i * 17 + 3) % 257;
        if (mode == 0) {
            if (k == 0) v[i] = -0.0f;
            else if (k == 1) v[i] = 0.0f;
            else if (k == 2) v[i] = fbits(0x00000001u);
            else if (k == 3) v[i] = fbits(0x80000001u);
            else if (k == 4) v[i] = 1e-40f;
            else if (k == 5) v[i] = -1e-40f;
            else v[i] = nd(rng);
        } else if (mode == 1) {
            // Signed zeros and pure subnormals (finite, no NaN/Inf).
            if (i % 3 == 0) v[i] = -0.0f;
            else if (i % 3 == 1) v[i] = fbits(1u + uint32_t(i % 1024u));
            else v[i] = fbits(0x80000000u | (1u + uint32_t(i % 512u)));
        } else if (mode == 2) {
            const float mag = (i % 7 == 0) ? 64.0f : (i % 5 == 0) ? 1e-6f : 3.25f;
            v[i] = nd(rng) * mag;
            if (i % 19 == 0) v[i] = -0.0f;
        } else {
            // Small magnitudes near RMS eps scale so sum/D + eps rounding is stressed.
            v[i] = nd(rng) * 3e-3f + (i % 11 == 0 ? 3.16e-3f : 0.0f);
            if (i % 23 == 0) v[i] = 0.0f;
        }
    }
}

sycl::queue make_queue(int card) {
    std::vector<sycl::device> gpus;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
    if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (card < 0 || static_cast<size_t>(card) >= gpus.size())
        throw std::runtime_error("requested --card out of range");
    return sycl::queue(gpus[static_cast<size_t>(card)],
                       sycl::property_list{sycl::property::queue::in_order{},
                                           sycl::property::queue::enable_profiling{}});
}

void test_hc_write_v2(sycl::queue& q) {
    std::mt19937 rng(20261228u);
    for (int E : {1, 63, 64, 65, 68, 127, 132, 3072, 3076}) {
        DevF dS0(q, size_t(8) * 3 * E), dS1(q, size_t(8) * 3 * E);
        DevF dMix(q, 9), dWw(q, 3), dU(q, size_t(8) * E), dUb(q, size_t(8) * E + 8);
        for (int M : {1, 2, 3, 4, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(size_t(8) * 3 * E), mix(9), ww(3), u(size_t(M) * E);
                fill_vals(s, mode, rng); fill_vals(mix, mode, rng); fill_vals(ww, mode, rng); fill_vals(u, mode, rng);
                dS0.put(s); dS1.put(s); dMix.put(mix); dWw.put(ww); dU.put(u);
                nc::launch_hc_write(q, dS0.data, dMix.data, dWw.data, dU.data, M, E, false);
                nc::launch_hc_write(q, dS1.data, dMix.data, dWw.data, dU.data, M, E, true);
                q.wait_and_throw();
                expect_bits(dS1.get(size_t(M) * 3 * E), dS0.get(size_t(M) * 3 * E),
                            "hc_write v2 streams memcmp E=" + std::to_string(E) + " M=" + std::to_string(M) +
                            " mode=" + std::to_string(mode));
            }
        }
        // Unaligned (4B but not 16B) u pointer exercises the safe scalar fallback on aligned D=64.
        if (E == 64) {
            std::vector<float> s(size_t(8) * 3 * E, 0.125f), mix(9, 0.25f), ww(3, -0.5f), ubig(size_t(8) * E + 8, 0.0f);
            fill_vals(ubig, 0, rng);
            dS0.put(s); dS1.put(s); dMix.put(mix); dWw.put(ww); dUb.put(ubig);
            nc::launch_hc_write(q, dS0.data, dMix.data, dWw.data, dUb.data + 1, 4, E, false);
            nc::launch_hc_write(q, dS1.data, dMix.data, dWw.data, dUb.data + 1, 4, E, true);
            q.wait_and_throw();
            expect_bits(dS1.get(size_t(4) * 3 * E), dS0.get(size_t(4) * 3 * E),
                        "hc_write v2 unaligned u fallback memcmp E=64");
        }
        check(dS0.guards_ok() && dS1.guards_ok(), "hc_write v2 guards intact E=" + std::to_string(E));
    }
}

void test_hc_norms_v2(sycl::queue& q) {
    std::mt19937 rng(777123u);
    const float eps = nc::kRmsEps;
    for (int E : {1, 63, 64, 65, 127, 3072}) {
        DevF dS(q, size_t(8) * 3 * E), dW1(q, 3), dN1(q, E), dW2(q, 3), dN2(q, E);
        DevF o1_v1(q, size_t(8) * E), o2_v1(q, size_t(8) * E), o1_v2s(q, size_t(8) * E), o2_v2s(q, size_t(8) * E);
        DevF o1_r1(q, size_t(8) * E), o2_r1(q, size_t(8) * E), o1_r2(q, size_t(8) * E), o2_r2(q, size_t(8) * E);
        for (int M : {1, 2, 4, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(size_t(8) * 3 * E), w1(3), n1(E), w2(3), n2(E);
                fill_vals(s, mode, rng); fill_vals(w1, mode, rng); fill_vals(n1, mode, rng);
                fill_vals(w2, mode, rng); fill_vals(n2, mode, rng);
                dS.put(s); dW1.put(w1); dN1.put(n1); dW2.put(w2); dN2.put(n2);
                const std::string tag = " E=" + std::to_string(E) + " M=" + std::to_string(M) +
                                        " mode=" + std::to_string(mode);
                nc::launch_hc_read_norm(q, dS.data, dW1.data, dN1.data, o1_v1.data, M, E, eps, false);
                nc::launch_hc_read_norm(q, dS.data, dW2.data, dN2.data, o2_v1.data, M, E, eps, false);
                nc::launch_hc_read_norm(q, dS.data, dW1.data, dN1.data, o1_v2s.data, M, E, eps, true);
                nc::launch_hc_read_norm(q, dS.data, dW2.data, dN2.data, o2_v2s.data, M, E, eps, true);
                nc::launch_hc_read2_norm(q, dS.data, dW1.data, dN1.data, o1_r1.data, dW2.data, dN2.data, o2_r1.data,
                                         M, E, eps, false);
                nc::launch_hc_read2_norm(q, dS.data, dW1.data, dN1.data, o1_r2.data, dW2.data, dN2.data, o2_r2.data,
                                         M, E, eps, true);
                q.wait_and_throw();
                expect_bits(o1_v2s.get(size_t(M) * E), o1_v1.get(size_t(M) * E), "hc_read_norm v2 w1" + tag);
                expect_bits(o2_v2s.get(size_t(M) * E), o2_v1.get(size_t(M) * E), "hc_read_norm v2 w2" + tag);
                expect_bits(o1_r1.get(size_t(M) * E), o1_v1.get(size_t(M) * E), "hc_read2_norm v1 out1 vs read1" + tag);
                expect_bits(o2_r1.get(size_t(M) * E), o2_v1.get(size_t(M) * E), "hc_read2_norm v1 out2 vs read2" + tag);
                expect_bits(o1_r2.get(size_t(M) * E), o1_v1.get(size_t(M) * E), "hc_read2_norm v2 out1" + tag);
                expect_bits(o2_r2.get(size_t(M) * E), o2_v1.get(size_t(M) * E), "hc_read2_norm v2 out2" + tag);
            }
        }
        check(dS.guards_ok() && o1_v2s.guards_ok() && o1_r2.guards_ok() && o2_r2.guards_ok(),
              "hc norms v2 guards intact E=" + std::to_string(E));
    }
}

void test_hc_write_read_v2(sycl::queue& q) {
    std::mt19937 rng(99177u);
    const float eps = nc::kRmsEps;
    for (int E : {1, 63, 64, 65, 127, 3072}) {
        DevF dSref(q, size_t(8) * 3 * E), dSc1(q, size_t(8) * 3 * E), dSc2(q, size_t(8) * 3 * E);
        DevF dMix(q, 9), dWw(q, 3), dRw(q, 3), dFn(q, E);
        DevF dU(q, size_t(8) * E), dOref(q, size_t(8) * E), dO1(q, size_t(8) * E), dO2(q, size_t(8) * E);
        DevF dSref2(q, size_t(8) * 3 * E), uv1(q, size_t(8) * E), uv2(q, size_t(8) * E), uref(q, size_t(8) * E);
        for (int M : {1, 2, 4, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(size_t(8) * 3 * E), mix(9), ww(3), rw(3), fn(E), u(size_t(M) * E);
                fill_vals(s, mode, rng); fill_vals(mix, mode, rng); fill_vals(ww, mode, rng);
                fill_vals(rw, mode, rng); fill_vals(fn, mode, rng); fill_vals(u, mode, rng);
                dMix.put(mix); dWw.put(ww); dRw.put(rw); dFn.put(fn); dU.put(u);
                dSref.put(s); dSc1.put(s); dSc2.put(s); dSref2.put(s);
                const std::string tag = " E=" + std::to_string(E) + " M=" + std::to_string(M) +
                                        " mode=" + std::to_string(mode);
                nc::launch_hc_write(q, dSref.data, dMix.data, dWw.data, dU.data, M, E, false);
                nc::launch_hc_read_norm(q, dSref.data, dRw.data, dFn.data, dOref.data, M, E, eps, false);
                nc::launch_hc_write_read_norm(q, dSc1.data, dMix.data, dWw.data, dU.data, dRw.data, dFn.data,
                                              dO1.data, M, E, eps, false);
                nc::launch_hc_write_read_norm(q, dSc2.data, dMix.data, dWw.data, dU.data, dRw.data, dFn.data,
                                              dO2.data, M, E, eps, true);
                q.wait_and_throw();
                expect_bits(dSc1.get(size_t(M) * 3 * E), dSref.get(size_t(M) * 3 * E), "hc_write_read v1 streams" + tag);
                expect_bits(dSc2.get(size_t(M) * 3 * E), dSref.get(size_t(M) * 3 * E), "hc_write_read v2 streams" + tag);
                expect_bits(dO1.get(size_t(M) * E), dOref.get(size_t(M) * E), "hc_write_read v1 out" + tag);
                expect_bits(dO2.get(size_t(M) * E), dOref.get(size_t(M) * E), "hc_write_read v2 out" + tag);

                // Exact u == out in-place aliasing on both v1 and v2 (fresh identical streams).
                dSref2.put(s); dSc1.put(s); dSc2.put(s);
                uref.put(u); uv1.put(u); uv2.put(u);
                nc::launch_hc_write(q, dSref2.data, dMix.data, dWw.data, uref.data, M, E, false);
                nc::launch_hc_read_norm(q, dSref2.data, dRw.data, dFn.data, uref.data, M, E, eps, false);
                nc::launch_hc_write_read_norm(q, dSc1.data, dMix.data, dWw.data, uv1.data, dRw.data, dFn.data,
                                              uv1.data, M, E, eps, false);
                nc::launch_hc_write_read_norm(q, dSc2.data, dMix.data, dWw.data, uv2.data, dRw.data, dFn.data,
                                              uv2.data, M, E, eps, true);
                q.wait_and_throw();
                expect_bits(uv1.get(size_t(M) * E), uref.get(size_t(M) * E), "hc_write_read v1 u==out" + tag);
                expect_bits(uv2.get(size_t(M) * E), uref.get(size_t(M) * E), "hc_write_read v2 u==out" + tag);
            }
        }
        check(dSref.guards_ok() && dSc1.guards_ok() && dSc2.guards_ok(), "write_read v2 guards intact");
    }
}

void test_hc_write_read2_norm(sycl::queue& q) {
    std::mt19937 rng(1357911u);
    const float eps = nc::kRmsEps;
    for (int E : {1, 63, 64, 65, 127, 3072}) {
        DevF dSref(q, size_t(8) * 3 * E), dSref2(q, size_t(8) * 3 * E), dSc(q, size_t(8) * 3 * E), dSp(q, size_t(8) * 3 * E);
        DevF dSi1(q, size_t(8) * 3 * E), dSi2(q, size_t(8) * 3 * E);
        DevF dMix(q, 9), dWw(q, 3), dW1(q, 3), dN1(q, E), dW2(q, 3), dN2(q, E);
        DevF o1A(q, size_t(8) * E), o2A(q, size_t(8) * E), o1B(q, size_t(8) * E), o2B(q, size_t(8) * E);
        DevF o1V(q, size_t(8) * E), o2V(q, size_t(8) * E), o1P(q, size_t(8) * E), o2P(q, size_t(8) * E);
        DevF uD(q, size_t(8) * E);
        DevF in1V(q, size_t(8) * E), in2V(q, size_t(8) * E), oOut1V(q, size_t(8) * E), oOut2V(q, size_t(8) * E);
        DevF in1P(q, size_t(8) * E), in2P(q, size_t(8) * E), oOut1P(q, size_t(8) * E), oOut2P(q, size_t(8) * E);
        for (int M : {1, 2, 3, 4, 6, 8}) {
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<float> s(size_t(8) * 3 * E), mix(9), ww(3), w1(3), n1(E), w2(3), n2(E), u(size_t(M) * E);
                fill_vals(s, mode, rng); fill_vals(mix, mode, rng); fill_vals(ww, mode, rng);
                fill_vals(w1, mode, rng); fill_vals(n1, mode, rng); fill_vals(w2, mode, rng); fill_vals(n2, mode, rng);
                fill_vals(u, mode, rng);
                dMix.put(mix); dWw.put(ww); dW1.put(w1); dN1.put(n1); dW2.put(w2); dN2.put(n2); uD.put(u);
                for (DevF* b : {&dSref, &dSref2, &dSc, &dSp, &dSi1, &dSi2}) b->put(s);
                const std::string tag = " E=" + std::to_string(E) + " M=" + std::to_string(M) +
                                        " mode=" + std::to_string(mode);
                // Reference A: hc_write + hc_read2_norm (V1).
                nc::launch_hc_write(q, dSref.data, dMix.data, dWw.data, uD.data, M, E, false);
                nc::launch_hc_read2_norm(q, dSref.data, dW1.data, dN1.data, o1A.data, dW2.data, dN2.data, o2A.data,
                                         M, E, eps, false);
                // Reference B: hc_write + 2x hc_read_norm (V1) on separate stream state.
                nc::launch_hc_write(q, dSref2.data, dMix.data, dWw.data, uD.data, M, E, false);
                nc::launch_hc_read_norm(q, dSref2.data, dW1.data, dN1.data, o1B.data, M, E, eps, false);
                nc::launch_hc_read_norm(q, dSref2.data, dW2.data, dN2.data, o2B.data, M, E, eps, false);
                // New fused V2 (hc_v2=true) and unfused pair via new entry point (hc_v2=false).
                nc::launch_hc_write_read2_norm(q, dSc.data, dMix.data, dWw.data, uD.data,
                                               dW1.data, dN1.data, o1V.data, dW2.data, dN2.data, o2V.data,
                                               M, E, eps, true);
                nc::launch_hc_write_read2_norm(q, dSp.data, dMix.data, dWw.data, uD.data,
                                               dW1.data, dN1.data, o1P.data, dW2.data, dN2.data, o2P.data,
                                               M, E, eps, false);

                // In-place u == out1 and u == out2 on BOTH hc_v2=true and hc_v2=false (all four use separate streams).
                in1V.put(u); in2V.put(u); in1P.put(u); in2P.put(u);
                nc::launch_hc_write_read2_norm(q, dSi1.data, dMix.data, dWw.data, in1V.data,
                                               dW1.data, dN1.data, in1V.data, dW2.data, dN2.data, oOut1V.data,
                                               M, E, eps, true);
                nc::launch_hc_write_read2_norm(q, dSi2.data, dMix.data, dWw.data, in2V.data,
                                               dW1.data, dN1.data, oOut2V.data, dW2.data, dN2.data, in2V.data,
                                               M, E, eps, true);
                q.wait_and_throw();
                expect_bits(o1A.get(size_t(M) * E), o1B.get(size_t(M) * E), "oracle A vs 2x read1" + tag);
                expect_bits(o2A.get(size_t(M) * E), o2B.get(size_t(M) * E), "oracle A vs 2x read2" + tag);
                expect_bits(dSc.get(size_t(M) * 3 * E), dSref.get(size_t(M) * 3 * E), "wr2 v2 streams" + tag);
                expect_bits(o1V.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 v2 out1" + tag);
                expect_bits(o2V.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 v2 out2" + tag);
                expect_bits(dSp.get(size_t(M) * 3 * E), dSref.get(size_t(M) * 3 * E), "wr2 pair streams" + tag);
                expect_bits(o1P.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 pair out1" + tag);
                expect_bits(o2P.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 pair out2" + tag);

                // Fresh streams for u==out1 on hc_v2=false pair path and u==out2 on pair path.
                dSi1.put(s); dSi2.put(s);
                nc::launch_hc_write_read2_norm(q, dSi1.data, dMix.data, dWw.data, in1P.data,
                                               dW1.data, dN1.data, in1P.data, dW2.data, dN2.data, oOut1P.data,
                                               M, E, eps, false);
                nc::launch_hc_write_read2_norm(q, dSi2.data, dMix.data, dWw.data, in2P.data,
                                               dW1.data, dN1.data, oOut2P.data, dW2.data, dN2.data, in2P.data,
                                               M, E, eps, false);
                q.wait_and_throw();
                expect_bits(in1V.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 v2 u==out1 value" + tag);
                expect_bits(oOut1V.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 v2 u==out1 other out2" + tag);
                expect_bits(in2V.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 v2 u==out2 value" + tag);
                expect_bits(oOut2V.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 v2 u==out2 other out1" + tag);
                expect_bits(in1P.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 pair u==out1 value" + tag);
                expect_bits(oOut1P.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 pair u==out1 other out2" + tag);
                expect_bits(in2P.get(size_t(M) * E), o2A.get(size_t(M) * E), "wr2 pair u==out2 value" + tag);
                expect_bits(oOut2P.get(size_t(M) * E), o1A.get(size_t(M) * E), "wr2 pair u==out2 other out1" + tag);
            }
        }
        check(dSc.guards_ok() && dSp.guards_ok() && dSi1.guards_ok() && dSi2.guards_ok() &&
              o1V.guards_ok() && o2V.guards_ok(), "write_read2 guards intact E=" + std::to_string(E));
    }
}

void test_hc_rejection_guards(sycl::queue& q) {
    const int M = 2, E = 64;
    const float eps = nc::kRmsEps;
    // All buffers live inside one large sentinel-filled pool so every formed pointer is in-bounds and we can prove
    // that rejected launches never wrote a single byte.
    DevF pool(q, size_t(16) * M * E, true);
    float* s = pool.data;               // 3*M*E floats at [0, 384)
    float* mix = pool.data + 1024;      // 9 floats
    float* ww = pool.data + 1056;       // 3 floats
    float* u = pool.data + 1088;        // M*E floats (128)
    float* w1 = pool.data + 1280;       // 3 floats
    float* n1 = pool.data + 1312;       // E floats (64)
    float* o1 = pool.data + 1408;       // M*E floats (128)
    float* w2 = pool.data + 1664;       // 3 floats
    float* n2 = pool.data + 1696;       // E floats (64)
    float* o2 = pool.data + 1792;       // M*E floats (128)

    for (bool v2 : {true, false}) {
        const std::string t = v2 ? " [hc_v2=true]" : " [hc_v2=false]";
        auto call = [&](float* ss, const float* mx, const float* wwp, const float* up,
                        const float* a, const float* na, float* oa, const float* b, const float* nb, float* ob,
                        int m, int e) {
            return nc::launch_hc_write_read2_norm(q, ss, mx, wwp, up, a, na, oa, b, nb, ob, m, e, eps, v2);
        };
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o2, 0, E); }), "wr2 M=0 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o2, -1, E); }), "wr2 M=-1 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o2, M, 0); }), "wr2 E=0 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o2, M, -5); }), "wr2 E=-5 rejected" + t);
        check(throws_ia([&] { call(nullptr, mix, ww, u, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 null streams" + t);
        check(throws_ia([&] { call(s, nullptr, ww, u, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 null mix" + t);
        check(throws_ia([&] { call(s, mix, nullptr, u, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 null write_w" + t);
        check(throws_ia([&] { call(s, mix, ww, nullptr, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 null u" + t);
        check(throws_ia([&] { call(s, mix, ww, u, nullptr, n1, o1, w2, n2, o2, M, E); }), "wr2 null w1" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, nullptr, o1, w2, n2, o2, M, E); }), "wr2 null norm1" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, nullptr, w2, n2, o2, M, E); }), "wr2 null out1" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, nullptr, n2, o2, M, E); }), "wr2 null w2" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, nullptr, o2, M, E); }), "wr2 null norm2" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, nullptr, M, E); }), "wr2 null out2" + t);

        for (int mt : {1, 2, 6}) {
            check(throws_ia([&] { call(s, mix, ww, s, w1, n1, o1, w2, n2, o2, mt, E); }), "wr2 u==streams rejected" + t);
            check(throws_ia([&] { call(s, mix, ww, s + E, w1, n1, o1, w2, n2, o2, mt, E); }), "wr2 u=streams+E rejected" + t);
            check(throws_ia([&] { call(s, mix, ww, s + 1, w1, n1, o1, w2, n2, o2, mt, E); }), "wr2 u=streams+1 rejected" + t);
        }
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, s, w2, n2, o2, M, E); }), "wr2 out1==streams rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, s + E, M, E); }), "wr2 out2=streams+E rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, s + 3 * M * E - 1, w2, n2, o2, M, E); }),
              "wr2 out1 tail overlap streams rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o1, M, E); }), "wr2 out1==out2 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, o1 + 1, M, E); }), "wr2 out1/out2 partial +1" + t);
        check(throws_ia([&] { call(s, mix, ww, o1 + 1, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 u=out1+1 partial" + t);
        check(throws_ia([&] { call(s, mix, ww, o1, w1, n1, o1 + 1, w2, n2, o2, M, E); }), "wr2 out1=u+1 partial" + t);
        check(throws_ia([&] { call(s, mix, ww, o2 + 3, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 u overlaps out2 partial" + t);

        // out1/out2 overlapping weights/norms (form in-bounds offsets inside pool).
        float* wx = pool.data + 1024;
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, wx, w2, n2, o2, M, E); }), "wr2 out1==mix rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, ww, M, E); }), "wr2 out2==write_w rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, w1, M, E); }), "wr2 out2 overlaps w1 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, n1, w2, n2, o2, M, E); }), "wr2 out1==norm1 rejected" + t);
        check(throws_ia([&] { call(s, mix, ww, u, w1, n1, o1, w2, n2, n2 + E - 1, M, E); }), "wr2 out2 tail hits norm2" + t);
        // streams overlapping weights/inputs.
        check(throws_ia([&] { call(wx, mix, ww, u, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 streams==mix rejected" + t);
        check(throws_ia([&] { call(w1, mix, ww, u, w1, n1, o1, w2, n2, o2, M, E); }), "wr2 streams overlaps w1" + t);
    }

    // V2 flags on existing HC launchers: null/size/overlap rejection.
    check(throws_ia([&] { nc::launch_hc_read_norm(q, s, w1, n1, o1, 0, E, eps, true); }), "read_norm v2 M=0 rejected");
    // o1 (1408..1535) is disjoint from s (0..383), w1 (1280..1282) and n1 (1312..1375): valid control must NOT throw.
    check(no_throw([&] { nc::launch_hc_read_norm(q, s, w1, n1, o1, M, E, eps, true); }), "read_norm v2 valid control ok");
    check(throws_ia([&] { nc::launch_hc_read_norm(q, s, w1, n1, s, M, E, eps, true); }), "read_norm v2 out==streams");
    check(throws_ia([&] { nc::launch_hc_read_norm(q, nullptr, w1, n1, o1, M, E, eps, true); }), "read_norm v2 null streams");
    check(throws_ia([&] { nc::launch_hc_write(q, s, mix, ww, s, M, E, true); }), "hc_write v2 u==streams rejected");
    check(throws_ia([&] { nc::launch_hc_write(q, s, nullptr, ww, u, M, E, true); }), "hc_write v2 null mix");
    check(throws_ia([&] { nc::launch_hc_write(q, s, mix, ww, u, M, 0, true); }), "hc_write v2 E=0");
    check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, w1, n1, o1, w2, n2, o2, 0, E, eps, true); }), "read2 v2 M=0");
    check(throws_ia([&] { nc::launch_hc_read2_norm(q, s, w1, n1, o1, w2, n2, o1, M, E, eps, true); }), "read2 v2 out1==out2");
    check(no_throw([&] { nc::launch_hc_write_read_norm(q, s, mix, ww, u, w1, n1, o1, M, E, eps, true); }),
          "wrn v2 valid control ok");

    q.wait_and_throw();
    // All rejected launches above never executed any kernel; verify pool bytes remain sentinel EXCEPT the 3 valid
    // control launches (read_norm into o1, write_read_norm into s/o1). So check the untouched regions explicitly.
    // Re-run a clean sentinel pool and ONLY rejected calls to prove 100% non-mutation byte-for-byte.
    pool.fill_sentinel();
    for (bool v2 : {true, false}) {
        auto bad = [&] { return nc::launch_hc_write_read2_norm(q, s, mix, ww, s, w1, n1, o1, w2, n2, o2, 2, E, eps, v2); };
        check(throws_ia(bad), "wr2 overlapping u/s rejected on clean pool");
        check(throws_ia([&] { nc::launch_hc_write_read2_norm(q, s, mix, ww, u, w1, n1, s, w2, n2, o2, 2, E, eps, v2); }),
              "wr2 out1=streams rejected on clean pool");
    }
    q.wait_and_throw();
    check(pool.all_sentinel(), "rejected HC launches left every pool byte sentinel-untouched");
    check(pool.guards_ok(), "HC rejection pool canary guards intact");
}

// Per-layer HC weights packed at fixed, non-overlapping offsets inside one slab (ws = 3*E + 128 floats/layer):
//   mixA@0(9) wwA@12(3) mixF@20(9) wwF@32(3) rwA@40(3) rwM@48(3) rwF@56(3)
//   nA@64(E) nM@(64+E)(E) nF@(64+2E)(E)
struct HcChainWeights {
    static constexpr int kL = 28;
    int E;
    size_t ws;
    DevF slab, uMix, uFfn;
    HcChainWeights(sycl::queue& q, int e_dim, std::mt19937& rng)
        : E(e_dim), ws(size_t(3 * E + 128)), slab(q, ws * kL),
          uMix(q, size_t(8) * size_t(E)), uFfn(q, size_t(8) * size_t(E)) {
        std::vector<float> w(ws * kL);
        fill_vals(w, 0, rng);
        slab.put(w);
        std::vector<float> um(size_t(8) * size_t(E)), uf(size_t(8) * size_t(E));
        fill_vals(um, 0, rng); fill_vals(uf, 2, rng);
        uMix.put(um); uFfn.put(uf);
    }
    const float* p(int l, size_t off) const { return slab.data + size_t(l) * ws + off; }
    const float* mixA(int l) const { return p(l, 0); }
    const float* wwA(int l) const { return p(l, 12); }
    const float* mixF(int l) const { return p(l, 20); }
    const float* wwF(int l) const { return p(l, 32); }
    const float* rwA(int l) const { return p(l, 40); }
    const float* rwM(int l) const { return p(l, 48); }
    const float* rwF(int l) const { return p(l, 56); }
    const float* nA(int l) const { return p(l, 64); }
    const float* nM(int l) const { return p(l, size_t(64) + size_t(E)); }
    const float* nF(int l) const { return p(l, size_t(64) + size_t(2 * E)); }
};

void push_ev(std::vector<sycl::event>* evs, sycl::event ev) {
    if (evs) evs->push_back(std::move(ev));
}

// Production-shaped NC6 HC chain per block: [read2 (attn+moe)] -> [write_read (attn write + ffn read)] -> [ffn write].
// Launches = 3 * kL = 84 per 28-block chain.
void run_nc6_chain(sycl::queue& q, const HcChainWeights& w, int M, int E, bool v2flag,
                   float* S, float* cur, float* sh, float* mid, std::vector<sycl::event>* evs) {
    const float eps = nc::kRmsEps;
    const size_t row = size_t(M) * size_t(E);
    for (int l = 0; l < HcChainWeights::kL; ++l) {
        push_ev(evs, nc::launch_hc_read2_norm(q, S, w.rwA(l), w.nA(l), cur + size_t(l) * row,
                                              w.rwM(l), w.nM(l), sh + size_t(l) * row, M, E, eps, v2flag));
        push_ev(evs, nc::launch_hc_write_read_norm(q, S, w.mixA(l), w.wwA(l), w.uMix.data, w.rwF(l), w.nF(l),
                                                   mid + size_t(l) * row, M, E, eps, v2flag));
        push_ev(evs, nc::launch_hc_write(q, S, w.mixF(l), w.wwF(l), w.uFfn.data, M, E, v2flag));
    }
}

// NC7 chain with fused FFN write + next block's read2_norm: 1 pre-read + L write_read + (L-1) write_read2 + 1 final write
// = 2*L + 1 = 57 launches per 28-block chain (saves 27 launches per 28 blocks; ~31 per 32 blocks).
void run_nc7_fused_chain(sycl::queue& q, const HcChainWeights& w, int M, int E,
                         float* S, float* cur, float* sh, float* mid, std::vector<sycl::event>* evs) {
    const float eps = nc::kRmsEps;
    const size_t row = size_t(M) * size_t(E);
    push_ev(evs, nc::launch_hc_read2_norm(q, S, w.rwA(0), w.nA(0), cur, w.rwM(0), w.nM(0), sh, M, E, eps, true));
    for (int l = 0; l < HcChainWeights::kL; ++l) {
        push_ev(evs, nc::launch_hc_write_read_norm(q, S, w.mixA(l), w.wwA(l), w.uMix.data, w.rwF(l), w.nF(l),
                                                   mid + size_t(l) * row, M, E, eps, true));
        if (l + 1 < HcChainWeights::kL) {
            push_ev(evs, nc::launch_hc_write_read2_norm(q, S, w.mixF(l), w.wwF(l), w.uFfn.data,
                                                        w.rwA(l + 1), w.nA(l + 1), cur + size_t(l + 1) * row,
                                                        w.rwM(l + 1), w.nM(l + 1), sh + size_t(l + 1) * row,
                                                        M, E, eps, true));
        } else {
            push_ev(evs, nc::launch_hc_write(q, S, w.mixF(l), w.wwF(l), w.uFfn.data, M, E, true));
        }
    }
}

void test_hc_chain28_parity(sycl::queue& q) {
    for (const auto& cfg : std::vector<std::pair<int, int>>{{3072, 1}, {3072, 4}, {3072, 6}, {127, 3}}) {
        const int E = cfg.first, M = cfg.second;
        std::mt19937 rng(static_cast<uint32_t>(4242 + E * 13 + M));
        HcChainWeights w(q, E, rng);
        const size_t ssz = size_t(M) * 3 * size_t(E), rowall = size_t(HcChainWeights::kL) * size_t(M) * size_t(E);
        std::vector<float> s0(ssz);
        fill_vals(s0, 0, rng);
        DevF sC(q, ssz), sF(q, ssz), sV(q, ssz);
        DevF curC(q, rowall), curF(q, rowall), curV(q, rowall);
        DevF shC(q, rowall), shF(q, rowall), shV(q, rowall);
        DevF midC(q, rowall), midF(q, rowall), midV(q, rowall);
        sC.put(s0); sF.put(s0); sV.put(s0);
        run_nc6_chain(q, w, M, E, false, sC.data, curC.data, shC.data, midC.data, nullptr);
        run_nc7_fused_chain(q, w, M, E, sF.data, curF.data, shF.data, midF.data, nullptr);
        run_nc6_chain(q, w, M, E, true, sV.data, curV.data, shV.data, midV.data, nullptr);
        q.wait_and_throw();
        const std::string tag = " E=" + std::to_string(E) + " M=" + std::to_string(M);
        expect_bits(sF.get(ssz), sC.get(ssz), "28-block NC7 fused final streams == NC6" + tag);
        expect_bits(curF.get(rowall), curC.get(rowall), "28-block NC7 fused cur rows == NC6" + tag);
        expect_bits(shF.get(rowall), shC.get(rowall), "28-block NC7 fused shortcut rows == NC6" + tag);
        expect_bits(midF.get(rowall), midC.get(rowall), "28-block NC7 fused mid rows == NC6" + tag);
        expect_bits(sV.get(ssz), sC.get(ssz), "28-block hc_v2-only final streams == NC6" + tag);
        expect_bits(curV.get(rowall), curC.get(rowall), "28-block hc_v2-only cur == NC6" + tag);
        expect_bits(shV.get(rowall), shC.get(rowall), "28-block hc_v2-only shortcut == NC6" + tag);
        expect_bits(midV.get(rowall), midC.get(rowall), "28-block hc_v2-only mid == NC6" + tag);
        check(sC.guards_ok() && sF.guards_ok() && sV.guards_ok() && curF.guards_ok() && shF.guards_ok(),
              "28-block chain guards intact" + tag);
    }
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

void bench_hc_cold_28(sycl::queue& q, int M) {
    const int E = 3072;
    std::mt19937 rng(static_cast<uint32_t>(8888 + M));
    HcChainWeights w(q, E, rng);
    const size_t ssz = size_t(M) * 3 * size_t(E), rowall = size_t(HcChainWeights::kL) * size_t(M) * size_t(E);
    std::vector<float> s0(ssz);
    fill_vals(s0, 0, rng);
    DevF S(q, ssz), cur(q, rowall), sh(q, rowall), mid(q, rowall);
    constexpr size_t kFlushBytes = size_t(64) * 1024 * 1024;
    DevF flushA(q, kFlushBytes / sizeof(float)), flushB(q, kFlushBytes / sizeof(float));

    auto measure = [&](int mode, std::vector<sycl::event>& evs, double& gpu_busy_ms) {
        q.memcpy(S.data, s0.data(), ssz * sizeof(float)).wait_and_throw();
        q.memcpy(flushA.data, flushB.data, kFlushBytes).wait_and_throw();
        evs.clear();
        const auto t0 = std::chrono::steady_clock::now();
        if (mode == 0) run_nc6_chain(q, w, M, E, false, S.data, cur.data, sh.data, mid.data, &evs);
        else if (mode == 1) run_nc6_chain(q, w, M, E, true, S.data, cur.data, sh.data, mid.data, &evs);
        else run_nc7_fused_chain(q, w, M, E, S.data, cur.data, sh.data, mid.data, &evs);
        q.wait_and_throw();
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        double busy_us = 0.0;
        for (const auto& e : evs) {
            const auto a = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            const auto b = e.get_profiling_info<sycl::info::event_profiling::command_end>();
            busy_us += double(b - a) * 1e-3;
        }
        gpu_busy_ms = busy_us * 1e-3;
        return wall_ms;
    };

    std::vector<sycl::event> evs;
    double gb = 0.0;
    for (int mode = 0; mode < 3; ++mode) measure(mode, evs, gb);
    std::vector<double> wv[3], gv[3];
    for (int round = 0; round < 15; ++round) {
        for (int step = 0; step < 3; ++step) {
            const int mode = (round + step) % 3;
            double busy = 0.0;
            const double wall = measure(mode, evs, busy);
            wv[mode].push_back(wall);
            gv[mode].push_back(busy);
        }
    }
    const double w0 = median_of(wv[0]), w1 = median_of(wv[1]), w2 = median_of(wv[2]);
    const double g0 = median_of(gv[0]), g1 = median_of(gv[1]), g2 = median_of(gv[2]);
    std::printf("BENCH_HC_NC7_28L_COLD M=%d E=3072 [64 MiB D2D L2 flush per sample, 15 rotated rounds] "
                "wall_ms: nc6=%.4f hc_v2_only=%.4f (%.4fx) nc7_fused=%.4f (%.4fx) | "
                "gpu_busy_ms: nc6=%.4f hc_v2_only=%.4f (%.4fx) nc7_fused=%.4f (%.4fx) | launches: 84/84/57\n",
                M, w0, w1, w0 / w1, w2, w0 / w2, g0, g1, g0 / g1, g2, g0 / g2);
}

} // namespace

int main(int argc, char** argv) {
    int card = 0;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--card" && i + 1 < argc) card = std::atoi(argv[++i]);
        else if (a == "--skip-bench") skip_bench = true;
        else if (a == "--help") {
            std::printf("usage: %s [--card N] [--skip-bench]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "usage: %s [--card N] [--skip-bench]\n", argv[0]);
            return 2;
        }
    }

    try {
        sycl::queue q = make_queue(card);
        std::printf("device card=%d: %s\n", card, q.get_device().get_info<sycl::info::device::name>().c_str());
        test_hc_rejection_guards(q);
        std::printf("rejection guards done (checks=%d failures=%d)\n", checks, failures);
        test_hc_write_v2(q);
        std::printf("hc_write v2 parity done (checks=%d failures=%d)\n", checks, failures);
        test_hc_norms_v2(q);
        std::printf("hc read norms v2 parity done (checks=%d failures=%d)\n", checks, failures);
        test_hc_write_read_v2(q);
        std::printf("hc write_read v2 parity done (checks=%d failures=%d)\n", checks, failures);
        test_hc_write_read2_norm(q);
        std::printf("hc write_read2_norm parity done (checks=%d failures=%d)\n", checks, failures);
        test_hc_chain28_parity(q);
        std::printf("28-block HC chain parity done (checks=%d failures=%d)\n", checks, failures);
        if (!skip_bench) {
            for (int M : {1, 4}) bench_hc_cold_28(q, M);
        } else {
            std::printf("SKIPPED cold-DRAM 28-block HC benchmark (--skip-bench)\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++failures;
    }

    std::printf("NEMOCHONK_NC7_OPS_GPU_%s checks=%d failures=%d PASS=%d FAIL=%d\n",
                failures ? "FAIL" : "PASS", checks, failures, failures ? 0 : checks, failures);
    return failures ? 1 : 0;
}
