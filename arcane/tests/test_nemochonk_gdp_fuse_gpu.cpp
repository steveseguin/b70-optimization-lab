// Wave-NC5 Track B GPU tests for the 0-ULP fused GDP kernels in models/nemochonk_ops.hpp:
//   launch_gdp_conv_state_l2  (GdpConv + GdpConvState + GdpL2Norm, 3 launches -> 1)
//   launch_gdp_rec_gate_norm  (GdpRecurrence + GdpGateNorm, 2 launches -> 1)
// Core-only build (B70_NEMOCHONK_CORE_ONLY): even if every core kernel in the header is emitted, 22 existing + 2 new = 24
// kernels (< 25); this test references only the 7 Gdp launcher kernels and never submits parallel_for/memset of its own.
// Every output, live state and snapshot comparison is bitwise (std::memcmp == 0, 0 ULP). Unfused launchers stay intact.
//
// Build from arcane/ (do not run on a busy card without checking lane state), card N selected by --card:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel -std=c++20 -O2 -Wall -Wextra -Werror
//        -Wno-overriding-option -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        -Isrc -Iinclude tests/test_nemochonk_gdp_fuse_gpu.cpp -o /tmp/test_nemochonk_gdp_fuse_gpu
//   timeout 300 /tmp/test_nemochonk_gdp_fuse_gpu --card 0
#define B70_NEMOCHONK_CORE_ONLY 1

#include <sycl/sycl.hpp>

#include "models/nemochonk_ops.hpp"

#include <algorithm>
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
#include <vector>

namespace nc = b70::nemochonk;

namespace {

constexpr size_t kC = static_cast<size_t>(nc::kGdpChannels);                 // 16896
constexpr size_t kI = static_cast<size_t>(nc::kGdpInner);                    // 1536
constexpr size_t kH = static_cast<size_t>(nc::kGdpHeads);                    // 24
constexpr size_t kST = static_cast<size_t>(nc::kGdpSteps);                   // 3
constexpr size_t kSFloats = static_cast<size_t>(nc::kGdpStateElems);         // 196608
constexpr size_t kConvFloats = static_cast<size_t>(nc::kConvKernel - 1) * kC; // 50688
constexpr size_t kCWFloats = kC * static_cast<size_t>(nc::kConvKernel);
constexpr size_t kBetaRow = kH * kST;
constexpr uint32_t kFillBits = 0x3C3C7A7Au;
constexpr uint32_t kGuardBits = 0x5BD1E995u;

int checks = 0;
int failures = 0;

void require(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

void expect_bits(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    ++checks;
    if (got.size() == want.size() &&
        (got.empty() || std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0))
        return;
    size_t bad = 0, first = 0;
    bool found = false;
    const size_t common = std::min(got.size(), want.size());
    for (size_t i = 0; i < common; ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            if (!found) first = i;
            found = true;
            ++bad;
        }
    }
    if (got.size() != want.size() && !found) {
        bad = 1;
        first = 0;
    }
    ++failures;
    std::fprintf(stderr, "FAIL %s: %zu of %zu words differ (sizes %zu vs %zu), first at %zu\n",
                 what.c_str(), bad, want.size(), got.size(), want.size(), first);
}

// Device float allocation with 32-word canary zones on both sides and a uniform sentinel fill option.
struct DeviceFloats {
    sycl::queue& q;
    float* alloc = nullptr;
    float* data = nullptr;
    size_t n = 0;
    static constexpr size_t G = 32;

    DeviceFloats(sycl::queue& q_, size_t n_, bool fill_sentinel = false) : q(q_), n(n_) {
        std::vector<uint32_t> tmp(n + 2 * G, kGuardBits);
        for (size_t i = 0; i < n; ++i) tmp[G + i] = fill_sentinel ? kFillBits : kGuardBits;
        if (!fill_sentinel)
            for (size_t i = 0; i < n; ++i) tmp[G + i] = 0u;
        alloc = sycl::malloc_device<float>(n + 2 * G, q);
        if (!alloc) throw std::runtime_error("sycl::malloc_device failed");
        try {
            q.memcpy(alloc, tmp.data(), tmp.size() * sizeof(uint32_t)).wait_and_throw();
        } catch (...) {
            // Constructor failure bypasses the destructor; free the device allocation before rethrowing.
            sycl::free(alloc, q);
            alloc = nullptr;
            data = nullptr;
            throw;
        }
        data = alloc + G;
    }
    ~DeviceFloats() {
        if (alloc) {
            q.wait();
            sycl::free(alloc, q);
        }
    }
    DeviceFloats(const DeviceFloats&) = delete;
    DeviceFloats& operator=(const DeviceFloats&) = delete;

    void upload(const std::vector<float>& v) {
        if (!v.empty()) q.memcpy(data, v.data(), v.size() * sizeof(float)).wait_and_throw();
    }
    void fill_sentinel() {
        std::vector<uint32_t> tmp(n, kFillBits);
        q.memcpy(data, tmp.data(), n * sizeof(uint32_t)).wait_and_throw();
    }
    std::vector<float> read() const {
        std::vector<float> v(n);
        if (n) q.memcpy(v.data(), data, n * sizeof(float)).wait_and_throw();
        return v;
    }
    bool guards_ok() const {
        std::vector<uint32_t> h(G), t(G);
        q.memcpy(h.data(), alloc, G * sizeof(uint32_t)).wait_and_throw();
        q.memcpy(t.data(), alloc + G + n, G * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : h) if (x != kGuardBits) return false;
        for (uint32_t x : t) if (x != kGuardBits) return false;
        return true;
    }
    bool all_bits(size_t offset, size_t count, uint32_t bits = kFillBits) const {
        if (offset + count > n) return false;
        std::vector<uint32_t> got(count, 0u);
        if (count) q.memcpy(got.data(), data + offset, count * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : got) if (x != bits) return false;
        return true;
    }
    bool slot_paddings_ok(size_t stride, size_t payload) const {
        if (stride == 0 || payload > stride) return false;
        const size_t pad = stride - payload;
        if (pad == 0) return true;
        std::vector<uint32_t> got(pad);
        for (size_t base = 0; base + stride <= n; base += stride) {
            q.memcpy(got.data(), data + base + payload, pad * sizeof(uint32_t)).wait_and_throw();
            for (uint32_t x : got) if (x != kFillBits) return false;
        }
        return true;
    }
};

template <class Fn>
void expect_invalid_argument(Fn&& fn, const std::string& what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception type for %s: %s\n", what.c_str(), e.what());
    } catch (...) {
        std::fprintf(stderr, "unexpected non-std exception for %s\n", what.c_str());
    }
    require(threw, what);
}

struct Inputs {
    std::vector<float> raw, beta, alpha, dt_b, a, conv_w, gate, norm_w, S0, conv0;
};

// pattern 0: normal mixed signs + signed zero/subnormal sentinels
// pattern 1: all zeros (signed-zero mix in raw/gate/state) -> exercises L2 eps clamp and RMSNorm on zeros
// pattern 2: large/small magnitudes and strong positive/negative gate, beta, alpha
// pattern 3: Q/K mixed values straddling the kL2Eps = 1e-6 norm threshold, ordinary V channels
Inputs make_inputs(int M, int pattern) {
    std::mt19937 rng(static_cast<uint32_t>(0x9E3779B9u + pattern * 7919u + M * 104729u));
    auto norm_vec = [&](size_t n, float sd, uint32_t salt) {
        std::normal_distribution<float> dist(0.0f, sd);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (i * 13 + salt) % 997;
            if (k == 0) v[i] = -0.0f;
            else if (k == 1) v[i] = 0.0f;
            else if (k == 2) v[i] = 1e-40f;
            else if (k == 3) v[i] = -1e-40f;
            else v[i] = dist(rng);
        }
        return v;
    };
    Inputs in;
    in.raw = norm_vec(size_t(M) * kC, 1.0f, 1);
    in.beta = norm_vec(size_t(M) * kBetaRow, 0.8f, 2);
    in.alpha = norm_vec(size_t(M) * kH, 0.7f, 3);
    in.dt_b = norm_vec(kH, 0.5f, 4);
    in.a = norm_vec(kH, 0.4f, 5);
    in.conv_w = norm_vec(kCWFloats, 0.25f, 6);
    in.gate = norm_vec(size_t(M) * kI, 1.2f, 7);
    in.norm_w = norm_vec(kI, 1.0f, 8);
    in.S0 = norm_vec(kSFloats, 0.05f, 9);
    in.conv0 = norm_vec(kConvFloats, 0.8f, 10);

    if (pattern == 1) {
        for (size_t i = 0; i < in.raw.size(); ++i) in.raw[i] = (i % 3 == 0) ? -0.0f : 0.0f;
        std::fill(in.beta.begin(), in.beta.end(), 0.0f);
        std::fill(in.alpha.begin(), in.alpha.end(), 0.0f);
        std::fill(in.dt_b.begin(), in.dt_b.end(), 0.0f);
        std::fill(in.a.begin(), in.a.end(), 0.0f);
        std::fill(in.conv_w.begin(), in.conv_w.end(), 0.0f);
        std::fill(in.gate.begin(), in.gate.end(), 0.0f);
        std::fill(in.norm_w.begin(), in.norm_w.end(), 0.0f);
        std::fill(in.S0.begin(), in.S0.end(), 0.0f);
        std::fill(in.conv0.begin(), in.conv0.end(), 0.0f);
    } else if (pattern == 2) {
        for (size_t i = 0; i < in.raw.size(); ++i) {
            const float mag = (i % 7 == 0) ? 1024.0f : (i % 5 == 0) ? 1e-6f : 3.5f;
            in.raw[i] *= mag;
        }
        for (size_t i = 0; i < in.conv_w.size(); ++i) in.conv_w[i] *= (i % 9 == 0) ? 8.0f : 0.05f;
        for (size_t i = 0; i < in.beta.size(); ++i) in.beta[i] = (i % 2 ? 24.0f : -24.0f) + 0.01f * float(i % 11);
        for (size_t i = 0; i < in.alpha.size(); ++i) in.alpha[i] = (i % 2 ? 12.0f : -12.0f);
        for (size_t i = 0; i < in.dt_b.size(); ++i) in.dt_b[i] = (i % 2 ? 3.0f : -3.0f);
        for (size_t i = 0; i < in.a.size(); ++i) in.a[i] = (i % 2 ? 0.5f : -0.5f);
        for (size_t i = 0; i < in.gate.size(); ++i) in.gate[i] *= 12.0f;
    } else if (pattern == 3) {
        // After conv, mixed Q/K values have magnitude ~1e-6..1e-5, straddling the L2 norm threshold.
        for (size_t r = 0; r < size_t(M); ++r)
            for (size_t c = 0; c < 12288; ++c)
                in.raw[r * kC + c] *= (c % 4 == 0) ? 2e-6f : 0.4e-6f;
        for (size_t i = 0; i < in.norm_w.size(); ++i) in.norm_w[i] = (i % 2) ? -std::abs(in.norm_w[i]) - 0.1f
                                                                            : std::abs(in.norm_w[i]) + 0.1f;
    }
    return in;
}

void run_unfused(sycl::queue& q, const float* raw, float* conv_state, const float* conv_w, float* mixed,
                 const float* beta, const float* alpha, const float* dt_b, const float* a, float* S,
                 const float* gate, const float* norm_w, float* out, int M,
                 float* snap_cv, size_t cv_stride, float* snap_s, size_t s_stride) {
    nc::launch_gdp_prepare(q, raw, conv_state, conv_w, mixed, M, snap_cv, cv_stride);
    nc::launch_gdp_recurrence(q, mixed, beta, alpha, dt_b, a, S, out, M, snap_s, s_stride);
    nc::launch_gdp_gate_norm(q, out, gate, norm_w, M);
}

void run_fused(sycl::queue& q, const float* raw, float* conv_state, const float* conv_w, float* mixed,
               const float* beta, const float* alpha, const float* dt_b, const float* a, float* S,
               const float* gate, const float* norm_w, float* out, int M,
               float* snap_cv, size_t cv_stride, float* snap_s, size_t s_stride) {
    nc::launch_gdp_conv_state_l2(q, raw, conv_state, conv_w, mixed, M, snap_cv, cv_stride);
    nc::launch_gdp_rec_gate_norm(q, mixed, beta, alpha, dt_b, a, S, gate, norm_w, out, M, snap_s, s_stride);
}

void test_parity_one(sycl::queue& q, int M, int pattern, bool use_snap, size_t cv_stride, size_t s_stride) {
    const std::string tag = " [M=" + std::to_string(M) + " pat=" + std::to_string(pattern) +
                            (use_snap ? " snap stride=" : " nosnap stride=") + std::to_string(cv_stride) +
                            "/" + std::to_string(s_stride) + "]";
    Inputs in = make_inputs(M, pattern);
    const size_t cv_storage = size_t(M) * (cv_stride ? cv_stride : kConvFloats);
    const size_t s_storage = size_t(M) * (s_stride ? s_stride : kSFloats);

    DeviceFloats dRaw(q, in.raw.size()), dBeta(q, in.beta.size()), dAlpha(q, in.alpha.size()),
        dDtB(q, in.dt_b.size()), dA(q, in.a.size()), dCW(q, in.conv_w.size()), dGate(q, in.gate.size()),
        dNormW(q, in.norm_w.size());
    dRaw.upload(in.raw); dBeta.upload(in.beta); dAlpha.upload(in.alpha); dDtB.upload(in.dt_b); dA.upload(in.a);
    dCW.upload(in.conv_w); dGate.upload(in.gate); dNormW.upload(in.norm_w);

    DeviceFloats dConvU(q, kConvFloats), dConvF(q, kConvFloats), dSU(q, kSFloats), dSF(q, kSFloats);
    DeviceFloats dMixU(q, size_t(M) * kC), dMixF(q, size_t(M) * kC), dOutU(q, size_t(M) * kI), dOutF(q, size_t(M) * kI);
    DeviceFloats snapCVU(q, cv_storage, true), snapCVF(q, cv_storage, true);
    DeviceFloats snapSU(q, s_storage, true), snapSF(q, s_storage, true);
    dConvU.upload(in.conv0); dConvF.upload(in.conv0); dSU.upload(in.S0); dSF.upload(in.S0);

    float* scvU = use_snap ? snapCVU.data : nullptr;
    float* scvF = use_snap ? snapCVF.data : nullptr;
    float* ssU = use_snap ? snapSU.data : nullptr;
    float* ssF = use_snap ? snapSF.data : nullptr;
    run_unfused(q, dRaw.data, dConvU.data, dCW.data, dMixU.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                dSU.data, dGate.data, dNormW.data, dOutU.data, M, scvU, cv_stride, ssU, s_stride);
    run_fused(q, dRaw.data, dConvF.data, dCW.data, dMixF.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
              dSF.data, dGate.data, dNormW.data, dOutF.data, M, scvF, cv_stride, ssF, s_stride);
    q.wait_and_throw();

    expect_bits(dMixF.read(), dMixU.read(), "fused mixed == unfused mixed bitwise" + tag);
    expect_bits(dOutF.read(), dOutU.read(), "fused out == unfused out bitwise" + tag);
    expect_bits(dSF.read(), dSU.read(), "fused S == unfused S bitwise" + tag);
    expect_bits(dConvF.read(), dConvU.read(), "fused conv_state == unfused conv_state bitwise" + tag);
    // Full-buffer memcmp covers written payloads, inter-slot stride padding AND the unused M-1 snapshot slot.
    expect_bits(snapCVF.read(), snapCVU.read(), "full conv snap buffer bitwise" + tag);
    expect_bits(snapSF.read(), snapSU.read(), "full S snap buffer bitwise" + tag);

    if (!use_snap || M == 1) {
        require(snapCVF.all_bits(0, snapCVF.n) && snapSF.all_bits(0, snapSF.n) &&
                snapCVU.all_bits(0, snapCVU.n) && snapSU.all_bits(0, snapSU.n),
                "snap completely untouched when snap==nullptr or M==1" + tag);
    } else {
        require(snapCVF.all_bits(size_t(M - 1) * cv_stride, cv_stride) &&
                snapSF.all_bits(size_t(M - 1) * s_stride, s_stride) &&
                snapCVF.slot_paddings_ok(cv_stride, kConvFloats) && snapSF.slot_paddings_ok(s_stride, kSFloats),
                "spare M-1 slot and stride padding stay sentinel-filled" + tag);
    }
    require(dConvU.guards_ok() && dConvF.guards_ok() && dSU.guards_ok() && dSF.guards_ok() &&
            dMixF.guards_ok() && dOutF.guards_ok() && snapCVF.guards_ok() && snapSF.guards_ok() &&
            dRaw.guards_ok() && dCW.guards_ok(),
            "device buffer canary guards intact" + tag);
}

void test_stride_validation(sycl::queue& q) {
    const int M = 4;
    DeviceFloats dRaw(q, size_t(M) * kC), dConv(q, kConvFloats), dCW(q, kCWFloats), dMix(q, size_t(M) * kC);
    DeviceFloats dBeta(q, size_t(M) * kBetaRow), dAlpha(q, size_t(M) * kH), dDtB(q, kH), dA(q, kH);
    DeviceFloats dS(q, kSFloats), dGate(q, size_t(M) * kI), dNormW(q, kI), dOut(q, size_t(M) * kI);
    DeviceFloats snapCV(q, size_t(M) * kConvFloats, true), snapS(q, size_t(M) * kSFloats, true);

    for (const size_t bad : {size_t(0), kConvFloats - 1})
        expect_invalid_argument(
            [&] { nc::launch_gdp_conv_state_l2(q, dRaw.data, dConv.data, dCW.data, dMix.data, M, snapCV.data, bad); },
            "launch_gdp_conv_state_l2 throws invalid_argument for stride=" + std::to_string(bad));
    for (const size_t bad : {size_t(0), kSFloats - 1})
        expect_invalid_argument(
            [&] {
                nc::launch_gdp_rec_gate_norm(q, dMix.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                                             dS.data, dGate.data, dNormW.data, dOut.data, M, snapS.data, bad);
            },
            "launch_gdp_rec_gate_norm throws invalid_argument for stride=" + std::to_string(bad));
    q.wait_and_throw();
    require(snapCV.all_bits(0, snapCV.n) && snapS.all_bits(0, snapS.n),
            "rejected fused launches never wrote into snap buffers");

    try {
        // M == 1 never writes snapshots, so stride 0 is accepted and snap stays byte-identical to its sentinel.
        nc::launch_gdp_conv_state_l2(q, dRaw.data, dConv.data, dCW.data, dMix.data, 1, snapCV.data, 0);
        nc::launch_gdp_rec_gate_norm(q, dMix.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                                     dS.data, dGate.data, dNormW.data, dOut.data, 1, snapS.data, 0);
        // snap == nullptr with stride 0 at M > 1 is also accepted.
        nc::launch_gdp_conv_state_l2(q, dRaw.data, dConv.data, dCW.data, dMix.data, M, nullptr, 0);
        nc::launch_gdp_rec_gate_norm(q, dMix.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                                     dS.data, dGate.data, dNormW.data, dOut.data, M, nullptr, 0);
        q.wait_and_throw();
        require(true, "fused launchers accept stride=0 when M==1 or snap==nullptr");
    } catch (const std::exception& e) {
        require(false, std::string("unexpected throw on valid fused stride path: ") + e.what());
    }
    require(snapCV.all_bits(0, snapCV.n) && snapS.all_bits(0, snapS.n),
            "M==1 fused launches leave entire snap buffers untouched");
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// Timed 32-layer cold-DRAM simulation (steady-clock CPU wall + q.wait after a 64 MiB D2D L2 flush before each run):
// unfused = 5 launches/layer x 32 (conv, conv_state, l2_norm, recurrence, gate_norm), fused = 2 launches/layer x 32.
// Per-layer buffers are distinct so the 32-layer working set exceeds L2 on its own. Also checks 32-layer flat-snapshot
// memcmp parity with the exact [snap][layer] stride layout used by MTP rollback.
void bench_cold_32layers(sycl::queue& q, int M) {
    constexpr int L = 32;
    const size_t cv_stride = size_t(L) * kConvFloats + 128;
    const size_t s_stride = size_t(L) * kSFloats + 256;

    DeviceFloats dRaw(q, size_t(L) * size_t(M) * kC), dBeta(q, size_t(L) * size_t(M) * kBetaRow),
        dAlpha(q, size_t(L) * size_t(M) * kH), dDtB(q, size_t(L) * kH), dA(q, size_t(L) * kH),
        dCW(q, size_t(L) * kCWFloats), dGate(q, size_t(L) * size_t(M) * kI), dNormW(q, size_t(L) * kI);
    DeviceFloats dConv(q, size_t(L) * kConvFloats), dS(q, size_t(L) * kSFloats);
    DeviceFloats dMix(q, size_t(L) * size_t(M) * kC), dOut(q, size_t(L) * size_t(M) * kI);
    DeviceFloats snapCV(q, size_t(M) * cv_stride, true), snapS(q, size_t(M) * s_stride, true);

    std::mt19937 rng(static_cast<uint32_t>(12345 + M));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill_rand = [&](std::vector<float>& v, float sd) { for (float& x : v) x = nd(rng) * sd; };

    std::vector<float> raw(size_t(L) * size_t(M) * kC), beta(size_t(L) * size_t(M) * kBetaRow),
        alpha(size_t(L) * size_t(M) * kH), dtb(size_t(L) * kH), av(size_t(L) * kH), cw(size_t(L) * kCWFloats),
        gate(size_t(L) * size_t(M) * kI), nw(size_t(L) * kI), cv0(size_t(L) * kConvFloats), s0(size_t(L) * kSFloats);
    fill_rand(raw, 1.0f); fill_rand(beta, 0.8f); fill_rand(alpha, 0.6f); fill_rand(dtb, 0.5f); fill_rand(av, 0.4f);
    fill_rand(cw, 0.2f); fill_rand(gate, 1.0f); fill_rand(nw, 1.0f); fill_rand(cv0, 0.5f); fill_rand(s0, 0.05f);
    dRaw.upload(raw); dBeta.upload(beta); dAlpha.upload(alpha); dDtB.upload(dtb); dA.upload(av);
    dCW.upload(cw); dGate.upload(gate); dNormW.upload(nw);

    auto reset_states = [&]() {
        dConv.upload(cv0);
        dS.upload(s0);
        snapCV.fill_sentinel();
        snapS.fill_sentinel();
        q.wait_and_throw();
    };
    auto unfused_all = [&]() {
        for (int li = 0; li < L; ++li) {
            const size_t l = static_cast<size_t>(li);
            // 5 launches per layer: conv, conv_state, l2_norm, recurrence, gate_norm.
            nc::launch_gdp_conv(q, dRaw.data + l * size_t(M) * kC, dConv.data + l * kConvFloats,
                                dCW.data + l * kCWFloats, dMix.data + l * size_t(M) * kC, M);
            nc::launch_gdp_conv_state(q, dRaw.data + l * size_t(M) * kC, dConv.data + l * kConvFloats, M,
                                      snapCV.data + l * kConvFloats, cv_stride);
            nc::launch_gdp_l2_norm(q, dMix.data + l * size_t(M) * kC, M);
            nc::launch_gdp_recurrence(q, dMix.data + l * size_t(M) * kC, dBeta.data + l * size_t(M) * kBetaRow,
                                      dAlpha.data + l * size_t(M) * kH, dDtB.data + l * kH, dA.data + l * kH,
                                      dS.data + l * kSFloats, dOut.data + l * size_t(M) * kI, M,
                                      snapS.data + l * kSFloats, s_stride);
            nc::launch_gdp_gate_norm(q, dOut.data + l * size_t(M) * kI, dGate.data + l * size_t(M) * kI,
                                     dNormW.data + l * kI, M);
        }
    };
    auto fused_all = [&]() {
        for (int li = 0; li < L; ++li) {
            const size_t l = static_cast<size_t>(li);
            // 2 launches per layer.
            nc::launch_gdp_conv_state_l2(q, dRaw.data + l * size_t(M) * kC, dConv.data + l * kConvFloats,
                                         dCW.data + l * kCWFloats, dMix.data + l * size_t(M) * kC, M,
                                         snapCV.data + l * kConvFloats, cv_stride);
            nc::launch_gdp_rec_gate_norm(q, dMix.data + l * size_t(M) * kC, dBeta.data + l * size_t(M) * kBetaRow,
                                         dAlpha.data + l * size_t(M) * kH, dDtB.data + l * kH, dA.data + l * kH,
                                         dS.data + l * kSFloats, dGate.data + l * size_t(M) * kI,
                                         dNormW.data + l * kI, dOut.data + l * size_t(M) * kI, M,
                                         snapS.data + l * kSFloats, s_stride);
        }
    };

    // One 32-layer exact-parity pass in the flat [snap][layer] layout (including spare slots and stride padding).
    const std::string tag = " [32-layer M=" + std::to_string(M) + "]";
    reset_states();
    unfused_all();
    q.wait_and_throw();
    const auto uMix = dMix.read(), uOut = dOut.read(), uS = dS.read(), uCV = dConv.read();
    const auto uSCV = snapCV.read(), uSS = snapS.read();

    reset_states();
    fused_all();
    q.wait_and_throw();
    expect_bits(dMix.read(), uMix, "32-layer fused mixed bitwise" + tag);
    expect_bits(dOut.read(), uOut, "32-layer fused out bitwise" + tag);
    expect_bits(dS.read(), uS, "32-layer fused S bitwise" + tag);
    expect_bits(dConv.read(), uCV, "32-layer fused conv_state bitwise" + tag);
    expect_bits(snapCV.read(), uSCV, "32-layer full conv snap buffer bitwise" + tag);
    expect_bits(snapS.read(), uSS, "32-layer full S snap buffer bitwise" + tag);
    require(dMix.guards_ok() && dOut.guards_ok() && dS.guards_ok() && dConv.guards_ok() &&
            snapCV.guards_ok() && snapS.guards_ok(),
            "32-layer device canary guards intact" + tag);

    constexpr size_t kFlushBytes = size_t(64) * 1024 * 1024;
    DeviceFloats flushA(q, kFlushBytes / sizeof(float)), flushB(q, kFlushBytes / sizeof(float));
    auto measure = [&](auto run) {
        reset_states();
        // Evict L2 (24 MiB) with a 64 MiB device-to-device copy outside the timed window.
        q.memcpy(flushA.data, flushB.data, kFlushBytes).wait_and_throw();
        const auto t0 = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    for (int i = 0; i < 3; ++i) { measure(unfused_all); measure(fused_all); }
    std::vector<double> tu, tf;
    for (int block = 0; block < 10; ++block) {
        // ABBA block: U F F U.
        tu.push_back(measure(unfused_all));
        tf.push_back(measure(fused_all));
        tf.push_back(measure(fused_all));
        tu.push_back(measure(unfused_all));
    }
    const double mu = median(tu), mf = median(tf);
    std::printf("BENCH_32L_COLD_DRAM_SIM M=%d unfused_ms=%.4f fused_ms=%.4f speedup=%.4fx "
                "(median ms/32-layers, U=%zu F=%zu samples, 64 MiB D2D L2 flush)\n",
                M, mu, mf, mu / mf, tu.size(), tf.size());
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
            std::printf("usage: %s [--card N] [--skip-bench]  (default --card 0)\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "usage: %s [--card N] [--skip-bench]\n", argv[0]);
            return 2;
        }
    }
    if (card < 0) {
        std::fprintf(stderr, "invalid --card %d\n", card);
        return 2;
    }

    try {
        std::vector<sycl::device> gpus;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        if (gpus.empty()) gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (static_cast<size_t>(card) >= gpus.size()) {
            std::fprintf(stderr, "FAIL --card %d out of range (%zu GPU devices visible)\n", card, gpus.size());
            return 1;
        }
        sycl::queue q(gpus[static_cast<size_t>(card)], sycl::property_list{sycl::property::queue::in_order{}});
        std::printf("device card=%d: %s\n", card, q.get_device().get_info<sycl::info::device::name>().c_str());

        test_stride_validation(q);
        std::printf("stride validation done (checks=%d failures=%d)\n", checks, failures);

        for (int M = 1; M <= 4; ++M) {
            test_parity_one(q, M, 0, false, 0, 0);
            test_parity_one(q, M, 0, true, kConvFloats + 91, kSFloats + 173);
            test_parity_one(q, M, 0, true, kConvFloats, kSFloats);
            if (M == 1) test_parity_one(q, M, 0, true, 0, 0);   // snap non-null, stride 0, M==1
            for (int pattern = 1; pattern <= 3; ++pattern) {
                test_parity_one(q, M, pattern, true, kConvFloats + 91, kSFloats + 173);
                test_parity_one(q, M, pattern, false, 0, 0);
            }
            q.wait_and_throw();
            std::printf("parity M=%d done (checks=%d failures=%d)\n", M, checks, failures);
        }

        // Prefill width M=8 (> 4): both fused launchers vs unfused (memcmp == 0) with snap=false and snap=true.
        for (int pattern = 0; pattern <= 3; ++pattern) {
            test_parity_one(q, 8, pattern, false, 0, 0);
            test_parity_one(q, 8, pattern, true, kConvFloats + 91, kSFloats + 173);
        }
        test_parity_one(q, 8, 0, true, kConvFloats, kSFloats);
        q.wait_and_throw();
        std::printf("parity M=8 done (checks=%d failures=%d)\n", checks, failures);

        if (!skip_bench) {
            for (int M : {1, 4}) bench_cold_32layers(q, M);
        } else {
            std::printf("SKIPPED cold-DRAM 32-layer benchmark (--skip-bench)\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++failures;
    }

    std::printf("NEMOCHONK_GDP_FUSE_GPU_%s checks=%d failures=%d PASS=%d FAIL=%d\n",
                failures ? "FAIL" : "PASS", checks, failures, failures ? 0 : checks, failures);
    return failures ? 1 : 0;
}
