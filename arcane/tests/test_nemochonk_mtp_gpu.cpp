// Wave-NC4 GPU tests for 0-ULP MTP block-40 snapshot/restore kernels in models/nemochonk_ops.hpp.
// Core-only build (B70_NEMOCHONK_CORE_ONLY) keeps the device image small. Includes ONLY standard headers,
// <sycl/sycl.hpp> and "models/nemochonk_ops.hpp". Every comparison is bitwise (std::memcmp == 0, 0 ULP).
//
// Build from arcane/ (do not run on a busy card without checking lane state), card N selected by --card:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -Werror -Wno-overriding-option
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        -Isrc -Iinclude tests/test_nemochonk_mtp_gpu.cpp -o /tmp/test_nemochonk_mtp_gpu
//   timeout 300 /tmp/test_nemochonk_mtp_gpu --card 0
#define B70_NEMOCHONK_CORE_ONLY 1

#include <sycl/sycl.hpp>

#include "models/nemochonk_ops.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace nc = b70::nemochonk;

namespace {

constexpr size_t kC = static_cast<size_t>(nc::kGdpChannels);              // 16896
constexpr size_t kI = static_cast<size_t>(nc::kGdpInner);                  // 1536
constexpr size_t kH = static_cast<size_t>(nc::kGdpHeads);                  // 24
constexpr size_t kST = static_cast<size_t>(nc::kGdpSteps);                 // 3
constexpr size_t kSFloats = static_cast<size_t>(nc::kGdpStateElems);       // 196608
constexpr size_t kConvFloats = static_cast<size_t>(nc::kConvKernel - 1) * kC;  // 3 * 16896 = 50688

static_assert(nc::kGdpStateElems == nc::kGdpHeads * nc::kGdpKey * nc::kGdpValue);
static_assert(nc::kConvKernel - 1 == 3);

int checks = 0;
int failures = 0;
std::mt19937 rng(20261228);

void require(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

void expect_bits(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
    ++checks;
    const bool same = got.size() == want.size() &&
                      (got.empty() || std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
    if (same) return;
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

void put_special(float& dst, size_t idx) {
    if (idx % 997 == 0) dst = -0.0f;
    else if (idx % 991 == 1) dst = 0.0f;
    else if (idx % 983 == 2) dst = 1e-40f;                    // subnormal
    else if (idx % 977 == 3) dst = -1e-40f;                   // negative subnormal
    else if (idx % 971 == 4) dst = 1.17549435e-38f;           // smallest normal
    else if (idx % 967 == 5) dst = -0.00390625f;              // exact small binary fraction
}

std::vector<float> non_trivial(size_t n, float scale = 1.0f, int tag = 0) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
        put_special(v[i], i + static_cast<size_t>(tag) * 37);
    }
    // Guarantee explicit -0.0f, +0.0f and subnormal sentinels in every non-tiny buffer.
    if (n >= 8) {
        v[0] = -0.0f;
        v[1] = 0.0f;
        v[2] = 1e-40f;
        v[3] = -1e-40f;
        v[4] = -2.5f;
        v[5] = 3.75f;
        v[6] = 1.401298464324817e-45f;   // min subnormal
        v[7] = -1.401298464324817e-45f;
    }
    return v;
}

// Device float allocation with 32-word canary zones on both sides to catch out-of-bounds kernel writes.
struct DeviceFloats {
    sycl::queue& q;
    float* alloc = nullptr;
    float* data = nullptr;
    size_t n = 0;
    static constexpr size_t G = 32;
    static constexpr uint32_t GUARD_BITS = 0x5BD1E995u;
    static constexpr uint32_t FILL_BITS = 0x3C3C7A7Au;

    DeviceFloats(sycl::queue& q_, size_t n_, bool fill_sentinel = false) : q(q_), n(n_) {
        const size_t total = n + 2 * G;
        std::vector<uint32_t> tmp(total, GUARD_BITS);
        if (fill_sentinel) std::fill(tmp.begin() + G, tmp.begin() + G + n, FILL_BITS);
        alloc = sycl::malloc_device<float>(total, q);
        if (!alloc) throw std::runtime_error("sycl::malloc_device failed");
        q.memcpy(alloc, tmp.data(), total * sizeof(float)).wait_and_throw();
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
        if (v.empty()) return;
        q.memcpy(data, v.data(), v.size() * sizeof(float)).wait_and_throw();
    }
    std::vector<float> read(size_t offset = 0, size_t count = SIZE_MAX) const {
        const size_t cnt = count == SIZE_MAX ? (n - offset) : count;
        std::vector<float> v(cnt);
        if (cnt) q.memcpy(v.data(), data + offset, cnt * sizeof(float)).wait_and_throw();
        return v;
    }
    bool guards_ok() const {
        std::vector<uint32_t> h(G), t(G);
        q.memcpy(h.data(), alloc, G * sizeof(uint32_t)).wait_and_throw();
        q.memcpy(t.data(), alloc + G + n, G * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : h) if (x != GUARD_BITS) return false;
        for (uint32_t x : t) if (x != GUARD_BITS) return false;
        return true;
    }
    bool padding_ok(size_t stride, size_t payload) const {
        if (stride == 0 || payload > stride) return false;
        std::vector<uint32_t> want(stride - payload, FILL_BITS);
        for (size_t slot = 0; slot < n / stride; ++slot) {
            const size_t off = slot * stride + payload;
            if (off + (stride - payload) > n) return false;
            std::vector<uint32_t> got(stride - payload);
            q.memcpy(got.data(), data + off, (stride - payload) * sizeof(uint32_t)).wait_and_throw();
            if (got != want) return false;
        }
        return true;
    }
    bool all_bits(size_t offset, size_t count, uint32_t bits = FILL_BITS) const {
        if (offset + count > n) return false;
        std::vector<uint32_t> got(count, 0u);
        if (count) q.memcpy(got.data(), data + offset, count * sizeof(uint32_t)).wait_and_throw();
        for (uint32_t x : got) if (x != bits) return false;
        return true;
    }
};

template <typename T>
struct DeviceTyped {
    static_assert(std::is_trivially_copyable_v<T>);
    sycl::queue& q;
    T* alloc = nullptr;
    T* data = nullptr;
    size_t n = 0;
    T fill_{};
    static constexpr size_t G = 32;

    DeviceTyped(sycl::queue& q_, size_t n_, T fill) : q(q_), n(n_), fill_(fill) {
        alloc = sycl::malloc_device<T>(n + 2 * G, q);
        if (!alloc) throw std::runtime_error("sycl::malloc_device failed");
        data = alloc + G;
        std::vector<T> tmp(n + 2 * G, fill_);
        q.memcpy(alloc, tmp.data(), tmp.size() * sizeof(T)).wait_and_throw();
    }
    ~DeviceTyped() {
        if (alloc) {
            q.wait();
            sycl::free(alloc, q);
        }
    }
    DeviceTyped(const DeviceTyped&) = delete;
    DeviceTyped& operator=(const DeviceTyped&) = delete;

    void upload(const std::vector<T>& v) {
        if (!v.empty()) q.memcpy(data, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> read() const {
        std::vector<T> v(n);
        if (n) q.memcpy(v.data(), data, n * sizeof(T)).wait_and_throw();
        return v;
    }
    bool guards_ok() const {
        std::vector<T> h(G), t(G);
        q.memcpy(h.data(), alloc, G * sizeof(T)).wait_and_throw();
        q.memcpy(t.data(), alloc + G + n, G * sizeof(T)).wait_and_throw();
        for (const T& x : h) if (std::memcmp(&x, &fill_, sizeof(T)) != 0) return false;
        for (const T& x : t) if (std::memcmp(&x, &fill_, sizeof(T)) != 0) return false;
        return true;
    }
};

// ExpertGroup is {int slot; int job_start; int count;}; job_start is the 'first' job index (m * kExpertsUsed + rank).
int group_first(const nc::ExpertGroup& g) {
    return static_cast<int>(g.job_start);
}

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
    std::vector<float> raw, beta, alpha, dt_b, a, conv_w, S0, conv0;

    Inputs(int steps, float scale_raw = 1.0f, int tag = 0)
        : raw(non_trivial(size_t(steps) * kC, scale_raw, tag)),
          beta(non_trivial(size_t(steps) * kH * kST, 0.7f, tag + 1)),
          alpha(non_trivial(size_t(steps) * kH, 0.6f, tag + 2)),
          dt_b(non_trivial(kH, 0.5f, tag + 3)),
          a(non_trivial(kH, 0.4f, tag + 4)),
          conv_w(non_trivial(kC * size_t(nc::kConvKernel), 0.2f, tag + 5)),
          S0(non_trivial(kSFloats, 0.05f, tag + 6)),
          conv0(non_trivial(kConvFloats, 0.8f, tag + 7)) {}
};

// 1. Single-layer conv_state + recurrence snapshot/restore, M = 1..4, every accept a in 0..M-1.
void test_single_layer_snapshot(sycl::queue& q, int M) {
    const std::string at = " [single M=" + std::to_string(M) + "]";
    Inputs in(M + 1, 1.0f, M * 11);   // steps 0..M inclusive: M verify tokens + fresh continuation tokens
    const size_t sStride = kSFloats + 173;   // padded stride proves snap_stride is honored in floats
    const size_t cvStride = kConvFloats + 91;

    DeviceFloats dRaw(q, in.raw.size());
    DeviceFloats dBeta(q, in.beta.size());
    DeviceFloats dAlpha(q, in.alpha.size());
    DeviceFloats dDtB(q, in.dt_b.size());
    DeviceFloats dA(q, in.a.size());
    DeviceFloats dConvW(q, in.conv_w.size());
    dRaw.upload(in.raw);
    dBeta.upload(in.beta);
    dAlpha.upload(in.alpha);
    dDtB.upload(in.dt_b);
    dA.upload(in.a);
    dConvW.upload(in.conv_w);

    // Ground-truth serial M=1 trace for t = 0..M (default snap == nullptr arguments exercised here).
    DeviceFloats dS_ser(q, kSFloats), dConv_ser(q, kConvFloats), dMixed1(q, kC), dOut1(q, kI);
    dS_ser.upload(in.S0);
    dConv_ser.upload(in.conv0);
    std::vector<std::vector<float>> S_ref(size_t(M) + 1), CV_ref(size_t(M) + 1), out_ref(size_t(M) + 1),
        mixed_ref(size_t(M) + 1);
    for (int t = 0; t <= M; ++t) {
        nc::launch_gdp_prepare(q, dRaw.data + size_t(t) * kC, dConv_ser.data, dConvW.data, dMixed1.data, 1);
        nc::launch_gdp_recurrence(q, dMixed1.data, dBeta.data + size_t(t) * kH * kST,
                                  dAlpha.data + size_t(t) * kH, dDtB.data, dA.data, dS_ser.data, dOut1.data, 1);
        q.wait();
        S_ref[size_t(t)] = dS_ser.read();
        CV_ref[size_t(t)] = dConv_ser.read();
        out_ref[size_t(t)] = dOut1.read();
        mixed_ref[size_t(t)] = dMixed1.read();
    }

    // Batched M-step verify WITH snap != nullptr.
    DeviceFloats dS(q, kSFloats), dConv(q, kConvFloats), dMixed(q, size_t(M) * kC), dOut(q, size_t(M) * kI);
    DeviceFloats snapS(q, size_t(M) * sStride, true), snapCV(q, size_t(M) * cvStride, true);
    dS.upload(in.S0);
    dConv.upload(in.conv0);

    nc::launch_gdp_prepare(q, dRaw.data, dConv.data, dConvW.data, dMixed.data, M, snapCV.data, cvStride);
    nc::launch_gdp_recurrence(q, dMixed.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                              dS.data, dOut.data, M, snapS.data, sStride);
    q.wait();

    require(snapS.guards_ok() && snapCV.guards_ok(), "snap guards intact after batched verify" + at);
    require(snapS.padding_ok(sStride, kSFloats) && snapCV.padding_ok(cvStride, kConvFloats),
            "inter-slot stride padding untouched across ALL slots including last" + at);
    const size_t spare_slot = size_t(M - 1);   // slot 0 when M == 1, else final spare slot M - 1
    require(snapS.all_bits(spare_slot * sStride, sStride) &&
            snapCV.all_bits(spare_slot * cvStride, cvStride),
            "entire trailing spare snapshot stride stays FILL_BITS" + at);

    std::vector<float> expMixed, expOut;
    for (int t = 0; t < M; ++t) {
        expMixed.insert(expMixed.end(), mixed_ref[size_t(t)].begin(), mixed_ref[size_t(t)].end());
        expOut.insert(expOut.end(), out_ref[size_t(t)].begin(), out_ref[size_t(t)].end());
    }
    expect_bits(dMixed.read(), expMixed, "batched prepare mixed == serial mixed" + at);
    expect_bits(dOut.read(), expOut, "batched out[0..M-1] == out_ref[0..M-1]" + at);
    expect_bits(dS.read(), S_ref[size_t(M - 1)], "live S after M-step == S_ref[M-1]" + at);
    expect_bits(dConv.read(), CV_ref[size_t(M - 1)], "live conv after M-step == conv_ref[M-1]" + at);
    for (int m = 0; m + 1 < M; ++m) {
        expect_bits(snapS.read(size_t(m) * sStride, kSFloats), S_ref[size_t(m)],
                    "snapS slot m == S_ref[m] m=" + std::to_string(m) + at);
        expect_bits(snapCV.read(size_t(m) * cvStride, kConvFloats), CV_ref[size_t(m)],
                    "snapCV slot m == conv_ref[m] m=" + std::to_string(m) + at);
    }
    const auto S_live_batched = dS.read(), CV_live_batched = dConv.read();

    // Direct launch_gdp_conv_state snapshot check on its own initial conv buffer.
    DeviceFloats dConv_direct(q, kConvFloats), snapCV_direct(q, size_t(M) * cvStride, true);
    dConv_direct.upload(in.conv0);
    nc::launch_gdp_conv_state(q, dRaw.data, dConv_direct.data, M, snapCV_direct.data, cvStride);
    q.wait();
    expect_bits(dConv_direct.read(), CV_live_batched, "standalone conv_state live == prepare live" + at);
    for (int m = 0; m + 1 < M; ++m)
        expect_bits(snapCV_direct.read(size_t(m) * cvStride, kConvFloats), CV_ref[size_t(m)],
                    "standalone conv_state snap slot m=" + std::to_string(m) + at);
    require(snapCV_direct.guards_ok() && snapCV_direct.padding_ok(cvStride, kConvFloats) &&
            snapCV_direct.all_bits(size_t(M - 1) * cvStride, cvStride),
            "standalone conv_state snap guards/padding/spare stride FILL_BITS" + at);

    // Accept a in 0..M-1: restore from snap[a] (keep live for a == M-1), then 1-token continuation with input a+1.
    for (int a = 0; a < M; ++a) {
        const std::string aa = at + " a=" + std::to_string(a);
        dS.upload(S_live_batched);              // reset to post-verify live state before each accept arm
        dConv.upload(CV_live_batched);
        if (a < M - 1) {
            q.memcpy(dS.data, snapS.data + size_t(a) * sStride, kSFloats * sizeof(float));
            q.memcpy(dConv.data, snapCV.data + size_t(a) * cvStride, kConvFloats * sizeof(float));
            q.wait();
        }
        expect_bits(dS.read(), S_ref[size_t(a)], "restored S == S_ref[a]" + aa);
        expect_bits(dConv.read(), CV_ref[size_t(a)], "restored conv == conv_ref[a]" + aa);

        const int nextTok = a + 1;              // == M for full accept a == M-1; fresh step-(a+1) input
        nc::launch_gdp_prepare(q, dRaw.data + size_t(nextTok) * kC, dConv.data, dConvW.data, dMixed1.data, 1);
        nc::launch_gdp_recurrence(q, dMixed1.data, dBeta.data + size_t(nextTok) * kH * kST,
                                  dAlpha.data + size_t(nextTok) * kH, dDtB.data, dA.data, dS.data, dOut1.data, 1);
        q.wait();
        expect_bits(dS.read(), S_ref[size_t(nextTok)], "continuation S == serial S_ref[a+1]" + aa);
        expect_bits(dConv.read(), CV_ref[size_t(nextTok)], "continuation conv == serial conv_ref[a+1]" + aa);
        expect_bits(dOut1.read(), out_ref[size_t(nextTok)], "continuation out == serial out_ref[a+1]" + aa);
    }

    // snap == nullptr path: no crash, bitwise identical live M-step outputs and states.
    DeviceFloats dS0(q, kSFloats), dConv0(q, kConvFloats), dMixed0(q, size_t(M) * kC), dOut0(q, size_t(M) * kI);
    dS0.upload(in.S0);
    dConv0.upload(in.conv0);
    nc::launch_gdp_prepare(q, dRaw.data, dConv0.data, dConvW.data, dMixed0.data, M, nullptr, 0);
    nc::launch_gdp_recurrence(q, dMixed0.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                              dS0.data, dOut0.data, M, nullptr, 0);
    q.wait();
    expect_bits(dOut0.read(), expOut, "snap==nullptr out bitwise matches" + at);
    expect_bits(dS0.read(), S_live_batched, "snap==nullptr live S bitwise matches" + at);
    expect_bits(dConv0.read(), CV_live_batched, "snap==nullptr live conv bitwise matches" + at);
    expect_bits(dMixed0.read(), expMixed, "snap==nullptr mixed bitwise matches" + at);

    DeviceFloats dConv0_direct(q, kConvFloats);
    dConv0_direct.upload(in.conv0);
    nc::launch_gdp_conv_state(q, dRaw.data, dConv0_direct.data, M);   // default snap/snap_stride
    q.wait();
    expect_bits(dConv0_direct.read(), CV_live_batched, "conv_state default snap==nullptr live conv" + at);
    require(dConv0_direct.guards_ok() && dS0.guards_ok() && dConv0.guards_ok(), "live buffer guards intact" + at);
}

// 2. 32 GDP layers flat [snap][layer] D2D snapshot layout and NemoChonkGraph's 2 flat q.memcpy restores (M = 2..4).
void test_multilayer_flat_snapshot(sycl::queue& q, int M) {
    constexpr int L = 32;
    const std::string at = " [32-layer flat M=" + std::to_string(M) + "]";
    const size_t kS = kSFloats, kCV = kConvFloats;
    const size_t cwFloats = kC * size_t(nc::kConvKernel);
    const size_t snapStrideS = size_t(L) * kS;
    const size_t snapStrideCV = size_t(L) * kCV;
    const size_t rawLayer = size_t(M + 1) * kC;
    const size_t betaLayer = size_t(M + 1) * kH * kST;
    const size_t alphaLayer = size_t(M + 1) * kH;

    std::vector<float> rawAll(size_t(L) * rawLayer), betaAll(size_t(L) * betaLayer),
        alphaAll(size_t(L) * alphaLayer), dtbAll(size_t(L) * kH), aAll(size_t(L) * kH),
        cwAll(size_t(L) * cwFloats), S0All(size_t(L) * kS), CV0All(size_t(L) * kCV);
    for (int l = 0; l < L; ++l) {
        const int tag = l * 13;
        auto r = non_trivial(rawLayer, 1.0f + 0.01f * l, tag);
        std::copy(r.begin(), r.end(), rawAll.begin() + size_t(l) * rawLayer);
        auto b = non_trivial(betaLayer, 0.7f, tag + 1);
        std::copy(b.begin(), b.end(), betaAll.begin() + size_t(l) * betaLayer);
        auto al = non_trivial(alphaLayer, 0.6f, tag + 2);
        std::copy(al.begin(), al.end(), alphaAll.begin() + size_t(l) * alphaLayer);
        auto dt = non_trivial(kH, 0.5f, tag + 3);
        std::copy(dt.begin(), dt.end(), dtbAll.begin() + size_t(l) * kH);
        auto av = non_trivial(kH, 0.4f, tag + 4);
        std::copy(av.begin(), av.end(), aAll.begin() + size_t(l) * kH);
        auto cw = non_trivial(cwFloats, 0.2f, tag + 5);
        std::copy(cw.begin(), cw.end(), cwAll.begin() + size_t(l) * cwFloats);
        auto s0 = non_trivial(kS, 0.05f, tag + 6);
        std::copy(s0.begin(), s0.end(), S0All.begin() + size_t(l) * kS);
        auto cv0 = non_trivial(kCV, 0.8f, tag + 7);
        std::copy(cv0.begin(), cv0.end(), CV0All.begin() + size_t(l) * kCV);
    }

    DeviceFloats dRaw(q, rawAll.size()), dBeta(q, betaAll.size()), dAlpha(q, alphaAll.size()),
        dDtB(q, dtbAll.size()), dA(q, aAll.size()), dConvW(q, cwAll.size());
    dRaw.upload(rawAll);
    dBeta.upload(betaAll);
    dAlpha.upload(alphaAll);
    dDtB.upload(dtbAll);
    dA.upload(aAll);
    dConvW.upload(cwAll);

    DeviceFloats dS_ser(q, size_t(L) * kS), dCV_ser(q, size_t(L) * kCV),
        dMixed1_ser(q, size_t(L) * kC), dOut1_ser(q, size_t(L) * kI);
    dS_ser.upload(S0All);
    dCV_ser.upload(CV0All);

    std::vector<std::vector<float>> refS(size_t(M) + 1), refCV(size_t(M) + 1), refOut(size_t(M) + 1);
    for (int t = 0; t <= M; ++t) {
        for (int l = 0; l < L; ++l) {
            nc::launch_gdp_prepare(q, dRaw.data + size_t(l) * rawLayer + size_t(t) * kC,
                                   dCV_ser.data + size_t(l) * kCV, dConvW.data + size_t(l) * cwFloats,
                                   dMixed1_ser.data + size_t(l) * kC, 1);
            nc::launch_gdp_recurrence(q, dMixed1_ser.data + size_t(l) * kC,
                                      dBeta.data + size_t(l) * betaLayer + size_t(t) * kH * kST,
                                      dAlpha.data + size_t(l) * alphaLayer + size_t(t) * kH,
                                      dDtB.data + size_t(l) * kH, dA.data + size_t(l) * kH,
                                      dS_ser.data + size_t(l) * kS, dOut1_ser.data + size_t(l) * kI, 1);
        }
        q.wait();
        refS[size_t(t)] = dS_ser.read();
        refCV[size_t(t)] = dCV_ser.read();
        refOut[size_t(t)] = dOut1_ser.read();
    }

    DeviceFloats dS_live(q, size_t(L) * kS), dCV_live(q, size_t(L) * kCV),
        dMixedB(q, size_t(L) * M * kC), dOutB(q, size_t(L) * M * kI);
    DeviceFloats snapS(q, size_t(M) * snapStrideS, true), snapCV(q, size_t(M) * snapStrideCV, true);
    dS_live.upload(S0All);
    dCV_live.upload(CV0All);

    for (int l = 0; l < L; ++l) {
        nc::launch_gdp_prepare(q, dRaw.data + size_t(l) * rawLayer, dCV_live.data + size_t(l) * kCV,
                               dConvW.data + size_t(l) * cwFloats, dMixedB.data + size_t(l) * M * kC,
                               M, snapCV.data + size_t(l) * kCV, snapStrideCV);
        nc::launch_gdp_recurrence(q, dMixedB.data + size_t(l) * M * kC,
                                  dBeta.data + size_t(l) * betaLayer,
                                  dAlpha.data + size_t(l) * alphaLayer,
                                  dDtB.data + size_t(l) * kH, dA.data + size_t(l) * kH,
                                  dS_live.data + size_t(l) * kS, dOutB.data + size_t(l) * M * kI,
                                  M, snapS.data + size_t(l) * kS, snapStrideS);
    }
    q.wait();

    require(snapS.guards_ok() && snapCV.guards_ok(), "flat snap head/tail guards intact" + at);
    require(snapS.all_bits(size_t(M - 1) * snapStrideS, snapStrideS) &&
            snapCV.all_bits(size_t(M - 1) * snapStrideCV, snapStrideCV),
            "flat snap trailing spare slot stays FILL_BITS" + at);

    // [snap][layer] layout: slot m of size L*kS is exactly the flat 32-layer state after token m.
    for (int m = 0; m + 1 < M; ++m) {
        expect_bits(snapS.read(size_t(m) * snapStrideS, snapStrideS), refS[size_t(m)],
                    "flat snapS slot layout [snap][layer] m=" + std::to_string(m) + at);
        expect_bits(snapCV.read(size_t(m) * snapStrideCV, snapStrideCV), refCV[size_t(m)],
                    "flat snapCV slot layout [snap][layer] m=" + std::to_string(m) + at);
    }

    std::vector<float> expOutB(size_t(L) * M * kI);
    for (int l = 0; l < L; ++l)
        for (int m = 0; m < M; ++m)
            std::memcpy(&expOutB[(size_t(l) * M + size_t(m)) * kI], &refOut[size_t(m)][size_t(l) * kI],
                        kI * sizeof(float));
    expect_bits(dOutB.read(), expOutB, "32-layer batched out matches serial ref across layers" + at);
    expect_bits(dS_live.read(), refS[size_t(M - 1)], "32-layer live S after M-step == refS[M-1]" + at);
    expect_bits(dCV_live.read(), refCV[size_t(M - 1)], "32-layer live conv after M-step == refCV[M-1]" + at);
    const auto S_live_save = dS_live.read(), CV_live_save = dCV_live.read();

    // NemoChonkGraph flat D2D restore for accept a in 0..M-2 (and live state check for full accept a == M-1).
    for (int a = 0; a < M; ++a) {
        const std::string aa = at + " accept=" + std::to_string(a);
        dS_live.upload(S_live_save);     // restart from post-verify state (differs from ref[a] for a < M-1)
        dCV_live.upload(CV_live_save);
        if (a < M - 1) {
            q.memcpy(dS_live.data, snapS.data + size_t(a) * snapStrideS, snapStrideS * sizeof(float));
            q.memcpy(dCV_live.data, snapCV.data + size_t(a) * snapStrideCV, snapStrideCV * sizeof(float));
            q.wait();
        }
        expect_bits(dS_live.read(), refS[size_t(a)], "flat 32-layer S after restore == refS[a]" + aa);
        expect_bits(dCV_live.read(), refCV[size_t(a)], "flat 32-layer conv after restore == refCV[a]" + aa);

        // 1-token continuation at token a+1 across all 32 layers after the flat restore.
        DeviceFloats dOutCont(q, size_t(L) * kI);
        for (int l = 0; l < L; ++l) {
            nc::launch_gdp_prepare(q, dRaw.data + size_t(l) * rawLayer + size_t(a + 1) * kC,
                                   dCV_live.data + size_t(l) * kCV, dConvW.data + size_t(l) * cwFloats,
                                   dMixed1_ser.data + size_t(l) * kC, 1);
            nc::launch_gdp_recurrence(q, dMixed1_ser.data + size_t(l) * kC,
                                      dBeta.data + size_t(l) * betaLayer + size_t(a + 1) * kH * kST,
                                      dAlpha.data + size_t(l) * alphaLayer + size_t(a + 1) * kH,
                                      dDtB.data + size_t(l) * kH, dA.data + size_t(l) * kH,
                                      dS_live.data + size_t(l) * kS, dOutCont.data + size_t(l) * kI, 1);
        }
        q.wait();
        expect_bits(dS_live.read(), refS[size_t(a + 1)], "flat 32-layer post-restore continuation S" + aa);
        expect_bits(dCV_live.read(), refCV[size_t(a + 1)], "flat 32-layer post-restore continuation conv" + aa);
        expect_bits(dOutCont.read(), refOut[size_t(a + 1)], "flat 32-layer post-restore continuation out" + aa);
        require(snapS.guards_ok() && snapCV.guards_ok(), "flat snap guards still intact after restores" + aa);
    }
    // Snap contents were only read as memcpy sources: slot 0 and the spare slot must still be untouched.
    expect_bits(snapS.read(0, snapStrideS), refS[0], "flat snapS slot 0 not corrupted by restores" + at);
    expect_bits(snapCV.read(0, snapStrideCV), refCV[0], "flat snapCV slot 0 not corrupted by restores" + at);
    require(snapS.all_bits(size_t(M - 1) * snapStrideS, snapStrideS) &&
            snapCV.all_bits(size_t(M - 1) * snapStrideCV, snapStrideCV),
            "flat snap trailing spare slot still FILL_BITS after restores" + at);
}

void test_snapshot_stride_validation(sycl::queue& q) {
    const int M = 4;
    const std::string at = " [snap_stride negative M=4]";
    DeviceFloats dRaw(q, size_t(M) * kC), dConv(q, kConvFloats), dMixed(q, size_t(M) * kC);
    DeviceFloats dBeta(q, size_t(M) * kH * kST), dAlpha(q, size_t(M) * kH), dDtB(q, kH), dA(q, kH);
    DeviceFloats dS(q, kSFloats), dOut(q, size_t(M) * kI);
    DeviceFloats snapCV(q, size_t(M) * kConvFloats, true), snapS(q, size_t(M) * kSFloats, true);

    for (const size_t bad_stride : {size_t(0), kConvFloats - 1}) {
        expect_invalid_argument(
            [&] { nc::launch_gdp_conv_state(q, dRaw.data, dConv.data, M, snapCV.data, bad_stride); },
            "launch_gdp_conv_state throws std::invalid_argument for snap_stride=" + std::to_string(bad_stride) + at);
    }
    for (const size_t bad_stride : {size_t(0), kSFloats - 1}) {
        expect_invalid_argument(
            [&] {
                nc::launch_gdp_recurrence(q, dMixed.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                                          dS.data, dOut.data, M, snapS.data, bad_stride);
            },
            "launch_gdp_recurrence throws std::invalid_argument for snap_stride=" + std::to_string(bad_stride) + at);
    }

    // Guard must NOT fire when M == 1 (zero snapshot slots written) or snap == nullptr.
    try {
        nc::launch_gdp_conv_state(q, dRaw.data, dConv.data, 1, snapCV.data, 0);
        nc::launch_gdp_recurrence(q, dMixed.data, dBeta.data, dAlpha.data, dDtB.data, dA.data,
                                  dS.data, dOut.data, 1, snapS.data, 0);
        nc::launch_gdp_conv_state(q, dRaw.data, dConv.data, M, nullptr, 0);
        q.wait();
        require(true, "snap_stride=0 accepted when M == 1 or snap == nullptr" + at);
    } catch (const std::exception& e) {
        require(false, std::string("unexpected throw on valid snap_stride path: ") + e.what() + at);
    }
    q.wait();
    require(snapCV.all_bits(0, snapCV.n) && snapS.all_bits(0, snapS.n),
            "rejected launches never wrote into snapshot buffers" + at);
}

// 4. Typed launch_route(..., ExpertGroup* groups): valid top-10 and non-finite fallback vs ref and groups==nullptr.
void test_route_expert_groups(sycl::queue& q, int M) {
    constexpr int K = nc::kExperts;
    constexpr int U = nc::kExpertsUsed;
    const std::string at = " [route groups M=" + std::to_string(M) + "]";
    std::vector<float> logits(size_t(M) * K, 0.0f), bias(K, 0.0f);
    const int base_top[U] = {0, 511, 1, 42, 7, 300, 19, 250, 88, 5};
    for (int e = 0; e < K; ++e) bias[size_t(e)] = 0.01f * static_cast<float>((e * 7) % 13) - 0.06f;
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < K; ++e)
            logits[size_t(m) * K + size_t(e)] = -5.0f + 0.001f * static_cast<float>((e * 13 + m * 5) % 19);
        for (int r = 0; r < U; ++r) {
            const int e = base_top[(r + m) % U];   // row m=1 rotates ranks so m*kExpertsUsed+rank indexing is tested
            logits[size_t(m) * K + size_t(e)] = 6.0f - 0.2f * static_cast<float>(r);
        }
    }
    std::vector<int32_t> exp_ids(size_t(M) * U, -99);
    std::vector<float> exp_wts(size_t(M) * U, -99.0f);
    nc::ref::route(logits.data(), bias.data(), exp_ids.data(), exp_wts.data(), M);
    for (int m = 0; m < M; ++m) {
        bool has0 = false, has1 = false, has511 = false;
        for (int r = 0; r < U; ++r) {
            const int e = exp_ids[size_t(m) * U + size_t(r)];
            has0 = has0 || e == 0;
            has1 = has1 || e == 1;
            has511 = has511 || e == 511;
        }
        require(has0 && has1 && has511, "constructed CPU-ref top-10 contains expert IDs 0, 1 and 511" + at);
    }

    DeviceFloats dLogits(q, logits.size()), dBias(q, bias.size());
    dLogits.upload(logits);
    dBias.upload(bias);
    DeviceTyped<int32_t> dIds(q, size_t(M) * U, int32_t(-777));
    DeviceFloats dWts(q, size_t(M) * U);
    DeviceTyped<nc::ExpertGroup> dGroups(q, size_t(M) * U, nc::ExpertGroup{-77, -88, -99});

    nc::launch_route(q, dLogits.data, dBias.data, dIds.data, dWts.data, M, dGroups.data);
    q.wait();
    const auto got_ids = dIds.read();
    const auto got_groups = dGroups.read();
    const auto got_wts = dWts.read();
    require(got_ids == exp_ids, "typed route ids == ref ids (top-10 exact)" + at);
    expect_bits(got_wts, exp_wts, "typed route wts bitwise == ref wts" + at);
    bool groups_ok = true;
    for (int m = 0; m < M && groups_ok; ++m) {
        for (int r = 0; r < U; ++r) {
            const size_t j = size_t(m) * U + size_t(r);
            const nc::ExpertGroup& g = got_groups[j];
            if (g.slot != exp_ids[j] + 1 || group_first(g) != int(m) * U + int(r) || g.count != 1) {
                groups_ok = false;
                break;
            }
        }
    }
    require(groups_ok, "valid route groups[rank]: slot=id+1 (1..512), first=m*10+rank, count=1" + at);
    require(dIds.guards_ok() && dWts.guards_ok() && dGroups.guards_ok(), "typed route buffer guards intact" + at);

    // groups == nullptr (explicit and default) must produce identical ids and wts.
    dIds.upload(std::vector<int32_t>(size_t(M) * U, int32_t(-555)));
    DeviceFloats dWtsNull(q, size_t(M) * U);
    nc::launch_route(q, dLogits.data, dBias.data, dIds.data, dWtsNull.data, M, nullptr);
    q.wait();
    require(dIds.read() == exp_ids, "groups==nullptr ids identical on valid route" + at);
    expect_bits(dWtsNull.read(), exp_wts, "groups==nullptr wts identical on valid route" + at);
    nc::launch_route(q, dLogits.data, dBias.data, dIds.data, dWts.data, M);
    q.wait();
    require(dIds.read() == exp_ids, "default groups arg ids identical on valid route" + at);
    expect_bits(dWts.read(), exp_wts, "default groups arg wts identical on valid route" + at);

    // Non-finite logits (NaN plus +Inf in each row) -> ids=-1, wts=0, slot=0, first=m*10+lane, count=1.
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<float> bad = logits;
        for (int m = 0; m < M; ++m) {
            if (mode == 0) {
                bad[size_t(m) * K + size_t((m * 37 + 3) % K)] = std::numeric_limits<float>::quiet_NaN();
                bad[size_t(m) * K + size_t((m * 91 + 511) % K)] = std::numeric_limits<float>::infinity();
            } else {
                bad[size_t(m) * K + size_t((m * 53 + 11) % K)] = std::numeric_limits<float>::infinity();
                bad[size_t(m) * K + size_t((m * 71 + 129) % K)] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        dLogits.upload(bad);
        dIds.upload(std::vector<int32_t>(size_t(M) * U, int32_t(42)));
        dWts.upload(std::vector<float>(size_t(M) * U, 7.0f));
        // Re-fill groups via host vector so stale valid slots cannot mask a missing write.
        const std::string mt = at + (mode == 0 ? " bad[NaN+Inf]#0" : " bad[Inf+NaN]#1");
        std::vector<nc::ExpertGroup> g_init(size_t(M) * U, nc::ExpertGroup{9, 9, 9});
        q.memcpy(dGroups.data, g_init.data(), g_init.size() * sizeof(nc::ExpertGroup)).wait_and_throw();
        nc::launch_route(q, dLogits.data, dBias.data, dIds.data, dWts.data, M, dGroups.data);
        q.wait();
        const auto b_ids = dIds.read();
        const auto b_groups = dGroups.read();
        const auto b_wts = dWts.read();
        std::vector<int32_t> want_ids(size_t(M) * U, -1);
        std::vector<float> want_wts(size_t(M) * U, 0.0f);
        require(b_ids == want_ids, "non-finite route ids == -1 for every lane" + mt);
        expect_bits(b_wts, want_wts, "non-finite route wts bitwise == 0.0f for every lane" + mt);
        bool g_ok = true;
        for (int m = 0; m < M && g_ok; ++m) {
            for (int lane = 0; lane < U; ++lane) {
                const size_t j = size_t(m) * U + size_t(lane);
                const nc::ExpertGroup& g = b_groups[j];
                if (g.slot != 0 || group_first(g) != int(m) * U + int(lane) || g.count != 1) {
                    g_ok = false;
                    break;
                }
            }
        }
        require(g_ok, "bad route groups[lane]: slot=0, first=m*10+lane, count=1" + mt);
        require(dIds.guards_ok() && dWts.guards_ok() && dGroups.guards_ok(), "bad route guards intact" + mt);

        // groups == nullptr on non-finite route gives the exact same ids/wts.
        nc::launch_route(q, dLogits.data, dBias.data, dIds.data, dWts.data, M, nullptr);
        q.wait();
        require(dIds.read() == want_ids, "bad route groups==nullptr ids == -1" + mt);
        expect_bits(dWts.read(), want_wts, "bad route groups==nullptr wts == 0.0f" + mt);
    }
}

// 3. launch_place_columns concat: [M, 3072] + [M, 3072] -> [M, 6144], pitch=6144, M=1..4, vs CPU reference.
void test_place_columns_concat(sycl::queue& q, int M) {
    constexpr int n = 3072, pitch = 6144;
    const std::string at = " [place concat M=" + std::to_string(M) + "]";
    const auto x0 = non_trivial(size_t(M) * n, 1.5f, 101 + M);
    const auto x1 = non_trivial(size_t(M) * n, 0.25f, 211 + M);
    std::vector<float> ref(size_t(M) * pitch, -777.25f);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < n; ++j) {
            ref[size_t(m) * pitch + size_t(j)] = x0[size_t(m) * n + size_t(j)];
            ref[size_t(m) * pitch + n + size_t(j)] = x1[size_t(m) * n + size_t(j)];
        }
    }
    DeviceFloats dx0(q, x0.size()), dx1(q, x1.size()), dOut(q, ref.size());
    dx0.upload(x0);
    dx1.upload(x1);
    const float sentinel = -12345.5f;
    std::vector<float> init(ref.size(), sentinel);
    dOut.upload(init);

    nc::launch_place_columns(q, dx0.data, dOut.data, M, n, pitch);
    nc::launch_place_columns(q, dx1.data, dOut.data + n, M, n, pitch);
    q.wait();

    expect_bits(dOut.read(), ref, "place_columns 3072+3072 concat pitch=6144" + at);
    require(dOut.guards_ok(), "place_columns output guards intact" + at);
}

} // namespace

int main(int argc, char** argv) {
    int card = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--card" && i + 1 < argc) {
            card = std::atoi(argv[++i]);
        } else if (a == "--help") {
            std::printf("usage: %s [--card N]  (default --card 0)\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "usage: %s [--card N]\n", argv[0]);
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

        test_place_columns_concat(q, 1);
        test_place_columns_concat(q, 2);
        test_place_columns_concat(q, 3);
        test_place_columns_concat(q, 4);
        std::printf("place_columns concat done (checks=%d failures=%d)\n", checks, failures);

        test_snapshot_stride_validation(q);
        for (int M = 1; M <= 4; ++M) test_single_layer_snapshot(q, M);
        std::printf("single-layer snapshot/restore done (checks=%d failures=%d)\n", checks, failures);

        for (int M = 2; M <= 4; ++M) test_multilayer_flat_snapshot(q, M);
        q.wait();
        std::printf("32-layer flat snapshot/restore done (checks=%d failures=%d)\n", checks, failures);

        for (int M = 1; M <= 2; ++M) test_route_expert_groups(q, M);
        q.wait();
        std::printf("typed route ExpertGroup tests done (checks=%d failures=%d)\n", checks, failures);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        ++failures;
    }

    std::printf("NEMOCHONK_MTP_GPU_%s checks=%d failures=%d PASS=%d FAIL=%d\n",
                failures ? "FAIL" : "PASS", checks, failures, failures ? 0 : checks, failures);
    return failures ? 1 : 0;
}
