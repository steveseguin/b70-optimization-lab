// Wave-22K Track B: standalone 0-ULP Q8_0 SLM decode and KC=128 prefill gate.
// Only xe2_dsv41_lossless_q8_0.hpp is included; references are the shipped M=1
// launchers (GemvMR arithmetic for ordinary rows, kpar arithmetic for wkv).
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_q8_0.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace q8 = b70::dsv41_lossless_q8_0;
namespace qd = b70::dsv41_lossless_q8_0::detail;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

size_t g_checks = 0;
void require(bool ok, const char* what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}
bool env_on() {
    const char* s = std::getenv("B70_DSV41_LOSSLESS_Q8_W22K");
    return !(s && s[0] == '0' && s[1] == '\0');
}

void host_checks() {
    const bool enabled = env_on();
    require(qd::w22k_env_enabled(b70::kernel_plan::dsv41_plan()) == enabled, "W22K env getter");
    for (int m = 1; m <= 8; ++m) {
        const qd::W22kDecCfg cells[] = {
            qd::q8_w22k_multi_cfg(qd::nq_b, qd::kq_b, m, enabled),
            qd::q8_w22k_multi_cfg(qd::no_b, qd::ko_b, m, enabled),
            qd::q8_w22k_multi_cfg(qd::nsh, qd::ksh, m, enabled),
            qd::q8_w22k_dual_cfg(m, enabled), qd::q8_w22k_shexp_cfg(m, enabled),
            qd::q8_w22k_woa_cfg(m, enabled)};
        for (const auto c : cells) {
            require(c.wg_sg == 0 || c.wg_sg == 8 || c.wg_sg == 16 || c.wg_sg == 32, "decode WG");
            require(c.r == 0 || c.r == 1 || c.r == 2 || c.r == 4, "decode R");
            require((c.wg_sg == 0) == (c.r == 0), "decode zero pair");
            if (!enabled) require(c.r == 0, "disabled decode policy");
        }
        require(cells[0].r == 0 && cells[2].r == 0 && cells[4].r == 0, "wq_b/sh_down/shexp stay on Wave-22H");
        require(cells[1].r == (enabled && (m == 2 || m == 4 || m == 5 || m == 6) ? 2 : 0) &&
                cells[1].wg_sg == (enabled ? (m == 5 ? 32 : (m == 2 || m == 4 || m == 6 ? 16 : 0)) : 0),
                "wo_b promoted cells");
        require(cells[3].r == (enabled && m == 8 ? 1 : 0) &&
                cells[3].wg_sg == (enabled && m == 8 ? 32 : 0), "dual_qkv promoted cell");
        const int wr = !enabled ? 0 : (m == 5 || m == 6) ? 4 : m == 8 ? 2 : 0;
        const int ww = wr ? 32 : 0;
        require(cells[5].r == wr && cells[5].wg_sg == ww, "woa promoted cells");
    }
    for (int fam : {q8::pf::woa, q8::pf::shexp}) {
        for (int m : {9, 64, 128, 256, 320, 512, q8::pf::max_m}) {
            const auto base = qd::pf_cfg(fam);
            const auto off = qd::pf_w22k_cfg(fam, m, false);
            require(off.mt == base.mt && off.r == base.r && off.kc == base.kc &&
                    off.band == base.band && off.wgsg == base.wgsg, "disabled prefill policy");
            const auto c = qd::pf_w22k_cfg(fam, m, enabled);
            require(c.mt == base.mt && c.r == base.r && c.kc == base.kc &&
                    c.band == base.band && c.wgsg == base.wgsg, "no prefill promotion below gate");
            require(c.mt == 16 && c.band == 16 && c.wgsg == 16 && (c.r == 2 || c.r == 4) &&
                    (c.kc == 64 || c.kc == 128), "prefill policy");
            require(qd::pf_geometry_ok(fam, fam == q8::pf::woa ? qd::woa_y_pitch : 0,
                                       fam == q8::pf::woa ? qd::woa_k : qd::kqkv, c), "prefill geometry");
        }
    }
    std::vector<int> seen(qd::kqkv / 32, 0);
    for (int s = 0; s < qd::kpar_sg; ++s) {
        int prev = -1;
        for (int b = s; b < qd::kqkv / 32; b += qd::kpar_sg) {
            require(b > prev && b % qd::kpar_sg == s, "kpar chain order");
            prev = b;
            ++seen[size_t(b)];
        }
    }
    for (int n : seen) require(n == 1, "kpar block coverage");
    // Negative alignment, overlap, and queue guards.
    alignas(64) uint8_t guard_buf[256]{};
    const void* gw = guard_buf;
    const void* gx = guard_buf + 64;
    const void* gy = guard_buf + 128;
    require(!qd::valid_multi_io(false, gw, gx, gy, 2, qd::no_b, qd::ko_b, 2), "multi out-of-order guard");
    require(!qd::valid_multi_io(true, guard_buf + 1, gx, gy, 2, qd::no_b, qd::ko_b, 2), "multi unaligned w guard");
    require(!qd::valid_multi_io(true, gw, guard_buf + 4, gy, 2, qd::no_b, qd::ko_b, 2), "multi unaligned x guard");
    require(!qd::valid_multi_io(true, gw, gx, gx, 2, qd::no_b, qd::ko_b, 2), "multi overlap x/out guard");
    require(!qd::valid_dual_io(true, gw, gx, gy, gy, guard_buf + 192, 8, 1), "dual overlap guard");
    require(!qd::valid_woa_io(true, guard_buf + 1, gx, gy, 6), "woa unaligned w guard");
    require(!qd::valid_woa_io(true, gw, gx, gx, 8), "woa overlap guard");
    std::printf("HOST checks=%zu w22k=%d FAIL=0\n", g_checks, int(enabled));
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr size_t kRingBytes = 280ull * 1024ull * 1024ull;
constexpr int kTail = 128;

struct Dev {
    sycl::queue q;
    std::vector<void*> allocs;
    explicit Dev(sycl::queue q_) : q(std::move(q_)) {}
    ~Dev() { for (void* p : allocs) sycl::free(p, q); }
    template<class T> T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("malloc_device failed");
        allocs.push_back(p);
        return p;
    }
};

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) {
    return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u)));
}
struct GenWeights {
    uint8_t* w;
    uint32_t seed;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0);
        uint16_t d = uint16_t((0x1800u + (h & 0x7ffu)) | ((h >> 31) << 15));
        uint8_t* blk = w + size_t(i) * 34;
        blk[0] = uint8_t(d); blk[1] = uint8_t(d >> 8);
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = hash3(seed, i, uint32_t(j + 1));
            for (int k = 0; k < 4; ++k) blk[2 + 4 * j + k] = uint8_t(r >> (8 * k));
        }
    }
};
uint8_t* make_weights(Dev& d, int rows, int K, uint32_t seed) {
    auto* w = d.dev<uint8_t>(qd::weight_bytes(rows, K));
    d.q.parallel_for(sycl::range<1>(size_t(rows) * size_t(K / 32)), GenWeights{w, seed});
    return w;
}

// Random, negative, subnormal/tiny, negative zero, cancellation, large/clamped.
struct GenX {
    float* x;
    uint32_t seed;
    int pattern;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0x51u), sign = h & 0x80000000u;
        float v;
        switch (pattern) {
            case 0: v = float(h >> 8) * 0x1p-22f - 2.0f; break;
            case 1: v = -float(h >> 8) * 0x1p-22f; break;
            case 2: {
                const uint32_t sel = (h >> 24) & 3u;
                v = sel == 0 ? sycl::bit_cast<float>(sign | (h & 0x007fffffu))
                  : sel == 1 ? sycl::bit_cast<float>(sign | ((1u + (h & 15u)) << 23) | (h & 0x7fffffu))
                  : sel == 2 ? sycl::bit_cast<float>(sign)
                             : float(int32_t(h & 0xffffu) - 32768) * 0x1p-15f;
                break;
            }
            case 3: v = -0.0f; break;
            case 4: v = (i & 3u) == 0 ? 0x1p24f : (i & 3u) == 1 ? 1.0f :
                         (i & 3u) == 2 ? -0x1p24f : -1.0f; break;
            default: v = sycl::bit_cast<float>(sign | ((127u + 8u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu)); break;
        }
        x[i] = v;
    }
};
float* make_x(Dev& d, int M, int pitch, int pattern, uint32_t seed) {
    auto* x = d.dev<float>(size_t(M) * pitch);
    d.q.parallel_for(sycl::range<1>(size_t(M) * pitch), GenX{x, seed, pattern});
    return x;
}

template<int FAM>
void ref_m1(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
            float* y0, float* y1, int M, int N, int K, int x_stride) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * x_stride;
        if constexpr (FAM == 0) {
            require(q8::try_launch_dsv41_lossless_multirow_q8_0(q, w0, xm, y0 + size_t(m) * N, 1, N, K, 0,
                                                                b70::kernel_plan::dsv41_plan()), "ref multi");
        } else if constexpr (FAM == 1) {
            require(q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, w0, w1, xm,
                    y0 + size_t(m) * qd::nq, y1 + size_t(m) * qd::nkv, 1, 0,
                    b70::kernel_plan::dsv41_plan()), "ref dual");
        } else if constexpr (FAM == 2) {
            require(q8::try_launch_dsv41_lossless_dual_shexp_q8_0(q, w0, w1, xm,
                    y0 + size_t(m) * qd::ff, 30.0f, 1, qd::ff, qd::kqkv), "ref shexp");
        } else {
            require(q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w0, xm,
                    y0 + size_t(m) * qd::woa_y_pitch, 1, b70::kernel_plan::dsv41_plan()), "ref woa");
        }
    }
}

template<int FAM, int M, int R, int WG>
void candidate_decode(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
                      float* y0, float* y1, int N, int K, int x_stride, int y_pitch) {
    qd::submit_w22k_slm<FAM, M, R, WG>(q, {w0, w1, x, y0, y1, N, K, x_stride, y_pitch, 30.0f});
}

template<int FAM, int M>
void public_decode(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
                   float* y0, float* y1, int N, int K) {
    const auto dplan = b70::kernel_plan::dsv41_plan();
    if constexpr (FAM == 0)
        require(q8::try_launch_dsv41_lossless_multirow_q8_0(q, w0, x, y0, M, N, K, 0, dplan), "public multi");
    else if constexpr (FAM == 1)
        require(q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, w0, w1, x, y0, y1, M, 0, dplan), "public dual");
    else if constexpr (FAM == 2)
        require(q8::try_launch_dsv41_lossless_dual_shexp_q8_0(q, w0, w1, x, y0, 30.0f, M, qd::ff, qd::kqkv),
                "public shexp");
    else
        require(q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, w0, x, y0, M, dplan), "public woa");
}

void compare(Dev& d, const float* ref, const float* got, const float* pub, size_t count, const char* what) {
    Floats a(count), b(count), c(count);
    d.q.memcpy(a.data(), ref, count * sizeof(float));
    d.q.memcpy(b.data(), got, count * sizeof(float));
    d.q.memcpy(c.data(), pub, count * sizeof(float));
    d.q.wait_and_throw();
    require(std::memcmp(a.data(), b.data(), count * sizeof(float)) == 0, what);
    require(std::memcmp(a.data(), c.data(), count * sizeof(float)) == 0, what);
    for (size_t i = count - kTail; i < count; ++i) {
        require(sycl::bit_cast<uint32_t>(b[i]) == UINT32_MAX, "candidate tail sentinel");
        require(sycl::bit_cast<uint32_t>(c[i]) == UINT32_MAX, "public tail sentinel");
    }
}

template<int FAM, int M, int R, int WG>
void verify_decode(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x,
                   int N0, int N1, int K, int x_stride, const char* name, int pattern) {
    Dev cell(d.q);
    const size_t n0 = size_t(M) * N0 + kTail, n1 = N1 ? size_t(M) * N1 + kTail : 0;
    auto* ref0 = cell.dev<float>(n0); auto* got0 = cell.dev<float>(n0); auto* pub0 = cell.dev<float>(n0);
    float *ref1 = nullptr, *got1 = nullptr, *pub1 = nullptr;
    d.q.memset(ref0, 0xff, n0 * sizeof(float)); d.q.memset(got0, 0xff, n0 * sizeof(float));
    d.q.memset(pub0, 0xff, n0 * sizeof(float));
    if (n1) {
        ref1 = cell.dev<float>(n1); got1 = cell.dev<float>(n1); pub1 = cell.dev<float>(n1);
        d.q.memset(ref1, 0xff, n1 * sizeof(float)); d.q.memset(got1, 0xff, n1 * sizeof(float));
        d.q.memset(pub1, 0xff, n1 * sizeof(float));
    }
    const int yp = FAM == 1 ? qd::nq : N0;
    ref_m1<FAM>(d.q, w0, w1, x, ref0, ref1, M, N0, K, x_stride);
    candidate_decode<FAM, M, R, WG>(d.q, w0, w1, x, got0, got1, N0, K, x_stride, yp);
    public_decode<FAM, M>(d.q, w0, w1, x, pub0, pub1, N0, K);
    compare(d, ref0, got0, pub0, n0, name);
    if (n1) compare(d, ref1, got1, pub1, n1, name);
    std::printf("PARITY_DECODE cell=%s M=%d R=%d WG=%d pattern=%d direct_memcmp=0 public_memcmp=0 tail=0\n",
                name, M, R, WG, pattern);
}

template<int FAM, int M, int R, int WG>
void decode_m(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x,
              int N0, int N1, int K, int xp, const char* name, int p) {
    verify_decode<FAM, M, R, WG>(d, w0, w1, x, N0, N1, K, xp, name, p);
}

template<int M>
void decode_all_m(Dev& d, const std::array<uint8_t*, 7>& w, const float* x, int p) {
    // dual_qkv: one row/SG; woa follows the Wave-22J geometry; other families R=2.
    decode_m<1, M, 1, 32>(d, w[0], w[1], x, qd::nq, qd::nkv, qd::kqkv, qd::kqkv, "dual_qkv", p);
    constexpr int WR = M == 8 ? 2 : 4;
    constexpr int WW = M == 2 ? 8 : M == 4 ? 16 : 32;
    decode_m<3, M, WR, WW>(d, w[2], nullptr, x, qd::woa_y_pitch, 0, qd::woa_k, qd::woa_x_pitch, "woa", p);
    decode_m<2, M, 1, 16>(d, w[3], w[4], x, qd::ff, 0, qd::kqkv, qd::kqkv, "dual_shexp", p);
    decode_m<0, M, 2, 16>(d, w[5], nullptr, x, qd::nq_b, 0, qd::kq_b, qd::kq_b, "wq_b", p);
    decode_m<0, M, 2, 16>(d, w[6], nullptr, x, qd::no_b, 0, qd::ko_b, qd::ko_b, "wo_b", p);
    // sh_down uses the wo_b slot's tail-independent allocation below in run_parity.
}

template<int FAM, int R, int KC>
void submit_pf(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x, float* y, int M) {
    constexpr int N = FAM == q8::pf::woa ? qd::woa_y_pitch : qd::ff;
    constexpr int K = FAM == q8::pf::woa ? qd::woa_k : qd::kqkv;
    qd::submit_prefill<FAM, 16, R, KC, 16>(d.q,
        {w0, w1, x, y, nullptr, M, N, K, 30.0f}, 16);
}

template<int FAM, int R>
void verify_prefill(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x, int M, int pattern) {
    Dev cell(d.q);
    constexpr int N = FAM == q8::pf::woa ? qd::woa_y_pitch : qd::ff;
    const size_t count = size_t(M) * N + kTail;
    auto* ref = cell.dev<float>(count); auto* got = cell.dev<float>(count); auto* pub = cell.dev<float>(count);
    d.q.memset(ref, 0xff, count * sizeof(float)); d.q.memset(got, 0xff, count * sizeof(float));
    d.q.memset(pub, 0xff, count * sizeof(float));
    submit_pf<FAM, R, 64>(d, w0, w1, x, ref, M);
    submit_pf<FAM, R, 128>(d, w0, w1, x, got, M);
    if constexpr (FAM == q8::pf::woa)
        require(q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(d.q, w0, x, pub, M), "public pf woa");
    else
        require(q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(d.q, w0, w1, x, pub, 30.0f, M, qd::ff, qd::kqkv),
                "public pf shexp");
    compare(d, ref, got, pub, count, "prefill memcmp");
    std::printf("PARITY_PREFILL cell=%s M=%d R=%d KC=128 pattern=%d direct_memcmp=0 public_memcmp=0 tail=0\n",
                FAM == q8::pf::woa ? "pf_woa" : "pf_shexp", M, R, pattern);
}

template<int FAM, int M>
void verify_public_odd(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x,
                       int N0, int N1, int K, int x_stride, const char* name, int pattern) {
    Dev cell(d.q);
    const size_t n0 = size_t(M) * N0 + kTail, n1 = N1 ? size_t(M) * N1 + kTail : 0;
    auto* ref0 = cell.dev<float>(n0); auto* pub0 = cell.dev<float>(n0);
    float *ref1 = nullptr, *pub1 = nullptr;
    d.q.memset(ref0, 0xff, n0 * sizeof(float));
    d.q.memset(pub0, 0xff, n0 * sizeof(float));
    if (n1) {
        ref1 = cell.dev<float>(n1); pub1 = cell.dev<float>(n1);
        d.q.memset(ref1, 0xff, n1 * sizeof(float));
        d.q.memset(pub1, 0xff, n1 * sizeof(float));
    }
    ref_m1<FAM>(d.q, w0, w1, x, ref0, ref1, M, N0, K, x_stride);
    public_decode<FAM, M>(d.q, w0, w1, x, pub0, pub1, N0, K);
    compare(d, ref0, ref0, pub0, n0, name);
    if (n1) compare(d, ref1, ref1, pub1, n1, name);
    std::printf("PARITY_ODD_DECODE cell=%s M=%d pattern=%d public_memcmp=0 tail=0\n", name, M, pattern);
}

template<int M>
void decode_odd_m(Dev& d, const std::array<uint8_t*, 7>& w, const uint8_t* wdown, const float* x, int p) {
    verify_public_odd<1, M>(d, w[0], w[1], x, qd::nq, qd::nkv, qd::kqkv, qd::kqkv, "dual_qkv", p);
    verify_public_odd<3, M>(d, w[2], nullptr, x, qd::woa_y_pitch, 0, qd::woa_k, qd::woa_x_pitch, "woa", p);
    verify_public_odd<2, M>(d, w[3], w[4], x, qd::ff, 0, qd::kqkv, qd::kqkv, "dual_shexp", p);
    verify_public_odd<0, M>(d, w[5], nullptr, x, qd::nq_b, 0, qd::kq_b, qd::kq_b, "wq_b", p);
    verify_public_odd<0, M>(d, w[6], nullptr, x, qd::no_b, 0, qd::ko_b, qd::ko_b, "wo_b", p);
    verify_public_odd<0, M>(d, wdown, nullptr, x, qd::nsh, 0, qd::ksh, qd::ksh, "sh_down", p);
}

void run_parity(Dev& d) {
    Dev weights(d.q);
    std::array<uint8_t*, 7> w{
        make_weights(weights, qd::nq, qd::kqkv, 10), make_weights(weights, qd::nkv, qd::kqkv, 11),
        make_weights(weights, qd::woa_y_pitch, qd::woa_k, 12), make_weights(weights, qd::ff, qd::kqkv, 13),
        make_weights(weights, qd::ff, qd::kqkv, 14), make_weights(weights, qd::nq_b, qd::kq_b, 15),
        make_weights(weights, qd::no_b, qd::ko_b, 16)};
    auto* wdown = make_weights(weights, qd::nsh, qd::ksh, 17);
    if (qd::w22k_env_enabled(b70::kernel_plan::dsv41_plan())) {
        for (int p = 0; p < 6; ++p) {
            Dev xs(d.q);
            auto* x = make_x(xs, 512, qd::woa_x_pitch, p, uint32_t(100 + p));
            decode_all_m<2>(d, w, x, p);
            decode_m<0, 2, 2, 16>(d, wdown, nullptr, x, qd::nsh, 0, qd::ksh, qd::ksh, "sh_down", p);
            decode_all_m<4>(d, w, x, p);
            decode_m<0, 4, 2, 16>(d, wdown, nullptr, x, qd::nsh, 0, qd::ksh, qd::ksh, "sh_down", p);
            decode_all_m<6>(d, w, x, p);
            decode_m<0, 6, 2, 16>(d, wdown, nullptr, x, qd::nsh, 0, qd::ksh, qd::ksh, "sh_down", p);
            decode_all_m<8>(d, w, x, p);
            decode_m<0, 8, 2, 16>(d, wdown, nullptr, x, qd::nsh, 0, qd::ksh, qd::ksh, "sh_down", p);
            if (p == 0) {
                decode_odd_m<1>(d, w, wdown, x, p);
                decode_odd_m<3>(d, w, wdown, x, p);
                decode_odd_m<5>(d, w, wdown, x, p);
                decode_odd_m<7>(d, w, wdown, x, p);
            }
            for (int m : {64, 128, 256, 320, 512}) {
                verify_prefill<q8::pf::woa, 4>(d, w[2], nullptr, x, m, p);
                verify_prefill<q8::pf::shexp, 2>(d, w[3], w[4], x, m, p);
            }
        }
    } else {
        Dev xs(d.q);
        auto* x = make_x(xs, 16, qd::woa_x_pitch, 0, 100u);
        decode_odd_m<1>(d, w, wdown, x, 0);
        decode_odd_m<3>(d, w, wdown, x, 0);
        decode_odd_m<5>(d, w, wdown, x, 0);
        decode_odd_m<7>(d, w, wdown, x, 0);
    }
    std::puts("W22K_Q8_PARITY_PASS");
}

template<class Fn>
int64_t time_sweep(sycl::queue& q, int slots, int passes, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < passes; ++p) for (int s = 0; s < slots; ++s) fn(s);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

struct Slot { uint8_t* w0; uint8_t* w1; float* x; };

template<class Make, class Base, class Cand>
void abba_cell(Dev& d, int run_id, const char* name, int M, int N0, int N1, int K, int x_pitch,
               int passes, uint32_t seed, Make&& make, Base&& base, Cand&& cand) {
    Dev cell(d.q);
    const size_t slot_w = size_t(N0 + N1) * qd::row_bytes(K);
    const int slots = int(std::max<size_t>(2, (kRingBytes + slot_w - 1) / slot_w));
    std::vector<Slot> ring(static_cast<size_t>(slots));
    for (int s = 0; s < slots; ++s) ring[size_t(s)] = make(cell, s, seed + uint32_t(s) * 101u);
    const size_t c0 = size_t(M) * N0, c1 = size_t(M) * N1;
    auto* a0 = cell.dev<float>(slots * c0); auto* b0 = cell.dev<float>(slots * c0);
    auto* a1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
    auto* b1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
    auto run_a = [&](int s) { base(ring[size_t(s)], a0 + s * c0, a1 ? a1 + s * c1 : nullptr); };
    auto run_b = [&](int s) { cand(ring[size_t(s)], b0 + s * c0, b1 ? b1 + s * c1 : nullptr); };
    run_a(0); run_b(0); d.q.wait_and_throw();
    const int64_t a1_ns = time_sweep(d.q, slots, passes, run_a);
    const int64_t b1_ns = time_sweep(d.q, slots, passes, run_b);
    const int64_t b2_ns = time_sweep(d.q, slots, passes, run_b);
    const int64_t a2_ns = time_sweep(d.q, slots, passes, run_a);
    Floats ha0(slots * c0), hb0(slots * c0);
    d.q.memcpy(ha0.data(), a0, ha0.size() * sizeof(float));
    d.q.memcpy(hb0.data(), b0, hb0.size() * sizeof(float));
    d.q.wait_and_throw();
    require(std::memcmp(ha0.data(), hb0.data(), ha0.size() * sizeof(float)) == 0, "ABBA y0");
    if (c1) {
        Floats ha1(slots * c1), hb1(slots * c1);
        d.q.memcpy(ha1.data(), a1, ha1.size() * sizeof(float));
        d.q.memcpy(hb1.data(), b1, hb1.size() * sizeof(float));
        d.q.wait_and_throw();
        require(std::memcmp(ha1.data(), hb1.data(), ha1.size() * sizeof(float)) == 0, "ABBA y1");
    }
    const double speed = double(a1_ns + a2_ns) / double(b1_ns + b2_ns);
    std::printf("ABBA run=%d cell=%s M=%d slots=%d ring_MiB=%.1f A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld SPEEDUP=%.4fx memcmp=0\n",
                run_id, name, M, slots, double(slots) * double(slot_w) / double(1ull << 20),
                (long long)a1_ns, (long long)b1_ns, (long long)b2_ns, (long long)a2_ns, speed);
    (void)x_pitch;
}

template<int M>
void abba_decode_m(Dev& d, int run) {
    const uint32_t seed = uint32_t(10000 * run + 100 * M);
    abba_cell(d, run, "dual_qkv", M, qd::nq, qd::nkv, qd::kqkv, qd::kqkv, 4, seed,
        [&](Dev& c, int, uint32_t z) { return Slot{make_weights(c, qd::nq, qd::kqkv, z),
            make_weights(c, qd::nkv, qd::kqkv, z + 1), make_x(c, M, qd::kqkv, 0, z + 2)}; },
        [&](const Slot& s, float* y0, float* y1) { d.q.parallel_for(sycl::nd_range<1>(
            size_t(qd::Dsv41LosslessQ8DualQkvKernel<M, 1>::groups) * qd::wg_sg * q8::q8_sg, qd::wg_sg * q8::q8_sg),
            qd::Dsv41LosslessQ8DualQkvKernel<M, 1>{s.w0, s.w1, s.x, y0, y1}); },
        [&](const Slot& s, float* y0, float* y1) { candidate_decode<1, M, 1, 32>(d.q, s.w0, s.w1, s.x, y0, y1,
            qd::nq, qd::kqkv, qd::kqkv, qd::nq); });
    constexpr int WR = M == 8 ? 2 : 4;
    constexpr int WW = M == 2 ? 8 : M == 4 ? 16 : 32;
    abba_cell(d, run, "woa", M, qd::woa_y_pitch, 0, qd::woa_k, qd::woa_x_pitch, 4, seed + 1000,
        [&](Dev& c, int, uint32_t z) { return Slot{make_weights(c, qd::woa_y_pitch, qd::woa_k, z), nullptr,
            make_x(c, M, qd::woa_x_pitch, 0, z + 1)}; },
        [&](const Slot& s, float* y, float*) { d.q.parallel_for(sycl::nd_range<1>(
            size_t(qd::woa_y_pitch / 2) * q8::q8_sg, qd::wg_sg * q8::q8_sg),
            qd::Dsv41LosslessQ8WoA1LaunchKernel<M>{s.w0, s.x, y}); },
        [&](const Slot& s, float* y, float*) { candidate_decode<3, M, WR, WW>(d.q, s.w0, nullptr, s.x, y, nullptr,
            qd::woa_y_pitch, qd::woa_k, qd::woa_x_pitch, qd::woa_y_pitch); });
    abba_cell(d, run, "dual_shexp", M, qd::ff, 0, qd::kqkv, qd::kqkv, 4, seed + 2000,
        [&](Dev& c, int, uint32_t z) { return Slot{make_weights(c, qd::ff, qd::kqkv, z),
            make_weights(c, qd::ff, qd::kqkv, z + 1), make_x(c, M, qd::kqkv, 0, z + 2)}; },
        [&](const Slot& s, float* y, float*) { d.q.parallel_for(sycl::nd_range<1>(
            size_t(qd::ff) * q8::q8_sg, qd::wg_sg * q8::q8_sg),
            qd::Dsv41LosslessQ8DualShexpKernel<M>{s.w0, s.w1, s.x, y, 30.0f}); },
        [&](const Slot& s, float* y, float*) { candidate_decode<2, M, 1, 16>(d.q, s.w0, s.w1, s.x, y, nullptr,
            qd::ff, qd::kqkv, qd::kqkv, qd::ff); });
    auto multi = [&](const char* name, int N, int K, int wi, auto rtag) {
        constexpr int BR = decltype(rtag)::value;
        abba_cell(d, run, name, M, N, 0, K, K, 4, seed + uint32_t(wi),
            [&](Dev& c, int, uint32_t z) { return Slot{make_weights(c, N, K, z), nullptr, make_x(c, M, K, 0, z + 1)}; },
            [&](const Slot& s, float* y, float*) { d.q.parallel_for(sycl::nd_range<1>(
                size_t(N / BR) * q8::q8_sg, qd::wg_sg * q8::q8_sg),
                qd::Dsv41LosslessQ8MultiRowKernel<M, BR>{s.w0, s.x, y, N, K}); },
            [&](const Slot& s, float* y, float*) { candidate_decode<0, M, 2, 16>(d.q, s.w0, nullptr, s.x, y, nullptr,
                N, K, K, N); });
    };
    multi("wq_b", qd::nq_b, qd::kq_b, 3000, std::integral_constant<int, M <= 4 ? 4 : 2>{});
    multi("wo_b", qd::no_b, qd::ko_b, 4000, std::integral_constant<int, 2>{});
    multi("sh_down", qd::nsh, qd::ksh, 5000, std::integral_constant<int, 2>{});
}

template<int FAM, int R>
void abba_prefill(Dev& d, int run, int M) {
    constexpr int N = FAM == q8::pf::woa ? qd::woa_y_pitch : qd::ff;
    constexpr int K = FAM == q8::pf::woa ? qd::woa_k : qd::kqkv;
    constexpr int XP = FAM == q8::pf::woa ? qd::woa_x_pitch : qd::kqkv;
    const char* name = FAM == q8::pf::woa ? "pf_woa" : "pf_shexp";
    abba_cell(d, run, name, M, N, 0, K, XP, 1, uint32_t(90000 + run * 1000 + M + FAM),
        [&](Dev& c, int, uint32_t z) { return Slot{make_weights(c, N == qd::ff ? qd::ff : N, K, z),
            FAM == q8::pf::shexp ? make_weights(c, qd::ff, K, z + 1) : nullptr, make_x(c, M, XP, 0, z + 2)}; },
        [&](const Slot& s, float* y, float*) { submit_pf<FAM, R, 64>(d, s.w0, s.w1, s.x, y, M); },
        [&](const Slot& s, float* y, float*) { submit_pf<FAM, R, 128>(d, s.w0, s.w1, s.x, y, M); });
}

void run_abba(Dev& d, int run) {
    require(qd::w22k_env_enabled(b70::kernel_plan::dsv41_plan()), "W22K must be enabled for ABBA");
    abba_decode_m<2>(d, run); abba_decode_m<4>(d, run);
    abba_decode_m<6>(d, run); abba_decode_m<8>(d, run);
    for (int m : {64, 128, 256, 320, 512}) {
        abba_prefill<q8::pf::woa, 4>(d, run, m);
        abba_prefill<q8::pf::shexp, 2>(d, run, m);
    }
    std::printf("ABBA_DONE run=%d cells=34 failures=0\n", run);
}
#endif
} // namespace

int main(int argc, char** argv) try {
    host_checks();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool parity = false, abba = false;
    int run = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity") == 0) parity = true;
        else if (std::strcmp(argv[i], "--abba") == 0) abba = true;
        else if (std::strcmp(argv[i], "--run") == 0 && i + 1 < argc) run = std::atoi(argv[++i]);
        else throw std::runtime_error("usage: [--parity] [--abba --run N]");
    }
    if (!parity && !abba) return 0;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    require(mask && std::strcmp(mask, "5") == 0 && pci == "0000:e3:00.0", "Card 5 ZE_AFFINITY_MASK=5 required");
    std::printf("GPU pci=%s\n", pci.c_str());
    Dev d(std::move(q));
    if (parity) run_parity(d);
    if (abba) run_abba(d, run);
#else
    (void)argc; (void)argv;
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
