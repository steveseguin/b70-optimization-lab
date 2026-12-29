// Wave-22L Track B: standalone 0-ULP Q5_K cooperative-SLM decode gate.
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_shexp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
namespace q5 = b70::dsv41_lossless_q5k;
namespace qd = b70::dsv41_lossless_q5k::detail;
namespace sh = b70::dsv41_lossless_shexp;
namespace sd = b70::dsv41_lossless_shexp::detail;
using Floats = std::vector<float>;
size_t g_checks = 0;
void require(bool ok, const char* what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}
bool env_on() {
    const char* s = std::getenv("B70_DSV41_LOSSLESS_Q5K_W22L");
    return !(s && s[0] == '0' && s[1] == '\0');
}

void host_checks() {
    const bool on = env_on();
    const auto dplan = b70::kernel_plan::dsv41_plan();
    require(qd::w22l_env_enabled(dplan) == on, "W22L env getter");
    for (int m = 1; m <= 8; ++m) {
        const qd::W22lDecCfg c[] = {
            qd::q5k_w22l_dual_cfg(m, on), qd::q5k_w22l_shexp_cfg(m, on),
            qd::q5k_w22l_multi_cfg(qd::nq_b, qd::kq_b, m, on),
            qd::q5k_w22l_multi_cfg(qd::no_b, qd::ko_b, m, on),
            qd::q5k_w22l_multi_cfg(qd::nsh, qd::ksh, m, on)};
        for (auto v : c) {
            require(v.wg_sg == 0 || v.wg_sg == 16 || v.wg_sg == 32, "WG policy");
            require(v.r == 0 || v.r == 1 || v.r == 2 || v.r == 4, "R policy");
            require((v.r == 0) == (v.wg_sg == 0), "zero policy pair");
            if (!on) require(v.r == 0, "disabled fallback policy");
        }
        require(c[0].r == 0 && c[1].r == 0 && c[2].r == 0, "non-winning cells pruned");
        const int expected = on && m == 8 ? 2 : 0;
        require(c[3].r == expected && c[4].r == expected, "M=8 promoted cells");
        require(c[3].wg_sg == (expected ? 32 : 0) && c[4].wg_sg == (expected ? 32 : 0),
                "promoted WG_SG=32");
    }
    constexpr uintptr_t w = 0x10000000, w2 = 0x30000000, x = 0x50000000, y = 0x70000000, y2 = 0x90000000;
    auto multi = [&](bool ordered, int m, int N, int K, int R) {
        return qd::valid_multi_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                  reinterpret_cast<void*>(y), m, N, K, R);
    };
    require(multi(true, 2, qd::no_b, qd::ko_b, 2), "valid multi");
    require(!multi(false, 2, qd::no_b, qd::ko_b, 2), "multi in_order guard");
    require(!multi(true, 0, qd::no_b, qd::ko_b, 2), "multi M guard");
    require(!multi(true, 2, 512, 5120, 2), "multi shape guard");
    require(!qd::valid_multi_io(true, reinterpret_cast<void*>(w + 1), reinterpret_cast<void*>(x),
                                reinterpret_cast<void*>(y), 2, qd::no_b, qd::ko_b, 2), "weight alignment");
    require(!qd::valid_multi_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x + 4),
                                reinterpret_cast<void*>(y), 2, qd::no_b, qd::ko_b, 2), "x alignment");
    require(!qd::valid_multi_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
                                reinterpret_cast<void*>(x), 2, qd::no_b, qd::ko_b, 2), "multi alias");
    require(qd::valid_dual_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                              reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), reinterpret_cast<void*>(y2),
                              2, qd::nq, qd::nkv, qd::kqkv, 1), "valid dual");
    require(!qd::valid_dual_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                               reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), reinterpret_cast<void*>(y),
                               2, qd::nq, qd::nkv, qd::kqkv, 1), "dual alias");
    require(sd::valid_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                         reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), 30.0f, 2, sd::ff, sd::k),
            "valid shexp");
    require(!sd::valid_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                          reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), 0.0f, 2, sd::ff, sd::k),
            "shexp positive limit");
    require(!sd::valid_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                          reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), NAN, 2, sd::ff, sd::k),
            "shexp finite limit");
    require(!sd::valid_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w2),
                          reinterpret_cast<void*>(x), reinterpret_cast<void*>(x), 30.0f, 2, sd::ff, sd::k),
            "shexp alias");
    std::printf("HOST checks=%zu w22l=%d FAIL=0\n", g_checks, int(on));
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
        uint8_t* blk = w + size_t(i) * 176;
        for (int j = 0; j < 44; ++j) {
            const uint32_t r = hash3(seed, i, uint32_t(j));
            for (int k = 0; k < 4; ++k) blk[4 * j + k] = uint8_t(r >> (8 * k));
        }
        blk[1] = uint8_t(0x04u + (blk[1] & 7u));
        blk[3] = uint8_t(0x14u + (blk[3] & 7u));
    }
};
uint8_t* make_weights(Dev& d, int rows, int K, uint32_t seed) {
    auto* w = d.dev<uint8_t>(qd::weight_bytes(rows, K));
    d.q.parallel_for(sycl::range<1>(size_t(rows) * size_t(K / 256)), GenWeights{w, seed});
    return w;
}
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
            default: v = float(h >> 8) * 0x1p-15f - 128.0f; break;
        }
        x[i] = v;
    }
};
float* make_x(Dev& d, int M, int K, int pattern, uint32_t seed) {
    auto* x = d.dev<float>(size_t(M) * K);
    d.q.parallel_for(sycl::range<1>(size_t(M) * K), GenX{x, seed, pattern});
    return x;
}

template<int FAM>
void ref_m1(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
            float* y0, float* y1, int M, int N, int K) {
    const auto dplan = b70::kernel_plan::dsv41_plan();
    for (int m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * K;
        if constexpr (FAM == 0) {
            require(q5::try_launch_dsv41_lossless_q5k_multi_row(q, w0, xm, y0 + size_t(m) * N, 1, N, K, 0, dplan),
                    "ref multi");
        } else if constexpr (FAM == 1) {
            require(q5::try_launch_dsv41_lossless_dual_qkv(q, w0, w1, xm, y0 + size_t(m) * qd::nq,
                    y1 + size_t(m) * qd::nkv, 1), "ref dual");
        } else {
            require(sh::try_launch_dsv41_lossless_dual_shexp(q, w0, w1, xm, y0 + size_t(m) * sd::ff,
                    30.0f, 1, sd::ff, sd::k, dplan), "ref shexp");
        }
    }
}

template<int FAM, int M, int N, int K>
constexpr bool candidate_enabled() {
#ifdef B70_W22L_EXHAUSTIVE
    return true;
#else
    if constexpr (FAM == 0) return qd::q5k_w22l_multi_cfg(N, K, M).r != 0;
    else if constexpr (FAM == 1) return qd::q5k_w22l_dual_cfg(M).r != 0;
    else return qd::q5k_w22l_shexp_cfg(M).r != 0;
#endif
}

template<int FAM, int M>
void candidate(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
               float* y0, float* y1, int N, int K) {
    if constexpr (FAM == 0)
        qd::submit_w22l_slm<0, M, 2, 32>(q, {w0, nullptr, x, y0, nullptr, N, K, N, 0.0f});
    else if constexpr (FAM == 1)
        qd::submit_w22l_slm<1, M, 1, 16>(q, {w0, w1, x, y0, y1, N, K, qd::nq, 0.0f});
    else
        sd::submit_w22l_shexp<M, 2, 32>(q, w0, w1, x, y0, 30.0f);
}

template<int FAM, int M>
void public_decode(sycl::queue& q, const uint8_t* w0, const uint8_t* w1, const float* x,
                   float* y0, float* y1, int N, int K) {
    const auto dplan = b70::kernel_plan::dsv41_plan();
    if constexpr (FAM == 0)
        require(q5::try_launch_dsv41_lossless_q5k_multi_row(q, w0, x, y0, M, N, K, 0, dplan), "public multi");
    else if constexpr (FAM == 1)
        require(q5::try_launch_dsv41_lossless_dual_qkv(q, w0, w1, x, y0, y1, M), "public dual");
    else
        require(sh::try_launch_dsv41_lossless_dual_shexp(q, w0, w1, x, y0, 30.0f, M, sd::ff, sd::k, dplan),
                "public shexp");
}

void compare(Dev& d, const float* ref, const float* got, const float* pub, size_t count, bool direct) {
    Floats a(count), b(count), c(count);
    d.q.memcpy(a.data(), ref, count * sizeof(float));
    d.q.memcpy(b.data(), got, count * sizeof(float));
    d.q.memcpy(c.data(), pub, count * sizeof(float));
    d.q.wait_and_throw();
    if (direct) require(std::memcmp(a.data(), b.data(), count * sizeof(float)) == 0, "direct memcmp");
    require(std::memcmp(a.data(), c.data(), count * sizeof(float)) == 0, "public memcmp");
    for (size_t i = count - kTail; i < count; ++i) {
        if (direct) require(sycl::bit_cast<uint32_t>(b[i]) == UINT32_MAX, "candidate tail");
        require(sycl::bit_cast<uint32_t>(c[i]) == UINT32_MAX, "public tail");
    }
}

template<int FAM, int M, int N, int K>
void verify_cell(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x,
                 const char* name, int pattern) {
    Dev cell(d.q);
    constexpr int N1 = FAM == 1 ? qd::nkv : 0;
    const size_t n0 = size_t(M) * N + kTail, n1 = N1 ? size_t(M) * N1 + kTail : 0;
    auto *r0 = cell.dev<float>(n0), *g0 = cell.dev<float>(n0), *p0 = cell.dev<float>(n0);
    float *r1 = nullptr, *g1 = nullptr, *p1 = nullptr;
    for (float* p : {r0, g0, p0}) d.q.memset(p, 0xff, n0 * sizeof(float));
    if (n1) {
        r1 = cell.dev<float>(n1); g1 = cell.dev<float>(n1); p1 = cell.dev<float>(n1);
        for (float* p : {r1, g1, p1}) d.q.memset(p, 0xff, n1 * sizeof(float));
    }
    ref_m1<FAM>(d.q, w0, w1, x, r0, r1, M, N, K);
    constexpr bool direct = candidate_enabled<FAM, M, N, K>();
    if constexpr (direct) candidate<FAM, M>(d.q, w0, w1, x, g0, g1, N, K);
    public_decode<FAM, M>(d.q, w0, w1, x, p0, p1, N, K);
    compare(d, r0, direct ? g0 : r0, p0, n0, direct);
    if (n1) compare(d, r1, direct ? g1 : r1, p1, n1, direct);
    std::printf("PARITY cell=%s M=%d pattern=%d direct=%d memcmp=0 tail=0\n", name, M, pattern, int(direct));
}

template<int M>
void verify_m(Dev& d, const std::array<uint8_t*, 7>& w, const float* x, int p) {
    verify_cell<1, M, qd::nq, qd::kqkv>(d, w[0], w[1], x, "dual_qkv", p);
    verify_cell<2, M, sd::ff, sd::k>(d, w[2], w[3], x, "dual_shexp", p);
    verify_cell<0, M, qd::nq_b, qd::kq_b>(d, w[4], nullptr, x, "wq_b", p);
    verify_cell<0, M, qd::no_b, qd::ko_b>(d, w[5], nullptr, x, "wo_b", p);
    verify_cell<0, M, qd::nsh, qd::ksh>(d, w[6], nullptr, x, "sh_down", p);
}
void run_parity(Dev& d) {
    Dev weights(d.q);
    std::array<uint8_t*, 7> w{
        make_weights(weights, qd::nq, qd::kqkv, 10), make_weights(weights, qd::nkv, qd::kqkv, 11),
        make_weights(weights, sd::ff, sd::k, 12), make_weights(weights, sd::ff, sd::k, 13),
        make_weights(weights, qd::nq_b, qd::kq_b, 14), make_weights(weights, qd::no_b, qd::ko_b, 15),
        make_weights(weights, qd::nsh, qd::ksh, 16)};
    if (qd::w22l_env_enabled(b70::kernel_plan::dsv41_plan())) {
        for (int p = 0; p < 6; ++p) {
            Dev xs(d.q);
            auto* x = make_x(xs, 8, qd::ko_b, p, uint32_t(100 + p));
            verify_m<2>(d, w, x, p); verify_m<4>(d, w, x, p);
            verify_m<6>(d, w, x, p); verify_m<8>(d, w, x, p);
            if (p == 0) { verify_m<1>(d, w, x, p); verify_m<3>(d, w, x, p);
                          verify_m<5>(d, w, x, p); verify_m<7>(d, w, x, p); }
        }
    } else {
        Dev xs(d.q);
        auto* x = make_x(xs, 8, qd::ko_b, 0, 100u);
        verify_m<1>(d, w, x, 0); verify_m<2>(d, w, x, 0); verify_m<3>(d, w, x, 0); verify_m<4>(d, w, x, 0);
        verify_m<5>(d, w, x, 0); verify_m<6>(d, w, x, 0); verify_m<7>(d, w, x, 0); verify_m<8>(d, w, x, 0);
    }
    std::puts("W22L_Q5K_PARITY_PASS");
}

template<class Fn>
int64_t time_sweep(sycl::queue& q, int slots, int passes, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < passes; ++p) for (int s = 0; s < slots; ++s) fn(s);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}
struct Slot { uint8_t *w0, *w1; float* x; };
template<class Make, class Base, class Cand>
void abba_cell(Dev& d, int run_id, const char* name, int M, int N0, int N1, int K,
               int passes, uint32_t seed, Make&& make, Base&& base, Cand&& cand) {
    Dev cell(d.q);
    const size_t slot_w = size_t(N0 + N1) * qd::row_bytes(K);
    const int slots = int(std::max<size_t>(2, (kRingBytes + slot_w - 1) / slot_w));
    std::vector<Slot> ring(static_cast<size_t>(slots));
    for (int s = 0; s < slots; ++s) ring[size_t(s)] = make(cell, s, seed + uint32_t(s) * 101u);
    const size_t c0 = size_t(M) * N0, c1 = size_t(M) * N1;
    auto *a0 = cell.dev<float>(slots * c0), *b0 = cell.dev<float>(slots * c0);
    float *a1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
    float *b1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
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
}

template<int FAM, int M, int N, int K>
void abba_one(Dev& d, int run, const char* name, uint32_t seed) {
    if constexpr (!candidate_enabled<FAM, M, N, K>()) return;
    else {
    constexpr int N1 = FAM == 1 ? qd::nkv : 0;
    abba_cell(d, run, name, M, N, N1, K, 4, seed,
        [&](Dev& c, int, uint32_t z) {
            return Slot{make_weights(c, N, K, z), FAM == 0 ? nullptr : make_weights(c, N1 ? N1 : N, K, z + 1),
                        make_x(c, M, K, 0, z + 2)};
        },
        [&](const Slot& s, float* y0, float* y1) {
            if constexpr (FAM == 0) {
                d.q.parallel_for(sycl::nd_range<1>(size_t(N / 2) * qd::q5k_sg,
                                                   qd::RawGemv<M>::WG_SG * qd::q5k_sg),
                    qd::Dsv41LosslessQ5KMultiRowKernel<M, 2>{s.w0, s.x, y0, N, K});
            } else if constexpr (FAM == 1) {
                d.q.parallel_for(sycl::nd_range<1>(size_t(qd::nq + qd::nkv) * qd::q5k_sg,
                                                   qd::RawGemv<M>::WG_SG * qd::q5k_sg),
                    qd::Dsv41LosslessDualQkvKernel<M, 1>{s.w0, s.w1, s.x, y0, y1});
            } else {
                d.q.parallel_for(sycl::nd_range<1>(size_t(sd::ff) * sd::shexp_sg,
                                                   sd::RawGemv<M>::WG_SG * sd::shexp_sg),
                    sd::Dsv41LosslessDualShexpKernel<M>{s.w0, s.w1, s.x, y0, 30.0f});
            }
        },
        [&](const Slot& s, float* y0, float* y1) { candidate<FAM, M>(d.q, s.w0, s.w1, s.x, y0, y1, N, K); });
    }
}
template<int M>
void abba_m(Dev& d, int run) {
    const uint32_t z = uint32_t(run * 10000 + M * 100);
    abba_one<1, M, qd::nq, qd::kqkv>(d, run, "dual_qkv", z);
    abba_one<2, M, sd::ff, sd::k>(d, run, "dual_shexp", z + 1000);
    abba_one<0, M, qd::nq_b, qd::kq_b>(d, run, "wq_b", z + 2000);
    abba_one<0, M, qd::no_b, qd::ko_b>(d, run, "wo_b", z + 3000);
    abba_one<0, M, qd::nsh, qd::ksh>(d, run, "sh_down", z + 4000);
}
void run_abba(Dev& d, int run) {
    require(qd::w22l_env_enabled(b70::kernel_plan::dsv41_plan()), "W22L must be enabled for ABBA");
    abba_m<2>(d, run); abba_m<4>(d, run); abba_m<6>(d, run); abba_m<8>(d, run);
    std::printf("ABBA_DONE run=%d failures=0\n", run);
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
    const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    require(mask && std::strcmp(mask, "5") == 0 && pci == "0000:e3:00.0", "Card 5 required");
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
