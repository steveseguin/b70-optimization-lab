// bench_w61d2.cpp: Cold-L2 16-round paired ABBA microbenchmark on Card 4 for Win 61D-2:
//   - #61D-2a: CtlDownDirect8K<8, 1/3> & <4, 1> vs exact incumbents across M=1..8 (24 launches/step)
//   - #61D-2b: CtlDownWideTok4TiledK<32/16, 3> & <16, 1> (1-buf 24.5 KiB & 2-buf 48.5 KiB) vs cdfw TOK2 at W=16, 32 (24L/step)
//   - #61D-3:  Bonus Screen CtlOutNormSplitK<4/8/16> vs unfused ctl64::ctl_rows64 + ops::rms_norm across M=1,2,4,6,8 (24L/step)

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/ops.hpp"
#include "../src/ctl_down_fused.hpp"
#include "../src/ctl_down_fused_m.hpp"
#include "../src/ctl_down_direct_m.hpp"
#include "../src/ctl_down_fused_wide.hpp"
#include "../src/ctl_out_pack64.hpp"
#include "../src/ctl_out_norm_fused.hpp"

#include "../src/ctl_down_direct8.hpp"
#include "../src/ctl_down_wide_tok4_tiled.hpp"
#include "../src/ctl_out_norm_splitk.hpp"

using namespace ink;

namespace {

constexpr int MODEL_E = 2304;
constexpr int MODEL_ROWS = 64;
constexpr int MODEL_COLS = 2 * MODEL_E;
constexpr int LAUNCHES = 24;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

int parse_env_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    errno = 0;
    char *end = nullptr;
    long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < lo || x > hi)
        throw std::invalid_argument(std::string("invalid ") + name);
    return static_cast<int>(x);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    uint16_t next_bf16() noexcept {
        return static_cast<uint16_t>(std::bit_cast<uint32_t>(next_f32(-1.0f, 1.0f)) >> 16);
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n) : q(&qq), count(n) {
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, std::max<size_t>(1u, n) * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count) { o.q = nullptr; o.ptr = nullptr; o.count = 0; }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); q = o.q; ptr = o.ptr; count = o.count; o.q = nullptr; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            try { q->wait_and_throw(); } catch (...) {}
            try { sycl::free(ptr, *q); } catch (...) {}
        }
        q = nullptr; ptr = nullptr; count = 0;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct L2FlushK {
    uint32_t *buf;
    size_t n;
    uint32_t salt;
    void operator()(sycl::id<1> idx) const {
        const size_t i = idx[0];
        if (i < n) buf[i] = buf[i] ^ salt;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, uint32_t salt) {
    q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}).wait_and_throw();
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, const char *label, int rounds,
                   FInc &&run_inc, FCand &&run_cand) {
    flush_l2(q, fbuf, 0x11111111u);
    run_inc();
    flush_l2(q, fbuf, 0x22222222u);
    run_cand();

    std::vector<double> va, vb, vd;
    va.reserve(static_cast<size_t>(rounds));
    vb.reserve(static_cast<size_t>(rounds));
    vd.reserve(static_cast<size_t>(rounds));
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 1));
        const double a1 = run_inc();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 2));
        const double b1 = run_cand();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 3));
        const double b2 = run_cand();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 4));
        const double a2 = run_inc();
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va);
    const double med_b = median_val(vb);
    const double med_d = median_val(vd);
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0;
    std::printf("%-48s | %7.1f us | %7.1f us | %+7.1f us (%+5.1f%%) | %2d/%-2d\n",
                label, med_a, med_b, med_d, pct, wins, rounds);
    std::fflush(stdout);
}

void bench_ctl_down_2a_2b(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    constexpr int MAX_TOK = 32;
    constexpr size_t W_U16 = static_cast<size_t>(MODEL_ROWS) * MODEL_COLS;
    constexpr size_t AB_EL = static_cast<size_t>(MAX_TOK) * MODEL_E;
    constexpr size_t Z_EL = static_cast<size_t>(MAX_TOK) * MODEL_ROWS;

    DevBuf<uint16_t> dW(d.q, static_cast<size_t>(LAUNCHES) * 3u * W_U16);
    DevBuf<float> dA(d.q, static_cast<size_t>(LAUNCHES) * 3u * AB_EL);
    DevBuf<float> dB(d.q, static_cast<size_t>(LAUNCHES) * 3u * AB_EL);
    DevBuf<float> dZ(d.q, static_cast<size_t>(LAUNCHES) * 3u * Z_EL);

    Rng rng(0x61D20001u);
    {
        std::vector<uint16_t> hw(3u * W_U16);
        std::vector<float> hab(3u * AB_EL);
        for (uint16_t &v : hw) v = rng.next_bf16();
        for (float &v : hab) v = rng.next_f32(-1.0f, 1.0f);
        for (int l = 0; l < LAUNCHES; ++l) {
            d.q.memcpy(dW.data() + static_cast<size_t>(l) * 3u * W_U16, hw.data(), hw.size() * sizeof(uint16_t));
            d.q.memcpy(dA.data() + static_cast<size_t>(l) * 3u * AB_EL, hab.data(), hab.size() * sizeof(float));
            d.q.memcpy(dB.data() + static_cast<size_t>(l) * 3u * AB_EL, hab.data(), hab.size() * sizeof(float));
        }
        d.q.wait_and_throw();
    }

    auto mk_cdf = [&](int l, int m) -> cdf::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdf::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_E, MODEL_E,
                cdf::W_BYTES_F32H, MODEL_ROWS};
    };
    auto mk_cdfm = [&](int l, int m, int nt) -> cdfm::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(nt) * MODEL_E, z_f = static_cast<size_t>(nt) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfm::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfm::W_BYTES_F32H, z_f};
    };
    auto mk_cdfd = [&](int l, int m, int nt) -> cdfd::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(nt) * MODEL_E, z_f = static_cast<size_t>(nt) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfd::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfd::W_BYTES_F32H, z_f};
    };
    auto mk_cdfw = [&](int l, int m, int nt) -> cdfw::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(nt) * MODEL_E, z_f = static_cast<size_t>(nt) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfw::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfw::W_BYTES_F32H, z_f};
    };
    auto mk_d8 = [&](int l, int m, int nt) -> cdfd8::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(nt) * MODEL_E, z_f = static_cast<size_t>(nt) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfd8::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfd8::W_BYTES_F32H, z_f};
    };
    auto mk_wt4 = [&](int l, int m, int nt) -> cdfwt4::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(nt) * MODEL_E, z_f = static_cast<size_t>(nt) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfwt4::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfwt4::W_BYTES_F32H, z_f};
    };

    std::printf("\n=== LEVER #61D-2a: CtlDownDirect8K (24 launches/step, cold-L2 ABBA, 36 MiB flush) ===\n");
    std::printf("%-48s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------------+------------+------------+--------------------+------\n");

    // NM=1 (M=1..8): incumbent is cdf<2,1> at M=1, cdfm<4,1> at M=2..8
    for (int M = 1; M <= 8; ++M) {
        std::vector<cdf::Plan<1>> inc1;
        std::vector<cdfm::Plan<1>> incm;
        std::vector<cdfd8::Direct8Plan<1>> cnd8, cnd4;
        for (int l = 0; l < LAUNCHES; ++l) {
            if (M == 1) inc1.push_back(cdf::Plan<1>::make({mk_cdf(l, 0)}, 2, 1e-6f));
            else incm.push_back(cdfm::Plan<1>::make({mk_cdfm(l, 0, M)}, M, 4, cdfm::Arm::TOK1, 1e-6f));
            cnd8.push_back(cdfd8::Direct8Plan<1>::make({mk_d8(l, 0, M)}, M, 8, 1e-6f));
            cnd4.push_back(cdfd8::Direct8Plan<1>::make({mk_d8(l, 0, M)}, M, 4, 1e-6f));
        }
        auto run_inc = [&] {
            const double t0 = ink::now_s();
            if (M == 1) { for (int l = 0; l < LAUNCHES; ++l) cdf::launch_rwg<2, 1>(d.q, inc1[l]); }
            else { for (int l = 0; l < LAUNCHES; ++l) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, incm[l]); }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "ctl_down1 M=%d (inc vs Direct8<8,1>)", M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfd8::launch_direct8<8, 1, false>(d.q, cnd8[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down1 M=%d (inc vs Direct8<4,1,regs>)", M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfd8::launch_direct8<4, 1, false>(d.q, cnd4[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down1 M=%d (inc vs Direct8<4,1,reload>)", M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfd8::launch_direct8<4, 1, true>(d.q, cnd4[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
    }

    // NM=3 (M=1..8): incumbent is cdf<8,3> at M=1, cdfm<8,3> at M=2..4, cdfd<16,3> at M=5..8
    for (int M = 1; M <= 8; ++M) {
        std::vector<cdf::Plan<3>> inc1;
        std::vector<cdfm::Plan<3>> incm;
        std::vector<cdfd::DirectMPlan<3>> incd;
        std::vector<cdfd8::Direct8Plan<3>> cnd8;
        for (int l = 0; l < LAUNCHES; ++l) {
            if (M == 1) inc1.push_back(cdf::Plan<3>::make({mk_cdf(l, 0), mk_cdf(l, 1), mk_cdf(l, 2)}, 8, 1e-6f));
            else if (M <= 4) incm.push_back(cdfm::Plan<3>::make({mk_cdfm(l, 0, M), mk_cdfm(l, 1, M), mk_cdfm(l, 2, M)}, M, 8, cdfm::Arm::TOK1, 1e-6f));
            else incd.push_back(cdfd::DirectMPlan<3>::make({mk_cdfd(l, 0, M), mk_cdfd(l, 1, M), mk_cdfd(l, 2, M)}, M, 16, 1e-6f));
            cnd8.push_back(cdfd8::Direct8Plan<3>::make({mk_d8(l, 0, M), mk_d8(l, 1, M), mk_d8(l, 2, M)}, M, 8, 1e-6f));
        }
        auto run_inc = [&] {
            const double t0 = ink::now_s();
            if (M == 1) { for (int l = 0; l < LAUNCHES; ++l) cdf::launch_rwg<8, 3>(d.q, inc1[l]); }
            else if (M <= 4) { for (int l = 0; l < LAUNCHES; ++l) cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, incm[l]); }
            else { for (int l = 0; l < LAUNCHES; ++l) cdfd::launch_direct_m<16, 3>(d.q, incd[l]); }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "ctl_down3 M=%d (%s vs Direct8<8,3>)",
                      M, M == 1 ? "cdf<8>" : (M <= 4 ? "cdfm<8>" : "cdfd<16>"));
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfd8::launch_direct8<8, 3, false>(d.q, cnd8[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
    }

    std::printf("\n=== LEVER #61D-2b: CtlDownWideTok4TiledK (24 launches/step, cold-L2 ABBA, 36 MiB flush) ===\n");
    std::printf("%-48s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------------+------------+------------+--------------------+------\n");

    for (int W : {16, 32}) {
        std::vector<cdfw::Plan<3>> inc3;
        std::vector<cdfwt4::WideTok4Plan<3>> cnd32_3, cnd16_3;
        std::vector<cdfw::Plan<1>> inc1;
        std::vector<cdfwt4::WideTok4Plan<1>> cnd16_1;
        for (int l = 0; l < LAUNCHES; ++l) {
            inc3.push_back(cdfw::Plan<3>::make({mk_cdfw(l, 0, W), mk_cdfw(l, 1, W), mk_cdfw(l, 2, W)}, W, 1e-6f));
            cnd32_3.push_back(cdfwt4::WideTok4Plan<3>::make({mk_wt4(l, 0, W), mk_wt4(l, 1, W), mk_wt4(l, 2, W)}, W, 32, 1e-6f));
            cnd16_3.push_back(cdfwt4::WideTok4Plan<3>::make({mk_wt4(l, 0, W), mk_wt4(l, 1, W), mk_wt4(l, 2, W)}, W, 16, 1e-6f));
            inc1.push_back(cdfw::Plan<1>::make({mk_cdfw(l, 0, W)}, W, 1e-6f));
            cnd16_1.push_back(cdfwt4::WideTok4Plan<1>::make({mk_wt4(l, 0, W)}, W, 16, 1e-6f));
        }
        auto run_inc3 = [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfw::launch_tok2<3>(d.q, inc3[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };
        auto run_inc1 = [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfw::launch_tok2<1>(d.q, inc1[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "ctl_down3_w W=%d (TOK2 vs TOK4<32,3> 1buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc3, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<32, 3, false>(d.q, cnd32_3[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down3_w W=%d (TOK2 vs TOK4<32,3> 2buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc3, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<32, 3, true>(d.q, cnd32_3[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down3_w W=%d (TOK2 vs TOK4<16,3> 1buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc3, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<16, 3, false>(d.q, cnd16_3[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down3_w W=%d (TOK2 vs TOK4<16,3> 2buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc3, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<16, 3, true>(d.q, cnd16_3[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down1_w W=%d (TOK2 vs TOK4<16,1> 1buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc1, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<16, 1, false>(d.q, cnd16_1[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ctl_down1_w W=%d (TOK2 vs TOK4<16,1> 2buf)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc1, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) cdfwt4::launch_wide_tok4_tiled<16, 1, true>(d.q, cnd16_1[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
    }
}

void bench_splitk_d3(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== BONUS SCREEN #61D-3: CtlOutNormSplitK<G> vs ctl64+rms_norm (24L/step, cold-L2 ABBA) ===\n");
    std::printf("%-48s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------------+------------+------------+--------------------+------\n");

    constexpr int E = ctlnorm_sk::ROWS;
    constexpr int R = ctlnorm_sk::COLS;
    constexpr int MAX_M = 8;

    DevBuf<uint8_t> dG(d.q, static_cast<size_t>(LAUNCHES) * ctlnorm::F32_BYTES);
    DevBuf<uint8_t> dF(d.q, static_cast<size_t>(LAUNCHES) * ctlnorm::F32_BYTES);
    DevBuf<float> dX(d.q, static_cast<size_t>(LAUNCHES) * MAX_M * R);
    DevBuf<float> dCur(d.q, static_cast<size_t>(LAUNCHES) * MAX_M * E);
    DevBuf<float> dMsg(d.q, static_cast<size_t>(LAUNCHES) * MAX_M * E);
    DevBuf<float> dW(d.q, static_cast<size_t>(LAUNCHES) * E);
    // Shared scratch buffers matching live Engine::step() L2 locality
    DevBuf<float> dCtlY(d.q, static_cast<size_t>(MAX_M) * E);
    DevBuf<float> dY(d.q, static_cast<size_t>(MAX_M) * E);
    DevBuf<float> dSS(d.q, ctlnorm_sk::ss_buf_floats(MAX_M));
    DevBuf<uint32_t> dDC(d.q, ctlnorm_sk::done_ctr_u32(MAX_M));

    Rng rng(0x61D30001u);
    {
        auto align64 = [](auto &vec) {
            uintptr_t p = reinterpret_cast<uintptr_t>(vec.data());
            uintptr_t a = (p + 63u) & ~uintptr_t(63u);
            return reinterpret_cast<decltype(vec.data())>(a);
        };
        std::vector<uint8_t> hg_raw(ctlnorm::F32_BYTES + 64u, 0u);
        std::vector<uint16_t> hi_raw(static_cast<size_t>(E) * R + 32u, 0u);
        uint8_t *hg = align64(hg_raw);
        uint16_t *hi = align64(hi_raw);
        for (size_t i = 0; i < static_cast<size_t>(E) * R; ++i) hi[i] = rng.next_bf16();
        std::memcpy(hg, hi, ctlnorm::HI16_BYTES);
        ctl64::repack_host(hi, reinterpret_cast<uint32_t *>(hg + ctlnorm::PACK_OFFSET), E, R);
        std::vector<float> hx(MAX_M * R), hcm(MAX_M * E), hw(E);
        for (auto &v : hx) v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : hcm) v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : hw) v = rng.next_f32(0.5f, 1.5f);
        for (int l = 0; l < LAUNCHES; ++l) {
            d.q.memcpy(dG.data() + static_cast<size_t>(l) * ctlnorm::F32_BYTES, hg, ctlnorm::F32_BYTES);
            d.q.memcpy(dF.data() + static_cast<size_t>(l) * ctlnorm::F32_BYTES, hg, ctlnorm::F32_BYTES);
            d.q.memcpy(dX.data() + static_cast<size_t>(l) * MAX_M * R, hx.data(), hx.size() * sizeof(float));
            d.q.memcpy(dCur.data() + static_cast<size_t>(l) * MAX_M * E, hcm.data(), hcm.size() * sizeof(float));
            d.q.memcpy(dMsg.data() + static_cast<size_t>(l) * MAX_M * E, hcm.data(), hcm.size() * sizeof(float));
            d.q.memcpy(dW.data() + static_cast<size_t>(l) * E, hw.data(), hw.size() * sizeof(float));
        }
        d.q.fill<uint32_t>(dDC.data(), 0u, ctlnorm_sk::done_ctr_u32(MAX_M));
        d.q.wait_and_throw();
    }

    for (int M : {1, 2, 4, 6, 8}) {
        std::vector<CtlJobs> inc_cj(LAUNCHES);
        std::vector<ctlnorm_sk::PlanSplitFfn> sk_pl;
        std::vector<ctlnorm::PlanFfn> tok1_pl;
        for (int l = 0; l < LAUNCHES; ++l) {
            const uint8_t *gp = dG.data() + static_cast<size_t>(l) * ctlnorm::F32_BYTES;
            const uint8_t *fp = dF.data() + static_cast<size_t>(l) * ctlnorm::F32_BYTES;
            const float *xp = dX.data() + static_cast<size_t>(l) * MAX_M * R;
            const float *cp = dCur.data() + static_cast<size_t>(l) * MAX_M * E;
            const float *mp = dMsg.data() + static_cast<size_t>(l) * MAX_M * E;
            const float *wp = dW.data() + static_cast<size_t>(l) * E;

            CtlJobs cj{};
            cj.nj = 1; cj.nsg = E; cj.nt = M; cj.kind = K_F32H;
            cj.j[0].A = gp; cj.j[0].B = fp; cj.j[0].rb = static_cast<size_t>(R) * 2u;
            cj.j[0].rows = E; cj.j[0].cols = R; cj.j[0].x = xp; cj.j[0].ldx = R; cj.j[0].sg0 = 0;
            cj.j[0].op = CtlOp{cp, mp, dCtlY.data(), E};
            inc_cj[l] = cj;

            ctlnorm_sk::SplitFfnSpec sp{};
            sp.g = gp; sp.g_bytes = ctlnorm::F32_BYTES;
            sp.f = fp; sp.f_bytes = ctlnorm::F32_BYTES;
            sp.x = xp; sp.ldx = R; sp.x_floats = static_cast<size_t>(M) * R;
            sp.cur = cp; sp.cur_floats = static_cast<size_t>(M) * E;
            sp.msg = mp; sp.msg_floats = static_cast<size_t>(M) * E;
            sp.w = wp; sp.w_floats = E;
            sp.ctl_y = dCtlY.data(); sp.ctl_y_floats = static_cast<size_t>(M) * E;
            sp.y = dY.data(); sp.ldy = E; sp.y_floats = static_cast<size_t>(M) * E;
            sp.ss_buf = dSS.data(); sp.ss_floats = ctlnorm_sk::ss_buf_floats(M);
            sp.done_ctr = dDC.data(); sp.done_u32 = ctlnorm_sk::done_ctr_u32(M);
            sp.packed_verified = true; sp.nt = M; sp.eps = 1e-6f;
            sk_pl.push_back(ctlnorm_sk::PlanSplitFfn::make(sp));

            ctlnorm::FfnSpec fs{};
            fs.g = gp; fs.g_bytes = ctlnorm::F32_BYTES;
            fs.f = fp; fs.f_bytes = ctlnorm::F32_BYTES;
            fs.x = xp; fs.ldx = R; fs.x_floats = static_cast<size_t>(M) * R;
            fs.cur = cp; fs.cur_floats = static_cast<size_t>(M) * E;
            fs.msg = mp; fs.msg_floats = static_cast<size_t>(M) * E;
            fs.w = wp; fs.w_floats = E;
            fs.y = dY.data(); fs.ldy = E; fs.y_floats = static_cast<size_t>(M) * E;
            fs.packed_verified = true; fs.nt = M; fs.eps = 1e-6f;
            tok1_pl.push_back(ctlnorm::PlanFfn::make(fs));
        }

        auto run_inc = [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) {
                ctl64::ctl_rows64(d.q, inc_cj[l], ctl64::CTL64_PACK16);
                ops::rms_norm(d.q, dCtlY.data(), dY.data(), dW.data() + static_cast<size_t>(l) * E, E, M, 1e-6f);
            }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };

        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "ffn ctl+norm M=%d (unfused vs SplitK<2> %dWG)", M, 2 * M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) ctlnorm_sk::launch_split_ffn<2>(d.q, sk_pl[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn ctl+norm M=%d (unfused vs SplitK<4> %dWG)", M, 4 * M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) ctlnorm_sk::launch_split_ffn<4>(d.q, sk_pl[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn ctl+norm M=%d (unfused vs SplitK<8> %dWG)", M, 8 * M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) ctlnorm_sk::launch_split_ffn<8>(d.q, sk_pl[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn ctl+norm M=%d (unfused vs SplitK<16> %dWG)", M, 16 * M);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int l = 0; l < LAUNCHES; ++l) ctlnorm_sk::launch_split_ffn<16>(d.q, sk_pl[l]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        if (M == 8) {
            std::snprintf(lbl, sizeof(lbl), "ffn ctl+norm M=8 (unfused vs FfnTok1<3> 8WG)");
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < LAUNCHES; ++l) ctlnorm::launch_ffn_tok1<3>(d.q, tok1_pl[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            });
        }
    }
}

} // namespace

int main() {
    try {
        const int rounds = parse_env_int("BENCH_ROUNDS", 16, 1, 128);
        Device d(0);
        std::printf("Device: %s  rounds=%d  L2_flush=36 MiB\n",
                    d.dev.get_info<sycl::info::device::name>().c_str(), rounds);

        DevBuf<uint32_t> fbuf(d.q, L2_FLUSH_U32);
        d.q.fill<uint32_t>(fbuf.data(), 0x5A5A5A5Au, L2_FLUSH_U32).wait_and_throw();

        bench_ctl_down_2a_2b(d, fbuf, rounds);
        bench_splitk_d3(d, fbuf, rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
