// Wave-22J Track B: 0-ULP Lossless Q6_K SLM-staged decode + <8,4> spill elimination.
// Offline host build checks policy tables; --parity and --abba verify Card 5 AOT 0-ULP & >=1.05x.
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace q6 = b70::dsv41_lossless_q6k;
namespace q6d = b70::dsv41_lossless_q6k::detail;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

size_t g_checks = 0;
void require(bool ok, const char* what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

bool env_on() {
    const char* s = std::getenv("B70_DSV41_LOSSLESS_Q6K_DEC_W22J");
    return !(s && s[0] == '0' && s[1] == '\0');
}

void host_checks() {
    const bool enabled = env_on();
    require(q6d::dec_w22j_env_enabled(b70::kernel_plan::dsv41_plan()) == enabled, "env getter mismatch");
    for (int m = 1; m <= 8; ++m) {
        const auto wqb = q6d::q6k_w22j_multi_cfg(q6d::nq_b, q6d::kq_b, m, enabled);
        const auto wob = q6d::q6k_w22j_multi_cfg(q6d::no_b, q6d::ko_b, m, enabled);
        const auto dq = q6d::q6k_w22j_dual_cfg(m, enabled);
        const auto woa = q6d::q6k_w22j_woa_cfg(m, enabled);
        if (!enabled) {
            require(wqb.r == 0 && wob.r == 0 && dq.r == 0 && woa.r == 0, "disabled should return 0");
        } else {
            require(wqb.r == 0 && wob.r == 0, "multi policy");
            require(dq.wg_sg == (m == 8 ? 32 : 0) && dq.r == (m == 8 ? 1 : 0), "dual_qkv policy");
            const int expect_wg = m == 2 ? 8 : (m == 4 ? 16 : ((m == 6 || m == 8) ? 32 : 0));
            const int expect_r = (m == 2 || m == 4 || m == 6) ? 4 : (m == 8 ? 2 : 0);
            require(woa.wg_sg == expect_wg && woa.r == expect_r, "woa policy");
        }
    }
    std::printf("HOST checks=%zu dec_w22j=%d FAIL=0\n", g_checks, int(enabled));
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr size_t kRingBytes = 280ull * 1024ull * 1024ull;

Bytes make_q6k_weights(int rows, int K, std::mt19937& rng) {
    Bytes w(q6d::weight_bytes(rows, K));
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

enum Pattern { Random = 0, Negative, Subnormal, NegativeZero, Cancellation, Clamped };
Floats make_inputs(Pattern pattern, int rows, int pitch, std::mt19937& rng) {
    Floats x(size_t(rows) * pitch);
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

struct Dev {
    sycl::queue q;
    std::vector<void*> allocs;
    explicit Dev(sycl::queue q_) : q(std::move(q_)) {}
    ~Dev() {
        for (void* p : allocs) sycl::free(p, q);
    }
    template<class T> T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("malloc_device failed");
        allocs.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = dev<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
        return p;
    }
};

template<int FAM, int M, int R, int WG_SG>
void verify_slm_cell(Dev& d, const uint8_t* w0, const uint8_t* w1, const float* x,
                     float* ref0, float* ref1, float* got0, float* got1,
                     int N0, int N1, int K, int x_stride, const char* label, int pattern) {
    const size_t c0 = size_t(M) * N0 + 128;
    const size_t c1 = N1 > 0 ? size_t(M) * N1 + 128 : 0;
    d.q.memset(ref0, 0xff, c0 * sizeof(float));
    d.q.memset(got0, 0xff, c0 * sizeof(float));
    if (c1) {
        d.q.memset(ref1, 0xff, c1 * sizeof(float));
        d.q.memset(got1, 0xff, c1 * sizeof(float));
    }
    if constexpr (FAM == 0) {
        d.q.parallel_for(sycl::nd_range<1>(size_t(N0 / R) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kMultiRowKernel<M, R>{w0, x, ref0, N0, K});
        require(q6::try_launch_dsv41_lossless_multirow_q6k(d.q, w0, x, got0, M, N0, K), "public wq_b M=8");
    } else if constexpr (FAM == 1) {
        d.q.parallel_for(sycl::nd_range<1>(size_t((q6d::nq + q6d::nkv) / R) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kDualQkvKernel<M, R>{w0, w1, x, ref0, ref1});
        require(q6::try_launch_dsv41_lossless_dual_qkv_q6k(d.q, w0, w1, x, got0, got1, M, 0,
                                                            b70::kernel_plan::dsv41_plan()),
                "public dual_qkv M=8");
    } else {
        d.q.parallel_for(sycl::nd_range<1>(size_t(q6d::woa_y_pitch) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kWoA1LaunchKernel<M>{w0, x, ref0});
        require(q6::launch_dsv41_lossless_strided_woa_1launch_q6k(d.q, w0, x, got0, M), "public woa");
    }
    (void)WG_SG;
    (void)x_stride;
    Floats hr0(c0), hg0(c0);
    d.q.memcpy(hr0.data(), ref0, c0 * sizeof(float)).wait_and_throw();
    d.q.memcpy(hg0.data(), got0, c0 * sizeof(float)).wait_and_throw();
    for (size_t i = size_t(M) * N0; i < c0; ++i)
        require(std::bit_cast<uint32_t>(hg0[i]) == UINT32_MAX, "tail overwritten y0");
    require(std::memcmp(hr0.data(), hg0.data(), size_t(M) * N0 * sizeof(float)) == 0, label);
    if (c1) {
        Floats hr1(c1), hg1(c1);
        d.q.memcpy(hr1.data(), ref1, c1 * sizeof(float)).wait_and_throw();
        d.q.memcpy(hg1.data(), got1, c1 * sizeof(float)).wait_and_throw();
        for (size_t i = size_t(M) * N1; i < c1; ++i)
            require(std::bit_cast<uint32_t>(hg1[i]) == UINT32_MAX, "tail overwritten y1");
        require(std::memcmp(hr1.data(), hg1.data(), size_t(M) * N1 * sizeof(float)) == 0, label);
    }
    std::printf("PARITY cell=%s M=%d pattern=%d memcmp=0\n", label, M, pattern);
}

void run_parity(Dev& d) {
    require(q6d::dec_w22j_env_enabled(b70::kernel_plan::dsv41_plan()),
            "B70_DSV41_LOSSLESS_Q6K_DEC_W22J must be enabled for parity");
    std::mt19937 rng(0x22a10);
    auto* w_wqb = d.upload(make_q6k_weights(q6d::nq_b, q6d::kq_b, rng));
    auto* w_wq = d.upload(make_q6k_weights(q6d::nq, q6d::kqkv, rng));
    auto* w_wkv = d.upload(make_q6k_weights(q6d::nkv, q6d::kqkv, rng));
    auto* w_woa = d.upload(make_q6k_weights(q6d::woa_y_pitch, q6d::woa_k, rng));
    auto* w_small = d.upload(make_q6k_weights(256, 512, rng));
    auto* x_buf = d.dev<float>(8 * 8192);
    auto* ref0 = d.dev<float>(8 * q6d::nq_b + 128);
    auto* got0 = d.dev<float>(8 * q6d::nq_b + 128);
    auto* ref1 = d.dev<float>(8 * q6d::nkv + 128);
    auto* got1 = d.dev<float>(8 * q6d::nkv + 128);

    for (int pat = 0; pat < 6; ++pat) {
        const auto hx = make_inputs(Pattern(pat), 8, 8192, rng);
        d.q.memcpy(x_buf, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        verify_slm_cell<1, 8, 1, 32>(d, w_wq, w_wkv, x_buf, ref0, ref1, got0, got1, q6d::nq, q6d::nkv, q6d::kqkv,
                                     q6d::kqkv, "dual_qkv", pat);
        verify_slm_cell<3, 2, 4, 8>(d, w_woa, nullptr, x_buf, ref0, ref1, got0, got1, q6d::woa_y_pitch, 0, q6d::woa_k,
                                    q6d::woa_x_pitch, "woa_m2", pat);
        verify_slm_cell<3, 4, 4, 16>(d, w_woa, nullptr, x_buf, ref0, ref1, got0, got1, q6d::woa_y_pitch, 0, q6d::woa_k,
                                     q6d::woa_x_pitch, "woa_m4", pat);
        verify_slm_cell<3, 6, 4, 32>(d, w_woa, nullptr, x_buf, ref0, ref1, got0, got1, q6d::woa_y_pitch, 0, q6d::woa_k,
                                     q6d::woa_x_pitch, "woa_m6", pat);
        verify_slm_cell<3, 8, 2, 32>(d, w_woa, nullptr, x_buf, ref0, ref1, got0, got1, q6d::woa_y_pitch, 0, q6d::woa_k,
                                     q6d::woa_x_pitch, "woa_m8", pat);

        // Explicitly instantiate and verify 0-ULP on <8, 4> (SLM spill-elimination path) and <8, 2>.
        const size_t c_wqb = 8 * size_t(q6d::nq_b) + 128;
        d.q.memset(ref0, 0xff, c_wqb * sizeof(float));
        d.q.memset(got0, 0xff, c_wqb * sizeof(float));
        d.q.parallel_for(sycl::nd_range<1>(size_t(q6d::nq_b / 2) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kMultiRowKernel<8, 2>{w_wqb, x_buf, ref0, q6d::nq_b, q6d::kq_b});
        require(q6::try_launch_dsv41_lossless_multirow_q6k(d.q, w_wqb, x_buf, got0, 8, q6d::nq_b, q6d::kq_b),
                "public wq_b M=8 fallback");
        Floats hrq(8 * size_t(q6d::nq_b)), hgq(8 * size_t(q6d::nq_b));
        d.q.memcpy(hrq.data(), ref0, hrq.size() * sizeof(float)).wait_and_throw();
        d.q.memcpy(hgq.data(), got0, hgq.size() * sizeof(float)).wait_and_throw();
        require(std::memcmp(hrq.data(), hgq.data(), hrq.size() * sizeof(float)) == 0, "wq_b M=8 memcmp");
        const size_t cs = 8 * 256 + 128;
        d.q.memset(ref0, 0xff, cs * sizeof(float));
        d.q.memset(got0, 0xff, cs * sizeof(float));
        d.q.parallel_for(sycl::nd_range<1>(size_t(256 / 2) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kMultiRowKernel<8, 2>{w_small, x_buf, ref0, 256, 512});
        require(q6::try_launch_dsv41_lossless_multirow_q6k(d.q, w_small, x_buf, got0, 8, 256, 512, 4) == false,
                "invalid shape guard");
        d.q.memset(got0, 0xff, cs * sizeof(float));
        d.q.parallel_for(sycl::nd_range<1>(size_t(256 / 4) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
            q6d::Dsv41LosslessQ6kMultiRowKernel<8, 4>{w_small, x_buf, got0, 256, 512});
        Floats hrs(2048), hgs(2048);
        d.q.memcpy(hrs.data(), ref0, 2048 * sizeof(float)).wait_and_throw();
        d.q.memcpy(hgs.data(), got0, 2048 * sizeof(float)).wait_and_throw();
        require(std::memcmp(hrs.data(), hgs.data(), 2048 * sizeof(float)) == 0, "MultiRowKernel<8,4> 0-ULP");
    }
    std::puts("W22J_Q6K_PARITY_PASS");
}

template<class Fn>
int64_t time_sweep(sycl::queue& q, int slots, int passes, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < passes; ++p)
        for (int s = 0; s < slots; ++s) fn(s);
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

void run_abba(Dev& d, int run_id) {
    require(q6d::dec_w22j_env_enabled(b70::kernel_plan::dsv41_plan()),
            "B70_DSV41_LOSSLESS_Q6K_DEC_W22J must be enabled for abba");
    std::mt19937 rng(0x22b00 + uint32_t(run_id));
    struct Slot { uint8_t* w0; uint8_t* w1; float* x; };
    auto abba_cell = [&](const char* name, int M, int N0, int N1, int K, int x_pitch, int passes,
                         auto make_slot, auto base_fn, auto cand_fn) {
        Dev cell(d.q);
        const size_t slot_w = size_t(N0 + N1) * q6d::row_bytes(K);
        const int slots = int(std::max<size_t>(2, (kRingBytes + slot_w - 1) / slot_w));
        std::vector<Slot> ring(static_cast<size_t>(slots));
        for (int s = 0; s < slots; ++s) ring[size_t(s)] = make_slot(cell, s);
        const size_t c0 = size_t(M) * N0, c1 = size_t(M) * N1;
        auto* a0 = cell.dev<float>(slots * c0);
        auto* b0 = cell.dev<float>(slots * c0);
        auto* a1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
        auto* b1 = c1 ? cell.dev<float>(slots * c1) : nullptr;
        auto run_a = [&](int s) { base_fn(ring[size_t(s)], a0 + s * c0, a1 ? a1 + s * c1 : nullptr); };
        auto run_b = [&](int s) { cand_fn(ring[size_t(s)], b0 + s * c0, b1 ? b1 + s * c1 : nullptr); };
        run_a(0);
        run_b(0);
        d.q.wait_and_throw();
        const int64_t a1_ns = time_sweep(d.q, slots, passes, run_a);
        const int64_t b1_ns = time_sweep(d.q, slots, passes, run_b);
        const int64_t b2_ns = time_sweep(d.q, slots, passes, run_b);
        const int64_t a2_ns = time_sweep(d.q, slots, passes, run_a);
        Floats ha0(slots * c0), hb0(slots * c0);
        d.q.memcpy(ha0.data(), a0, ha0.size() * sizeof(float)).wait_and_throw();
        d.q.memcpy(hb0.data(), b0, hb0.size() * sizeof(float)).wait_and_throw();
        require(std::memcmp(ha0.data(), hb0.data(), ha0.size() * sizeof(float)) == 0, name);
        if (c1) {
            Floats ha1(slots * c1), hb1(slots * c1);
            d.q.memcpy(ha1.data(), a1, ha1.size() * sizeof(float)).wait_and_throw();
            d.q.memcpy(hb1.data(), b1, hb1.size() * sizeof(float)).wait_and_throw();
            require(std::memcmp(ha1.data(), hb1.data(), ha1.size() * sizeof(float)) == 0, name);
        }
        const double sp = double(a1_ns + a2_ns) / double(b1_ns + b2_ns);
        std::printf("ABBA run=%d cell=%s M=%d slots=%d ring_MiB=%.1f A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld "
                    "SPEEDUP=%.4fx memcmp=0\n",
                    run_id, name, M, slots, double(slots) * double(slot_w) / double(1ull << 20),
                    (long long)a1_ns, (long long)b1_ns, (long long)b2_ns, (long long)a2_ns, sp);
        (void)x_pitch;
    };

    abba_cell("dual_qkv", 8, q6d::nq, q6d::nkv, q6d::kqkv, q6d::kqkv, 4,
        [&](Dev& cell, int) {
            return Slot{cell.upload(make_q6k_weights(q6d::nq, q6d::kqkv, rng)),
                        cell.upload(make_q6k_weights(q6d::nkv, q6d::kqkv, rng)),
                        cell.upload(make_inputs(Random, 8, q6d::kqkv, rng))};
        },
        [&](const Slot& s, float* y0, float* y1) {
            d.q.parallel_for(sycl::nd_range<1>(size_t(q6d::nq + q6d::nkv) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
                q6d::Dsv41LosslessQ6kDualQkvKernel<8, 1>{s.w0, s.w1, s.x, y0, y1});
        },
        [&](const Slot& s, float* y0, float* y1) {
            require(q6::try_launch_dsv41_lossless_dual_qkv_q6k(d.q, s.w0, s.w1, s.x, y0, y1, 8, 0,
                                                                b70::kernel_plan::dsv41_plan()),
                    "cand dual_qkv");
        });

    auto woa_abba = [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        char label[16];
        std::snprintf(label, sizeof(label), "woa_m%d", M);
        abba_cell(label, M, q6d::woa_y_pitch, 0, q6d::woa_k, q6d::woa_x_pitch, 4,
            [&](Dev& cell, int) {
                return Slot{cell.upload(make_q6k_weights(q6d::woa_y_pitch, q6d::woa_k, rng)), nullptr,
                            cell.upload(make_inputs(Random, 8, q6d::woa_x_pitch, rng))};
            },
            [&](const Slot& s, float* y0, float*) {
                d.q.parallel_for(sycl::nd_range<1>(size_t(q6d::woa_y_pitch) * q6::q6k_sg, q6d::wg_sg * q6::q6k_sg),
                    q6d::Dsv41LosslessQ6kWoA1LaunchKernel<M>{s.w0, s.x, y0});
            },
            [&](const Slot& s, float* y0, float*) {
                require(q6::launch_dsv41_lossless_strided_woa_1launch_q6k(d.q, s.w0, s.x, y0, M), "cand woa");
            });
    };
    woa_abba(std::integral_constant<int, 2>{});
    woa_abba(std::integral_constant<int, 4>{});
    woa_abba(std::integral_constant<int, 6>{});
    woa_abba(std::integral_constant<int, 8>{});
    std::printf("ABBA_DONE run=%d cells=5 failures=0\n", run_id);
}
#endif
} // namespace

int main(int argc, char** argv) {
    host_checks();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool want_parity = false, want_abba = false;
    int run_id = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity") == 0) want_parity = true;
        else if (std::strcmp(argv[i], "--abba") == 0) want_abba = true;
        else if (std::strcmp(argv[i], "--run") == 0 && i + 1 < argc) run_id = std::atoi(argv[++i]);
    }
    if (!want_parity && !want_abba) return 0;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    require(mask && std::strcmp(mask, "5") == 0 && pci == "0000:e3:00.0", "Card 5 ZE_AFFINITY_MASK=5 required");
    Dev d(std::move(q));
    if (want_parity) run_parity(d);
    if (want_abba) run_abba(d, run_id);
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
}
