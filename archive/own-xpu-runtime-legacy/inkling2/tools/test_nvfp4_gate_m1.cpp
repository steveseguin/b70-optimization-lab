// test_nvfp4_gate_m1.cpp: Tier-0 (host ASan+UBSan) & Tier-1 (Card 0 GPU) 0-ULP bit-exactness,
// guard-band, negative Plan, and 0 B private / 0 B spill resource verification for Win #61A-3
// (nvfp4_gate_m1_c1c23.hpp).

#include "../src/nvfp4_gate_m1_c1c23.hpp"

#ifndef INK_NVGU_M1_HOST_ONLY
#include "../src/device.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int MODEL_E = 2304;
constexpr int NU = 8;
constexpr size_t GUARD_EL = 256u;
constexpr uint16_t POISON_REF = 0xBEEFu;
constexpr uint16_t POISON_CAND = 0xCAFEu;
constexpr uint16_t GUARD_PAT = 0xA55Au;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = fbits(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &d) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - std::bit_cast<float>(static_cast<uint32_t>(a) << 16);
    b = f32_to_bf16_rne(r1);
    const float r2 = r1 - std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    d = f32_to_bf16_rne(r2);
}

void fill_nvfp4_tile(std::vector<uint8_t> &tile, const nvsp::Geo &g, uint32_t seed, bool signed_zero_stress = false) {
    tile.resize(g.tensor_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile.data() + static_cast<size_t>(e) * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + static_cast<size_t>(b) * static_cast<size_t>(g.steps) * nvsp::TB;
            for (int p = 0; p < g.steps; p += nvsp::TP) {
                uint8_t *pb = wb + static_cast<size_t>(p) * nvsp::TB;
                if (signed_zero_stress && ((b + p) % 3 == 0)) {
                    // Code 0x88 = two negative-zero NVFP4 codes (-0.0f) per byte
                    for (int i = 0; i < 512; ++i) pb[i] = 0x88u;
                } else {
                    for (int i = 0; i < 512; ++i) pb[i] = static_cast<uint8_t>(u8d(rng));
                }
                const uint8_t base = static_cast<uint8_t>(0x34u + ((e + b + p) & 0x1Fu));
                const int mode = (e + b + (p / 16)) % 5;
                for (int ln = 0; ln < 16; ++ln) {
                    for (int s = 0; s < 4; ++s) {
                        uint8_t sc = base;
                        if (signed_zero_stress && ((b + (p / 16)) % 4 == 0)) {
                            sc = ((ln + s) & 1) ? 0x7Fu : 0x00u;
                        } else if (signed_zero_stress && ((b + (p / 16)) % 4 == 1)) {
                            sc = 0x7Fu; // width 0 all-0x7F group
                        } else if (mode == 1) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x0Fu));
                        else if (mode == 2) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x1Fu));
                        else if (mode == 3) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x3Fu));
                        else if (mode == 4) {
                            const uint32_t r = u8d(rng);
                            if (r == 0u) sc = 0x7Fu;
                            else if (r == 1u) sc = 0xFFu;
                            else if (r < 6u) sc = static_cast<uint8_t>(r);
                            else sc = static_cast<uint8_t>(base + (r & 0x1Fu));
                        }
                        pb[512 + 4 * ln + s] = sc;
                    }
                }
            }
        }
    }
}

void fill_p(std::vector<uint16_t> &P, int rows, int cols, size_t pp, uint32_t seed, bool signed_zero_stress = false) {
    P.assign(3u * pp, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (signed_zero_stress && (c % 5 == 0)) {
                P[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = 0x8000u; // -0.0 bf16
                P[pp + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = 0x8000u;
                P[2u * pp + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = 0x8000u;
                continue;
            }
            uint16_t a, b, d;
            split3_f32(dist(rng), a, b, d);
            P[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = a;
            P[pp + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = b;
            P[2u * pp + static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)] = d;
        }
    }
}

int test_negative_plans() {
    constexpr int nff = 256, cols = MODEL_E, ne = 16;
    const size_t estride = static_cast<size_t>((2 * nff) / 16) * static_cast<size_t>(cols / 16) * nvsp::TB;
    nvsp::Geo g{};
    if (nvsp::Geo::make(2 * nff, cols, ne, estride, g) != nullptr) throw std::runtime_error("Geo::make failed");
    std::vector<uint8_t> tile, packed(g.tensor_bytes);
    fill_nvfp4_tile(tile, g, 1234u);
    alignas(64) uint8_t dummy_w[64]{};
    (void)dummy_w;
    // Allocate 64-byte aligned host buffer for cert
    void *w_mem = nullptr;
    if (posix_memalign(&w_mem, 64, g.tensor_bytes) != 0) throw std::bad_alloc();
    std::unique_ptr<uint8_t, void (*)(void *)> w_guard(static_cast<uint8_t *>(w_mem), std::free);
    const nvsp::Cert cert = nvsp::pack_tensor_host(g, nvsp::Arm::SEP_PACK, tile.data(), w_guard.get(), w_guard.get());
    if (!cert.ok) throw std::runtime_error("pack_host failed: " + cert.why);
    const nvsp::CertView cv = nvsp::CertView::from(cert);

    alignas(64) int32_t ntiles[1] = {8};
    alignas(64) int32_t texp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    alignas(64) int32_t ts0[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    alignas(64) int32_t tn[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const size_t pp = static_cast<size_t>(cols);
    const size_t hpp = static_cast<size_t>(8 * nff);
    std::vector<uint16_t> P(3u * pp, 0u);
    std::vector<uint16_t> Hp(3u * hpp, 0u);
    std::vector<float> esc(ne, 1.0f);

    nvgu_m1::Spec base{};
    base.cert = cv;
    base.cols = cols;
    base.nff = nff;
    base.tiles = 8;
    base.g = {ntiles, texp, ts0, tn, 8u};
    base.P = P.data(); base.pp = pp; base.p_cap = P.size(); base.p_rows = 1; base.one = true;
    base.escale = esc.data(); base.escale_cap = esc.size();
    base.beta = 1.0f; base.lb = 7.0f;
    base.Hp = Hp.data(); base.hpp = hpp; base.hp_cap = Hp.size(); base.hp_rows = 8;

    // Sanity: valid plans succeed for all 3 arms
    for (int a = 0; a < nvgu_m1::NUM_ARMS; ++a) {
        auto p = nvgu_m1::Plan::make(base, static_cast<nvgu_m1::Arm>(a));
        (void)p;
    }

    int rejects = 0;
    auto expect_reject = [&](const char *name, auto mut) {
        nvgu_m1::Spec sp = base;
        nvgu_m1::Arm arm = nvgu_m1::Arm::C1C23_4SG;
        mut(sp, arm);
        bool threw = false;
        try {
            auto p = nvgu_m1::Plan::make(sp, arm);
            (void)p;
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        if (!threw) {
            std::fprintf(stderr, "FAIL negative plan accepted: %s\n", name);
            std::exit(1);
        }
        ++rejects;
    };

    expect_reject("bad_arm_neg", [](auto &, auto &a) { a = static_cast<nvgu_m1::Arm>(-1); });
    expect_reject("bad_arm_hi", [](auto &, auto &a) { a = static_cast<nvgu_m1::Arm>(nvgu_m1::NUM_ARMS); });
    expect_reject("bad_cols", [](auto &s, auto &) { s.cols = 2048; });
    expect_reject("bad_nff_unaligned", [](auto &s, auto &) { s.nff = 250; });
    expect_reject("bad_nff_zero", [](auto &s, auto &) { s.nff = 0; });
    expect_reject("bad_cert_empty", [](auto &s, auto &) { s.cert = nvsp::CertView{}; });
    expect_reject("bad_tiles_neg", [](auto &s, auto &) { s.tiles = -1; });
    expect_reject("bad_tiles_gt_cap", [](auto &s, auto &) { s.tiles = 9; });
    expect_reject("bad_ntiles_null", [](auto &s, auto &) { s.g.ntiles = nullptr; });
    expect_reject("bad_p_rows_0", [](auto &s, auto &) { s.p_rows = 0; });
    expect_reject("bad_pp_small", [](auto &s, auto &) { s.pp = 100; });
    expect_reject("bad_p_cap_small", [](auto &s, auto &) { s.p_cap = s.pp * 2u; });
    expect_reject("bad_hp_null", [](auto &s, auto &) { s.Hp = nullptr; });
    expect_reject("bad_hpp_small", [](auto &s, auto &) { s.hpp = 100; });
    expect_reject("bad_hp_cap_small", [](auto &s, auto &) { s.hp_cap = s.hpp * 2u; });
    expect_reject("bad_beta_zero", [](auto &s, auto &) { s.beta = 0.0f; });
    expect_reject("bad_beta_nan", [](auto &s, auto &) { s.beta = std::numeric_limits<float>::quiet_NaN(); });
    expect_reject("bad_lb_inf", [](auto &s, auto &) { s.lb = std::numeric_limits<float>::infinity(); });
    expect_reject("bad_escale_small", [](auto &s, auto &) { s.escale_cap = 4u; });
    expect_reject("bad_null_escale_nonzero_cap", [](auto &s, auto &) { s.escale = nullptr; s.escale_cap = 4u; });
    expect_reject("bad_hp_overlaps_P", [](auto &s, auto &) { s.Hp = const_cast<uint16_t *>(s.P); });

    std::printf("[PASS] Negative Plan::make validation (%d/%d rejected)\n", rejects, rejects);
    return rejects;
}

#ifndef INK_NVGU_M1_HOST_ONLY

template <class T>
struct DevBuf {
    Device *dev = nullptr;
    T *ptr = nullptr;
    size_t n = 0;
    DevBuf() = default;
    DevBuf(Device &d, size_t count) : dev(&d), n(count) {
        ptr = d.alloc_aligned<T>(64u, std::max<size_t>(1u, count));
    }
    ~DevBuf() {
        if (dev && ptr) {
            try { dev->release(ptr); } catch (...) {}
        }
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    T *data() noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

template <class Kernel>
void check_kernel_resources(Device &d, const char *name, size_t min_wg) {
    auto kid = sycl::get_kernel_id<Kernel>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {kid});
    auto k = bundle.get_kernel(kid);
    const size_t priv = k.template get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    const size_t max_wg = k.template get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
    size_t spill = 0;
    bool has_spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
    if (has_spill) {
        spill = k.template get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    }
    std::printf("  [RES] %-24s private=%4zu B  spill=%4zu B  max_wg=%zu\n", name, priv, spill, max_wg);
    if (priv != 0u || !has_spill || spill != 0u || max_wg < min_wg) {
        throw std::runtime_error(std::string("Resource gate failed for ") + name);
    }
}

void run_gpu_tests() {
    Device d(0);
    std::printf("[GPU] device=%s\n", d.dev.get_info<sycl::info::device::name>().c_str());

    std::printf("\n=== Stage 1: Kernel Resource Gate (grf_size<128>, 0 B private, 0 B spill) ===\n");
    check_kernel_resources<nvgu_m1::XGateM1C1C23K>(d, "XGateM1C1C23K", 64u);
    check_kernel_resources<nvgu_m1::XGateM1K9PairedK>(d, "XGateM1K9PairedK", 144u);
    check_kernel_resources<nvgu_m1::XGateM1K9Split18K>(d, "XGateM1K9Split18K", 288u);

    std::printf("\n=== Stage 2: 0-ULP Exactness vs nvsp::XGateS<SEP_PACK> + Guard Bands ===\n");
    struct Case {
        const char *label;
        int nff;
        int ne;
        int tiles;
        int nt_live;
        bool one;
        bool has_esc;
        float lb;
        bool sz_stress;
        bool corrupt_meta;
    };
    const Case cases[] = {
        {"TP4-256_one1_esc1_lb7",  256, 32, 8, 8, true,  true,  7.0f, false, false},
        {"TP4-256_one1_esc0_lb0",  256, 32, 8, 8, true,  false, 0.0f, false, false},
        {"TP4-288_59I_one1_esc1",  288, 32, 8, 8, true,  true,  7.0f, false, false}, // exact #59I shape (idx 2095!)
        {"TP4-320_one1_esc1_lb7",  320, 32, 8, 8, true,  true,  7.0f, false, false},
        {"TP2-576_one1_esc1_lb7",  576, 32, 8, 8, true,  true,  7.0f, false, false},
        {"1xB70-1152_one1_esc1",  1152, 16, 8, 8, true,  true,  7.0f, false, false},
        {"TP4-256_one0_esc1_lb7",  256, 32, 8, 8, false, true,  7.0f, false, false},
        {"TP4-288_signed_zero",    288, 16, 8, 8, true,  true,  7.0f, true,  false},
        {"TP4-320_signed_zero_n0", 320, 16, 8, 8, true,  false, 0.0f, true,  false},
        {"TP4-256_ntiles0",        256, 16, 8, 0, true,  true,  7.0f, false, false},
        {"TP4-256_partial_nt5",    256, 16, 8, 5, true,  true,  7.0f, false, false},
        {"TP4-256_corrupt_meta",   256, 16, 8, 8, true,  true,  7.0f, false, true},
    };

    int total_checks = 0;
    for (const Case &cs : cases) {
        const int cols = MODEL_E;
        const size_t estride = static_cast<size_t>((2 * cs.nff) / 16) * static_cast<size_t>(cols / 16) * nvsp::TB;
        nvsp::Geo geo{};
        if (nvsp::Geo::make(2 * cs.nff, cols, cs.ne, estride, geo) != nullptr)
            throw std::runtime_error("Geo::make failed");

        std::vector<uint8_t> h_tile;
        fill_nvfp4_tile(h_tile, geo, 0x7700u + static_cast<uint32_t>(cs.nff + total_checks * 13), cs.sz_stress);

        DevBuf<uint8_t> d_W(d, geo.tensor_bytes);
        DevBuf<uint8_t> d_tmp(d, geo.estride);
        const size_t sc_words = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) *
                                static_cast<size_t>(geo.ngroups) + 2u;
        DevBuf<uint32_t> d_scratch(d, sc_words);
        d.q.memcpy(d_W.data(), h_tile.data(), geo.tensor_bytes).wait_and_throw();
        const nvsp::Cert cert = nvsp::pack_tensor(d.q, d_W.data(), geo, nvsp::Arm::SEP_PACK,
                                                  d_tmp.data(), geo.estride, d_scratch.data(), sc_words);
        if (!cert.ok) throw std::runtime_error("pack_tensor failed: " + cert.why);
        const nvsp::CertView cv = nvsp::CertView::from(cert);

        const int p_rows = cs.one ? 1 : NU;
        const size_t pp = static_cast<size_t>(p_rows) * static_cast<size_t>(cols);
        const size_t hpp = static_cast<size_t>(NU) * static_cast<size_t>(cs.nff);
        std::vector<uint16_t> h_P;
        fill_p(h_P, p_rows, cols, pp, 0x3300u + static_cast<uint32_t>(cs.nff + total_checks), cs.sz_stress);

        std::vector<float> h_es(cs.ne);
        std::mt19937 rng(0x5500u + static_cast<uint32_t>(total_checks));
        std::uniform_real_distribution<float> ed(-1.5f, 1.5f);
        for (int i = 0; i < cs.ne; ++i) h_es[i] = cs.sz_stress && (i % 3 == 0) ? -0.0f : ed(rng);

        std::vector<int32_t> h_nt = {cs.nt_live};
        std::vector<int32_t> h_exp(NU), h_s0(NU), h_tn(NU, 1);
        for (int i = 0; i < NU; ++i) {
            h_exp[i] = (i * 3 + 1) % cs.ne;
            h_s0[i] = i;
        }
        if (cs.corrupt_meta) {
            h_tn[1] = 2;      // invalid cnt != 1 -> must skip
            h_s0[2] = -1;     // invalid s0 < 0 -> must skip
            h_s0[3] = NU;     // invalid s0 >= hp_rows -> must skip
            h_exp[4] = -5;    // out-of-range expert -> clamped to 0 (matching XGateS)
            h_exp[5] = cs.ne + 7; // out-of-range expert -> clamped to ne-1 (matching XGateS)
        }

        DevBuf<uint16_t> d_P(d, 3u * pp);
        DevBuf<float> d_es(d, cs.ne);
        DevBuf<int32_t> d_nt(d, 1), d_exp(d, NU), d_s0(d, NU), d_tn(d, NU);
        d.q.memcpy(d_P.data(), h_P.data(), h_P.size() * sizeof(uint16_t)).wait_and_throw();
        d.q.memcpy(d_es.data(), h_es.data(), h_es.size() * sizeof(float)).wait_and_throw();
        d.q.memcpy(d_nt.data(), h_nt.data(), sizeof(int32_t)).wait_and_throw();
        d.q.memcpy(d_exp.data(), h_exp.data(), NU * sizeof(int32_t)).wait_and_throw();
        d.q.memcpy(d_s0.data(), h_s0.data(), NU * sizeof(int32_t)).wait_and_throw();
        d.q.memcpy(d_tn.data(), h_tn.data(), NU * sizeof(int32_t)).wait_and_throw();

        const size_t hp_tot = 3u * hpp;
        const size_t hp_buf_sz = hp_tot + 2u * GUARD_EL;
        DevBuf<uint16_t> d_Hp_ref(d, hp_buf_sz);
        DevBuf<uint16_t> d_Hp_cand(d, hp_buf_sz);

        std::vector<uint16_t> h_init_ref(hp_buf_sz, POISON_REF);
        std::vector<uint16_t> h_init_cand(hp_buf_sz, POISON_CAND);
        for (size_t i = 0; i < GUARD_EL; ++i) {
            h_init_ref[i] = GUARD_PAT;
            h_init_ref[GUARD_EL + hp_tot + i] = GUARD_PAT;
            h_init_cand[i] = GUARD_PAT;
            h_init_cand[GUARD_EL + hp_tot + i] = GUARD_PAT;
        }
        // For skipped/partial cases, make interior poison match between ref and cand so untouched slots compare equal
        if (cs.nt_live < cs.tiles || cs.corrupt_meta) {
            std::fill(h_init_cand.begin() + GUARD_EL, h_init_cand.begin() + GUARD_EL + hp_tot, POISON_REF);
        }

        d.q.memcpy(d_Hp_ref.data(), h_init_ref.data(), hp_buf_sz * sizeof(uint16_t)).wait_and_throw();
        nvsp::GateViewArgs ga{};
        ga.cert = cv; ga.cols = cols; ga.nff = cs.nff; ga.tiles = cs.tiles;
        ga.g = {d_nt.data(), d_exp.data(), d_s0.data(), d_tn.data(), static_cast<size_t>(NU)};
        ga.P = d_P.data(); ga.pp = pp; ga.p_cap = 3u * pp; ga.one = cs.one; ga.p_rows = p_rows;
        ga.escale = cs.has_esc ? d_es.data() : nullptr;
        ga.escale_cap = cs.has_esc ? static_cast<size_t>(cs.ne) : 0u;
        ga.beta = 1.0f; ga.lb = cs.lb;
        ga.Hp = d_Hp_ref.data() + GUARD_EL; ga.hpp = hpp; ga.hp_cap = hp_tot; ga.hp_rows = NU;
        nvsp::launch_gate_up<nvsp::Arm::SEP_PACK>(d.q, nvsp::GatePlan::make(ga)).wait_and_throw();

        std::vector<uint16_t> h_ref(hp_buf_sz);
        d.q.memcpy(h_ref.data(), d_Hp_ref.data(), hp_buf_sz * sizeof(uint16_t)).wait_and_throw();

        for (int a = 0; a < nvgu_m1::NUM_ARMS; ++a) {
            const auto arm = static_cast<nvgu_m1::Arm>(a);
            d.q.memcpy(d_Hp_cand.data(), h_init_cand.data(), hp_buf_sz * sizeof(uint16_t)).wait_and_throw();
            nvgu_m1::Spec sp{};
            sp.cert = cv; sp.cols = cols; sp.nff = cs.nff; sp.tiles = cs.tiles;
            sp.g = {d_nt.data(), d_exp.data(), d_s0.data(), d_tn.data(), static_cast<size_t>(NU)};
            sp.P = d_P.data(); sp.pp = pp; sp.p_cap = 3u * pp; sp.one = cs.one; sp.p_rows = p_rows;
            sp.escale = cs.has_esc ? d_es.data() : nullptr;
            sp.escale_cap = cs.has_esc ? static_cast<size_t>(cs.ne) : 0u;
            sp.beta = 1.0f; sp.lb = cs.lb;
            sp.Hp = d_Hp_cand.data() + GUARD_EL; sp.hpp = hpp; sp.hp_cap = hp_tot; sp.hp_rows = NU;
            nvgu_m1::launch(d.q, nvgu_m1::Plan::make(sp, arm)).wait_and_throw();

            std::vector<uint16_t> h_cand(hp_buf_sz);
            d.q.memcpy(h_cand.data(), d_Hp_cand.data(), hp_buf_sz * sizeof(uint16_t)).wait_and_throw();

            // Verify guard bands untouched
            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (h_cand[i] != GUARD_PAT || h_cand[GUARD_EL + hp_tot + i] != GUARD_PAT) {
                    std::fprintf(stderr, "FAIL guard band clobbered: case=%s arm=%s idx=%zu\n",
                                 cs.label, nvgu_m1::arm_name(arm), i);
                    std::exit(1);
                }
            }
            // Verify 0-ULP bit-exact match across all 3 planes
            size_t diffs = 0;
            size_t first_idx = 0;
            uint16_t first_r = 0, first_c = 0;
            for (size_t i = 0; i < hp_tot; ++i) {
                if (h_ref[GUARD_EL + i] != h_cand[GUARD_EL + i]) {
                    if (diffs == 0) {
                        first_idx = i;
                        first_r = h_ref[GUARD_EL + i];
                        first_c = h_cand[GUARD_EL + i];
                    }
                    ++diffs;
                }
            }
            if (diffs != 0) {
                std::fprintf(stderr, "FAIL 0-ULP mismatch: case=%s arm=%s diffs=%zu first_idx=%zu ref=0x%04x cand=0x%04x\n",
                             cs.label, nvgu_m1::arm_name(arm), diffs, first_idx, first_r, first_c);
                std::exit(1);
            }
            ++total_checks;
        }
        std::printf("  [PASS] %-24s (all %d arms 0-ULP bit-exact vs XGateS + guards OK)\n",
                    cs.label, nvgu_m1::NUM_ARMS);
    }
    std::printf("[PASS] GPU exactness complete: %d/%d arm-case checks 0-ULP bit-exact!\n", total_checks, total_checks);
}

#else

void run_host_tests() {
    constexpr int nff = 64, cols = MODEL_E, ne = 4;
    const size_t estride = static_cast<size_t>((2 * nff) / 16) * static_cast<size_t>(cols / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (nvsp::Geo::make(2 * nff, cols, ne, estride, geo) != nullptr) throw std::runtime_error("Geo::make failed");
    std::vector<uint8_t> tile;
    fill_nvfp4_tile(tile, geo, 42u, true);
    void *w_mem = nullptr;
    if (posix_memalign(&w_mem, 64, geo.tensor_bytes) != 0) throw std::bad_alloc();
    std::unique_ptr<uint8_t, void (*)(void *)> w_guard(static_cast<uint8_t *>(w_mem), std::free);
    const nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, tile.data(), w_guard.get(), w_guard.get());
    if (!cert.ok) throw std::runtime_error("pack_host failed: " + cert.why);

    const size_t pp = static_cast<size_t>(cols);
    const size_t hpp = static_cast<size_t>(NU * nff);
    std::vector<uint16_t> P;
    fill_p(P, 1, cols, pp, 99u, true);
    std::vector<uint16_t> Hp(3u * hpp + 2u * GUARD_EL, GUARD_PAT);
    std::vector<float> esc = {0.75f, -0.0f, 1.25f, 0.5f};
    alignas(64) int32_t nt[1] = {4};
    alignas(64) int32_t texp[8] = {0, 1, 2, 3, 0, 1, 2, 3};
    alignas(64) int32_t ts0[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    alignas(64) int32_t tn[8] = {1, 1, 1, 1, 1, 1, 1, 1};

    nvgu_m1::Spec sp{};
    sp.cert = nvsp::CertView::from(cert);
    sp.cols = cols; sp.nff = nff; sp.tiles = 8;
    sp.g = {nt, texp, ts0, tn, 8u};
    sp.P = P.data(); sp.pp = pp; sp.p_cap = P.size(); sp.p_rows = 1; sp.one = true;
    sp.escale = esc.data(); sp.escale_cap = esc.size();
    sp.beta = 1.0f; sp.lb = 7.0f;
    sp.Hp = Hp.data() + GUARD_EL; sp.hpp = hpp; sp.hp_cap = 3u * hpp; sp.hp_rows = NU;

    nvgu_m1::host_ref::eval(nvgu_m1::Plan::make(sp, nvgu_m1::Arm::C1C23_4SG));
    for (size_t i = 0; i < GUARD_EL; ++i) {
        if (Hp[i] != GUARD_PAT || Hp[GUARD_EL + 3u * hpp + i] != GUARD_PAT) {
            throw std::runtime_error("Host guard band clobbered!");
        }
    }
    std::printf("[PASS] Host ASan/UBSan reference evaluation + guard bands OK\n");
}

#endif

} // namespace

int main() {
    try {
        test_negative_plans();
#ifdef INK_NVGU_M1_HOST_ONLY
        run_host_tests();
#else
        run_gpu_tests();
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
