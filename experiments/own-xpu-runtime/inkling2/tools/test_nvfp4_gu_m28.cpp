// test_nvfp4_gu_m28.cpp: Tier-0 (host ASan+UBSan) & Tier-1 (Card-0 GPU FMA & -DINK_NO_FMA)
// verification for Win #61A-4 (nvfp4_gu_m28_kpar.hpp).
//
// Host build:
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -DINK_NVGU_M28_HOST_ONLY \
//       -I../src \
//       test_nvfp4_gu_m28.cpp -o test_nvgu_m28_host
//
// GPU builds (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -O2 -fsycl-targets=intel_gpu_bmg_g31 \
//       -I../src \
//       test_nvfp4_gu_m28.cpp -o test_nvgu_m28_fma
//   icpx -fsycl -std=c++20 -O2 -ffp-contract=off -DINK_NO_FMA -fsycl-targets=intel_gpu_bmg_g31 \
//       -I../src \
//       test_nvfp4_gu_m28.cpp -o test_nvgu_m28_nofma

#ifndef INK_NVGU_M28_HOST_ONLY
#include "../src/device.hpp"
#endif
#include "../src/nvfp4_gu_m28_kpar.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int E_COLS = 2304;
constexpr uint16_t POISON_REF = 0xA55Au;
constexpr uint16_t POISON_CAND = 0x5AA5u;
constexpr uint16_t GUARD_PAT = 0xBEEFu;
constexpr size_t GUARD_ELEMS = 64u; // 128 B preserves 64B alignment

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - std::bit_cast<float>(static_cast<uint32_t>(a) << 16);
    b = f32_to_bf16_rne(r1);
    c = f32_to_bf16_rne(r1 - std::bit_cast<float>(static_cast<uint32_t>(b) << 16));
}

void fill_tile_weights(std::vector<uint8_t> &buf, const nvsp::Geo &geo, uint64_t seed) {
    buf.assign(geo.tensor_bytes, 0u);
    std::mt19937_64 rng(seed);
    for (int e = 0; e < geo.ne; ++e) {
        uint8_t *te = buf.data() + static_cast<size_t>(e) * geo.estride;
        for (int b = 0; b < geo.nblk; ++b) {
            uint8_t *tb = te + static_cast<size_t>(b) * static_cast<size_t>(geo.steps) * nvsp::TB;
            for (int g = 0; g < geo.ngroups; ++g) {
                const uint32_t base_sc = (e == 0 && b == 0 && g == 0) ? 0x7Fu : (48u + static_cast<uint32_t>((e * 7 + b * 3 + g * 5) % 28));
                const uint32_t spread = (e == 0 && b == 0 && g == 0) ? 0u
                                      : (g % 5 == 0) ? 0u
                                      : (g % 5 == 1) ? 8u
                                      : (g % 5 == 2) ? 15u
                                      : (g % 5 == 3) ? 28u
                                                     : 54u;
                const int k0 = g * nvsp::SEG;
                for (int kk = 0; kk < nvsp::SEG; ++kk) {
                    const int k = k0 + kk;
                    const int s = k & 3;
                    uint8_t *pb = tb + static_cast<size_t>(k - s) * nvsp::TB;
                    for (int r = 0; r < 16; ++r) {
                        // Include explicit code 8 (-0.0) in expert 0 block 0 to stress signed zero
                        const uint64_t cw = (e == 0 && b == 0 && g == 0) ? 0x8888888888888888ull : rng();
                        std::memcpy(pb + 128u * static_cast<size_t>(s) + static_cast<size_t>(r) * 8u, &cw, 8u);
                        const uint32_t sc = std::min<uint32_t>(
                            254u, base_sc + (spread ? static_cast<uint32_t>(rng() % (spread + 1u)) : 0u));
                        pb[512u + static_cast<size_t>(r) * 4u + static_cast<size_t>(s)] = static_cast<uint8_t>(sc);
                    }
                }
            }
        }
    }
}

void run_host_plan_and_emul_tests() {
    std::printf("[HOST] Running negative Plan::make tests + K3 7-slot signed-zero & exactness tests...\n");
    const int nff = 256;
    const int ne = 4;
    const size_t estride = static_cast<size_t>((2 * nff) / 16) * static_cast<size_t>(E_COLS / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (nvsp::Geo::make(2 * nff, E_COLS, ne, estride, geo) != nullptr)
        throw std::runtime_error("Geo::make failed");

    std::vector<uint8_t> tile;
    fill_tile_weights(tile, geo, 0x12345678ull);
    alignas(64) std::vector<uint8_t> packed_raw(geo.tensor_bytes + 64u, 0u);
    uint8_t *W_aligned = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(packed_raw.data()) + 63u) & ~uintptr_t(63u));
    const nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, tile.data(), W_aligned, W_aligned);
    if (!cert.ok) throw std::runtime_error("pack_tensor_host failed: " + cert.why);
    const nvsp::CertView cv = nvsp::CertView::from(cert);

    constexpr int P_ROWS = 32;
    constexpr int HP_ROWS = 32;
    constexpr int TILES = 8;
    const size_t pp = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_COLS);
    const size_t hpp = static_cast<size_t>(HP_ROWS) * static_cast<size_t>(nff);
    std::vector<uint16_t> P(3u * pp, 0u);
    std::vector<uint16_t> Hp_ref(3u * hpp, POISON_REF);
    std::vector<uint16_t> Hp_cand(3u * hpp, POISON_CAND);
    std::vector<float> escale(ne, 1.0f);
    escale[0] = 0.75f; escale[1] = 1.25f; escale[2] = -0.5f; escale[3] = 2.0f;

    int32_t ntiles = 6;
    std::array<int32_t, TILES> texp = {0, 1, 2, 3, -1, 4, 0, 0}; // includes invalid experts -1 and 4 (== ne)
    std::array<int32_t, TILES> ts0 = {0, 1, 4, 9, 25, 26, 0, 0};
    std::array<int32_t, TILES> tn = {1, 3, 5, 16, 1, 2, 0, 0}; // covers 1, 3, 5, 16 (2-pass!), plus invalid exp

    nvgu_m28::ViewArgs base{};
    base.cert = cv;
    base.cols = E_COLS;
    base.nff = nff;
    base.tiles = TILES;
    base.g = {&ntiles, texp.data(), ts0.data(), tn.data(), TILES};
    base.P = P.data();
    base.pp = pp;
    base.p_cap = P.size();
    base.p_rows = P_ROWS;
    base.one = false;
    base.escale = escale.data();
    base.escale_cap = escale.size();
    base.beta = 1.0f;
    base.lb = 7.0f;
    base.Hp = Hp_cand.data();
    base.hpp = hpp;
    base.hp_cap = Hp_cand.size();
    base.hp_rows = HP_ROWS;

    // 1. Negative Plan tests (must reject every violation)
    int neg_ok = 0;
    auto expect_throw = [&](const char *tag, auto fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        if (!threw) throw std::runtime_error(std::string("Expected Plan::make throw on: ") + tag);
        ++neg_ok;
    };

    expect_throw("invalid_arm_neg", [&] { (void)nvgu_m28::Plan::make(base, static_cast<nvgu_m28::Arm>(-1)); });
    expect_throw("invalid_arm_hi", [&] { (void)nvgu_m28::Plan::make(base, static_cast<nvgu_m28::Arm>(nvgu_m28::NUM_ARMS)); });
    { auto a = base; a.cols = 1152; expect_throw("bad_cols", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.nff = 250; expect_throw("bad_nff", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.beta = 0.0f; expect_throw("zero_beta", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.beta = std::numeric_limits<float>::quiet_NaN(); expect_throw("nan_beta", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.lb = std::numeric_limits<float>::infinity(); expect_throw("inf_lb", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.hp_cap = 2u * hpp; expect_throw("small_hp_cap", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.p_cap = 2u * pp; expect_throw("small_p_cap", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.Hp = P.data(); a.hpp = pp; a.hp_cap = P.size(); expect_throw("hp_overlaps_p", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.escale_cap = 1u; expect_throw("small_escale_cap", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }
    { auto a = base; a.tiles = TILES + 1; expect_throw("tiles_gt_cap", [&] { (void)nvgu_m28::Plan::make(a, nvgu_m28::Arm::K3_3SG_7K); }); }

    // 2. Host K3 7-slot signed-zero & exactness parity vs slmgu1::host::eval_1bar
    for (int a_i = 0; a_i < nvgu_m28::NUM_ARMS; ++a_i) {
        const auto plan = nvgu_m28::Plan::make(base, static_cast<nvgu_m28::Arm>(a_i));
        (void)plan;
    }

    auto ref_args = base;
    ref_args.Hp = Hp_ref.data();
    const slmgu1::Plan ref_plan = slmgu1::Plan::make(ref_args);
    const nvgu_m28::Plan cand_plan = nvgu_m28::Plan::make(base, nvgu_m28::Arm::K3_3SG_7K);

    // Stress signed-zero (-0.0f across all 9 segments) AND non-associative magnitudes
    auto eval_seg = [](int e, int rbk, int seg, int sub_s0, int scnt,
                       std::array<std::array<float, 16>, nvgu_m28::MMAX> &gp,
                       std::array<std::array<float, 16>, nvgu_m28::MMAX> &up) {
        for (int m = 0; m < scnt; ++m) {
            for (int ln = 0; ln < 16; ++ln) {
                if (e == 0 && rbk == 0 && ln == 0) {
                    gp[static_cast<size_t>(m)][static_cast<size_t>(ln)] = -0.0f;
                    up[static_cast<size_t>(m)][static_cast<size_t>(ln)] = -0.0f;
                } else {
                    const uint32_t h = static_cast<uint32_t>((e + 1) * 2654435761u ^ (rbk + 3) * 40503u ^
                                                             (seg + 7) * 12289u ^ (sub_s0 + m + 11) * 7919u ^ ln * 97u);
                    const float mag = (seg == 0 || seg == 4) ? 1024.0f : (seg == 1 ? -1024.0f : 1e-4f);
                    gp[static_cast<size_t>(m)][static_cast<size_t>(ln)] = mag + static_cast<float>(static_cast<int32_t>(h & 0xFFu) - 128) * 1e-3f;
                    up[static_cast<size_t>(m)][static_cast<size_t>(ln)] = -mag + static_cast<float>(static_cast<int32_t>((h >> 8) & 0xFFu) - 128) * 1e-3f;
                }
            }
        }
    };

    slmgu1::host::eval_1bar(ref_plan, eval_seg);
    nvgu_m28::host::eval_k3_emul(cand_plan, eval_seg);

    // Active rows written: [0, 25); rows [25, 32) were skipped due to invalid experts / unused -> must remain poisoned
    for (int p = 0; p < 3; ++p) {
        for (int r = 0; r < HP_ROWS; ++r) {
            for (int c = 0; c < nff; ++c) {
                const size_t idx = static_cast<size_t>(p) * hpp + static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c);
                if (r < 25) {
                    if (Hp_ref[idx] != Hp_cand[idx]) {
                        throw std::runtime_error("Host K3 signed-zero/exactness mismatch at p=" + std::to_string(p) +
                                                 " r=" + std::to_string(r) + " c=" + std::to_string(c));
                    }
                } else {
                    if (Hp_ref[idx] != POISON_REF || Hp_cand[idx] != POISON_CAND) {
                        throw std::runtime_error("Host untouched-row poison clobbered at r=" + std::to_string(r));
                    }
                }
            }
        }
    }
    std::printf("[HOST PASS] %d/%d negative Plan checks + K3 7-slot signed-zero & non-associative 0-ULP exactness PASS!\n",
                neg_ok, neg_ok);
}

#ifndef INK_NVGU_M28_HOST_ONLY

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;
    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        if (n > 0) {
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr; }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr && !(skip_free && *skip_free)) {
            try { q->wait_and_throw(); sycl::free(ptr, *q); } catch (...) {}
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { q.wait_and_throw(); } catch (...) { if (skip_free) *skip_free = true; }
    }
};

template <class KN>
bool check_res(Device &d, const char *label, size_t req_wg) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    const size_t max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
    size_t spill = 0;
    if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
        spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    }
    const bool ok = (priv == 0u && spill == 0u && max_wg >= req_wg);
    std::printf("  RES %-28s  priv=%4zu B  spill=%4zu B  max_wg=%4zu (req=%3zu)  [%s]\n",
                label, priv, spill, max_wg, req_wg, ok ? "PASS" : "FAIL");
    return ok;
}

void run_gpu_tests() {
    Device d(0);
    std::printf("\n[GPU] Device: %s  build=%s\n",
                d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                "NO_FMA (-ffp-contract=off)"
#else
                "FMA"
#endif
    );

    // Stage 0: strict resource gate
    std::printf("\n=== Stage 0: Resource Gate (grf_size<128>, 0 B priv, 0 B spill) ===\n");
    bool res_ok = true;
    res_ok &= check_res<slmgu1::XSmall3SlmGu1BarK<nvsp::IU_DEF>>(d, "INC_XSmall3SlmGu1BarK", 144u);
    res_ok &= check_res<nvgu_m28::XGuM28K3PairedK>(d, "K3_3SG_7K", 48u);
    res_ok &= check_res<nvgu_m28::XGuM28K3Split6K<false>>(d, "K3_6SG_7K", 96u);
    res_ok &= check_res<nvgu_m28::XGuM28K3Split6K<true>>(d, "K3_6SG_PF4", 96u);
    res_ok &= check_res<nvgu_m28::XGuM28K9Split18K<false>>(d, "K9_18SG_PF1", 288u);
    res_ok &= check_res<nvgu_m28::XGuM28K9Split18K<true>>(d, "K9_18SG_PF4", 288u);
    if (!res_ok) throw std::runtime_error("Stage 0 resource gate FAILED (non-zero priv/spill or max_wg)");

    // Stage 1: exhaustive 0-ULP GPU exactness across nff in {256, 320, 576, 1152}
    std::printf("\n=== Stage 1: Exhaustive 0-ULP Bit-Exactness vs slmgu1::XSmall3SlmGu1BarK ===\n");
    const int nffs[] = {256, 320, 576, 1152};
    uint64_t global_digest = 14695981039346656037ull;
    int total_checks = 0;

    for (int nff : nffs) {
        const int ne = 16;
        const size_t estride = static_cast<size_t>((2 * nff) / 16) * static_cast<size_t>(E_COLS / 16) * nvsp::TB;
        nvsp::Geo geo{};
        if (nvsp::Geo::make(2 * nff, E_COLS, ne, estride, geo) != nullptr)
            throw std::runtime_error("Geo::make failed");

        bool skip_free = false;
        QueueDrainGuard drain{d.q, &skip_free};

        DevBuf<uint8_t> d_W(d.q, geo.tensor_bytes, &skip_free);
        {
            std::vector<uint8_t> h_tile;
            fill_tile_weights(h_tile, geo, 0xABC000ull + static_cast<uint64_t>(nff));
            d.q.memcpy(d_W.data(), h_tile.data(), geo.tensor_bytes).wait_and_throw();
        }
        DevBuf<uint8_t> d_tmp(d.q, geo.estride, &skip_free);
        const size_t sc_words = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) *
                                static_cast<size_t>(geo.ngroups) + 2u;
        DevBuf<uint32_t> d_scratch(d.q, sc_words, &skip_free);
        const nvsp::Cert cert = nvsp::pack_tensor(d.q, d_W.data(), geo, nvsp::Arm::SEP_PACK,
                                                  d_tmp.data(), geo.estride, d_scratch.data(), sc_words);
        d.q.wait_and_throw();
        if (!cert.ok) throw std::runtime_error("pack_tensor failed: " + cert.why);
        const nvsp::CertView cv = nvsp::CertView::from(cert);

        // Cover ALL heights {1,2,3,4,5,6,7,8,9,13,16}, non-zero s0, signed zero row, invalid experts
        constexpr int P_ROWS = 96;
        constexpr int HP_ROWS = 96;
        constexpr int TILES = 16;
        const size_t pp = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_COLS);
        const size_t hpp = static_cast<size_t>(HP_ROWS) * static_cast<size_t>(nff);

        std::vector<uint16_t> h_P(3u * pp, 0u);
        {
            std::mt19937 rng(0x7777u + static_cast<uint32_t>(nff));
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
            for (int r = 0; r < P_ROWS; ++r) {
                for (int c = 0; c < E_COLS; ++c) {
                    const float val = (r == 0) ? -0.0f : dist(rng); // row 0 = -0.0f for signed-zero stress!
                    uint16_t a, b, cc;
                    split3_f32(val, a, b, cc);
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(E_COLS) + static_cast<size_t>(c);
                    h_P[off] = a;
                    h_P[pp + off] = b;
                    h_P[2u * pp + off] = cc;
                }
            }
        }
        DevBuf<uint16_t> d_P(d.q, h_P.size(), &skip_free);
        d.q.memcpy(d_P.data(), h_P.data(), h_P.size() * sizeof(uint16_t)).wait_and_throw();

        std::vector<float> h_es(ne);
        {
            std::mt19937 rng(0x3333u + static_cast<uint32_t>(nff));
            std::uniform_real_distribution<float> dist(0.4f, 1.6f);
            for (int e = 0; e < ne; ++e) h_es[e] = dist(rng);
        }
        DevBuf<float> d_es(d.q, ne, &skip_free);
        d.q.memcpy(d_es.data(), h_es.data(), ne * sizeof(float)).wait_and_throw();

        // Guarded Hp buffers (prefix + payload + suffix guard bands)
        const size_t hp_total = 3u * hpp;
        DevBuf<uint16_t> d_Hp_ref(d.q, hp_total + 2u * GUARD_ELEMS, &skip_free);
        DevBuf<uint16_t> d_Hp_cand(d.q, hp_total + 2u * GUARD_ELEMS, &skip_free);
        DevBuf<int32_t> d_nt(d.q, 1, &skip_free);
        DevBuf<int32_t> d_exp(d.q, TILES, &skip_free);
        DevBuf<int32_t> d_s0(d.q, TILES, &skip_free);
        DevBuf<int32_t> d_tn(d.q, TILES, &skip_free);

        struct CaseCfg {
            const char *name;
            bool one;
            bool use_escale;
            float lb;
            int ntiles;
            std::array<int32_t, TILES> exp;
            std::array<int32_t, TILES> s0;
            std::array<int32_t, TILES> tn;
        };

        const CaseCfg cases[] = {
            // Case 0: ALL heights 1..8 + signed-zero tile 0 (e=0, s0=0) + invalid experts -1 & ne
            {"mix_1_to_8_inv_exp", false, true, 7.0f, 11,
             {0, 1, 2, 3, 4, 5, 6, 7, 8, -1, ne, 0, 0, 0, 0, 0},
             {0, 2, 4, 7, 11, 16, 22, 29, 37, 50, 52, 0, 0, 0, 0, 0},
             {1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 2, 0, 0, 0, 0, 0}},
            // Case 1: degenerate 2-pass heights {9, 13, 16} + no escale + lb=0
            {"degen_9_13_16_noesc", false, false, 0.0f, 4,
             {0, 5, 11, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             {0, 10, 24, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             {9, 13, 16, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
            // Case 2: one=true mode with heights {1, 2, 4, 5, 8}
            {"one_true_1_2_4_5_8", true, true, 7.0f, 5,
             {0, 3, 7, 12, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             {0, 1, 3, 7, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
             {1, 2, 4, 5, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        };

        std::vector<uint16_t> h_init_ref(hp_total + 2u * GUARD_ELEMS, POISON_REF);
        std::vector<uint16_t> h_init_cand(hp_total + 2u * GUARD_ELEMS, POISON_CAND);
        for (size_t i = 0; i < GUARD_ELEMS; ++i) {
            h_init_ref[i] = GUARD_PAT;
            h_init_ref[GUARD_ELEMS + hp_total + i] = GUARD_PAT;
            h_init_cand[i] = GUARD_PAT;
            h_init_cand[GUARD_ELEMS + hp_total + i] = GUARD_PAT;
        }
        std::vector<uint16_t> h_ref(hp_total + 2u * GUARD_ELEMS);
        std::vector<uint16_t> h_cand(hp_total + 2u * GUARD_ELEMS);

        for (const auto &cs : cases) {
            d.q.memcpy(d_nt.data(), &cs.ntiles, sizeof(int32_t));
            d.q.memcpy(d_exp.data(), cs.exp.data(), TILES * sizeof(int32_t));
            d.q.memcpy(d_s0.data(), cs.s0.data(), TILES * sizeof(int32_t));
            d.q.memcpy(d_tn.data(), cs.tn.data(), TILES * sizeof(int32_t));
            d.q.memcpy(d_Hp_ref.data(), h_init_ref.data(), h_init_ref.size() * sizeof(uint16_t));
            d.q.wait_and_throw();

            slmgu1::ViewArgs ra{};
            ra.cert = cv; ra.cols = E_COLS; ra.nff = nff; ra.tiles = TILES;
            ra.g = {d_nt.data(), d_exp.data(), d_s0.data(), d_tn.data(), TILES};
            ra.P = d_P.data(); ra.pp = pp; ra.p_cap = h_P.size(); ra.p_rows = P_ROWS; ra.one = cs.one;
            ra.escale = cs.use_escale ? d_es.data() : nullptr;
            ra.escale_cap = cs.use_escale ? static_cast<size_t>(ne) : 0u;
            ra.beta = 1.0f; ra.lb = cs.lb;
            ra.Hp = d_Hp_ref.data() + GUARD_ELEMS; ra.hpp = hpp; ra.hp_cap = hp_total; ra.hp_rows = HP_ROWS;
            const slmgu1::Plan rplan = slmgu1::Plan::make(ra);
            slmgu1::launch(d.q, rplan).wait_and_throw();
            d.q.memcpy(h_ref.data(), d_Hp_ref.data(), h_ref.size() * sizeof(uint16_t)).wait_and_throw();

            // Build written-row mask
            std::vector<uint8_t> written(HP_ROWS, 0u);
            for (int t = 0; t < cs.ntiles; ++t) {
                if (cs.use_escale && (cs.exp[static_cast<size_t>(t)] < 0 || cs.exp[static_cast<size_t>(t)] >= ne)) continue;
                for (int r = 0; r < cs.tn[static_cast<size_t>(t)]; ++r) {
                    written[static_cast<size_t>(cs.s0[static_cast<size_t>(t)] + r)] = 1u;
                }
            }

            // Hash written rows of ref
            for (int p = 0; p < 3; ++p) {
                for (int r = 0; r < HP_ROWS; ++r) {
                    if (!written[static_cast<size_t>(r)]) continue;
                    const size_t off = GUARD_ELEMS + static_cast<size_t>(p) * hpp + static_cast<size_t>(r) * static_cast<size_t>(nff);
                    global_digest = fnv1a_u64(&h_ref[off], static_cast<size_t>(nff) * sizeof(uint16_t), global_digest);
                }
            }

            for (int a_i = 0; a_i < nvgu_m28::NUM_ARMS; ++a_i) {
                const auto arm = static_cast<nvgu_m28::Arm>(a_i);
                d.q.memcpy(d_Hp_cand.data(), h_init_cand.data(), h_init_cand.size() * sizeof(uint16_t)).wait_and_throw();

                nvgu_m28::ViewArgs ca = ra;
                ca.Hp = d_Hp_cand.data() + GUARD_ELEMS;
                const nvgu_m28::Plan cplan = nvgu_m28::Plan::make(ca, arm);
                nvgu_m28::launch(d.q, cplan).wait_and_throw();
                d.q.memcpy(h_cand.data(), d_Hp_cand.data(), h_cand.size() * sizeof(uint16_t)).wait_and_throw();

                // Verify guard bands
                for (size_t i = 0; i < GUARD_ELEMS; ++i) {
                    if (h_cand[i] != GUARD_PAT || h_cand[GUARD_ELEMS + hp_total + i] != GUARD_PAT) {
                        throw std::runtime_error(std::string("Guard band clobbered on ") + nvgu_m28::arm_name(arm));
                    }
                }

                // Verify 0-ULP on written rows and untouched poison on non-written rows
                size_t diffs = 0;
                for (int p = 0; p < 3; ++p) {
                    for (int r = 0; r < HP_ROWS; ++r) {
                        for (int c = 0; c < nff; ++c) {
                            const size_t idx = GUARD_ELEMS + static_cast<size_t>(p) * hpp +
                                               static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c);
                            if (written[static_cast<size_t>(r)]) {
                                if (h_cand[idx] != h_ref[idx]) {
                                    if (diffs < 5) {
                                        std::fprintf(stderr, "DIFF nff=%d case=%s arm=%s p=%d r=%d c=%d ref=0x%04x cand=0x%04x\n",
                                                     nff, cs.name, nvgu_m28::arm_name(arm), p, r, c, h_ref[idx], h_cand[idx]);
                                    }
                                    ++diffs;
                                }
                            } else {
                                if (h_cand[idx] != POISON_CAND) {
                                    throw std::runtime_error(std::string("Untouched row clobbered on ") + nvgu_m28::arm_name(arm));
                                }
                            }
                        }
                    }
                }
                if (diffs != 0) {
                    throw std::runtime_error("0-ULP mismatch (" + std::to_string(diffs) + " elems) on nff=" +
                                             std::to_string(nff) + " case=" + cs.name + " arm=" + nvgu_m28::arm_name(arm));
                }
                ++total_checks;
            }
        }
        std::printf("  nff=%-4d  ALL 3 cases x %d arms = %d/15 0-ULP BIT-EXACT + guards PASS\n",
                    nff, nvgu_m28::NUM_ARMS, 3 * nvgu_m28::NUM_ARMS);
    }

    std::printf("\n[GPU PASS] %d/%d 0-ULP exactness checks PASS! cross_build_digest=0x%016llx\n",
                total_checks, total_checks, static_cast<unsigned long long>(global_digest));
}

#endif // INK_NVGU_M28_HOST_ONLY

} // namespace

int main() {
    try {
        run_host_plan_and_emul_tests();
#ifndef INK_NVGU_M28_HOST_ONLY
        run_gpu_tests();
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
