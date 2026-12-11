// test_tp2_down_combine_m28.cpp: Tier-0 (host ASan+UBSan) & Tier-1 (Card 0 GPU) 0-ULP bit-exactness,
// negative Plan validation, and kernel resource (0 B private / 0 B spill) verification for
// Mega-Win #60A (src/tp2_down_combine_m28.hpp).
//
// Host-only ASan/UBSan build:
//   g++ -O2 -std=c++20 -DINK_TP2DM_HOST_ONLY -fsanitize=address,undefined -fno-omit-frame-pointer \
//       tools/test_tp2_down_combine_m28.cpp -o /tmp/test_tp2dm_host
// GPU build (FMA and -DINK_NO_FMA):
//   scripts/build.sh test_tp2_down_combine_m28 /mnt/fast-ai/inkling-cache/tmp/test_tp2dm_fma
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh test_tp2_down_combine_m28 /mnt/fast-ai/inkling-cache/tmp/test_tp2dm_nofma

#include "../src/tp2_down_combine_m28.hpp"

#ifndef INK_TP2DM_HOST_ONLY
#include "../src/device.hpp"
#include "../src/tp2_combine_all8.hpp"
#include "../src/xmx_nvfp4_slm.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int MODEL_E = 2304;
constexpr int MODEL_NE = 128;
constexpr int NU = 8;
constexpr size_t GUARD_EL = 256u;
constexpr uint32_t POISON_REF1 = 0x7FC0BEEFu;
constexpr uint32_t POISON_REF2 = 0x7FC0BABEu;
constexpr uint32_t POISON_CAND = 0x7FC0CAFEu;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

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

void fill_nvfp4_tile(std::vector<uint8_t> &tile, const nvsp::Geo &g, uint32_t seed) {
    tile.resize(g.tensor_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile.data() + static_cast<size_t>(e) * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + static_cast<size_t>(b) * static_cast<size_t>(g.steps) * nvsp::TB;
            for (int p = 0; p < g.steps; p += nvsp::TP) {
                uint8_t *pb = wb + static_cast<size_t>(p) * nvsp::TB;
                for (int i = 0; i < 512; ++i) pb[i] = static_cast<uint8_t>(u8d(rng));
                const uint8_t base = static_cast<uint8_t>(0x34u + ((e + b + p) & 0x1Fu));
                const int mode = (e + b + (p / 16)) % 5;
                for (int ln = 0; ln < 16; ++ln) {
                    for (int s = 0; s < 4; ++s) {
                        uint8_t sc = base;
                        if (mode == 1) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x0Fu));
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

void fill_hp(std::vector<uint16_t> &hp, int rows, int nff, size_t hpp, uint32_t seed) {
    hp.assign(3u * hpp, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < nff; ++c) {
            uint16_t a, b, d;
            split3_f32(dist(rng), a, b, d);
            hp[static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = a;
            hp[hpp + static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = b;
            hp[2u * hpp + static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = d;
        }
    }
}

// Host grouping matching moe_route_group / rgo (ascending expert, ascending slots, max 8 per tile for XSmall3S).
struct GroupedHost {
    int ntiles = 0;
    std::vector<int32_t> tile_exp;
    std::vector<int32_t> tile_s0;
    std::vector<int32_t> tile_n;
    std::vector<int32_t> slots;
    std::vector<int32_t> sloc;
};

GroupedHost build_groups_host(const std::vector<int32_t> &ids, int ntok, int ne, int tile_h = 8,
                              const std::vector<uint8_t> *active_mask = nullptr) {
    const int K = ntok * NU;
    GroupedHost g;
    g.sloc.assign(static_cast<size_t>(K), -1);
    g.slots.assign(static_cast<size_t>(K), -1);
    int cur = 0;
    for (int e = 0; e < ne; ++e) {
        std::vector<int> ss;
        for (int s = 0; s < K; ++s) {
            if (active_mask && !(*active_mask)[static_cast<size_t>(s)]) continue;
            if (ids[static_cast<size_t>(s)] == e) ss.push_back(s);
        }
        if (ss.empty()) continue;
        const int cnt = static_cast<int>(ss.size());
        const int nt = (cnt + tile_h - 1) / tile_h;
        const int t0 = g.ntiles;
        for (int ti = 0; ti < nt; ++ti) {
            g.tile_exp.push_back(e);
            g.tile_s0.push_back(cur + ti * tile_h);
            g.tile_n.push_back(std::min(tile_h, cnt - ti * tile_h));
            ++g.ntiles;
        }
        for (int r = 0; r < cnt; ++r) {
            const int s = ss[static_cast<size_t>(r)];
            g.slots[static_cast<size_t>(cur + r)] = s;
            const int tl = t0 + (r / tile_h);
            const int ri = r % tile_h;
            g.sloc[static_cast<size_t>(s)] = (tl << 4) | ri;
        }
        cur += cnt;
    }
    return g;
}

// Negative / fail-closed Plan validation tests (runs on both host-only and GPU builds).
void run_plan_refusal_tests() {
    const int E = 64, nff = 320, ne = 8, ntok = 4;
    const size_t estride = static_cast<size_t>(E / 16) * static_cast<size_t>(nff / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (nvsp::Geo::make(E, nff, ne, estride, geo) != nullptr) throw std::runtime_error("Geo::make failed");
    std::vector<uint8_t> tile, packed(geo.tensor_bytes);
    fill_nvfp4_tile(tile, geo, 777u);
    alignas(64) uint8_t aligned_dummy[64]{};
    (void)aligned_dummy;
    // Allocate 64-byte aligned backing for packed weights
    void *w_raw = nullptr;
    if (posix_memalign(&w_raw, 64, geo.tensor_bytes) != 0) throw std::runtime_error("posix_memalign failed");
    auto *w_buf = static_cast<uint8_t *>(w_raw);
    const nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, tile.data(), w_buf, w_buf);
    if (!cert.ok) {
        std::free(w_raw);
        throw std::runtime_error("pack_tensor_host failed: " + cert.why);
    }
    const nvsp::CertView cv = nvsp::CertView::from(cert);

    const int K = ntok * NU;
    const int hp_rows = K + 8;
    const size_t hpp = static_cast<size_t>(hp_rows) * static_cast<size_t>(nff);
    std::vector<int32_t> ntiles = {4};
    std::vector<int32_t> tile_s0(K, 0);
    std::vector<int32_t> sloc(K, 0);
    std::vector<uint16_t> hp(3u * hpp, 0u);
    std::vector<int32_t> ids(K, 0);
    std::vector<float> wts(K, 0.125f);
    std::vector<float> escale(ne, 1.0f);
    std::vector<float> y_out(static_cast<size_t>(ntok) * static_cast<size_t>(E), 0.0f);

    auto make_good = [&]() {
        tp2dm::Spec s{};
        s.cert = cv;
        s.ntok = ntok;
        s.E = E;
        s.nff = nff;
        s.ne_global = ne;
        s.e_lo = 0;
        s.e_hi = ne;
        s.tiles = K;
        s.mmax = 8;
        s.ntiles = ntiles.data();
        s.ntiles_cap = ntiles.size();
        s.tile_s0 = tile_s0.data();
        s.tile_s0_cap = tile_s0.size();
        s.sloc = sloc.data();
        s.sloc_cap = sloc.size();
        s.Hp = hp.data();
        s.hpp = hpp;
        s.hp_cap = hp.size();
        s.hp_rows = hp_rows;
        s.ids = ids.data();
        s.ids_cap = ids.size();
        s.wts = wts.data();
        s.wts_cap = wts.size();
        s.escale = escale.data();
        s.escale_cap = escale.size();
        s.y_out = y_out.data();
        s.y_out_cap = y_out.size();
        return s;
    };

    // Baseline valid plans must succeed for all 3 arms
    for (int a = 0; a < tp2dm::NUM_ARMS; ++a) {
        (void)tp2dm::Plan::make(make_good(), static_cast<tp2dm::Arm>(a));
    }

    int refusals = 0;
    auto expect_throw = [&](const char *tag, auto mutator, tp2dm::Arm arm = tp2dm::Arm::SEG_PAR_32) {
        tp2dm::Spec s = make_good();
        mutator(s);
        bool threw = false;
        try {
            (void)tp2dm::Plan::make(s, arm);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        if (!threw) {
            std::free(w_raw);
            throw std::runtime_error(std::string("Plan::make failed to reject: ") + tag);
        }
        ++refusals;
    };

    expect_throw("invalid arm", [](tp2dm::Spec &) {}, static_cast<tp2dm::Arm>(99));
    expect_throw("ntok=1", [](tp2dm::Spec &s) { s.ntok = 1; });
    expect_throw("ntok=9", [](tp2dm::Spec &s) { s.ntok = 9; });
    expect_throw("E=16 (<32)", [](tp2dm::Spec &s) { s.E = 16; });
    expect_throw("E not mult 32", [](tp2dm::Spec &s) { s.E = 48; });
    expect_throw("nff=0", [](tp2dm::Spec &s) { s.nff = 0; });
    expect_throw("nff=1152 (>768)", [](tp2dm::Spec &s) { s.nff = 1152; });
    expect_throw("nff=192 (tail_steps=12)", [](tp2dm::Spec &s) { s.nff = 192; });
    expect_throw("empty cert", [](tp2dm::Spec &s) { s.cert = nvsp::CertView{}; });
    expect_throw("bad e_lo/e_hi", [](tp2dm::Spec &s) { s.e_lo = 4; s.e_hi = 4; });
    expect_throw("tiles=0", [](tp2dm::Spec &s) { s.tiles = 0; });
    expect_throw("mmax=0", [](tp2dm::Spec &s) { s.mmax = 0; });
    expect_throw("mmax=17", [](tp2dm::Spec &s) { s.mmax = 17; });
    expect_throw("null ntiles nonzero cap", [](tp2dm::Spec &s) { s.ntiles = nullptr; s.ntiles_cap = 1; });
    expect_throw("short tile_s0_cap", [](tp2dm::Spec &s) { s.tile_s0_cap = static_cast<size_t>(s.tiles - 1); });
    expect_throw("short sloc_cap", [](tp2dm::Spec &s) { s.sloc_cap = 31; });
    expect_throw("short hp_cap", [](tp2dm::Spec &s) { s.hp_cap = 3u * s.hpp - 1u; });
    expect_throw("short ids_cap", [](tp2dm::Spec &s) { s.ids_cap = 31; });
    expect_throw("short wts_cap", [](tp2dm::Spec &s) { s.wts_cap = 31; });
    expect_throw("short escale_cap", [](tp2dm::Spec &s) { s.escale_cap = 7; });
    expect_throw("null escale nonzero cap", [](tp2dm::Spec &s) { s.escale = nullptr; s.escale_cap = 1; });
    expect_throw("short y_out_cap", [](tp2dm::Spec &s) { s.y_out_cap = static_cast<size_t>(s.ntok * s.E - 1); });
    expect_throw("y_out overlaps wts", [&](tp2dm::Spec &s) { s.y_out = wts.data(); s.y_out_cap = wts.size(); s.ntok = 2; s.E = 32; });
    expect_throw("y_out overlaps escale", [&](tp2dm::Spec &s) {
        s.y_out = reinterpret_cast<float *>(w_buf);
    });

    // Also run host_ref::eval on signed-zero, zero-valid-slot, and normal routes under ASan/UBSan
    {
        auto s = make_good();
        std::fill(sloc.begin(), sloc.end(), -1);
        const auto p = tp2dm::Plan::make(s, tp2dm::Arm::SEG_PAR_32);
        std::fill(y_out.begin(), y_out.end(), ffrom(POISON_CAND));
        tp2dm::host_ref::eval(p);
        for (float v : y_out) {
            if (fbits(v) != 0x00000000u) {
                std::free(w_raw);
                throw std::runtime_error("host_ref: zero-valid-slot row did not emit +0.0f");
            }
        }
    }
    // Single valid slot with negative weight on zero Hp -> must emit -0.0f (0x80000000)
    {
        auto s = make_good();
        std::fill(hp.begin(), hp.end(), 0u);
        std::fill(sloc.begin(), sloc.end(), -1);
        sloc[0 * NU + 3] = 0; // token 0 slot 3 valid -> tile 0 row 0 -> hp_row 0
        tile_s0[0] = 0;
        ids[0 * NU + 3] = 2;
        wts[0 * NU + 3] = -0.5f;
        escale[2] = 1.0f;
        const auto p = tp2dm::Plan::make(s, tp2dm::Arm::FULLK_16);
        std::fill(y_out.begin(), y_out.end(), ffrom(POISON_CAND));
        tp2dm::host_ref::eval(p);
        for (int c = 0; c < E; ++c) {
            if (fbits(y_out[static_cast<size_t>(c)]) != 0x80000000u) {
                std::free(w_raw);
                throw std::runtime_error("host_ref: single-slot -0.0f not preserved");
            }
        }
        for (int t = 1; t < ntok; ++t) {
            for (int c = 0; c < E; ++c) {
                if (fbits(y_out[static_cast<size_t>(t * E + c)]) != 0x00000000u) {
                    std::free(w_raw);
                    throw std::runtime_error("host_ref: inactive token did not emit +0.0f");
                }
            }
        }
    }

    std::free(w_raw);
    std::printf("[host] Plan refusal tests: %d/%d PASS; host_ref zero/signed-zero PASS\n", refusals, refusals);
}

#ifndef INK_TP2DM_HOST_ONLY

template <class T>
struct DevBuf {
    Device *dev = nullptr;
    T *ptr = nullptr;
    size_t n = 0;
    bool *skip_free = nullptr;
    DevBuf() = default;
    DevBuf(Device &d, size_t count, bool *sf = nullptr) : dev(&d), n(count), skip_free(sf) {
        ptr = d.alloc_aligned<T>(64u, std::max<size_t>(1u, count));
    }
    ~DevBuf() {
        if (dev && ptr && !(skip_free && *skip_free)) {
            try { dev->release(ptr); } catch (...) {}
        }
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

struct QueueDrainGuard {
    sycl::queue &q;
    bool &skip_free;
    ~QueueDrainGuard() {
        try { q.wait_and_throw(); } catch (...) { skip_free = true; }
    }
};

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n > 0) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n > 0) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}

template <class KN>
void require_zero_priv_spill(Device &d, const char *label) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    bool has_spill_q = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
    if (has_spill_q) {
        spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    }
    const size_t wg_max = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
    std::printf("[resource] %-42s priv=%4zu B  spill=%4zu B  max_wg=%zu%s\n",
                label, priv, spill, wg_max, has_spill_q ? "" : " (NO_SPILL_ASPECT)");
    if (!has_spill_q || priv != 0u || spill != 0u) {
        throw std::runtime_error(std::string("FAIL resource gate for ") + label);
    }
}

enum class RouteKind : int {
    DISTINCT = 0,     // low-overlap random routing
    HEAVY_OVERLAP = 1, // concentrated onto 10 experts -> cnt up to 8 (dpas.8x2/8x4/8x8!)
    DUP_EXPERT = 2,    // duplicate expert IDs within same token + cross-token overlap
    ZERO_AND_NEG0 = 3, // token 0: zero valid slots (+0.0f); token 1: 1 valid slot -> -0.0f; rest active
};

const char *route_name(RouteKind rk) {
    switch (rk) {
    case RouteKind::DISTINCT: return "distinct";
    case RouteKind::HEAVY_OVERLAP: return "heavy_ovlp";
    case RouteKind::DUP_EXPERT: return "dup_expert";
    case RouteKind::ZERO_AND_NEG0: return "zero_neg0";
    }
    return "?";
}

void run_gpu_exactness_suite() {
    const char *cenv = std::getenv("INK_CARD");
    const int card = (cenv && *cenv) ? std::atoi(cenv) : 0;
    Device d(card);
    std::printf("[gpu] card=%d device=%s\n", card, d.dev.get_info<sycl::info::device::name>().c_str());

    // 1. Unconditional fail-hard 0 B private & 0 B spill gate on ALL 8 candidate kernels
    require_zero_priv_spill<tp2dm::XDownCombineM28Seg32K<1, false>>(d, "XDownCombineM28Seg32K<1,false>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Seg32K<2, true>>(d, "XDownCombineM28Seg32K<2,true>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Seg32K<3, true>>(d, "XDownCombineM28Seg32K<3,true>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Full16K<false>>(d, "XDownCombineM28Full16K<false>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Full16K<true>>(d, "XDownCombineM28Full16K<true>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Full32K<1, false>>(d, "XDownCombineM28Full32K<1,false>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Full32K<2, true>>(d, "XDownCombineM28Full32K<2,true>");
    require_zero_priv_spill<tp2dm::XDownCombineM28Full32K<3, true>>(d, "XDownCombineM28Full32K<3,true>");

    const int nffs[] = {256, 320, 576};
    const int ms[] = {2, 3, 4, 5, 6, 7, 8};
    uint64_t global_digest = 14695981039346656037ull;
    int total_checks = 0;

    for (int nff : nffs) {
        const int E = MODEL_E;
        const int ne = MODEL_NE;
        const int nseg = tp2dm::nseg_of(nff);
        const size_t estride = static_cast<size_t>(E / 16) * static_cast<size_t>(nff / 16) * nvsp::TB;
        nvsp::Geo geo{};
        const char *gerr = nvsp::Geo::make(E, nff, ne, estride, geo);
        if (gerr != nullptr) throw std::runtime_error(gerr);

        bool skip_free = false;
        DevBuf<uint8_t> d_W(d, geo.tensor_bytes, &skip_free);
        DevBuf<uint8_t> d_tmp(d, geo.estride, &skip_free);
        const size_t sc_words = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) *
                                static_cast<size_t>(geo.ngroups) + 2u;
        DevBuf<uint32_t> d_scratch(d, sc_words, &skip_free);

        std::vector<uint8_t> h_tile;
        fill_nvfp4_tile(h_tile, geo, 0x13579u + static_cast<uint32_t>(nff));
        upload_sync(d.q, d_W.data(), h_tile.data(), geo.tensor_bytes);

        const nvsp::Cert cert = nvsp::pack_tensor(d.q, d_W.data(), geo, nvsp::Arm::SEP_PACK,
                                                  d_tmp.data(), geo.estride, d_scratch.data(), sc_words);
        if (!cert.ok) throw std::runtime_error("pack_tensor failed: " + cert.why);
        const nvsp::CertView cv = nvsp::CertView::from(cert);

        const int max_K = 8 * NU;
        const int hp_rows = max_K + 8;
        const size_t hpp = static_cast<size_t>(hp_rows) * static_cast<size_t>(nff);
        const size_t s_floats = static_cast<size_t>(max_K) * static_cast<size_t>(nseg) * 8u * static_cast<size_t>(E);
        const size_t yk_floats = static_cast<size_t>(max_K) * static_cast<size_t>(E);
        const size_t yout_floats = static_cast<size_t>(8) * static_cast<size_t>(E);

        DevBuf<uint16_t> d_Hp(d, 3u * hpp, &skip_free);
        DevBuf<int32_t> d_ntiles(d, 1, &skip_free);
        DevBuf<int32_t> d_tile_exp(d, max_K, &skip_free);
        DevBuf<int32_t> d_tile_s0(d, max_K, &skip_free);
        DevBuf<int32_t> d_tile_n(d, max_K, &skip_free);
        DevBuf<int32_t> d_slots(d, max_K, &skip_free);
        DevBuf<int32_t> d_sloc(d, max_K, &skip_free);
        DevBuf<int32_t> d_ids(d, max_K, &skip_free);
        DevBuf<float> d_wts(d, max_K, &skip_free);
        DevBuf<float> d_es(d, ne, &skip_free);
        DevBuf<float> d_S(d, s_floats, &skip_free);
        DevBuf<float> d_yk(d, yk_floats, &skip_free);
        DevBuf<float> d_y_ref1(d, yout_floats + 2u * GUARD_EL, &skip_free);
        DevBuf<float> d_y_ref2(d, yout_floats + 2u * GUARD_EL, &skip_free);
        DevBuf<float> d_y_cand(d, yout_floats + 2u * GUARD_EL, &skip_free);
        QueueDrainGuard drain{d.q, skip_free};

        std::vector<float> h_es(ne);
        {
            std::mt19937 rng(0xBEEFu + static_cast<uint32_t>(nff));
            std::uniform_real_distribution<float> dist(0.25f, 1.75f);
            for (int e = 0; e < ne; ++e) h_es[static_cast<size_t>(e)] = dist(rng);
        }
        upload_sync(d.q, d_es.data(), h_es.data(), ne);

        for (int M : ms) {
            const int K = M * NU;
            for (int rki = 0; rki < 4; ++rki) {
                const auto rk = static_cast<RouteKind>(rki);
                for (int has_es = 0; has_es <= 1; ++has_es) {
                    std::mt19937 rng(0x4242u ^ (static_cast<uint32_t>(nff) << 12) ^
                                     (static_cast<uint32_t>(M) << 6) ^ static_cast<uint32_t>(rki * 2 + has_es));
                    std::vector<uint16_t> h_Hp;
                    fill_hp(h_Hp, hp_rows, nff, hpp, rng());

                    std::vector<int32_t> h_ids(K, 0);
                    std::vector<float> h_wts(K, 0.0f);
                    std::vector<uint8_t> active(K, 1u);
                    std::uniform_real_distribution<float> wdist(-0.5f, 1.0f);

                    if (rk == RouteKind::DISTINCT) {
                        for (int t = 0; t < M; ++t) {
                            std::vector<int> perm(ne);
                            for (int e = 0; e < ne; ++e) perm[e] = e;
                            std::shuffle(perm.begin(), perm.end(), rng);
                            for (int k = 0; k < NU; ++k) {
                                h_ids[static_cast<size_t>(t * NU + k)] = perm[static_cast<size_t>(k)];
                                h_wts[static_cast<size_t>(t * NU + k)] = wdist(rng);
                            }
                        }
                    } else if (rk == RouteKind::HEAVY_OVERLAP) {
                        // Concentrate onto 10 experts -> many tiles with cnt = 2..8
                        for (int t = 0; t < M; ++t) {
                            int pool[10] = {0, 3, 7, 15, 31, 42, 63, 77, 100, 127};
                            std::shuffle(pool, pool + 10, rng);
                            for (int k = 0; k < NU; ++k) {
                                h_ids[static_cast<size_t>(t * NU + k)] = pool[k];
                                h_wts[static_cast<size_t>(t * NU + k)] = wdist(rng);
                            }
                        }
                    } else if (rk == RouteKind::DUP_EXPERT) {
                        // Duplicate experts within the same token (keeping max cnt per expert <= 8 for XSmall3S tile_h=8)
                        std::array<int, MODEL_NE> cnt{};
                        for (int t = 0; t < M; ++t) {
                            const int base_e = (t * 3) % 12;
                            for (int k = 0; k < NU; ++k) {
                                int e = (k < 4) ? base_e : ((base_e + (k % 3) + 1) % 16);
                                while (cnt[static_cast<size_t>(e)] >= 8) e = (e + 1) % ne;
                                ++cnt[static_cast<size_t>(e)];
                                h_ids[static_cast<size_t>(t * NU + k)] = e;
                                h_wts[static_cast<size_t>(t * NU + k)] = wdist(rng);
                            }
                        }
                    } else { // ZERO_AND_NEG0
                        // Token 0: all 8 slots inactive (sloc = -1) -> must produce +0.0f
                        for (int k = 0; k < NU; ++k) {
                            active[static_cast<size_t>(k)] = 0u;
                            h_ids[static_cast<size_t>(k)] = k;
                            h_wts[static_cast<size_t>(k)] = -1.0f;
                        }
                        // Token 1: only slot 5 active, with zero Hp row and negative wt -> must produce -0.0f!
                        for (int k = 0; k < NU; ++k) {
                            active[static_cast<size_t>(NU + k)] = (k == 5) ? 1u : 0u;
                            h_ids[static_cast<size_t>(NU + k)] = 19;
                            h_wts[static_cast<size_t>(NU + k)] = (k == 5) ? -0.75f : 0.5f;
                        }
                        // Remaining tokens active on mixed experts
                        for (int t = 2; t < M; ++t) {
                            for (int k = 0; k < NU; ++k) {
                                h_ids[static_cast<size_t>(t * NU + k)] = (t * 5 + k * 7) % ne;
                                h_wts[static_cast<size_t>(t * NU + k)] = wdist(rng);
                            }
                        }
                    }

                    GroupedHost g = build_groups_host(h_ids, M, ne, 8, &active);
                    if (rk == RouteKind::ZERO_AND_NEG0) {
                        // Zero out the exact Hp row used by token 1 slot 5 so down dot == 0 -> * (-0.75f) == -0.0f!
                        const int loc15 = g.sloc[static_cast<size_t>(NU + 5)];
                        const int hp_r = g.tile_s0[static_cast<size_t>(loc15 >> 4)] + (loc15 & 15);
                        for (int p = 0; p < 3; ++p) {
                            for (int c = 0; c < nff; ++c) {
                                h_Hp[static_cast<size_t>(p) * hpp + static_cast<size_t>(hp_r) * static_cast<size_t>(nff) +
                                     static_cast<size_t>(c)] = 0u;
                            }
                        }
                    }

                    const int32_t nt = g.ntiles;
                    std::vector<int32_t> h_texp(max_K, 0), h_ts0(max_K, 0), h_tn(max_K, 0);
                    for (int ti = 0; ti < nt; ++ti) {
                        h_texp[static_cast<size_t>(ti)] = g.tile_exp[static_cast<size_t>(ti)];
                        h_ts0[static_cast<size_t>(ti)] = g.tile_s0[static_cast<size_t>(ti)];
                        h_tn[static_cast<size_t>(ti)] = g.tile_n[static_cast<size_t>(ti)];
                    }

                    upload_sync(d.q, d_Hp.data(), h_Hp.data(), 3u * hpp);
                    upload_sync(d.q, d_ntiles.data(), &nt, 1);
                    upload_sync(d.q, d_tile_exp.data(), h_texp.data(), max_K);
                    upload_sync(d.q, d_tile_s0.data(), h_ts0.data(), max_K);
                    upload_sync(d.q, d_tile_n.data(), h_tn.data(), max_K);
                    upload_sync(d.q, d_slots.data(), g.slots.data(), K);
                    upload_sync(d.q, d_sloc.data(), g.sloc.data(), K);
                    upload_sync(d.q, d_ids.data(), h_ids.data(), K);
                    upload_sync(d.q, d_wts.data(), h_wts.data(), K);

                    const size_t n_out = static_cast<size_t>(M) * static_cast<size_t>(E);
                    std::vector<float> h_poison1(yout_floats + 2u * GUARD_EL, ffrom(POISON_REF1));
                    std::vector<float> h_poison2(yout_floats + 2u * GUARD_EL, ffrom(POISON_REF2));
                    upload_sync(d.q, d_y_ref1.data(), h_poison1.data(), h_poison1.size());
                    upload_sync(d.q, d_y_ref2.data(), h_poison2.data(), h_poison2.size());

                    // Incumbent A: XSmall3S<1, SEP_PACK> + TP2CombineAll8SegK<NSEG, SG_BCAST>
                    {
                        nvsp::Small3ViewArgs sa{};
                        sa.cert = cv;
                        sa.mode = 1;
                        sa.cols = nff;
                        sa.nff = nff;
                        sa.ncol = E;
                        sa.nrb = E / 32;
                        sa.tiles = K;
                        sa.g = {d_ntiles.data(), d_tile_exp.data(), d_tile_s0.data(), d_tile_n.data(),
                                static_cast<size_t>(max_K)};
                        sa.P = d_Hp.data();
                        sa.pp = hpp;
                        sa.p_cap = 3u * hpp;
                        sa.p_rows = hp_rows;
                        sa.one = false;
                        sa.S = d_S.data();
                        sa.s_cap = s_floats;
                        nvsp::launch_small3<nvsp::Arm::SEP_PACK, 1>(d.q, nvsp::Small3Plan::make(sa));

                        tp2c8::Spec cs{};
                        cs.segmented = true;
                        cs.y_src = d_S.data();
                        cs.y_src_cap = s_floats;
                        cs.sloc = d_sloc.data();
                        cs.sloc_cap = static_cast<size_t>(K);
                        cs.ids = d_ids.data();
                        cs.ids_cap = static_cast<size_t>(K);
                        cs.wts = d_wts.data();
                        cs.wts_cap = static_cast<size_t>(K);
                        cs.escale = has_es ? d_es.data() : nullptr;
                        cs.escale_cap = has_es ? static_cast<size_t>(ne) : 0u;
                        cs.y_out = d_y_ref1.data() + GUARD_EL;
                        cs.y_out_cap = n_out;
                        cs.ntok = M;
                        cs.E = E;
                        cs.tiles = K;
                        cs.nseg = nseg;
                        cs.mmax = 8;
                        tp2c8::detail::launch_arm<tp2c8::Arm::SG_BCAST>(d.q, tp2c8::Plan::make(cs, tp2c8::Arm::SG_BCAST),
                                                                        nullptr);
                        d.q.wait_and_throw();
                    }

                    // Incumbent B: XSmall3SlmDn<NSEG> + TP2CombineAll8FlatK<SG_BCAST>
                    {
                        nvsp::Small3SlmDnViewArgs da{};
                        da.cert = cv;
                        da.cols = nff;
                        da.E = E;
                        da.tiles = K;
                        da.g = {d_ntiles.data(), d_tile_exp.data(), d_tile_s0.data(), d_tile_n.data(),
                                static_cast<size_t>(max_K)};
                        da.slots = d_slots.data();
                        da.slots_cap = static_cast<size_t>(K);
                        da.P = d_Hp.data();
                        da.pp = hpp;
                        da.p_cap = 3u * hpp;
                        da.p_rows = hp_rows;
                        da.one = false;
                        da.Y = d_yk.data();
                        da.ldy = E;
                        da.y_rows = K;
                        da.y_cap = yk_floats;
                        nvsp::launch_small3_slm_dn(d.q, nvsp::Small3SlmDnPlan::make(da));

                        tp2c8::Spec cs{};
                        cs.segmented = false;
                        cs.y_src = d_yk.data();
                        cs.y_src_cap = yk_floats;
                        cs.sloc = d_sloc.data();
                        cs.sloc_cap = static_cast<size_t>(K);
                        cs.ids = d_ids.data();
                        cs.ids_cap = static_cast<size_t>(K);
                        cs.wts = d_wts.data();
                        cs.wts_cap = static_cast<size_t>(K);
                        cs.escale = has_es ? d_es.data() : nullptr;
                        cs.escale_cap = has_es ? static_cast<size_t>(ne) : 0u;
                        cs.y_out = d_y_ref2.data() + GUARD_EL;
                        cs.y_out_cap = n_out;
                        cs.ntok = M;
                        cs.E = E;
                        tp2c8::detail::launch_arm<tp2c8::Arm::SG_BCAST>(d.q, tp2c8::Plan::make(cs, tp2c8::Arm::SG_BCAST),
                                                                        nullptr);
                        d.q.wait_and_throw();
                    }

                    std::vector<float> h_ref1(yout_floats + 2u * GUARD_EL);
                    std::vector<float> h_ref2(yout_floats + 2u * GUARD_EL);
                    download_sync(d.q, h_ref1.data(), d_y_ref1.data(), h_ref1.size());
                    download_sync(d.q, h_ref2.data(), d_y_ref2.data(), h_ref2.size());

                    // Verify Incumbent A == Incumbent B bit-for-bit first
                    for (size_t i = 0; i < n_out; ++i) {
                        if (fbits(h_ref1[GUARD_EL + i]) != fbits(h_ref2[GUARD_EL + i])) {
                            throw std::runtime_error("Incumbent A vs B mismatch at nff=" + std::to_string(nff) +
                                                     " M=" + std::to_string(M) + " route=" + route_name(rk));
                        }
                    }

                    // Verify zero_neg0 expected literal bits on incumbent too
                    if (rk == RouteKind::ZERO_AND_NEG0) {
                        for (int c = 0; c < E; ++c) {
                            if (fbits(h_ref1[GUARD_EL + static_cast<size_t>(c)]) != 0x00000000u)
                                throw std::runtime_error("Incumbent token 0 not +0.0f");
                            if (fbits(h_ref1[GUARD_EL + static_cast<size_t>(E + c)]) != 0x80000000u)
                                throw std::runtime_error("Incumbent token 1 not -0.0f");
                        }
                    }

                    // Test ALL 3 candidate arms against Ref1 (and guards)
                    for (int a = 0; a < tp2dm::NUM_ARMS; ++a) {
                        const auto arm = static_cast<tp2dm::Arm>(a);
                        std::vector<float> h_pc(yout_floats + 2u * GUARD_EL, ffrom(POISON_CAND));
                        upload_sync(d.q, d_y_cand.data(), h_pc.data(), h_pc.size());

                        tp2dm::Spec sp{};
                        sp.cert = cv;
                        sp.ntok = M;
                        sp.E = E;
                        sp.nff = nff;
                        sp.ne_global = ne;
                        sp.e_lo = 0;
                        sp.e_hi = ne;
                        sp.tiles = K;
                        sp.mmax = 8;
                        sp.ntiles = d_ntiles.data();
                        sp.ntiles_cap = 1u;
                        sp.tile_s0 = d_tile_s0.data();
                        sp.tile_s0_cap = static_cast<size_t>(max_K);
                        sp.sloc = d_sloc.data();
                        sp.sloc_cap = static_cast<size_t>(K);
                        sp.Hp = d_Hp.data();
                        sp.hpp = hpp;
                        sp.hp_cap = 3u * hpp;
                        sp.hp_rows = hp_rows;
                        sp.ids = d_ids.data();
                        sp.ids_cap = static_cast<size_t>(K);
                        sp.wts = d_wts.data();
                        sp.wts_cap = static_cast<size_t>(K);
                        sp.escale = has_es ? d_es.data() : nullptr;
                        sp.escale_cap = has_es ? static_cast<size_t>(ne) : 0u;
                        sp.y_out = d_y_cand.data() + GUARD_EL;
                        sp.y_out_cap = n_out;
                        tp2dm::launch(d.q, tp2dm::Plan::make(sp, arm));
                        d.q.wait_and_throw();

                        std::vector<float> h_cand(yout_floats + 2u * GUARD_EL);
                        download_sync(d.q, h_cand.data(), d_y_cand.data(), h_cand.size());

                        // Guard checks
                        for (size_t gi = 0; gi < GUARD_EL; ++gi) {
                            if (fbits(h_cand[gi]) != POISON_CAND)
                                throw std::runtime_error(std::string("Leading guard corrupted for ") + tp2dm::arm_name(arm));
                        }
                        for (size_t gi = GUARD_EL + n_out; gi < h_cand.size(); ++gi) {
                            if (fbits(h_cand[gi]) != POISON_CAND)
                                throw std::runtime_error(std::string("Trailing guard corrupted for ") + tp2dm::arm_name(arm));
                        }

                        // 0-ULP bit-exact check
                        size_t diffs = 0;
                        for (size_t i = 0; i < n_out; ++i) {
                            const uint32_t rb = fbits(h_ref1[GUARD_EL + i]);
                            const uint32_t cb = fbits(h_cand[GUARD_EL + i]);
                            if (rb != cb) {
                                if (diffs < 4) {
                                    std::fprintf(stderr,
                                                 "MISMATCH arm=%s nff=%d M=%d route=%s es=%d idx=%zu ref=0x%08x (%.6g) cand=0x%08x (%.6g)\n",
                                                 tp2dm::arm_name(arm), nff, M, route_name(rk), has_es, i,
                                                 rb, h_ref1[GUARD_EL + i], cb, h_cand[GUARD_EL + i]);
                                }
                                ++diffs;
                            }
                        }
                        if (diffs > 0) {
                            throw std::runtime_error("0-ULP MISMATCH count=" + std::to_string(diffs));
                        }
                        if (a == 0) {
                            global_digest = fnv1a_u64(h_cand.data() + GUARD_EL, n_out * sizeof(float), global_digest);
                        }
                        ++total_checks;
                    }
                }
            }
        }
        std::printf("[gpu] nff=%3d (NSEG=%d): M=2..8 x 4 routes x es={0,1} x 3 arms = 0-ULP PASS\n", nff, nseg);
    }

    std::printf("[PASS] ALL %d GPU checks 0-ULP BIT-EXACT (0 diffs, 0 guard faults, 0 B priv, 0 B spill) digest=0x%016llx%s\n",
                total_checks, static_cast<unsigned long long>(global_digest),
#ifdef INK_NO_FMA
                " [NO_FMA]"
#else
                " [FMA]"
#endif
    );
}
#endif

} // namespace

int main() {
    try {
        run_plan_refusal_tests();
#ifndef INK_TP2DM_HOST_ONLY
        run_gpu_exactness_suite();
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
