// test_tp_down_combine.cpp: Tier-0 host ASan+UBSan verification for Win #55B (src/tp_down_combine.hpp).
// Verifies:
//   1. Immutable fail-closed Nvfp4Plan & XqPlan validation (bounds, alignment, overflow, overlap, hostile args).
//   2. Exact 0-ULP combine_slots_f32 across 0..8 active slots, -0.0f preservation on 1-active, +0.0f on 0-active,
//      escale on/off, hostile out-of-range ids & sloc, and FMA vs -DINK_NO_FMA parity.
//   3. Full NVFP4 SEP_PACK host packer + eval_nvfp4_host vs unfused 2-stage (slot_partials + TP2LocalCombineFlatK)
//      across nff in {256, 320, 576, 1152} (both ALLOW_NS4=false & ALLOW_NS4=true), n_ff-split (sloc=nullptr) &
//      expert-split (compacted sloc != nullptr), with distinct ref/got poisons and leading/trailing guards.

#define INK_TPDC_HOST_ONLY 1
#include "../src/tp_down_combine.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ink;

namespace {

constexpr size_t GUARD = 64u;
constexpr uint32_t POISON_A = 0x7FC0BEEFu;
constexpr uint32_t POISON_B = 0x7FC0CAFEu;

int g_pass = 0, g_fail = 0;

void check(bool ok, const char *msg) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void expect_throw(const std::function<void()> &fn, const char *msg) {
    try {
        fn();
        check(false, msg);
    } catch (const std::invalid_argument &) {
        check(true, msg);
    } catch (...) {
        check(false, msg);
    }
}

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

template <class T, size_t Align = 64u>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t n = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t count, T init = T{}) : n(count) {
        const size_t bytes = std::max<size_t>(Align, ((count * sizeof(T) + Align - 1u) / Align) * Align);
        ptr = static_cast<T *>(std::aligned_alloc(Align, bytes));
        if (!ptr) throw std::bad_alloc();
        for (size_t i = 0; i < count; ++i) ptr[i] = init;
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
    T &operator[](size_t i) noexcept { return ptr[i]; }
    const T &operator[](size_t i) const noexcept { return ptr[i]; }
};

struct GuardedF32 {
    AlignedBuf<float> buf;
    size_t live = 0;
    uint32_t poison = POISON_A;

    GuardedF32(size_t n, uint32_t p) : buf(GUARD + n + GUARD, ffrom(p)), live(n), poison(p) {}
    float *data() noexcept { return buf.data() + GUARD; }
    const float *data() const noexcept { return buf.data() + GUARD; }
    int check_guards() const noexcept {
        int err = 0;
        for (size_t i = 0; i < GUARD; ++i) {
            err += (fbits(buf[i]) != poison);
            err += (fbits(buf[GUARD + live + i]) != poison);
        }
        return err;
    }
};

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = fbits(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void split3_f32_host(float x, uint16_t &a, uint16_t &b, uint16_t &d) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - tpdc::host_ref::bf16_to_f32(a);
    b = f32_to_bf16_rne(r1);
    const float r2 = r1 - tpdc::host_ref::bf16_to_f32(b);
    d = f32_to_bf16_rne(r2);
}

// Fill tile-layout NVFP4 tensor with realistic UE4M3 scales (including 0x7F/0xFF/subnormals/zero-width/mixed-width groups)
void fill_nvfp4_tile(uint8_t *tile, const nvsp::Geo &g, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile + (size_t)e * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + (size_t)b * (size_t)g.steps * nvsp::TB;
            for (int p = 0; p < g.steps; p += nvsp::TP) {
                uint8_t *pb = wb + (size_t)p * nvsp::TB;
                for (int i = 0; i < 512; ++i) pb[i] = static_cast<uint8_t>(u8d(rng));
                const uint8_t base = static_cast<uint8_t>(0x30u + ((e + b + p) & 0x1Fu));
                const int mode = (e + b + (p / 16)) % 5;
                for (int ln = 0; ln < 16; ++ln) {
                    for (int s = 0; s < 4; ++s) {
                        uint8_t sc = base;
                        if (mode == 1) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x0Fu));      // w=4
                        else if (mode == 2) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x1Fu)); // w=5/6
                        else if (mode == 3) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x3Fu)); // w=6
                        else if (mode == 4) {
                            // Occasional 0x7F (special zero in DecPP) & 0xFF (240*2^15) + subnormal scales
                            const uint32_t r = u8d(rng);
                            if (r == 0u) sc = 0x7Fu;
                            else if (r == 1u) sc = 0xFFu;
                            else if (r < 8u) sc = static_cast<uint8_t>(r);
                            else sc = static_cast<uint8_t>(base + (r & 0x1Fu));
                        }
                        pb[512 + 4 * ln + s] = sc;
                    }
                }
            }
        }
    }
}

void test_combine_edge_cases(uint64_t &digest) {
    // 1. 0 active slots -> +0.0f (0x00000000u)
    {
        float yv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        float wts[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        int32_t ids[8] = {64, 65, 66, 67, 68, 69, 70, 71};
        const float r = tpdc::combine_slots_f32(yv, ids, nullptr, wts, nullptr, 0, 64, 8);
        check(fbits(r) == 0x00000000u, "combine 0 active slots -> +0.0f");
        digest = fnv1a_u64(&r, sizeof(r), digest);
    }
    // 2. 1 active slot with -0.0f -> MUST preserve -0.0f (0x80000000u), NOT +0.0f!
    {
        float yv[8] = {0, 0, -0.0f, 0, 0, 0, 0, 0};
        float wts[8] = {1, 1, 1.0f, 1, 1, 1, 1, 1};
        int32_t ids[8] = {10, 11, 70, 12, 13, 14, 15, 16};
        int32_t sloc[8] = {-1, -1, 0 << 4, -1, -1, -1, -1, -1};
        const float r = tpdc::combine_slots_f32(yv, ids, sloc, wts, nullptr, 64, 128, 8);
        check(fbits(r) == 0x80000000u, "combine 1 active slot preserves -0.0f");
        digest = fnv1a_u64(&r, sizeof(r), digest);
    }
    // 3. 2 active slots both -0.0f -> -0.0f + -0.0f == -0.0f
    {
        float yv[8] = {-0.0f, 0, -0.0f, 0, 0, 0, 0, 0};
        float wts[8] = {1.0f, 1, 1.0f, 1, 1, 1, 1, 1};
        int32_t ids[8] = {0, 100, 1, 100, 100, 100, 100, 100};
        const float r = tpdc::combine_slots_f32(yv, ids, nullptr, wts, nullptr, 0, 64, 8);
        check(fbits(r) == 0x80000000u, "combine 2 active -0.0f slots -> -0.0f");
        digest = fnv1a_u64(&r, sizeof(r), digest);
    }
    // 4. Hostile out-of-range ids (-1, 128, 999, INT_MAX), malformed low-bit sloc (1, (2<<4)|3),
    //    and oversized positive sloc (hp_rows << 4) are all rejected cleanly!
    {
        float yv[8] = {2.0f, 3.0f, 5.0f, 7.0f, 11.0f, 13.0f, 17.0f, 19.0f};
        float wts[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        int32_t ids[8] = {-1, 128, 5, 999, 6, 4, 7, 3};
        // slot 0: id=-1 (bad), slot 1: id=128 (bad), slot 2: valid (row 2), slot 3: id=999 (bad),
        // slot 4: sloc=8<<4 (rj=8 >= hp_rows=8 -> bad), slot 5: sloc=1 (low nibble != 0 -> bad!),
        // slot 6: valid (row 3), slot 7: sloc=(1<<4)|5 (low nibble != 0 -> bad!)
        int32_t sloc[8] = {0, 16, 2 << 4, 48, 8 << 4, 1, 3 << 4, (1 << 4) | 5};
        float es[128];
        for (int i = 0; i < 128; ++i) es[i] = 0.5f;
        // Independently computed expected: only slot 2 (5 * 0.5 = 2.5) + slot 6 (17 * 0.5 = 8.5) = 11.0f
        const float r = tpdc::combine_slots_f32(yv, ids, sloc, wts, es, 0, 128, 8);
        check(fbits(r) == fbits(11.0f), "combine rejects hostile ids, low-bit sloc=1, and oversized sloc");
        digest = fnv1a_u64(&r, sizeof(r), digest);
    }
    // 5. All slots rejected by malformed low-bit sloc=1 -> literal +0.0f (0x00000000u)
    {
        float yv[8] = {-1, -2, -3, -4, -5, -6, -7, -8};
        float wts[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        int32_t ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t sloc[8] = {1, 2, 3, 17, 33, 49, 65, 81};
        const float r = tpdc::combine_slots_f32(yv, ids, sloc, wts, nullptr, 0, 128, 8);
        check(fbits(r) == 0x00000000u, "combine all malformed low-bit sloc -> literal +0.0f");
        digest = fnv1a_u64(&r, sizeof(r), digest);
    }
}

void test_nvfp4_fused_vs_unfused(uint64_t &digest) {
    constexpr int E = 64;
    constexpr int NE_G = 16;
    const int nffs[] = {256, 320, 576, 1152};
    struct SplitCase {
        int e_lo, e_hi;
        bool use_sloc;
        bool use_escale;
        int n_active_hint; // -1 = all active, 0 = none active, 1 = single active, 3 = partial
    };
    const SplitCase cases[] = {
        {0, NE_G, false, true, -1},   // n_ff-split with escale
        {0, NE_G, false, false, -1},  // n_ff-split without escale
        {0, 8, true, true, 3},        // expert-split [0, 8) partial
        {8, NE_G, true, true, 1},     // expert-split [8, 16) single active
        {8, NE_G, true, false, 0},    // expert-split [8, 16) zero active -> literal +0.0f
        {4, 12, true, true, 8},       // expert-split [4, 12) all 8 active (with duplicate experts)
        {0, NE_G, true, true, 9},     // hostile metadata (low-bit sloc=1, oversized sloc, ids=-1/128/999)
        {8, NE_G, true, false, 10},   // 1 active slot producing literal -0.0f (0x80000000u)
    };

    int pass = 0;
    for (int nff : nffs) {
        for (const auto &sc : cases) {
            const int ne_loc = sc.e_hi - sc.e_lo;
            const size_t estride = (size_t)(E / 16) * (size_t)(nff / 16) * nvsp::TB;
            nvsp::Geo geo{};
            const char *gerr = nvsp::Geo::make(E, nff, ne_loc, estride, geo);
            check(gerr == nullptr, "nvsp::Geo::make valid");
            if (gerr) continue;

            AlignedBuf<uint8_t> tile(geo.tensor_bytes), packed(geo.tensor_bytes);
            fill_nvfp4_tile(tile.data(), geo, 0x55B000u + (uint32_t)(nff * 17 + pass));
            nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, tile.data(), packed.data(), packed.data());
            check(cert.ok && cert.arm == nvsp::Arm::SEP_PACK, "nvsp::pack_tensor_host SEP_PACK certified");
            if (!cert.ok) continue;
            nvsp::CertView cv = nvsp::CertView::from(cert);

            constexpr int HP_ROWS = 12;
            const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
            AlignedBuf<uint16_t> Hp(3u * hpp, 0u);
            std::mt19937 rng(0x55B100u + (uint32_t)(nff * 31 + pass));
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            for (int r = 0; r < HP_ROWS; ++r) {
                for (int c = 0; c < nff; ++c) {
                    uint16_t a, b, d;
                    split3_f32_host(dist(rng), a, b, d);
                    Hp[(size_t)r * (size_t)nff + (size_t)c] = a;
                    Hp[hpp + (size_t)r * (size_t)nff + (size_t)c] = b;
                    Hp[2u * hpp + (size_t)r * (size_t)nff + (size_t)c] = d;
                }
            }

            AlignedBuf<int32_t> ids(tpdc::NU, 0), sloc(tpdc::NU, -1);
            AlignedBuf<float> wts(tpdc::NU, 0.0f), escale(NE_G, 1.0f);
            for (int i = 0; i < NE_G; ++i) escale[i] = 0.5f + 0.05f * (float)i;
            for (int k = 0; k < tpdc::NU; ++k) wts[k] = 0.05f + 0.03f * (float)(k + 1);

            if (sc.n_active_hint == -1) {
                for (int k = 0; k < tpdc::NU; ++k) ids[k] = (k * 3 + pass) % NE_G;
            } else if (sc.n_active_hint == 0) {
                for (int k = 0; k < tpdc::NU; ++k) ids[k] = (sc.e_lo > 0) ? (k % sc.e_lo) : (sc.e_hi + k) % NE_G;
            } else if (sc.n_active_hint == 1) {
                for (int k = 0; k < tpdc::NU; ++k) ids[k] = 0;
                ids[5] = sc.e_lo + (pass % ne_loc);
            } else if (sc.n_active_hint == 3) {
                for (int k = 0; k < tpdc::NU; ++k) ids[k] = sc.e_hi + (k % (NE_G - sc.e_hi));
                ids[1] = sc.e_lo;
                ids[4] = sc.e_lo + 1;
                ids[7] = sc.e_lo + 2;
            } else if (sc.n_active_hint == 9) {
                // Hostile metadata: invalid ids (-1, 128, 999), malformed low-bit sloc (1, (2<<4)|3), oversized sloc
                ids[0] = -1;       sloc[0] = 0 << 4;
                ids[1] = 128;      sloc[1] = 1 << 4;
                ids[2] = 3;        sloc[2] = 1;                  // malformed low nibble -> MUST skip!
                ids[3] = 4;        sloc[3] = 2 << 4;             // VALID
                ids[4] = 999;      sloc[4] = 3 << 4;
                ids[5] = 5;        sloc[5] = HP_ROWS << 4;       // oversized hp_row -> MUST skip!
                ids[6] = 6;        sloc[6] = (4 << 4) | 3;       // malformed low nibble -> MUST skip!
                ids[7] = 7;        sloc[7] = 5 << 4;             // VALID
            } else if (sc.n_active_hint == 10) {
                // Single active slot with zeroed Hp and negative weight -> literal -0.0f (0x80000000u)
                for (size_t i = 0; i < Hp.size(); ++i) Hp[i] = 0u;
                for (int k = 0; k < tpdc::NU; ++k) { ids[k] = 0; sloc[k] = -1; }
                ids[4] = sc.e_lo + 1;
                sloc[4] = 0 << 4;
                wts[4] = -0.25f;
            } else {
                for (int k = 0; k < tpdc::NU; ++k) ids[k] = sc.e_lo + (k % 3); // duplicates
            }

            if (sc.n_active_hint != 9 && sc.n_active_hint != 10) {
                int next_row = 0;
                for (int k = 0; k < tpdc::NU; ++k) {
                    if (ids[k] >= sc.e_lo && ids[k] < sc.e_hi) {
                        sloc[k] = (next_row << 4);
                        ++next_row;
                    } else {
                        sloc[k] = -1;
                    }
                }
            }

            const uint32_t pa = (pass & 1) ? POISON_B : POISON_A;
            const uint32_t pb = (pass & 1) ? POISON_A : POISON_B;
            ++pass;

            GuardedF32 y_ref(E, pa), y_got(E, pb);

            // Independently sanitized unfused reference (does NOT call combine_slots_f32!)
            std::vector<float> y_slots((size_t)tpdc::NU * (size_t)E, ffrom(pa));
            bool slot_valid[tpdc::NU]{};
            for (int k = 0; k < tpdc::NU; ++k) {
                const int e = ids[k];
                const int loc = sc.use_sloc ? sloc[k] : (k << 4);
                const bool ok = (loc >= 0 && (loc & 15) == 0 && (loc >> 4) < HP_ROWS && e >= sc.e_lo && e < sc.e_hi);
                slot_valid[k] = ok;
                if (!ok) continue;
                const int hp_row = loc >> 4;
                const int e_loc = e - sc.e_lo;
                const uint8_t *We = packed.data() + (size_t)e_loc * geo.estride;
                const uint16_t *pa_ptr = Hp.data() + (size_t)hp_row * (size_t)nff;
                tpdc::host_ref::HostX1T<true> o{};
                for (int b = 0; b < E / 16; ++b) {
                    const auto res = nvsp::xfull_pack(
                        o, We + (size_t)b * (size_t)geo.steps * nvsp::CSB,
                        We + geo.desc_off + (size_t)b * (size_t)geo.ngroups * 4u,
                        We + geo.pay_off, geo.pay_cap, geo.steps, geo.ngroups, pa_ptr, hpp);
                    for (int ln = 0; ln < 16; ++ln) y_slots[(size_t)k * (size_t)E + (size_t)b * 16u + (size_t)ln] = res[ln];
                }
            }
            for (int c = 0; c < E; ++c) {
                float acc = 0.0f;
                bool any = false;
                for (int k = 0; k < tpdc::NU; ++k) {
                    if (!slot_valid[k]) continue;
                    float v = y_slots[(size_t)k * (size_t)E + (size_t)c];
                    if (sc.use_escale) v = v * escale[ids[k]];
                    v = v * wts[k];
                    acc = any ? (acc + v) : v;
                    any = true;
                }
                y_ref.data()[c] = acc;
            }

            // Fused candidate via Nvfp4Plan + eval_nvfp4_host
            tpdc::Nvfp4Spec sp{};
            sp.cert = cv;
            sp.E = E; sp.nff = nff; sp.ne_global = NE_G; sp.e_lo = sc.e_lo; sp.e_hi = sc.e_hi;
            sp.Hp = Hp.data(); sp.hpp = hpp; sp.hp_cap = Hp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = ids.data(); sp.ids_cap = ids.size();
            sp.sloc = sc.use_sloc ? sloc.data() : nullptr;
            sp.sloc_cap = sc.use_sloc ? sloc.size() : 0u;
            sp.wts = wts.data(); sp.wts_cap = wts.size();
            sp.escale = sc.use_escale ? escale.data() : nullptr;
            sp.escale_cap = sc.use_escale ? escale.size() : 0u;
            sp.y_out = y_got.data(); sp.y_out_cap = (size_t)E;

            const tpdc::Nvfp4Plan pl = tpdc::Nvfp4Plan::make(sp);
            check(pl.needs_ns4() == ((nff % 128) != 0), "Nvfp4Plan::needs_ns4 exact");
            tpdc::host_ref::eval_nvfp4_host(pl);

            int diffs = 0, psurv = 0;
            for (int c = 0; c < E; ++c) {
                const uint32_t br = fbits(y_ref.data()[c]), bg = fbits(y_got.data()[c]);
                diffs += (br != bg);
                psurv += (br == pa) + (bg == pb);
            }
            const int guard_err = y_ref.check_guards() + y_got.check_guards();
            check(diffs == 0 && psurv == 0 && guard_err == 0, "NVFP4 fused == unfused 0-ULP + guards");
            if (sc.n_active_hint == 0) {
                int zerr = 0;
                for (int c = 0; c < E; ++c) zerr += (fbits(y_got.data()[c]) != 0x00000000u);
                check(zerr == 0, "NVFP4 0-active produces literal +0.0f (0x00000000)");
            } else if (sc.n_active_hint == 10) {
                int nzerr = 0;
                for (int c = 0; c < E; ++c) nzerr += (fbits(y_got.data()[c]) != 0x80000000u);
                check(nzerr == 0, "NVFP4 1-active negative zero produces literal -0.0f (0x80000000)");
            }
            digest = fnv1a_u64(y_got.data(), (size_t)E * sizeof(float), digest);
        }
    }
}

void test_plan_validation() {
    constexpr int E = 64, NFF = 320, NE = 16;
    const size_t estride = (size_t)(E / 16) * (size_t)(NFF / 16) * nvsp::TB;
    nvsp::Geo geo{};
    check(nvsp::Geo::make(E, NFF, NE, estride, geo) == nullptr, "val Geo::make");
    AlignedBuf<uint8_t> tile(geo.tensor_bytes, 0u), packed(geo.tensor_bytes, 0u);
    nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, tile.data(), packed.data(), packed.data());
    nvsp::CertView cv = nvsp::CertView::from(cert);

    const size_t hpp = 8u * (size_t)NFF;
    AlignedBuf<uint16_t> Hp(3u * hpp, 0u);
    AlignedBuf<int32_t> ids(8u, 0), sloc(8u, 0);
    AlignedBuf<float> wts(8u, 1.0f), esc(NE, 1.0f), yout(E, 0.0f);

    auto base_nv = [&]() {
        tpdc::Nvfp4Spec s{};
        s.cert = cv; s.E = E; s.nff = NFF; s.ne_global = NE; s.e_lo = 0; s.e_hi = NE;
        s.Hp = Hp.data(); s.hpp = hpp; s.hp_cap = Hp.size(); s.hp_rows = 8;
        s.ids = ids.data(); s.ids_cap = 8;
        s.wts = wts.data(); s.wts_cap = 8;
        s.escale = esc.data(); s.escale_cap = NE;
        s.y_out = yout.data(); s.y_out_cap = E;
        return s;
    };
    check(tpdc::Nvfp4Plan::make(base_nv()).nwg() == E / 16, "Nvfp4Plan valid base");

    // Negative Nvfp4Plan checks
    expect_throw([&] { auto s = base_nv(); s.E = 48 + 4; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 bad E%16");
    expect_throw([&] { auto s = base_nv(); s.nff = 300; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 bad nff%64");
    expect_throw([&] { auto s = base_nv(); s.e_lo = 8; s.e_hi = 8; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 empty [e_lo,e_hi)");
    expect_throw([&] { auto s = base_nv(); s.e_hi = NE - 1; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 cert ne mismatch");
    expect_throw([&] { auto s = base_nv(); s.cert = nvsp::CertView{}; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 empty cert");
    expect_throw([&] { auto s = base_nv(); s.hp_rows = 7; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 hp_rows < 8");
    expect_throw([&] { auto s = base_nv(); s.hp_cap = 3u * hpp - 1u; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 hp_cap short");
    expect_throw([&] { auto s = base_nv(); s.sloc = nullptr; s.sloc_cap = 8; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 null sloc nonzero cap");
    expect_throw([&] { auto s = base_nv(); s.sloc = sloc.data(); s.sloc_cap = 7; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 sloc_cap < 8");
    expect_throw([&] { auto s = base_nv(); s.escale_cap = NE - 1; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 escale_cap < ne_global");
    expect_throw([&] { auto s = base_nv(); s.y_out_cap = E - 1; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 y_out_cap < E");
    expect_throw([&] { auto s = base_nv(); s.y_out = wts.data(); s.y_out_cap = E; (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 y_out overlaps wts");
    expect_throw([&] { auto s = base_nv(); s.y_out = reinterpret_cast<float *>(packed.data()); (void)tpdc::Nvfp4Plan::make(s); }, "Nvfp4 y_out overlaps W");

    // XqPlan validation (both Q5_0 & IQ4_NL)
    const size_t xq_es = (size_t)(E / 16) * xqdt::rb16_bytes(xqdt::F_Q5_0, NFF);
    AlignedBuf<uint8_t> Wq((size_t)NE * xq_es, 0u);
    auto base_xq = [&]() {
        tpdc::XqSpec s{};
        s.fmt = xqdt::F_Q5_0; s.E = E; s.nff = NFF; s.ne_global = NE; s.e_lo = 0; s.e_hi = NE;
        s.W = Wq.data(); s.estride = xq_es; s.w_bytes = Wq.size();
        s.Hp = Hp.data(); s.hpp = hpp; s.hp_cap = Hp.size(); s.hp_rows = 8;
        s.ids = ids.data(); s.ids_cap = 8;
        s.wts = wts.data(); s.wts_cap = 8;
        s.escale = esc.data(); s.escale_cap = NE;
        s.y_out = yout.data(); s.y_out_cap = E;
        return s;
    };
    check(tpdc::XqPlan::make(base_xq()).nwg() == E / 16, "XqPlan valid Q5_0");
    {
        auto s = base_xq();
        s.fmt = xqdt::F_IQ4_NL;
        s.estride = (size_t)(E / 16) * xqdt::rb16_bytes(xqdt::F_IQ4_NL, NFF);
        check(tpdc::XqPlan::make(s).fmt() == xqdt::F_IQ4_NL, "XqPlan valid IQ4_NL");
    }
    expect_throw([&] { auto s = base_xq(); s.fmt = 99; (void)tpdc::XqPlan::make(s); }, "XqPlan bad fmt");
    expect_throw([&] { auto s = base_xq(); s.estride -= 8; (void)tpdc::XqPlan::make(s); }, "XqPlan estride short");
    expect_throw([&] { auto s = base_xq(); s.w_bytes -= 1; (void)tpdc::XqPlan::make(s); }, "XqPlan w_bytes short");
    expect_throw([&] { auto s = base_xq(); s.Hp = Hp.data() + 1; (void)tpdc::XqPlan::make(s); }, "XqPlan Hp misaligned 16B");
    expect_throw([&] { auto s = base_xq(); s.y_out = esc.data(); (void)tpdc::XqPlan::make(s); }, "XqPlan y_out overlaps escale");
    expect_throw([&] { auto s = base_xq(); s.e_hi = NE + 1; (void)tpdc::XqPlan::make(s); }, "XqPlan e_hi > ne_global");
}

} // namespace

int main() {
    uint64_t digest = 14695981039346656037ull;
    test_combine_edge_cases(digest);
    test_nvfp4_fused_vs_unfused(digest);
    test_plan_validation();

    const char *mode =
#ifdef INK_NO_FMA
        "NO_FMA";
#else
        "FMA";
#endif
    std::printf("[test_tp_down_combine] mode=%s PASS=%d FAIL=%d digest=0x%016llx\n",
                mode, g_pass, g_fail, (unsigned long long)digest);
    return g_fail == 0 ? 0 : 1;
}
