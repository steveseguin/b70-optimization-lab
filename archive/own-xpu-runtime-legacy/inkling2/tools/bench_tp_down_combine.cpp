// bench_tp_down_combine.cpp: Tier-1 Card-0 GPU resource gate, 0-ULP bit-exactness, and 16-round cold-bank ABBA
// shootout for Win #55B (src/tp_down_combine.hpp — Fused M=1 moe_down + tp2_combine for NVFP4 & XQ Q5_0/IQ4_NL).
//
// Stages:
//   1. Unconditional fail-hard 0 B private & 0 B spill gate on ALL 4 candidate kernels (exact oneAPI 2026.1
//      private_mem_size + ext_intel_spill_memory_size aspect query; fails hard if unavailable or > 0):
//        XDownCombineNvfp4K<false>, XDownCombineNvfp4K<true>, XDownCombineXqK<Q5_0>, XDownCombineXqK<IQ4_NL>.
//   2. Live Sysman free VRAM preflight (requires ZES_ENABLE_SYSMAN=1).
//   3. Full GPU 0-ULP bit-exactness vs incumbents:
//        - NVFP4: tpdc::launch_nvfp4 vs (nvsp::launch_down_only + tp2m::launch_local_combine)
//        - XQ:    tpdc::launch_xq    vs (xqd::full1<1,5>        + tp2m::launch_local_combine)
//      across nff_loc in {256, 320, 576, 1152}, n_ff-split (sloc=nullptr) & expert-split (compacted sloc != nullptr,
//      0-active literal +0.0f, 1-active literal -0.0f, 3-active, 8-active, escale on/off, AND hostile metadata:
//      malformed low-bit sloc=1, oversized positive sloc, globally invalid ids -1/128/999 vs independently sanitized
//      reference), distinct ref/cand poisons, and 256-float leading/trailing guards.
//   4. 16-round cold-cache paired ABBA shootout with untimed 36 MiB L2 flush before every timed half
//      (A(b0) -> B(b0) -> B(b1) -> A(b1)) and exact Inkling-2-Mini 48-app counts (44 NVFP4 + 3 Q5_0 + 1 IQ4_NL).

#include "../src/device.hpp"
#include "../src/tp2_moe.hpp"
#include "../src/tp_down_combine.hpp"
#include "../src/xmx_nvfp4_scale_pack_ext.hpp"
#include "../src/xmx_q_direct.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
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
constexpr uint32_t POISON_A = 0x7FC0BEEFu;
constexpr uint32_t POISON_B = 0x7FC0CAFEu;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t COLD_POOL_MIN_BYTES = 48ull << 20; // >= 2.67x 18 MiB L2

double bench_now_s() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int parse_env_int_strict(const char *name, int def, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (v == nullptr) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < (long)min_v || x > (long)max_v) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "' (expected integer in [" +
                                    std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
    }
    return static_cast<int>(x);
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
    DevBuf(DevBuf &&o) noexcept : dev(o.dev), ptr(o.ptr), n(o.n), skip_free(o.skip_free) {
        o.dev = nullptr; o.ptr = nullptr; o.n = 0; o.skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
    size_t bytes() const noexcept { return n * sizeof(T); }
};

// RAII drain guard declared AFTER all DevBufs in a scope: waits on in-flight GPU work before any DevBuf releases USM;
// if wait fails, sets skip_free = true so DevBuf destructors skip sycl::free on potentially still-active device memory.
struct QueueDrainGuard {
    sycl::queue &q;
    bool &skip_free;
    ~QueueDrainGuard() {
        try { q.wait_and_throw(); }
        catch (...) { skip_free = true; }
    }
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

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0u) return;
    q.memcpy(dst, src, count * sizeof(T)).wait_and_throw();
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0u) return;
    q.memcpy(dst, src, count * sizeof(T)).wait_and_throw();
}

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits) {
    std::vector<float> tmp(n, ffrom(bits));
    upload_sync(q, dst, tmp.data(), n);
}

// Strict oneAPI 2026.1 runtime resource query: returns {private_bytes, spill_bytes}, or std::nullopt on unsupported/err.
template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_spill(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-34s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = fbits(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &d) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - std::bit_cast<float>((uint32_t)a << 16);
    b = f32_to_bf16_rne(r1);
    const float r2 = r1 - std::bit_cast<float>((uint32_t)b << 16);
    d = f32_to_bf16_rne(r2);
}

void fill_hp(std::vector<uint16_t> &hp, int rows, int nff, size_t hpp, uint32_t seed) {
    hp.assign(3u * hpp, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < nff; ++c) {
            uint16_t a, b, d;
            split3_f32(dist(rng), a, b, d);
            hp[(size_t)r * (size_t)nff + (size_t)c] = a;
            hp[hpp + (size_t)r * (size_t)nff + (size_t)c] = b;
            hp[2u * hpp + (size_t)r * (size_t)nff + (size_t)c] = d;
        }
    }
}

void fill_nvfp4_tile(std::vector<uint8_t> &tile, const nvsp::Geo &g, uint32_t seed) {
    tile.resize(g.tensor_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile.data() + (size_t)e * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + (size_t)b * (size_t)g.steps * nvsp::TB;
            for (int p = 0; p < g.steps; p += nvsp::TP) {
                uint8_t *pb = wb + (size_t)p * nvsp::TB;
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

void fill_xq_weights(std::vector<uint8_t> &w, int fmt, int E, int nff, int ne, uint32_t seed) {
    const size_t r16 = xqdt::rb16_bytes(fmt, nff);
    const size_t estride = (size_t)(E / 16) * r16;
    w.resize((size_t)ne * estride);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    const size_t ub = (size_t)xqdt::unit_bytes(fmt);
    const int nb = nff / 32;
    for (int e = 0; e < ne; ++e) {
        uint8_t *We = w.data() + (size_t)e * estride;
        for (int b = 0; b < E / 16; ++b) {
            uint8_t *wb = We + (size_t)b * r16;
            for (int bi = 0; bi < nb; ++bi) {
                uint8_t *u = wb + (size_t)bi * ub;
                const size_t scale_off = ub - 32u;
                for (size_t i = 0; i < scale_off; ++i) u[i] = static_cast<uint8_t>(u8d(rng));
                for (int ln = 0; ln < 16; ++ln) {
                    const uint16_t sgn = (u8d(rng) & 1u) ? 0x8000u : 0x0000u;
                    const uint16_t exp = static_cast<uint16_t>((8u + (u8d(rng) % 7u)) << 10);
                    const uint16_t man = static_cast<uint16_t>(u8d(rng) & 0x3FFu);
                    const uint16_t h16 = static_cast<uint16_t>(sgn | exp | man);
                    std::memcpy(u + scale_off + (size_t)ln * 2u, &h16, 2u);
                }
            }
        }
    }
}

struct GuardResult {
    int diffs = 0, guard = 0, psurv = 0, lit_err = 0;
    bool ok() const noexcept { return diffs == 0 && guard == 0 && psurv == 0 && lit_err == 0; }
};

GuardResult verify_y(const std::vector<float> &hr, const std::vector<float> &hc, int E,
                     uint32_t pr, uint32_t pc, uint64_t &digest,
                     std::optional<uint32_t> expect_literal_bits = std::nullopt) {
    GuardResult r{};
    for (size_t i = 0; i < GUARD_EL; ++i) {
        r.guard += (fbits(hr[i]) != pr) + (fbits(hc[i]) != pc);
        r.guard += (fbits(hr[GUARD_EL + (size_t)E + i]) != pr) + (fbits(hc[GUARD_EL + (size_t)E + i]) != pc);
    }
    for (int c = 0; c < E; ++c) {
        const uint32_t br = fbits(hr[GUARD_EL + (size_t)c]), bc = fbits(hc[GUARD_EL + (size_t)c]);
        r.diffs += (br != bc);
        r.psurv += (br == pr) + (bc == pc);
        if (expect_literal_bits.has_value()) r.lit_err += (bc != *expect_literal_bits);
    }
    digest = fnv1a_u64(hc.data() + GUARD_EL, (size_t)E * sizeof(float), digest);
    return r;
}

// Build candidate (raw, possibly hostile) + independently sanitized incumbent routing arrays.
void build_slot_routing(int e_lo, int e_hi, int hp_rows, bool use_sloc, int mode_slots, uint32_t seed,
                        std::vector<uint16_t> &hHp,
                        std::vector<int32_t> &cand_ids, std::vector<int32_t> &cand_sloc,
                        std::vector<float> &h_wts,
                        std::vector<int32_t> &ref_ids, std::vector<int32_t> &ref_sloc,
                        std::vector<int32_t> &ref_ntiles, std::vector<int32_t> &ref_texp,
                        std::vector<int32_t> &ref_ts0, std::vector<int32_t> &ref_tn, std::vector<int32_t> &ref_slots,
                        std::optional<uint32_t> &expect_lit) {
    const int ne_loc = e_hi - e_lo;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wdist(0.05f, 0.35f);
    cand_ids.assign(NU, 0);
    cand_sloc.assign(NU, -1);
    h_wts.assign(NU, 0.0f);
    for (int k = 0; k < NU; ++k) h_wts[k] = wdist(rng);
    expect_lit = std::nullopt;

    if (mode_slots == 0) {
        for (int k = 0; k < NU; ++k) cand_ids[k] = e_lo + (int)(rng() % (uint32_t)ne_loc);
    } else if (mode_slots == 1) {
        // 0 active slots -> literal +0.0f (0x00000000u)
        for (int k = 0; k < NU; ++k) cand_ids[k] = (e_lo > 0) ? (k % e_lo) : (e_hi + k) % MODEL_NE;
        expect_lit = 0x00000000u;
    } else if (mode_slots == 2) {
        // 1 active slot with zeroed Hp & negative weight -> literal -0.0f (0x80000000u)
        for (int k = 0; k < NU; ++k) cand_ids[k] = (e_lo > 0) ? 0 : e_hi;
        cand_ids[3] = e_lo + (ne_loc / 2);
        std::fill(hHp.begin(), hHp.end(), 0u);
        h_wts[3] = -0.25f;
        expect_lit = 0x80000000u;
    } else if (mode_slots == 3) {
        // 3 active slots + duplicate expert IDs
        for (int k = 0; k < NU; ++k) cand_ids[k] = (e_lo > 0) ? 0 : e_hi;
        cand_ids[0] = e_lo;
        cand_ids[4] = e_lo;
        cand_ids[7] = e_lo + (ne_loc - 1);
    } else {
        // mode_slots == 4: hostile metadata — malformed low-bit sloc (1, (2<<4)|5), oversized positive sloc,
        // and globally invalid ids (-1, 128, 999), alongside 2 valid local slots (slots 3 and 7)!
        cand_ids[0] = -1;            cand_sloc[0] = 0 << 4;
        cand_ids[1] = 128;           cand_sloc[1] = 1 << 4;
        cand_ids[2] = e_lo;          cand_sloc[2] = 1;                // malformed low nibble -> skip
        cand_ids[3] = e_lo + 1;      cand_sloc[3] = 2 << 4;           // VALID (row 2)
        cand_ids[4] = 999;           cand_sloc[4] = 3 << 4;
        cand_ids[5] = e_lo + 2;      cand_sloc[5] = hp_rows << 4;     // oversized hp_row -> skip
        cand_ids[6] = e_lo + 3;      cand_sloc[6] = (4 << 4) | 5;     // malformed low nibble -> skip
        cand_ids[7] = e_lo + ne_loc - 1; cand_sloc[7] = 5 << 4;       // VALID (row 5)
    }

    if (mode_slots != 4) {
        if (!use_sloc) {
            for (int k = 0; k < NU; ++k) cand_sloc[k] = (k << 4);
        } else {
            int na = 0;
            for (int k = 0; k < NU; ++k) {
                if (cand_ids[k] >= e_lo && cand_ids[k] < e_hi) cand_sloc[k] = (na++ << 4);
                else cand_sloc[k] = -1;
            }
        }
    }

    // Independently sanitize for incumbent reference (XDownOnlyS + TP2LocalCombineFlatK).
    // Both XDownOnlyS and xqd::full1 index g.slots[s0] where s0 == hp_row, so ref_slots is sized hp_rows and
    // maps ref_slots[hp_row] = k!
    ref_ids.assign(NU, 0);
    ref_sloc.assign(NU, -1);
    ref_ntiles.assign(1, 0);
    ref_texp.assign(NU, 0);
    ref_ts0.assign(NU, 0);
    ref_tn.assign(NU, 1);
    ref_slots.assign((size_t)hp_rows, 0);
    int na = 0;
    for (int k = 0; k < NU; ++k) {
        const int e = cand_ids[k];
        const int loc = use_sloc ? cand_sloc[k] : (k << 4);
        const bool ok = (loc >= 0 && (loc & 15) == 0 && (loc >> 4) < hp_rows && e >= e_lo && e < e_hi);
        if (ok) {
            const int hp_row = loc >> 4;
            ref_ids[k] = e;
            ref_sloc[k] = (na << 4);
            ref_texp[na] = e - e_lo;
            ref_ts0[na] = hp_row;   // reads exact same Hp row as candidate!
            ref_tn[na] = 1;
            ref_slots[hp_row] = k;  // g.slots[s0] -> writes yk[k][E] matching TP2LocalCombineFlatK slot k!
            ++na;
        } else {
            ref_ids[k] = 0;
            ref_sloc[k] = -1;
        }
    }
    ref_ntiles[0] = na;
}

void run_exact_nvfp4(Device &d, int E, int nff, int e_lo, int e_hi, bool use_sloc, bool use_escale,
                     int mode_slots, uint32_t seed, int parity, int &checks, int &failures, uint64_t &digest) {
    const int ne_loc = e_hi - e_lo;
    const size_t estride = (size_t)(E / 16) * (size_t)(nff / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (const char *err = nvsp::Geo::make(E, nff, ne_loc, estride, geo))
        throw std::runtime_error(std::string("Geo::make: ") + err);

    std::vector<uint8_t> htile, hpack(geo.tensor_bytes);
    fill_nvfp4_tile(htile, geo, seed);
    bool skip_free = false;
    DevBuf<uint8_t> dW(d, geo.tensor_bytes, &skip_free);
    nvsp::Cert cert = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, htile.data(), hpack.data(), dW.data());
    if (!cert.ok || cert.arm != nvsp::Arm::SEP_PACK)
        throw std::runtime_error("NVFP4 SEP_PACK cert failed: " + cert.why);

    constexpr int HP_ROWS = 16;
    const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
    std::vector<uint16_t> hHp;
    fill_hp(hHp, HP_ROWS, nff, hpp, seed + 17u);

    std::vector<int32_t> cand_ids, cand_sloc, ref_ids, ref_sloc, ref_nt, ref_te, ref_ts0, ref_tn, ref_sl;
    std::vector<float> h_wts, h_es(MODEL_NE);
    for (int i = 0; i < MODEL_NE; ++i) h_es[i] = 0.5f + 0.01f * (float)i;
    std::optional<uint32_t> expect_lit;
    build_slot_routing(e_lo, e_hi, HP_ROWS, use_sloc, mode_slots, seed + 33u, hHp,
                       cand_ids, cand_sloc, h_wts, ref_ids, ref_sloc, ref_nt, ref_te, ref_ts0, ref_tn, ref_sl, expect_lit);

    DevBuf<uint16_t> dHp(d, hHp.size(), &skip_free);
    DevBuf<int32_t> d_cids(d, NU, &skip_free), d_csloc(d, NU, &skip_free), d_rids(d, NU, &skip_free), d_rsloc(d, NU, &skip_free);
    DevBuf<int32_t> d_nt(d, 1, &skip_free), d_te(d, NU, &skip_free), d_ts0(d, NU, &skip_free), d_tn(d, NU, &skip_free), d_sl(d, HP_ROWS, &skip_free);
    DevBuf<float> d_wts(d, NU, &skip_free), d_es(d, MODEL_NE, &skip_free), d_yk(d, (size_t)NU * (size_t)E, &skip_free);
    const size_t y_tot = GUARD_EL + (size_t)E + GUARD_EL;
    DevBuf<float> d_yr(d, y_tot, &skip_free), d_yc(d, y_tot, &skip_free);
    QueueDrainGuard qg{d.q, skip_free}; // ALWAYS drains in-flight work before any DevBuf releases USM!

    upload_sync(d.q, dW.data(), hpack.data(), geo.tensor_bytes);
    nvsp::CertView cv = nvsp::CertView::from(cert);
    upload_sync(d.q, dHp.data(), hHp.data(), hHp.size());
    upload_sync(d.q, d_cids.data(), cand_ids.data(), NU);
    upload_sync(d.q, d_csloc.data(), cand_sloc.data(), NU);
    upload_sync(d.q, d_rids.data(), ref_ids.data(), NU);
    upload_sync(d.q, d_rsloc.data(), ref_sloc.data(), NU);
    upload_sync(d.q, d_nt.data(), ref_nt.data(), 1);
    upload_sync(d.q, d_te.data(), ref_te.data(), NU);
    upload_sync(d.q, d_ts0.data(), ref_ts0.data(), NU);
    upload_sync(d.q, d_tn.data(), ref_tn.data(), NU);
    upload_sync(d.q, d_sl.data(), ref_sl.data(), HP_ROWS);
    upload_sync(d.q, d_wts.data(), h_wts.data(), NU);
    upload_sync(d.q, d_es.data(), h_es.data(), MODEL_NE);

    const uint32_t pr = (parity & 1) ? POISON_B : POISON_A;
    const uint32_t pc = (parity & 1) ? POISON_A : POISON_B;
    fill_dev_u32_f32(d.q, d_yk.data(), d_yk.size(), pr);
    fill_dev_u32_f32(d.q, d_yr.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, d_yc.data(), y_tot, pc);

    // Incumbent: XDownOnlyS + TP2LocalCombineFlatK (sanitized routing)
    {
        nvsp::DownOnlyViewArgs doa{};
        doa.cert = cv;
        doa.cols = nff; doa.rows = E; doa.tiles = NU;
        doa.g = {d_nt.data(), d_te.data(), d_ts0.data(), d_tn.data(), d_sl.data(), NU, HP_ROWS};
        doa.P = dHp.data(); doa.pp = hpp; doa.p_cap = dHp.size(); doa.one = false; doa.p_rows = HP_ROWS;
        doa.Y = d_yk.data(); doa.ldy = E; doa.y_rows = NU; doa.y_cap = d_yk.size();
        nvsp::launch_down_only(d.q, nvsp::DownOnlyPlan::make(doa));

        tp2m::CombineSpec cs{};
        cs.segmented = false;
        cs.y_src = d_yk.data(); cs.y_src_cap = d_yk.size();
        cs.sloc = d_rsloc.data(); cs.sloc_cap = NU;
        cs.ids = d_rids.data(); cs.ids_cap = NU;
        cs.wts = d_wts.data(); cs.wts_cap = NU;
        cs.escale = use_escale ? d_es.data() : nullptr;
        cs.escale_cap = use_escale ? (size_t)MODEL_NE : 0u;
        cs.y_out = d_yr.data() + GUARD_EL; cs.y_out_cap = (size_t)E;
        cs.ntok = 1; cs.E = E;
        tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs));
        d.q.wait_and_throw();
    }

    // Candidate: fused tpdc::launch_nvfp4 (raw, possibly hostile ids/sloc!)
    {
        tpdc::Nvfp4Spec sp{};
        sp.cert = cv;
        sp.E = E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = e_lo; sp.e_hi = e_hi;
        sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
        sp.ids = d_cids.data(); sp.ids_cap = NU;
        sp.sloc = use_sloc ? d_csloc.data() : nullptr;
        sp.sloc_cap = use_sloc ? (size_t)NU : 0u;
        sp.wts = d_wts.data(); sp.wts_cap = NU;
        sp.escale = use_escale ? d_es.data() : nullptr;
        sp.escale_cap = use_escale ? (size_t)MODEL_NE : 0u;
        sp.y_out = d_yc.data() + GUARD_EL; sp.y_out_cap = (size_t)E;
        tpdc::launch_nvfp4(d.q, tpdc::Nvfp4Plan::make(sp));
        d.q.wait_and_throw();
    }

    std::vector<float> hr(y_tot), hc(y_tot);
    download_sync(d.q, hr.data(), d_yr.data(), y_tot);
    download_sync(d.q, hc.data(), d_yc.data(), y_tot);
    const GuardResult gr = verify_y(hr, hc, E, pr, pc, digest, expect_lit);
    ++checks;
    if (!gr.ok()) {
        ++failures;
        std::fprintf(stderr, "FAIL NVFP4 E=%d nff=%d [%d,%d) sloc=%d es=%d mode=%d diffs=%d guard=%d psurv=%d lit=%d\n",
                     E, nff, e_lo, e_hi, (int)use_sloc, (int)use_escale, mode_slots,
                     gr.diffs, gr.guard, gr.psurv, gr.lit_err);
    }
}

void run_exact_xq(Device &d, int fmt, int E, int nff, int e_lo, int e_hi, bool use_sloc, bool use_escale,
                  int mode_slots, uint32_t seed, int parity, int &checks, int &failures, uint64_t &digest) {
    const int ne_loc = e_hi - e_lo;
    const size_t estride = (size_t)(E / 16) * xqdt::rb16_bytes(fmt, nff);
    std::vector<uint8_t> hW;
    fill_xq_weights(hW, fmt, E, nff, ne_loc, seed);

    constexpr int HP_ROWS = 16;
    const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
    std::vector<uint16_t> hHp;
    fill_hp(hHp, HP_ROWS, nff, hpp, seed + 19u);

    std::vector<int32_t> cand_ids, cand_sloc, ref_ids, ref_sloc, ref_nt, ref_te, ref_ts0, ref_tn, ref_sl;
    std::vector<float> h_wts, h_es(MODEL_NE);
    for (int i = 0; i < MODEL_NE; ++i) h_es[i] = 0.5f + 0.01f * (float)i;
    std::optional<uint32_t> expect_lit;
    build_slot_routing(e_lo, e_hi, HP_ROWS, use_sloc, mode_slots, seed + 41u, hHp,
                       cand_ids, cand_sloc, h_wts, ref_ids, ref_sloc, ref_nt, ref_te, ref_ts0, ref_tn, ref_sl, expect_lit);

    bool skip_free = false;
    DevBuf<uint8_t> dW(d, hW.size(), &skip_free);
    DevBuf<uint16_t> dHp(d, hHp.size(), &skip_free);
    DevBuf<int32_t> d_cids(d, NU, &skip_free), d_csloc(d, NU, &skip_free), d_rids(d, NU, &skip_free), d_rsloc(d, NU, &skip_free);
    DevBuf<int32_t> d_nt(d, 1, &skip_free), d_te(d, NU, &skip_free), d_ts0(d, NU, &skip_free), d_tn(d, NU, &skip_free), d_sl(d, HP_ROWS, &skip_free);
    DevBuf<float> d_wts(d, NU, &skip_free), d_es(d, MODEL_NE, &skip_free), d_yk(d, (size_t)NU * (size_t)E, &skip_free);
    const size_t y_tot = GUARD_EL + (size_t)E + GUARD_EL;
    DevBuf<float> d_yr(d, y_tot, &skip_free), d_yc(d, y_tot, &skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    upload_sync(d.q, dW.data(), hW.data(), hW.size());
    upload_sync(d.q, dHp.data(), hHp.data(), hHp.size());
    upload_sync(d.q, d_cids.data(), cand_ids.data(), NU);
    upload_sync(d.q, d_csloc.data(), cand_sloc.data(), NU);
    upload_sync(d.q, d_rids.data(), ref_ids.data(), NU);
    upload_sync(d.q, d_rsloc.data(), ref_sloc.data(), NU);
    upload_sync(d.q, d_nt.data(), ref_nt.data(), 1);
    upload_sync(d.q, d_te.data(), ref_te.data(), NU);
    upload_sync(d.q, d_ts0.data(), ref_ts0.data(), NU);
    upload_sync(d.q, d_tn.data(), ref_tn.data(), NU);
    upload_sync(d.q, d_sl.data(), ref_sl.data(), HP_ROWS);
    upload_sync(d.q, d_wts.data(), h_wts.data(), NU);
    upload_sync(d.q, d_es.data(), h_es.data(), MODEL_NE);

    const uint32_t pr = (parity & 1) ? POISON_B : POISON_A;
    const uint32_t pc = (parity & 1) ? POISON_A : POISON_B;
    fill_dev_u32_f32(d.q, d_yk.data(), d_yk.size(), pr);
    fill_dev_u32_f32(d.q, d_yr.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, d_yc.data(), y_tot, pc);

    // Incumbent: xqd::full1<1, 5> + TP2LocalCombineFlatK (sanitized routing)
    {
        MoeGroups gg{};
        gg.ntiles = d_nt.data(); gg.tile_exp = d_te.data();
        gg.tile_s0 = d_ts0.data(); gg.tile_n = d_tn.data(); gg.slots = d_sl.data();
        const xm::ActOp aop{};
        xqd::full1<1, 5>(d.q, fmt, dW.data(), estride, nff, nff, E, gg, NU,
                         dHp.data(), hpp, false, nullptr, NU, aop, nullptr, 0, d_yk.data(), E);

        tp2m::CombineSpec cs{};
        cs.segmented = false;
        cs.y_src = d_yk.data(); cs.y_src_cap = d_yk.size();
        cs.sloc = d_rsloc.data(); cs.sloc_cap = NU;
        cs.ids = d_rids.data(); cs.ids_cap = NU;
        cs.wts = d_wts.data(); cs.wts_cap = NU;
        cs.escale = use_escale ? d_es.data() : nullptr;
        cs.escale_cap = use_escale ? (size_t)MODEL_NE : 0u;
        cs.y_out = d_yr.data() + GUARD_EL; cs.y_out_cap = (size_t)E;
        cs.ntok = 1; cs.E = E;
        tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs));
        d.q.wait_and_throw();
    }

    // Candidate: fused tpdc::launch_xq (raw, possibly hostile ids/sloc!)
    {
        tpdc::XqSpec sp{};
        sp.fmt = fmt; sp.E = E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = e_lo; sp.e_hi = e_hi;
        sp.W = dW.data(); sp.estride = estride; sp.w_bytes = dW.bytes();
        sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
        sp.ids = d_cids.data(); sp.ids_cap = NU;
        sp.sloc = use_sloc ? d_csloc.data() : nullptr;
        sp.sloc_cap = use_sloc ? (size_t)NU : 0u;
        sp.wts = d_wts.data(); sp.wts_cap = NU;
        sp.escale = use_escale ? d_es.data() : nullptr;
        sp.escale_cap = use_escale ? (size_t)MODEL_NE : 0u;
        sp.y_out = d_yc.data() + GUARD_EL; sp.y_out_cap = (size_t)E;
        tpdc::launch_xq(d.q, tpdc::XqPlan::make(sp));
        d.q.wait_and_throw();
    }

    std::vector<float> hr(y_tot), hc(y_tot);
    download_sync(d.q, hr.data(), d_yr.data(), y_tot);
    download_sync(d.q, hc.data(), d_yc.data(), y_tot);
    const GuardResult gr = verify_y(hr, hc, E, pr, pc, digest, expect_lit);
    ++checks;
    if (!gr.ok()) {
        ++failures;
        std::fprintf(stderr, "FAIL XQ fmt=%d E=%d nff=%d [%d,%d) sloc=%d es=%d mode=%d diffs=%d guard=%d psurv=%d lit=%d\n",
                     fmt, E, nff, e_lo, e_hi, (int)use_sloc, (int)use_escale, mode_slots,
                     gr.diffs, gr.guard, gr.psurv, gr.lit_err);
    }
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

int cold_bank_count(int min_banks, size_t bank_bytes) {
    const int need = (bank_bytes > 0u) ? (int)((COLD_POOL_MIN_BYTES + bank_bytes - 1u) / bank_bytes) : min_banks;
    return std::max({2, min_banks, need});
}

// Cold-cache paired ABBA with an untimed 36 MiB (2x L2) flush before EVERY timed half so neither B half
// can ever inherit L2-hot weights from A (even for 1-app IQ4_NL and 3-app Q5_0!).
template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, const char *label, int layers, int nbanks, int rounds,
                   FInc &&run_inc, FCand &&run_cand) {
    // Untimed warmup
    flush_l2(q, fbuf, 0x11111111u);
    run_inc(0);
    flush_l2(q, fbuf, 0x22222222u);
    run_cand(0);

    std::vector<double> va, vb, vd;
    va.reserve((size_t)rounds);
    vb.reserve((size_t)rounds);
    vd.reserve((size_t)rounds);
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const size_t b0 = (size_t)(2 * r) % (size_t)nbanks;
        const size_t b1 = (size_t)(2 * r + 1) % (size_t)nbanks;
        flush_l2(q, fbuf, (uint32_t)(r * 4 + 1));
        const double a1 = run_inc(b0);
        flush_l2(q, fbuf, (uint32_t)(r * 4 + 2));
        const double b1t = run_cand(b0);
        flush_l2(q, fbuf, (uint32_t)(r * 4 + 3));
        const double b2t = run_cand(b1);
        flush_l2(q, fbuf, (uint32_t)(r * 4 + 4));
        const double a2 = run_inc(b1);
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1t + b2t);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    std::printf("%-26s | %2dL | %2dx | %6.3f ms | %6.3f ms | %+7.3f ms | %2d/%-2d\n",
                label, layers, nbanks, median_val(va), median_val(vb), median_val(vd), wins, rounds);
}

void bench_nvfp4_case(Device &d, DevBuf<uint32_t> &fbuf, const char *label, int nff, int layers, int min_banks, int rounds) {
    const size_t estride = (size_t)(MODEL_E / 16) * (size_t)(nff / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (const char *err = nvsp::Geo::make(MODEL_E, nff, MODEL_NE, estride, geo))
        throw std::runtime_error(err);
    const int nbanks = cold_bank_count(min_banks, geo.tensor_bytes);

    bool skip_free = false;
    std::vector<DevBuf<uint8_t>> banks;
    std::vector<nvsp::CertView> cvs;
    banks.reserve((size_t)nbanks);
    cvs.reserve((size_t)nbanks);
    std::vector<uint8_t> htile, hpack(geo.tensor_bytes);

    constexpr int HP_ROWS = 72;
    const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
    std::vector<uint16_t> hHp;
    fill_hp(hHp, HP_ROWS, nff, hpp, 0x55B950u + (uint32_t)nff);
    DevBuf<uint16_t> dHp(d, hHp.size(), &skip_free);
    std::vector<DevBuf<int32_t>> d_ids_v;
    d_ids_v.reserve((size_t)layers);
    DevBuf<int32_t> d_nt(d, 1, &skip_free), d_ts0(d, NU, &skip_free), d_tn(d, NU, &skip_free), d_sl(d, NU, &skip_free), d_sloc(d, NU, &skip_free);
    DevBuf<float> d_wts(d, NU, &skip_free), d_es(d, MODEL_NE, &skip_free), d_yk(d, (size_t)NU * (size_t)MODEL_E, &skip_free), d_y(d, MODEL_E, &skip_free);
    for (int b = 0; b < nbanks; ++b) banks.emplace_back(d, geo.tensor_bytes, &skip_free);
    for (int l = 0; l < layers; ++l) d_ids_v.emplace_back(d, NU, &skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    for (int b = 0; b < nbanks; ++b) {
        fill_nvfp4_tile(htile, geo, 0x55B900u + (uint32_t)(b * 13 + nff));
        nvsp::Cert c = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, htile.data(), hpack.data(), banks[(size_t)b].data());
        if (!c.ok) throw std::runtime_error("bench NVFP4 cert failed");
        upload_sync(d.q, banks[(size_t)b].data(), hpack.data(), geo.tensor_bytes);
        cvs.push_back(nvsp::CertView::from(c));
    }
    upload_sync(d.q, dHp.data(), hHp.data(), hHp.size());
    for (int l = 0; l < layers; ++l) {
        std::vector<int32_t> ids(NU);
        for (int k = 0; k < NU; ++k) ids[k] = (l * 11 + k * 13) % MODEL_NE;
        upload_sync(d.q, d_ids_v[(size_t)l].data(), ids.data(), NU);
    }

    std::vector<int32_t> h_nt(1, NU), h_iota(NU), h_ones(NU, 1), h_sloc(NU);
    for (int k = 0; k < NU; ++k) { h_iota[k] = k; h_sloc[k] = (k << 4); }
    std::vector<float> h_wts(NU, 0.125f), h_es(MODEL_NE, 1.0f);
    upload_sync(d.q, d_nt.data(), h_nt.data(), 1);
    upload_sync(d.q, d_ts0.data(), h_iota.data(), NU);
    upload_sync(d.q, d_tn.data(), h_ones.data(), NU);
    upload_sync(d.q, d_sl.data(), h_iota.data(), NU);
    upload_sync(d.q, d_sloc.data(), h_sloc.data(), NU);
    upload_sync(d.q, d_wts.data(), h_wts.data(), NU);
    upload_sync(d.q, d_es.data(), h_es.data(), MODEL_NE);

    std::vector<nvsp::DownOnlyPlan> inc_dn;
    std::vector<tp2m::CombinePlan> inc_cb;
    std::vector<tpdc::Nvfp4Plan> cand_pl;
    inc_dn.reserve((size_t)(nbanks * layers));
    inc_cb.reserve((size_t)layers);
    cand_pl.reserve((size_t)(nbanks * layers));

    for (int l = 0; l < layers; ++l) {
        tp2m::CombineSpec cs{};
        cs.segmented = false;
        cs.y_src = d_yk.data(); cs.y_src_cap = d_yk.size();
        cs.sloc = d_sloc.data(); cs.sloc_cap = NU;
        cs.ids = d_ids_v[(size_t)l].data(); cs.ids_cap = NU;
        cs.wts = d_wts.data(); cs.wts_cap = NU;
        cs.escale = d_es.data(); cs.escale_cap = MODEL_NE;
        cs.y_out = d_y.data(); cs.y_out_cap = MODEL_E;
        cs.ntok = 1; cs.E = MODEL_E;
        inc_cb.push_back(tp2m::CombinePlan::make(cs));
        for (int b = 0; b < nbanks; ++b) {
            nvsp::DownOnlyViewArgs doa{};
            doa.cert = cvs[(size_t)b];
            doa.cols = nff; doa.rows = MODEL_E; doa.tiles = NU;
            doa.g = {d_nt.data(), d_ids_v[(size_t)l].data(), d_ts0.data(), d_tn.data(), d_sl.data(), NU, NU};
            doa.P = dHp.data(); doa.pp = hpp; doa.p_cap = dHp.size(); doa.one = false; doa.p_rows = HP_ROWS;
            doa.Y = d_yk.data(); doa.ldy = MODEL_E; doa.y_rows = NU; doa.y_cap = d_yk.size();
            inc_dn.push_back(nvsp::DownOnlyPlan::make(doa));

            tpdc::Nvfp4Spec sp{};
            sp.cert = cvs[(size_t)b];
            sp.E = MODEL_E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = 0; sp.e_hi = MODEL_NE;
            sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = d_ids_v[(size_t)l].data(); sp.ids_cap = NU;
            sp.wts = d_wts.data(); sp.wts_cap = NU;
            sp.escale = d_es.data(); sp.escale_cap = MODEL_NE;
            sp.y_out = d_y.data(); sp.y_out_cap = MODEL_E;
            cand_pl.push_back(tpdc::Nvfp4Plan::make(sp));
        }
    }

    auto run_inc = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < layers; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            nvsp::launch_down_only(d.q, inc_dn[(size_t)l * (size_t)nbanks + bi]);
            tp2m::launch_local_combine(d.q, inc_cb[(size_t)l]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < layers; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            tpdc::launch_nvfp4(d.q, cand_pl[(size_t)l * (size_t)nbanks + bi]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    run_abba_cold(d.q, fbuf, label, layers, nbanks, rounds, run_inc, run_cand);
}

void bench_xq_case(Device &d, DevBuf<uint32_t> &fbuf, const char *label, int fmt, int nff, int layers, int min_banks, int rounds) {
    const size_t estride = (size_t)(MODEL_E / 16) * xqdt::rb16_bytes(fmt, nff);
    const size_t bank_bytes = (size_t)MODEL_NE * estride;
    const int nbanks = cold_bank_count(min_banks, bank_bytes);

    constexpr int HP_ROWS = 72;
    const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
    std::vector<uint16_t> hHp;
    fill_hp(hHp, HP_ROWS, nff, hpp, 0x55BA50u + (uint32_t)nff);

    bool skip_free = false;
    std::vector<DevBuf<uint8_t>> banks;
    banks.reserve((size_t)nbanks);
    for (int b = 0; b < nbanks; ++b) banks.emplace_back(d, bank_bytes, &skip_free);
    DevBuf<uint16_t> dHp(d, hHp.size(), &skip_free);
    std::vector<DevBuf<int32_t>> d_ids_v;
    d_ids_v.reserve((size_t)layers);
    for (int l = 0; l < layers; ++l) d_ids_v.emplace_back(d, NU, &skip_free);
    DevBuf<int32_t> d_nt(d, 1, &skip_free), d_ts0(d, NU, &skip_free), d_tn(d, NU, &skip_free), d_sl(d, NU, &skip_free), d_sloc(d, NU, &skip_free);
    DevBuf<float> d_wts(d, NU, &skip_free), d_es(d, MODEL_NE, &skip_free), d_yk(d, (size_t)NU * (size_t)MODEL_E, &skip_free), d_y(d, MODEL_E, &skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    std::vector<uint8_t> hW;
    for (int b = 0; b < nbanks; ++b) {
        fill_xq_weights(hW, fmt, MODEL_E, nff, MODEL_NE, 0x55BA00u + (uint32_t)(b * 17 + nff + fmt * 100));
        upload_sync(d.q, banks[(size_t)b].data(), hW.data(), hW.size());
    }
    upload_sync(d.q, dHp.data(), hHp.data(), hHp.size());
    for (int l = 0; l < layers; ++l) {
        std::vector<int32_t> ids(NU);
        for (int k = 0; k < NU; ++k) ids[k] = (l * 17 + k * 13) % MODEL_NE;
        upload_sync(d.q, d_ids_v[(size_t)l].data(), ids.data(), NU);
    }

    std::vector<int32_t> h_nt(1, NU), h_iota(NU), h_ones(NU, 1), h_sloc(NU);
    for (int k = 0; k < NU; ++k) { h_iota[k] = k; h_sloc[k] = (k << 4); }
    std::vector<float> h_wts(NU, 0.125f), h_es(MODEL_NE, 1.0f);
    upload_sync(d.q, d_nt.data(), h_nt.data(), 1);
    upload_sync(d.q, d_ts0.data(), h_iota.data(), NU);
    upload_sync(d.q, d_tn.data(), h_ones.data(), NU);
    upload_sync(d.q, d_sl.data(), h_iota.data(), NU);
    upload_sync(d.q, d_sloc.data(), h_sloc.data(), NU);
    upload_sync(d.q, d_wts.data(), h_wts.data(), NU);
    upload_sync(d.q, d_es.data(), h_es.data(), MODEL_NE);

    std::vector<tp2m::CombinePlan> inc_cb;
    std::vector<tpdc::XqPlan> cand_pl;
    inc_cb.reserve((size_t)layers);
    cand_pl.reserve((size_t)(nbanks * layers));
    for (int l = 0; l < layers; ++l) {
        tp2m::CombineSpec cs{};
        cs.segmented = false;
        cs.y_src = d_yk.data(); cs.y_src_cap = d_yk.size();
        cs.sloc = d_sloc.data(); cs.sloc_cap = NU;
        cs.ids = d_ids_v[(size_t)l].data(); cs.ids_cap = NU;
        cs.wts = d_wts.data(); cs.wts_cap = NU;
        cs.escale = d_es.data(); cs.escale_cap = MODEL_NE;
        cs.y_out = d_y.data(); cs.y_out_cap = MODEL_E;
        cs.ntok = 1; cs.E = MODEL_E;
        inc_cb.push_back(tp2m::CombinePlan::make(cs));
        for (int b = 0; b < nbanks; ++b) {
            tpdc::XqSpec sp{};
            sp.fmt = fmt; sp.E = MODEL_E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = 0; sp.e_hi = MODEL_NE;
            sp.W = banks[(size_t)b].data(); sp.estride = estride; sp.w_bytes = banks[(size_t)b].bytes();
            sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = d_ids_v[(size_t)l].data(); sp.ids_cap = NU;
            sp.wts = d_wts.data(); sp.wts_cap = NU;
            sp.escale = d_es.data(); sp.escale_cap = MODEL_NE;
            sp.y_out = d_y.data(); sp.y_out_cap = MODEL_E;
            cand_pl.push_back(tpdc::XqPlan::make(sp));
        }
    }

    const xm::ActOp aop{};
    auto run_inc = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < layers; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            MoeGroups gg{};
            gg.ntiles = d_nt.data(); gg.tile_exp = d_ids_v[(size_t)l].data();
            gg.tile_s0 = d_ts0.data(); gg.tile_n = d_tn.data(); gg.slots = d_sl.data();
            xqd::full1<1, 5>(d.q, fmt, banks[bi].data(), estride, nff, nff, MODEL_E, gg, NU,
                             dHp.data(), hpp, false, nullptr, NU, aop, nullptr, 0, d_yk.data(), MODEL_E);
            tp2m::launch_local_combine(d.q, inc_cb[(size_t)l]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < layers; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            tpdc::launch_xq(d.q, cand_pl[(size_t)l * (size_t)nbanks + bi]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    run_abba_cold(d.q, fbuf, label, layers, nbanks, rounds, run_inc, run_cand);
}

// Combined full-step 48-app cold-cache ABBA: 44 NVFP4 + 3 XQ Q5_0 + 1 XQ IQ4_NL in a single timed half!
void bench_combined_48app_case(Device &d, DevBuf<uint32_t> &fbuf, const char *label, int nff, int min_banks, int rounds) {
    constexpr int L_NVFP4 = 44;
    constexpr int L_Q50 = 3;
    constexpr int L_IQ4NL = 1;
    constexpr int L_TOT = L_NVFP4 + L_Q50 + L_IQ4NL;

    const size_t nv_estride = (size_t)(MODEL_E / 16) * (size_t)(nff / 16) * nvsp::TB;
    nvsp::Geo geo{};
    if (const char *err = nvsp::Geo::make(MODEL_E, nff, MODEL_NE, nv_estride, geo))
        throw std::runtime_error(err);
    const size_t q50_estride = (size_t)(MODEL_E / 16) * xqdt::rb16_bytes(xqdt::F_Q5_0, nff);
    const size_t iq4_estride = (size_t)(MODEL_E / 16) * xqdt::rb16_bytes(xqdt::F_IQ4_NL, nff);
    const size_t q50_bytes = (size_t)MODEL_NE * q50_estride;
    const size_t iq4_bytes = (size_t)MODEL_NE * iq4_estride;
    const int nbanks = cold_bank_count(min_banks, std::min({geo.tensor_bytes, q50_bytes, iq4_bytes}));

    constexpr int HP_ROWS = 72;
    const size_t hpp = (size_t)HP_ROWS * (size_t)nff;
    std::vector<uint16_t> hHp;
    fill_hp(hHp, HP_ROWS, nff, hpp, 0x55BC50u + (uint32_t)nff);

    bool skip_free = false;
    std::vector<DevBuf<uint8_t>> nv_banks, q50_banks, iq4_banks;
    std::vector<nvsp::CertView> nv_cvs;
    nv_banks.reserve((size_t)nbanks);
    q50_banks.reserve((size_t)nbanks);
    iq4_banks.reserve((size_t)nbanks);
    nv_cvs.reserve((size_t)nbanks);
    for (int b = 0; b < nbanks; ++b) {
        nv_banks.emplace_back(d, geo.tensor_bytes, &skip_free);
        q50_banks.emplace_back(d, q50_bytes, &skip_free);
        iq4_banks.emplace_back(d, iq4_bytes, &skip_free);
    }
    DevBuf<uint16_t> dHp(d, hHp.size(), &skip_free);
    std::vector<DevBuf<int32_t>> d_ids_v;
    d_ids_v.reserve((size_t)L_TOT);
    for (int l = 0; l < L_TOT; ++l) d_ids_v.emplace_back(d, NU, &skip_free);
    DevBuf<int32_t> d_nt(d, 1, &skip_free), d_ts0(d, NU, &skip_free), d_tn(d, NU, &skip_free), d_sl(d, NU, &skip_free), d_sloc(d, NU, &skip_free);
    DevBuf<float> d_wts(d, NU, &skip_free), d_es(d, MODEL_NE, &skip_free), d_yk(d, (size_t)NU * (size_t)MODEL_E, &skip_free), d_y(d, MODEL_E, &skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    std::vector<uint8_t> htile, hpack(geo.tensor_bytes), hW;
    for (int b = 0; b < nbanks; ++b) {
        fill_nvfp4_tile(htile, geo, 0x55BC00u + (uint32_t)(b * 13 + nff));
        nvsp::Cert c = nvsp::pack_tensor_host(geo, nvsp::Arm::SEP_PACK, htile.data(), hpack.data(), nv_banks[(size_t)b].data());
        if (!c.ok) throw std::runtime_error("bench FULL48 NVFP4 cert failed");
        upload_sync(d.q, nv_banks[(size_t)b].data(), hpack.data(), geo.tensor_bytes);
        nv_cvs.push_back(nvsp::CertView::from(c));

        fill_xq_weights(hW, xqdt::F_Q5_0, MODEL_E, nff, MODEL_NE, 0x55BD00u + (uint32_t)(b * 17 + nff));
        upload_sync(d.q, q50_banks[(size_t)b].data(), hW.data(), hW.size());
        fill_xq_weights(hW, xqdt::F_IQ4_NL, MODEL_E, nff, MODEL_NE, 0x55BE00u + (uint32_t)(b * 19 + nff));
        upload_sync(d.q, iq4_banks[(size_t)b].data(), hW.data(), hW.size());
    }
    upload_sync(d.q, dHp.data(), hHp.data(), hHp.size());
    for (int l = 0; l < L_TOT; ++l) {
        std::vector<int32_t> ids(NU);
        for (int k = 0; k < NU; ++k) ids[k] = (l * 11 + k * 13) % MODEL_NE;
        upload_sync(d.q, d_ids_v[(size_t)l].data(), ids.data(), NU);
    }

    std::vector<int32_t> h_nt(1, NU), h_iota(NU), h_ones(NU, 1), h_sloc(NU);
    for (int k = 0; k < NU; ++k) { h_iota[k] = k; h_sloc[k] = (k << 4); }
    std::vector<float> h_wts(NU, 0.125f), h_es(MODEL_NE, 1.0f);
    upload_sync(d.q, d_nt.data(), h_nt.data(), 1);
    upload_sync(d.q, d_ts0.data(), h_iota.data(), NU);
    upload_sync(d.q, d_tn.data(), h_ones.data(), NU);
    upload_sync(d.q, d_sl.data(), h_iota.data(), NU);
    upload_sync(d.q, d_sloc.data(), h_sloc.data(), NU);
    upload_sync(d.q, d_wts.data(), h_wts.data(), NU);
    upload_sync(d.q, d_es.data(), h_es.data(), MODEL_NE);

    std::vector<tp2m::CombinePlan> inc_cb;
    std::vector<nvsp::DownOnlyPlan> inc_nv;
    std::vector<tpdc::Nvfp4Plan> cand_nv;
    std::vector<tpdc::XqPlan> cand_q50, cand_iq4;
    inc_cb.reserve((size_t)L_TOT);
    inc_nv.reserve((size_t)(L_NVFP4 * nbanks));
    cand_nv.reserve((size_t)(L_NVFP4 * nbanks));
    cand_q50.reserve((size_t)(L_Q50 * nbanks));
    cand_iq4.reserve((size_t)(L_IQ4NL * nbanks));

    for (int l = 0; l < L_TOT; ++l) {
        tp2m::CombineSpec cs{};
        cs.segmented = false;
        cs.y_src = d_yk.data(); cs.y_src_cap = d_yk.size();
        cs.sloc = d_sloc.data(); cs.sloc_cap = NU;
        cs.ids = d_ids_v[(size_t)l].data(); cs.ids_cap = NU;
        cs.wts = d_wts.data(); cs.wts_cap = NU;
        cs.escale = d_es.data(); cs.escale_cap = MODEL_NE;
        cs.y_out = d_y.data(); cs.y_out_cap = MODEL_E;
        cs.ntok = 1; cs.E = MODEL_E;
        inc_cb.push_back(tp2m::CombinePlan::make(cs));
    }
    for (int l = 0; l < L_NVFP4; ++l) {
        for (int b = 0; b < nbanks; ++b) {
            nvsp::DownOnlyViewArgs doa{};
            doa.cert = nv_cvs[(size_t)b];
            doa.cols = nff; doa.rows = MODEL_E; doa.tiles = NU;
            doa.g = {d_nt.data(), d_ids_v[(size_t)l].data(), d_ts0.data(), d_tn.data(), d_sl.data(), NU, NU};
            doa.P = dHp.data(); doa.pp = hpp; doa.p_cap = dHp.size(); doa.one = false; doa.p_rows = HP_ROWS;
            doa.Y = d_yk.data(); doa.ldy = MODEL_E; doa.y_rows = NU; doa.y_cap = d_yk.size();
            inc_nv.push_back(nvsp::DownOnlyPlan::make(doa));

            tpdc::Nvfp4Spec sp{};
            sp.cert = nv_cvs[(size_t)b];
            sp.E = MODEL_E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = 0; sp.e_hi = MODEL_NE;
            sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = d_ids_v[(size_t)l].data(); sp.ids_cap = NU;
            sp.wts = d_wts.data(); sp.wts_cap = NU;
            sp.escale = d_es.data(); sp.escale_cap = MODEL_NE;
            sp.y_out = d_y.data(); sp.y_out_cap = MODEL_E;
            cand_nv.push_back(tpdc::Nvfp4Plan::make(sp));
        }
    }
    for (int i = 0; i < L_Q50; ++i) {
        const int l = L_NVFP4 + i;
        for (int b = 0; b < nbanks; ++b) {
            tpdc::XqSpec sp{};
            sp.fmt = xqdt::F_Q5_0; sp.E = MODEL_E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = 0; sp.e_hi = MODEL_NE;
            sp.W = q50_banks[(size_t)b].data(); sp.estride = q50_estride; sp.w_bytes = q50_banks[(size_t)b].bytes();
            sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = d_ids_v[(size_t)l].data(); sp.ids_cap = NU;
            sp.wts = d_wts.data(); sp.wts_cap = NU;
            sp.escale = d_es.data(); sp.escale_cap = MODEL_NE;
            sp.y_out = d_y.data(); sp.y_out_cap = MODEL_E;
            cand_q50.push_back(tpdc::XqPlan::make(sp));
        }
    }
    for (int i = 0; i < L_IQ4NL; ++i) {
        const int l = L_NVFP4 + L_Q50 + i;
        for (int b = 0; b < nbanks; ++b) {
            tpdc::XqSpec sp{};
            sp.fmt = xqdt::F_IQ4_NL; sp.E = MODEL_E; sp.nff = nff; sp.ne_global = MODEL_NE; sp.e_lo = 0; sp.e_hi = MODEL_NE;
            sp.W = iq4_banks[(size_t)b].data(); sp.estride = iq4_estride; sp.w_bytes = iq4_banks[(size_t)b].bytes();
            sp.Hp = dHp.data(); sp.hpp = hpp; sp.hp_cap = dHp.size(); sp.hp_rows = HP_ROWS;
            sp.ids = d_ids_v[(size_t)l].data(); sp.ids_cap = NU;
            sp.wts = d_wts.data(); sp.wts_cap = NU;
            sp.escale = d_es.data(); sp.escale_cap = MODEL_NE;
            sp.y_out = d_y.data(); sp.y_out_cap = MODEL_E;
            cand_iq4.push_back(tpdc::XqPlan::make(sp));
        }
    }

    const xm::ActOp aop{};
    auto run_inc = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < L_NVFP4; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            nvsp::launch_down_only(d.q, inc_nv[(size_t)l * (size_t)nbanks + bi]);
            tp2m::launch_local_combine(d.q, inc_cb[(size_t)l]);
        }
        for (int i = 0; i < L_Q50; ++i) {
            const int l = L_NVFP4 + i;
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            MoeGroups gg{};
            gg.ntiles = d_nt.data(); gg.tile_exp = d_ids_v[(size_t)l].data();
            gg.tile_s0 = d_ts0.data(); gg.tile_n = d_tn.data(); gg.slots = d_sl.data();
            xqd::full1<1, 5>(d.q, xqdt::F_Q5_0, q50_banks[bi].data(), q50_estride, nff, nff, MODEL_E, gg, NU,
                             dHp.data(), hpp, false, nullptr, NU, aop, nullptr, 0, d_yk.data(), MODEL_E);
            tp2m::launch_local_combine(d.q, inc_cb[(size_t)l]);
        }
        for (int i = 0; i < L_IQ4NL; ++i) {
            const int l = L_NVFP4 + L_Q50 + i;
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            MoeGroups gg{};
            gg.ntiles = d_nt.data(); gg.tile_exp = d_ids_v[(size_t)l].data();
            gg.tile_s0 = d_ts0.data(); gg.tile_n = d_tn.data(); gg.slots = d_sl.data();
            xqd::full1<1, 5>(d.q, xqdt::F_IQ4_NL, iq4_banks[bi].data(), iq4_estride, nff, nff, MODEL_E, gg, NU,
                             dHp.data(), hpp, false, nullptr, NU, aop, nullptr, 0, d_yk.data(), MODEL_E);
            tp2m::launch_local_combine(d.q, inc_cb[(size_t)l]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = bench_now_s();
        for (int l = 0; l < L_NVFP4; ++l) {
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            tpdc::launch_nvfp4(d.q, cand_nv[(size_t)l * (size_t)nbanks + bi]);
        }
        for (int i = 0; i < L_Q50; ++i) {
            const int l = L_NVFP4 + i;
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            tpdc::launch_xq(d.q, cand_q50[(size_t)i * (size_t)nbanks + bi]);
        }
        for (int i = 0; i < L_IQ4NL; ++i) {
            const int l = L_NVFP4 + L_Q50 + i;
            const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
            tpdc::launch_xq(d.q, cand_iq4[(size_t)i * (size_t)nbanks + bi]);
        }
        d.q.wait_and_throw();
        return (bench_now_s() - t0) * 1e3;
    };
    run_abba_cold(d.q, fbuf, label, L_TOT, nbanks, rounds, run_inc, run_cand);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        const int rounds = parse_env_int_strict("BENCH_ROUNDS", 16, 1, 1000);
        const int run_exact = parse_env_int_strict("BENCH_EXACT", 1, 0, 1);
        const int run_speed = parse_env_int_strict("BENCH_SPEED", 1, 0, 1);
        const int min_banks = parse_env_int_strict("BENCH_BANKS", 4, 2, 16);

        Device d(card);
        std::printf("[bench_tp_down_combine] card=%d mode=%s rounds=%d min_banks=%d\n",
                    card,
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds, min_banks);

        // ---- Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate on ALL 4 Candidate Kernels ------------------------
        (void)query_kernel_spill<nvsp::XDownOnlyS>(d, "INC::XDownOnlyS");
        (void)query_kernel_spill<tp2m::TP2LocalCombineFlatK>(d, "INC::TP2LocalCombineFlatK");

        int spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *name) {
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s (priv/spill=%s)\n", name,
                             res.has_value() ? (std::to_string(res->first) + "/" + std::to_string(res->second)).c_str()
                                             : "UNSUPPORTED/ERR");
            }
        };
        req_zero(query_kernel_spill<tpdc::XDownCombineNvfp4K<false>>(d, "CAND::XDownCombineNvfp4<NS4=0>"),
                 "XDownCombineNvfp4<NS4=0>");
        req_zero(query_kernel_spill<tpdc::XDownCombineNvfp4K<true>>(d, "CAND::XDownCombineNvfp4<NS4=1>"),
                 "XDownCombineNvfp4<NS4=1>");
        req_zero(query_kernel_spill<tpdc::XDownCombineXqK<xq::F_Q5_0>>(d, "CAND::XDownCombineXq<Q5_0>"),
                 "XDownCombineXq<Q5_0>");
        req_zero(query_kernel_spill<tpdc::XDownCombineXqK<xq::F_IQ4_NL>>(d, "CAND::XDownCombineXq<IQ4_NL>"),
                 "XDownCombineXq<IQ4_NL>");
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d candidate kernels failed strict 0 B private & 0 B spill gate!\n", spill_fails);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (4/4 candidate kernels 0 B private & 0 B spill)\n");

        // ---- Stage 2: Live Sysman Free VRAM Preflight ----------------------------------------------------------
        {
            const size_t peak_bank = (size_t)MODEL_NE * (size_t)(MODEL_E / 16) * (size_t)(1152 / 16) * nvsp::TB;
            const int peak_nb = cold_bank_count(min_banks, peak_bank);
            const size_t comb_nv576 = (size_t)MODEL_NE * (size_t)(MODEL_E / 16) * (size_t)(576 / 16) * nvsp::TB;
            const size_t comb_q50_576 = (size_t)MODEL_NE * (size_t)(MODEL_E / 16) * xqdt::rb16_bytes(xqdt::F_Q5_0, 576);
            const size_t comb_iq4_576 = (size_t)MODEL_NE * (size_t)(MODEL_E / 16) * xqdt::rb16_bytes(xqdt::F_IQ4_NL, 576);
            const size_t comb_bank = comb_nv576 + comb_q50_576 + comb_iq4_576;
            const int comb_nb = cold_bank_count(min_banks, std::min({comb_nv576, comb_q50_576, comb_iq4_576}));
            const size_t peak_pool = std::max((size_t)peak_nb * peak_bank, (size_t)comb_nb * comb_bank);
            const size_t preflight_need = peak_pool + L2_FLUSH_BYTES + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  peak_need=%zu MiB (peak_pool=%zu MiB, full48_576=%dx%.1f MiB + 36 MiB L2 flush)\n",
                        free_bytes >> 20, preflight_need >> 20, peak_pool >> 20, comb_nb,
                        (double)comb_bank / (1024.0 * 1024.0));
            if (free_bytes < preflight_need)
                throw std::runtime_error("insufficient free VRAM");
        }

        // ---- Stage 3: Full GPU 0-ULP Bit-Exactness Suite -------------------------------------------------------
        if (run_exact) {
            int checks = 0, failures = 0, parity = 0;
            uint64_t digest = 14695981039346656037ull;

            for (int nff : {256, 320, 576, 1152}) {
                // n_ff-split (e_lo=0, e_hi=128, sloc=nullptr), escale on/off
                run_exact_nvfp4(d, MODEL_E, nff, 0, MODEL_NE, false, true, 0, 100u + (uint32_t)nff, parity++, checks, failures, digest);
                run_exact_nvfp4(d, MODEL_E, nff, 0, MODEL_NE, false, false, 0, 110u + (uint32_t)nff, parity++, checks, failures, digest);
                // expert-split (sloc!=nullptr): 0-active (+0.0f), 1-active (-0.0f), 3-active, 8-active, hostile metadata
                run_exact_nvfp4(d, MODEL_E, nff, 0, 64, true, true, 1, 120u + (uint32_t)nff, parity++, checks, failures, digest);
                run_exact_nvfp4(d, MODEL_E, nff, 64, 128, true, true, 2, 130u + (uint32_t)nff, parity++, checks, failures, digest);
                run_exact_nvfp4(d, MODEL_E, nff, 32, 64, true, true, 3, 140u + (uint32_t)nff, parity++, checks, failures, digest);
                run_exact_nvfp4(d, MODEL_E, nff, 32, 64, true, false, 0, 150u + (uint32_t)nff, parity++, checks, failures, digest);
                run_exact_nvfp4(d, MODEL_E, nff, 0, MODEL_NE, true, true, 4, 160u + (uint32_t)nff, parity++, checks, failures, digest);

                for (int fmt : {xqdt::F_Q5_0, xqdt::F_IQ4_NL}) {
                    run_exact_xq(d, fmt, MODEL_E, nff, 0, MODEL_NE, false, true, 0, 200u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                    run_exact_xq(d, fmt, MODEL_E, nff, 0, MODEL_NE, false, false, 0, 210u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                    run_exact_xq(d, fmt, MODEL_E, nff, 0, 64, true, true, 1, 220u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                    run_exact_xq(d, fmt, MODEL_E, nff, 64, 128, true, true, 2, 230u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                    run_exact_xq(d, fmt, MODEL_E, nff, 32, 64, true, true, 3, 240u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                    run_exact_xq(d, fmt, MODEL_E, nff, 0, MODEL_NE, true, true, 4, 250u + (uint32_t)(nff + fmt * 10), parity++, checks, failures, digest);
                }
            }
            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, (unsigned long long)digest);
            if (failures != 0) return 1;
        } else {
            std::printf("Stage 3 (EXACT): SKIPPED (BENCH_EXACT=0)\n");
        }

        // ---- Stage 4: 16-Round Cold-Cache Paired ABBA Shootout (exact 48-app schedule: 44 NVFP4 + 3 Q5_0 + 1 IQ4_NL)
        if (run_speed) {
            bool skip_free_flush = false;
            DevBuf<uint32_t> d_flush(d, L2_FLUSH_U32, &skip_free_flush);
            QueueDrainGuard qg_flush{d.q, skip_free_flush};
            d.q.fill<uint32_t>(d_flush.data(), 0xA5A5A5A5u, d_flush.size()).wait_and_throw();
            std::printf("\n=== Cold-Cache Paired ABBA (M=1 moe_down+tp2_combine -> fused XDownCombine, %d rounds, 36 MiB L2 flush/half) ===\n",
                        rounds);
            std::printf("%-26s | %-3s | %3s | %-9s | %-9s | %-10s | %s\n",
                        "Scenario", "App", "Bnk", "Incumbent", "Candidate", "MedDelta", "Wins");
            std::printf("---------------------------+-----+-----+-----------+-----------+------------+------\n");

            bench_nvfp4_case(d, d_flush, "NVFP4 TP4 r2/3 nff=256", 256, 44, min_banks, rounds);
            bench_nvfp4_case(d, d_flush, "NVFP4 TP4 r0/1 nff=320", 320, 44, min_banks, rounds);
            bench_nvfp4_case(d, d_flush, "NVFP4 TP2      nff=576", 576, 44, min_banks, rounds);
            bench_nvfp4_case(d, d_flush, "NVFP4 1x       nff=1152", 1152, 44, min_banks, rounds);

            bench_xq_case(d, d_flush, "XQ Q5_0   TP4  nff=320", xqdt::F_Q5_0, 320, 3, min_banks, rounds);
            bench_xq_case(d, d_flush, "XQ IQ4_NL TP4  nff=320", xqdt::F_IQ4_NL, 320, 1, min_banks, rounds);
            bench_xq_case(d, d_flush, "XQ Q5_0   TP2  nff=576", xqdt::F_Q5_0, 576, 3, min_banks, rounds);
            bench_xq_case(d, d_flush, "XQ IQ4_NL TP2  nff=576", xqdt::F_IQ4_NL, 576, 1, min_banks, rounds);

            bench_combined_48app_case(d, d_flush, "FULL48 TP4 r2/3 nff=256", 256, min_banks, rounds);
            bench_combined_48app_case(d, d_flush, "FULL48 TP4 r0/1 nff=320", 320, min_banks, rounds);
            bench_combined_48app_case(d, d_flush, "FULL48 TP2      nff=576", 576, min_banks, rounds);
        } else {
            std::printf("Stage 4 (SPEED): SKIPPED (BENCH_SPEED=0)\n");
        }

        d.q.wait_and_throw();
        std::printf("QUEUE_DRAIN_OK\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_tp_down_combine error: %s\n", e.what());
        return 1;
    }
}
