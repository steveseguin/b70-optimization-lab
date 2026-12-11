// bench_61c_df2.cpp: Cold-L2 16-round paired ABBA benchmark on Card 3 for Win #61C-2 (df2_packed_side0.hpp)
// and Win #61C-3 (df2_attn_short1c.hpp), 5 layers/step, 36 MiB L2 flush before EVERY timed half,
// rotating multi-bank weights/KV rings, fail-closed Sysman VRAM preflight, and pre-timing 0-ULP verification.
//
// Run ONLY on Card 3: ZE_AFFINITY_MASK=3 ZES_ENABLE_SYSMAN=1 ./bench_61c_df2

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/df2_packed_side0.hpp"
#include "../src/df2_attn_short1c.hpp"

using namespace ink;

namespace {

constexpr int NLAYERS = 5;
constexpr int DF2_B = 8;
constexpr int DF2_E = 2304;
constexpr int DF2_F = 6912;
constexpr int DF2_CONV_K = 2;
constexpr int DF2_CONV_G = 16;
constexpr int DF2_NQ = 4096;
constexpr int DF2_NK = 1024;
constexpr int DF2_NV = 1024;
constexpr int DF2_WIN = 2048;
constexpr int DF2_RING = 4096;
constexpr int DF2_NCH_CAP = 64;

constexpr size_t GUARD_U32 = 32u;
constexpr size_t GUARD_U16 = 64u;
constexpr uint32_t POISON_F32_A = 0x41234567u;
constexpr uint32_t POISON_F32_B = 0x41765432u;
constexpr uint16_t POISON_H16_A = 0x3A5Au;
constexpr uint16_t POISON_H16_B = 0x35A5u;

constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

int parse_env_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < lo || x > hi) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "'");
    }
    return static_cast<int>(x);
}

uint32_t fbits(float x) noexcept { return std::bit_cast<uint32_t>(x); }

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_ev(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); } catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool ok = !(skip_free && *skip_free);
            if (ok) {
                try { wait_checked(*q, skip_free); } catch (...) { ok = false; }
            }
            if (ok) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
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

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, uint32_t salt, bool *skip_free) {
    wait_ev(q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}), skip_free);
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
};

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

void fill_repacked_q8(std::vector<uint8_t> &rep, int N, int K, uint64_t seed) {
    const size_t ntiles = static_cast<size_t>(N / dspreg::TILE_ROWS) * static_cast<size_t>(K / dspreg::TILE_K);
    rep.resize(ntiles * dspreg::TILE_BYTES);
    Rng rng(seed);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *tile = rep.data() + t * dspreg::TILE_BYTES;
        for (int i = 0; i < 512; i += 4) {
            const uint32_t u = rng.next_u32();
            std::memcpy(tile + i, &u, 4);
        }
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t d = dspreg::f32_to_f16_bits(rng.next_f32(-0.04f, 0.04f));
            tile[512 + 2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
            tile[512 + 2 * ln + 1] = static_cast<uint8_t>((d >> 8) & 0xFFu);
        }
    }
}

void fill_repacked_q4(std::vector<uint8_t> &rep, int N, int K, uint64_t seed) {
    const size_t ntiles = static_cast<size_t>(N / df2q4::TILE_ROWS) * static_cast<size_t>(K / df2q4::TILE_K);
    rep.resize(ntiles * df2q4::TILE_BYTES);
    Rng rng(seed);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *tile = rep.data() + t * df2q4::TILE_BYTES;
        for (int i = 0; i < 256; i += 4) {
            const uint32_t u = rng.next_u32();
            std::memcpy(tile + i, &u, 4);
        }
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t d = dspreg::f32_to_f16_bits(rng.next_f32(-0.06f, 0.06f));
            tile[256 + 2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
            tile[256 + 2 * ln + 1] = static_cast<uint8_t>((d >> 8) & 0xFFu);
        }
    }
}

template <class KN>
std::pair<size_t, size_t> query_res(Device &d, const char *label, bool require_zero) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    unsigned nargs = 0;
    try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[res] %-38s args=%2u  priv=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
    if (require_zero && (priv != 0u || spill != 0u)) {
        throw std::runtime_error(std::string("RESOURCE_GATE_FAIL on ") + label);
    }
    return {priv, spill};
}

template <class FnInc, class FnCand>
void run_abba_us(const char *label, sycl::queue &q, DevBuf<uint32_t> &d_flush, uint32_t &salt,
                 int rounds, int nbanks, bool *skip_free, FnInc &&fn_inc, FnCand &&fn_cand) {
    auto timed_inc = [&](int bank) -> double {
        flush_l2(q, d_flush, salt++, skip_free);
        const double t0 = ink::now_s();
        fn_inc(bank);
        wait_checked(q, skip_free);
        return (ink::now_s() - t0) * 1e6; // us
    };
    auto timed_cand = [&](int bank) -> double {
        flush_l2(q, d_flush, salt++, skip_free);
        const double t0 = ink::now_s();
        fn_cand(bank);
        wait_checked(q, skip_free);
        return (ink::now_s() - t0) * 1e6; // us
    };

    // Warmup both
    (void)timed_inc(0);
    (void)timed_cand(0);

    std::vector<double> inc_us, cand_us, delta_us;
    inc_us.reserve(rounds);
    cand_us.reserve(rounds);
    delta_us.reserve(rounds);
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const int b0 = (r * 4 + 0) % nbanks;
        const int b1 = (r * 4 + 1) % nbanks;
        const int b2 = (r * 4 + 2) % nbanks;
        const int b3 = (r * 4 + 3) % nbanks;
        const double a1 = timed_inc(b0);
        const double c1 = timed_cand(b1);
        const double c2 = timed_cand(b2);
        const double a2 = timed_inc(b3);
        const double am = 0.5 * (a1 + a2);
        const double cm = 0.5 * (c1 + c2);
        inc_us.push_back(am);
        cand_us.push_back(cm);
        delta_us.push_back(am - cm);
        if (cm < am) ++wins;
    }
    const double med_inc = median_val(inc_us);
    const double med_cand = median_val(cand_us);
    const double med_delta = median_val(delta_us);
    const double saved_pct = (med_inc > 0.0) ? (100.0 * med_delta / med_inc) : 0.0;
    std::printf("[ABBA] %-34s Inc=%7.2f us  Cand=%7.2f us  MedDelta=%+7.2f us (%+5.2f%%)  Wins=%2d/%d\n",
                label, med_inc, med_cand, med_delta, saved_pct, wins, rounds);
}

void bench_61c2(Device &d, DevBuf<uint32_t> &d_flush, uint32_t &salt, int rounds, int nbanks, bool *skip_free) {
    std::printf("\n--- Lever #61C-2: Packed Side-0 Conv -> Q8 QKV & Q4 Gate/Up/SiLU (5 layers/step) ---\n");
    const int n_groups = DF2_E / DF2_CONV_G;
    const size_t be = static_cast<size_t>(DF2_B) * DF2_E;
    const size_t dyn_el = static_cast<size_t>(DF2_B) * 2u * DF2_CONV_K * n_groups;
    const size_t base_el = 2u * DF2_CONV_K * DF2_E;
    const size_t wq_b = dspreg::repack_q8_bytes(DF2_NQ, DF2_E);
    const size_t wk_b = dspreg::repack_q8_bytes(DF2_NK, DF2_E);
    const size_t wv_b = dspreg::repack_q8_bytes(DF2_NV, DF2_E);
    const size_t wg_b = df2q4::repack_q4_bytes(DF2_F, DF2_E);
    const size_t wu_b = df2q4::repack_q4_bytes(DF2_F, DF2_E);
    const size_t yq_el = static_cast<size_t>(DF2_B) * DF2_NQ;
    const size_t yk_el = static_cast<size_t>(DF2_B) * DF2_NK;
    const size_t yv_el = static_cast<size_t>(DF2_B) * DF2_NV;
    const size_t gh_el = static_cast<size_t>(DF2_B) * DF2_F;

    const size_t bank_b = static_cast<size_t>(NLAYERS) *
                          (wq_b + wk_b + wv_b + wg_b + wu_b +
                           2u * (be + dyn_el + base_el) * sizeof(float));
    const size_t need_b = static_cast<size_t>(nbanks) * bank_b + L2_FLUSH_BYTES + (256ull << 20);
    size_t free_b = 0;
    if (!d.free_mem_opt(free_b) || free_b < need_b) {
        throw std::runtime_error("VRAM preflight failed for #61C-2");
    }
    std::printf("[vram-61C-2] free=%.1f MiB >= need=%.1f MiB (%.1f MiB/bank x %d)\n",
                free_b / 1048576.0, need_b / 1048576.0, bank_b / 1048576.0, nbanks);

    struct BankLayer {
        DevBuf<float> hid_a, dyn_a, base_a;
        DevBuf<float> hid_f, dyn_f, base_f;
        DevBuf<uint8_t> wq, wk, wv, wg, wu;
    };
    std::vector<std::array<BankLayer, NLAYERS>> banks(nbanks);
    DevBuf<uint16_t> d_xh16(d.q, be, skip_free);
    std::array<DevBuf<float>, NLAYERS> dyq_r, dyk_r, dyv_r, dyq_c, dyk_c, dyv_c;
    std::array<DevBuf<uint16_t>, NLAYERS> dgh_r, dgh_c;

    for (int l = 0; l < NLAYERS; ++l) {
        dyq_r[l] = DevBuf<float>(d.q, yq_el, skip_free);
        dyk_r[l] = DevBuf<float>(d.q, yk_el, skip_free);
        dyv_r[l] = DevBuf<float>(d.q, yv_el, skip_free);
        dyq_c[l] = DevBuf<float>(d.q, yq_el, skip_free);
        dyk_c[l] = DevBuf<float>(d.q, yk_el, skip_free);
        dyv_c[l] = DevBuf<float>(d.q, yv_el, skip_free);
        dgh_r[l] = DevBuf<uint16_t>(d.q, gh_el, skip_free);
        dgh_c[l] = DevBuf<uint16_t>(d.q, gh_el, skip_free);
    }

    std::vector<float> h_hid(be), h_dyn(dyn_el), h_base(base_el);
    std::vector<uint8_t> hwq, hwk, hwv, hwg, hwu;
    Rng rng(0x61C2B001ull);
    for (int l = 0; l < NLAYERS; ++l) {
        for (size_t i = 0; i < be; ++i) h_hid[i] = rng.next_f32(-1.5f, 1.5f);
        for (size_t i = 0; i < dyn_el; ++i) h_dyn[i] = rng.next_f32(-0.5f, 0.5f);
        for (size_t i = 0; i < base_el; ++i) h_base[i] = rng.next_f32(-0.7f, 0.7f);
        fill_repacked_q8(hwq, DF2_NQ, DF2_E, 0x61C2100ull + l * 31u);
        fill_repacked_q8(hwk, DF2_NK, DF2_E, 0x61C2200ull + l * 31u);
        fill_repacked_q8(hwv, DF2_NV, DF2_E, 0x61C2300ull + l * 31u);
        fill_repacked_q4(hwg, DF2_F, DF2_E, 0x61C2400ull + l * 31u);
        fill_repacked_q4(hwu, DF2_F, DF2_E, 0x61C2500ull + l * 31u);

        auto &bl = banks[0][l];
        bl.hid_a = DevBuf<float>(d.q, be, skip_free);
        bl.dyn_a = DevBuf<float>(d.q, dyn_el, skip_free);
        bl.base_a = DevBuf<float>(d.q, base_el, skip_free);
        bl.hid_f = DevBuf<float>(d.q, be, skip_free);
        bl.dyn_f = DevBuf<float>(d.q, dyn_el, skip_free);
        bl.base_f = DevBuf<float>(d.q, base_el, skip_free);
        bl.wq = DevBuf<uint8_t>(d.q, wq_b, skip_free);
        bl.wk = DevBuf<uint8_t>(d.q, wk_b, skip_free);
        bl.wv = DevBuf<uint8_t>(d.q, wv_b, skip_free);
        bl.wg = DevBuf<uint8_t>(d.q, wg_b, skip_free);
        bl.wu = DevBuf<uint8_t>(d.q, wu_b, skip_free);
        wait_ev(d.q.memcpy(bl.hid_a.data(), h_hid.data(), be * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.dyn_a.data(), h_dyn.data(), dyn_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.base_a.data(), h_base.data(), base_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.hid_f.data(), h_hid.data(), be * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.dyn_f.data(), h_dyn.data(), dyn_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.base_f.data(), h_base.data(), base_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.wq.data(), hwq.data(), wq_b), skip_free);
        wait_ev(d.q.memcpy(bl.wk.data(), hwk.data(), wk_b), skip_free);
        wait_ev(d.q.memcpy(bl.wv.data(), hwv.data(), wv_b), skip_free);
        wait_ev(d.q.memcpy(bl.wg.data(), hwg.data(), wg_b), skip_free);
        wait_ev(d.q.memcpy(bl.wu.data(), hwu.data(), wu_b), skip_free);
    }
    for (int b = 1; b < nbanks; ++b) {
        for (int l = 0; l < NLAYERS; ++l) {
            auto &s0 = banks[0][l];
            auto &bl = banks[b][l];
            bl.hid_a = DevBuf<float>(d.q, be, skip_free);
            bl.dyn_a = DevBuf<float>(d.q, dyn_el, skip_free);
            bl.base_a = DevBuf<float>(d.q, base_el, skip_free);
            bl.hid_f = DevBuf<float>(d.q, be, skip_free);
            bl.dyn_f = DevBuf<float>(d.q, dyn_el, skip_free);
            bl.base_f = DevBuf<float>(d.q, base_el, skip_free);
            bl.wq = DevBuf<uint8_t>(d.q, wq_b, skip_free);
            bl.wk = DevBuf<uint8_t>(d.q, wk_b, skip_free);
            bl.wv = DevBuf<uint8_t>(d.q, wv_b, skip_free);
            bl.wg = DevBuf<uint8_t>(d.q, wg_b, skip_free);
            bl.wu = DevBuf<uint8_t>(d.q, wu_b, skip_free);
            wait_ev(d.q.memcpy(bl.hid_a.data(), s0.hid_a.data(), be * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.dyn_a.data(), s0.dyn_a.data(), dyn_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.base_a.data(), s0.base_a.data(), base_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.hid_f.data(), s0.hid_f.data(), be * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.dyn_f.data(), s0.dyn_f.data(), dyn_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.base_f.data(), s0.base_f.data(), base_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.wq.data(), s0.wq.data(), wq_b), skip_free);
            wait_ev(d.q.memcpy(bl.wk.data(), s0.wk.data(), wk_b), skip_free);
            wait_ev(d.q.memcpy(bl.wv.data(), s0.wv.data(), wv_b), skip_free);
            wait_ev(d.q.memcpy(bl.wg.data(), s0.wg.data(), wg_b), skip_free);
            wait_ev(d.q.memcpy(bl.wu.data(), s0.wu.data(), wu_b), skip_free);
        }
    }

    struct LayerPlans {
        df2cf::ConvSide0H16Plan c_inc_a, c_inc_f;
        df2ps0::ConvSide0PackedPlan c_pak_a, c_pak_f;
        df2qkv::QkvPlan qkv_inc;
        df2ps0::QkvPackedPlan qkv_pak;
        df2q4::GateUpSiluPlan gus_inc;
        df2ps0::GateUpSiluPackedPlan gus_pak;
    };
    std::vector<std::vector<LayerPlans>> plans(nbanks);
    for (int b = 0; b < nbanks; ++b) {
        plans[b].reserve(NLAYERS);
        for (int l = 0; l < NLAYERS; ++l) {
            auto &bl = banks[b][l];
            df2cf::ConvSide0H16Input cia{DF2_B, DF2_E, DF2_CONV_K, DF2_CONV_G, 0,
                                         bl.hid_a.data(), be, bl.dyn_a.data(), dyn_el, bl.base_a.data(), base_el,
                                         d_xh16.data(), be};
            df2cf::ConvSide0H16Input cif{DF2_B, DF2_E, DF2_CONV_K, DF2_CONV_G, 0,
                                         bl.hid_f.data(), be, bl.dyn_f.data(), dyn_el, bl.base_f.data(), base_el,
                                         d_xh16.data(), be};
            df2ps0::ConvSide0PackedInput cpa{DF2_B, DF2_E, DF2_CONV_K, DF2_CONV_G, 0,
                                             bl.hid_a.data(), be, bl.dyn_a.data(), dyn_el, bl.base_a.data(), base_el,
                                             d_xh16.data(), be};
            df2ps0::ConvSide0PackedInput cpf{DF2_B, DF2_E, DF2_CONV_K, DF2_CONV_G, 0,
                                             bl.hid_f.data(), be, bl.dyn_f.data(), dyn_el, bl.base_f.data(), base_el,
                                             d_xh16.data(), be};
            df2qkv::QkvSpec qsi{DF2_NQ, DF2_NK, DF2_NV, DF2_E, bl.wq.data(), wq_b, bl.wk.data(), wk_b, bl.wv.data(), wv_b,
                                d_xh16.data(), be, dyq_r[l].data(), yq_el, dyk_r[l].data(), yk_el, dyv_r[l].data(), yv_el};
            df2qkv::QkvSpec qsp{DF2_NQ, DF2_NK, DF2_NV, DF2_E, bl.wq.data(), wq_b, bl.wk.data(), wk_b, bl.wv.data(), wv_b,
                                d_xh16.data(), be, dyq_c[l].data(), yq_el, dyk_c[l].data(), yk_el, dyv_c[l].data(), yv_el};
            df2q4::GateUpSiluPlanInput gsi{DF2_F, DF2_E, bl.wg.data(), wg_b, bl.wu.data(), wu_b,
                                           d_xh16.data(), be, dgh_r[l].data(), gh_el};
            df2q4::GateUpSiluPlanInput gsp{DF2_F, DF2_E, bl.wg.data(), wg_b, bl.wu.data(), wu_b,
                                           d_xh16.data(), be, dgh_c[l].data(), gh_el};
            plans[b].push_back(LayerPlans{
                df2cf::ConvSide0H16Plan::make(cia), df2cf::ConvSide0H16Plan::make(cif),
                df2ps0::ConvSide0PackedPlan::make(cpa), df2ps0::ConvSide0PackedPlan::make(cpf),
                df2qkv::QkvPlan::make(qsi), df2ps0::QkvPackedPlan::make(qsp),
                df2q4::GateUpSiluPlan::make(gsi), df2ps0::GateUpSiluPackedPlan::make(gsp)});
        }
    }

    // Pre-timing 5-layer 0-ULP sanity check (both Flat and Tile)
    for (int l = 0; l < NLAYERS; ++l) {
        (void)df2cf::launch_conv_side0_h16(d.q, plans[0][l].c_inc_a);
        (void)df2qkv::launch(d.q, plans[0][l].qkv_inc);
        (void)df2cf::launch_conv_side0_h16(d.q, plans[0][l].c_inc_f);
        (void)df2q4::launch_gate_up_silu(d.q, plans[0][l].gus_inc);
    }
    wait_checked(d.q, skip_free);
    auto verify_5l = [&](bool use_tile) {
        for (int l = 0; l < NLAYERS; ++l) {
            if (use_tile) (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[0][l].c_pak_a);
            else (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[0][l].c_pak_a);
            (void)df2ps0::launch_qkv_packed(d.q, plans[0][l].qkv_pak);
            if (use_tile) (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[0][l].c_pak_f);
            else (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[0][l].c_pak_f);
            (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[0][l].gus_pak);
        }
        wait_checked(d.q, skip_free);
        std::vector<float> hr(yq_el), hc(yq_el);
        std::vector<uint16_t> hgr(gh_el), hgc(gh_el);
        for (int l = 0; l < NLAYERS; ++l) {
            wait_ev(d.q.memcpy(hr.data(), dyq_r[l].data(), yq_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dyq_c[l].data(), yq_el * sizeof(float)), skip_free);
            for (size_t i = 0; i < yq_el; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-2 Yq 0-ULP fail");
            wait_ev(d.q.memcpy(hr.data(), dyk_r[l].data(), yk_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dyk_c[l].data(), yk_el * sizeof(float)), skip_free);
            for (size_t i = 0; i < yk_el; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-2 Yk 0-ULP fail");
            wait_ev(d.q.memcpy(hr.data(), dyv_r[l].data(), yv_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dyv_c[l].data(), yv_el * sizeof(float)), skip_free);
            for (size_t i = 0; i < yv_el; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-2 Yv 0-ULP fail");
            wait_ev(d.q.memcpy(hgr.data(), dgh_r[l].data(), gh_el * sizeof(uint16_t)), skip_free);
            wait_ev(d.q.memcpy(hgc.data(), dgh_c[l].data(), gh_el * sizeof(uint16_t)), skip_free);
            for (size_t i = 0; i < gh_el; ++i)
                if (hgr[i] != hgc[i]) throw std::runtime_error("61C-2 GH 0-ULP fail");
        }
    };
    verify_5l(false);
    verify_5l(true);
    std::printf("[sanity-61C-2] 5-layer QKV + GUS 0-ULP PASS (Flat & Tile)\n");

    // ABBA 1: Pair 1 (5L Conv0 + QKV) — Flat and Tile
    run_abba_us("61C-2 QKV Pair 5L (Flat)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2qkv::launch(d.q, plans[b][l].qkv_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_qkv_packed(d.q, plans[b][l].qkv_pak);
            }
        });

    run_abba_us("61C-2 QKV Pair 5L (Tile)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2qkv::launch(d.q, plans[b][l].qkv_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_qkv_packed(d.q, plans[b][l].qkv_pak);
            }
        });

    // ABBA 2: Pair 2 (5L Conv0 + GUS) — Flat and Tile
    run_abba_us("61C-2 GUS Pair 5L (Flat)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
                (void)df2q4::launch_gate_up_silu(d.q, plans[b][l].gus_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_f);
                (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[b][l].gus_pak);
            }
        });

    run_abba_us("61C-2 GUS Pair 5L (Tile)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
                (void)df2q4::launch_gate_up_silu(d.q, plans[b][l].gus_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_f);
                (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[b][l].gus_pak);
            }
        });

    // ABBA 3: Combined both pairs (5L = 10 conv + 5 qkv + 5 gus)
    run_abba_us("61C-2 Both Pairs 5L (Flat)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2qkv::launch(d.q, plans[b][l].qkv_inc);
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
                (void)df2q4::launch_gate_up_silu(d.q, plans[b][l].gus_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_qkv_packed(d.q, plans[b][l].qkv_pak);
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_f);
                (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[b][l].gus_pak);
            }
        });

    run_abba_us("61C-2 Both Pairs 5L (Tile)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2qkv::launch(d.q, plans[b][l].qkv_inc);
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
                (void)df2q4::launch_gate_up_silu(d.q, plans[b][l].gus_inc);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_qkv_packed(d.q, plans[b][l].qkv_pak);
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_f);
                (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[b][l].gus_pak);
            }
        });

    // Diagnostic component breakdown (5L producer-only & consumer-only)
    run_abba_us("diag: Conv0 10x (Flat)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_conv_side0_packed_flat(d.q, plans[b][l].c_pak_f);
            }
        });
    run_abba_us("diag: Conv0 10x (Tile)", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_a);
                (void)df2cf::launch_conv_side0_h16(d.q, plans[b][l].c_inc_f);
            }
        },
        [&](int b) {
            for (int l = 0; l < NLAYERS; ++l) {
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_a);
                (void)df2ps0::launch_conv_side0_packed_tile(d.q, plans[b][l].c_pak_f);
            }
        });
    run_abba_us("diag: QKV consumer 5x", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) { for (int l = 0; l < NLAYERS; ++l) (void)df2qkv::launch(d.q, plans[b][l].qkv_inc); },
        [&](int b) { for (int l = 0; l < NLAYERS; ++l) (void)df2ps0::launch_qkv_packed(d.q, plans[b][l].qkv_pak); });
    run_abba_us("diag: GUS consumer 5x", d.q, d_flush, salt, rounds, nbanks, skip_free,
        [&](int b) { for (int l = 0; l < NLAYERS; ++l) (void)df2q4::launch_gate_up_silu(d.q, plans[b][l].gus_inc); },
        [&](int b) { for (int l = 0; l < NLAYERS; ++l) (void)df2ps0::launch_gate_up_silu_packed(d.q, plans[b][l].gus_pak); });
}

void bench_61c3(Device &d, DevBuf<uint32_t> &d_flush, uint32_t &salt, int rounds, int nbanks, bool *skip_free) {
    std::printf("\n--- Lever #61C-3: Single-Chunk Short-Context df2_attn (5 layers/step) ---\n");
    constexpr int HQ = df2a1c::HQ, HKV = df2a1c::HKV, HD = df2a1c::HD, NR = df2a1c::NR;
    const size_t q_el = static_cast<size_t>(DF2_B) * HQ * HD;
    const size_t kv_el = static_cast<size_t>(DF2_B) * HKV * HD;
    const size_t ring_el = static_cast<size_t>(DF2_RING) * HKV * HD;
    const size_t pO_cap = static_cast<size_t>(HKV) * NR * DF2_NCH_CAP * HD;
    const size_t pML_cap = static_cast<size_t>(HKV) * NR * DF2_NCH_CAP;
    const size_t ah_el = q_el;

    const size_t bank_b = static_cast<size_t>(NLAYERS) *
                          ((q_el + 2u * kv_el) * sizeof(float) + 2u * ring_el * sizeof(uint16_t));
    const size_t need_b = static_cast<size_t>(nbanks) * bank_b + L2_FLUSH_BYTES + (256ull << 20);
    size_t free_b = 0;
    if (!d.free_mem_opt(free_b) || free_b < need_b) {
        throw std::runtime_error("VRAM preflight failed for #61C-3");
    }
    std::printf("[vram-61C-3] free=%.1f MiB >= need=%.1f MiB (%.1f MiB/bank x %d)\n",
                free_b / 1048576.0, need_b / 1048576.0, bank_b / 1048576.0, nbanks);

    struct BankLayer {
        DevBuf<float> q, k, v;
        DevBuf<uint16_t> K, Vv;
    };
    std::vector<std::array<BankLayer, NLAYERS>> banks(nbanks);
    std::array<DevBuf<float>, NLAYERS> dpO_r, dpM_r, dpL_r, dpO_c, dpM_c, dpL_c;
    std::array<DevBuf<uint16_t>, NLAYERS> dah_r, dah_c;
    for (int l = 0; l < NLAYERS; ++l) {
        dpO_r[l] = DevBuf<float>(d.q, pO_cap, skip_free);
        dpM_r[l] = DevBuf<float>(d.q, pML_cap, skip_free);
        dpL_r[l] = DevBuf<float>(d.q, pML_cap, skip_free);
        dpO_c[l] = DevBuf<float>(d.q, pO_cap, skip_free);
        dpM_c[l] = DevBuf<float>(d.q, pML_cap, skip_free);
        dpL_c[l] = DevBuf<float>(d.q, pML_cap, skip_free);
        dah_r[l] = DevBuf<uint16_t>(d.q, ah_el, skip_free);
        dah_c[l] = DevBuf<uint16_t>(d.q, ah_el, skip_free);
    }

    std::vector<float> hq(q_el), hk(kv_el), hv(kv_el);
    std::vector<uint16_t> hK(ring_el), hVv(ring_el);
    Rng rng(0x61C3B001ull);
    for (int l = 0; l < NLAYERS; ++l) {
        for (size_t i = 0; i < q_el; ++i) hq[i] = rng.next_f32(-1.2f, 1.2f);
        for (size_t i = 0; i < kv_el; ++i) { hk[i] = rng.next_f32(-1.2f, 1.2f); hv[i] = rng.next_f32(-1.2f, 1.2f); }
        for (size_t i = 0; i < ring_el; ++i) {
            hK[i] = dspreg::f32_to_f16_bits(rng.next_f32(-1.2f, 1.2f));
            hVv[i] = dspreg::f32_to_f16_bits(rng.next_f32(-1.2f, 1.2f));
        }
        auto &bl = banks[0][l];
        bl.q = DevBuf<float>(d.q, q_el, skip_free);
        bl.k = DevBuf<float>(d.q, kv_el, skip_free);
        bl.v = DevBuf<float>(d.q, kv_el, skip_free);
        bl.K = DevBuf<uint16_t>(d.q, ring_el, skip_free);
        bl.Vv = DevBuf<uint16_t>(d.q, ring_el, skip_free);
        wait_ev(d.q.memcpy(bl.q.data(), hq.data(), q_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.k.data(), hk.data(), kv_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.v.data(), hv.data(), kv_el * sizeof(float)), skip_free);
        wait_ev(d.q.memcpy(bl.K.data(), hK.data(), ring_el * sizeof(uint16_t)), skip_free);
        wait_ev(d.q.memcpy(bl.Vv.data(), hVv.data(), ring_el * sizeof(uint16_t)), skip_free);
    }
    for (int b = 1; b < nbanks; ++b) {
        for (int l = 0; l < NLAYERS; ++l) {
            auto &s0 = banks[0][l];
            auto &bl = banks[b][l];
            bl.q = DevBuf<float>(d.q, q_el, skip_free);
            bl.k = DevBuf<float>(d.q, kv_el, skip_free);
            bl.v = DevBuf<float>(d.q, kv_el, skip_free);
            bl.K = DevBuf<uint16_t>(d.q, ring_el, skip_free);
            bl.Vv = DevBuf<uint16_t>(d.q, ring_el, skip_free);
            wait_ev(d.q.memcpy(bl.q.data(), s0.q.data(), q_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.k.data(), s0.k.data(), kv_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.v.data(), s0.v.data(), kv_el * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(bl.K.data(), s0.K.data(), ring_el * sizeof(uint16_t)), skip_free);
            wait_ev(d.q.memcpy(bl.Vv.data(), s0.Vv.data(), ring_el * sizeof(uint16_t)), skip_free);
        }
    }

    const int nks[4] = {64, 128, 256, 320};
    for (int nk : nks) {
        const int P0 = nk - DF2_B;
        const int ch = df2a1c::short1c_choose_ch(nk);
        struct LayerP {
            df2fast::AttnFastPlan inc;
            df2a1c::AttnShort1cPlan cand;
        };
        std::vector<std::vector<LayerP>> plans(nbanks);
        for (int b = 0; b < nbanks; ++b) {
            plans[b].reserve(NLAYERS);
            for (int l = 0; l < NLAYERS; ++l) {
                auto &bl = banks[b][l];
                df2fast::AttnFastPlanInput ai_r{};
                ai_r.P0 = P0; ai_r.win = DF2_WIN; ai_r.km = DF2_RING - 1; ai_r.ch = ch; ai_r.rh = 8;
                ai_r.nch_cap = DF2_NCH_CAP; ai_r.use_fma = df2a1c::DEFAULT_USE_FMA;
                ai_r.q = bl.q.data(); ai_r.q_elems = q_el;
                ai_r.k = bl.k.data(); ai_r.k_elems = kv_el;
                ai_r.v = bl.v.data(); ai_r.v_elems = kv_el;
                ai_r.K = bl.K.data(); ai_r.K_elems = ring_el;
                ai_r.Vv = bl.Vv.data(); ai_r.Vv_elems = ring_el;
                ai_r.pO = dpO_r[l].data(); ai_r.pO_elems = pO_cap;
                ai_r.pM = dpM_r[l].data(); ai_r.pM_elems = pML_cap;
                ai_r.pL = dpL_r[l].data(); ai_r.pL_elems = pML_cap;
                ai_r.ah = dah_r[l].data(); ai_r.ah_elems = ah_el;

                df2fast::AttnFastPlanInput ai_c = ai_r;
                ai_c.pO = dpO_c[l].data(); ai_c.pM = dpM_c[l].data(); ai_c.pL = dpL_c[l].data();
                ai_c.ah = dah_c[l].data();

                plans[b].push_back(LayerP{df2fast::AttnFastPlan::make(ai_r, true),
                                          df2a1c::AttnShort1cPlan::make(ai_c, true)});
            }
        }

        // Pre-timing 5-layer 0-ULP sanity check
        for (int l = 0; l < NLAYERS; ++l) {
            if (ch == 32) {
                (void)df2fast::launch_attn_span_fast_cfg<32, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[0][l].inc);
                (void)df2a1c::launch_attn_short1c_cfg<32, df2a1c::DEFAULT_USE_FMA>(d.q, plans[0][l].cand);
            } else {
                (void)df2fast::launch_attn_span_fast_cfg<64, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[0][l].inc);
                (void)df2a1c::launch_attn_short1c_cfg<64, df2a1c::DEFAULT_USE_FMA>(d.q, plans[0][l].cand);
            }
            (void)df2fast::launch_attn_comb_fast(d.q, plans[0][l].inc);
            (void)df2fast::launch_attn_comb_fast(d.q, plans[0][l].cand.base());
        }
        wait_checked(d.q, skip_free);
        const int nch = plans[0][0].cand.nch();
        const size_t pO_n = static_cast<size_t>(HKV) * NR * nch * HD;
        const size_t pML_n = static_cast<size_t>(HKV) * NR * nch;
        std::vector<float> hr(pO_n), hc(pO_n);
        std::vector<uint16_t> har(ah_el), hac(ah_el);
        for (int l = 0; l < NLAYERS; ++l) {
            wait_ev(d.q.memcpy(hr.data(), dpO_r[l].data(), pO_n * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dpO_c[l].data(), pO_n * sizeof(float)), skip_free);
            for (size_t i = 0; i < pO_n; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-3 pO 0-ULP fail");
            wait_ev(d.q.memcpy(hr.data(), dpM_r[l].data(), pML_n * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dpM_c[l].data(), pML_n * sizeof(float)), skip_free);
            for (size_t i = 0; i < pML_n; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-3 pM 0-ULP fail");
            wait_ev(d.q.memcpy(hr.data(), dpL_r[l].data(), pML_n * sizeof(float)), skip_free);
            wait_ev(d.q.memcpy(hc.data(), dpL_c[l].data(), pML_n * sizeof(float)), skip_free);
            for (size_t i = 0; i < pML_n; ++i)
                if (fbits(hr[i]) != fbits(hc[i])) throw std::runtime_error("61C-3 pL 0-ULP fail");
            wait_ev(d.q.memcpy(har.data(), dah_r[l].data(), ah_el * sizeof(uint16_t)), skip_free);
            wait_ev(d.q.memcpy(hac.data(), dah_c[l].data(), ah_el * sizeof(uint16_t)), skip_free);
            for (size_t i = 0; i < ah_el; ++i)
                if (har[i] != hac[i]) throw std::runtime_error("61C-3 ah 0-ULP fail");
        }

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "61C-3 df2_attn 5L nk=%d CH=%d", nk, ch);
        run_abba_us(lbl, d.q, d_flush, salt, rounds, nbanks, skip_free,
            [&](int b) {
                for (int l = 0; l < NLAYERS; ++l) {
                    if (ch == 32) (void)df2fast::launch_attn_span_fast_cfg<32, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].inc);
                    else (void)df2fast::launch_attn_span_fast_cfg<64, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].inc);
                }
            },
            [&](int b) {
                for (int l = 0; l < NLAYERS; ++l) {
                    if (ch == 32) (void)df2a1c::launch_attn_short1c_cfg<32, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].cand);
                    else (void)df2a1c::launch_attn_short1c_cfg<64, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].cand);
                }
            });

        std::snprintf(lbl, sizeof(lbl), "61C-3 attn+comb 5L nk=%d CH=%d", nk, ch);
        run_abba_us(lbl, d.q, d_flush, salt, rounds, nbanks, skip_free,
            [&](int b) {
                for (int l = 0; l < NLAYERS; ++l) {
                    if (ch == 32) (void)df2fast::launch_attn_span_fast_cfg<32, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].inc);
                    else (void)df2fast::launch_attn_span_fast_cfg<64, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].inc);
                    (void)df2fast::launch_attn_comb_fast(d.q, plans[b][l].inc);
                }
            },
            [&](int b) {
                for (int l = 0; l < NLAYERS; ++l) {
                    if (ch == 32) (void)df2a1c::launch_attn_short1c_cfg<32, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].cand);
                    else (void)df2a1c::launch_attn_short1c_cfg<64, df2a1c::DEFAULT_USE_FMA>(d.q, plans[b][l].cand);
                    (void)df2fast::launch_attn_comb_fast(d.q, plans[b][l].cand.base());
                }
            });
    }
}

} // namespace

int main() {
    bool skip_free = false;
    int rc = 1;
    try {
        const int rounds = parse_env_int("BENCH_ROUNDS", 16, 1, 64);
        const int nbanks = parse_env_int("BENCH_BANKS", 4, 1, 16);

        Device d(0);
        std::printf("=== bench_61c_df2 (%s) on %s (rounds=%d, banks=%d) ===\n",
                    df2a1c::DEFAULT_USE_FMA ? "FMA" : "NO_FMA", d.name().c_str(), rounds, nbanks);

        // Stage 1: Resource Gate (0 B private / 0 B spill on ALL candidates + incumbent readout)
        (void)query_res<df2cf::ConvSide0H16K>(d, "inc ConvSide0H16K", false);
        (void)query_res<df2ps0::ConvSide0PackedFlatK>(d, "cand ConvSide0PackedFlatK", true);
        (void)query_res<df2ps0::ConvSide0PackedTileK>(d, "cand ConvSide0PackedTileK", true);
        (void)query_res<df2qkv::DspFfnQkvRegK<8>>(d, "inc DspFfnQkvRegK<8>", false);
        (void)query_res<df2ps0::DspFfnQkvRegPackedK<8>>(d, "cand DspFfnQkvRegPackedK<8>", true);
        (void)query_res<df2q4::DspQ4GateUpSiluK>(d, "inc DspQ4GateUpSiluK", false);
        (void)query_res<df2ps0::DspQ4GateUpSiluPackedK>(d, "cand DspQ4GateUpSiluPackedK", true);
        (void)query_res<df2fast::AttnSpanFastK<32, 8, df2a1c::DEFAULT_USE_FMA>>(d, "inc AttnSpanFastK<32,8>", false);
        (void)query_res<df2fast::AttnSpanFastK<64, 8, df2a1c::DEFAULT_USE_FMA>>(d, "inc AttnSpanFastK<64,8>", false);
        (void)query_res<df2a1c::AttnSpanShort1cK<32, df2a1c::DEFAULT_USE_FMA>>(d, "cand AttnSpanShort1cK<32>", true);
        (void)query_res<df2a1c::AttnSpanShort1cK<64, df2a1c::DEFAULT_USE_FMA>>(d, "cand AttnSpanShort1cK<64>", true);

        {
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg{d.q, &skip_free};
            wait_ev(d.q.fill<uint32_t>(d_flush.data(), 0xA5A55A5Au, L2_FLUSH_U32), &skip_free);
            uint32_t salt = 0x13579BDFu;

            bench_61c2(d, d_flush, salt, rounds, nbanks, &skip_free);
            bench_61c3(d, d_flush, salt, rounds, nbanks, &skip_free);
            rc = 0;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "BENCH_FATAL: %s\n", e.what());
        rc = 1;
    }
    if (skip_free) {
        std::fprintf(stderr, "BENCH_FATAL: queue drain failed\n");
        return 1;
    }
    return rc;
}
