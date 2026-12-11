// test_df2_conv_fuse.cpp: Tier-1 Card-0 GPU & CPU 0-ULP bit-exactness + fail-hard resource gate
// for Mega-Win #57B (src/df2_conv_fuse.hpp — DFlash2 Side-0 FP16-only Conv & Side-1 Conv+Residual Epilogue).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/test_df2_conv_fuse.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/test_df2_conv_fuse.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 test_df2_conv_fuse [card=0]
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, distinct finite poisons on physical prefix/suffix guards.

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/df2_conv_fuse.hpp"

using namespace ink;

namespace {

constexpr int E_DEF = dflash2::DEFAULT_E;       // 2304
constexpr int G_DEF = dflash2::DEFAULT_CONV_G;  // 16
constexpr int MAX_B_TEST = 8;
constexpr int MAX_K_TEST = 4;
constexpr size_t GUARD = 64u;                   // 256 B (f32) / 128 B (u16) -> 64B aligned payload
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
// Distinct finite non-NaN sentinels (never collide with computed NaNs or zeros)
constexpr uint32_t POISON_F32_A = 0x41234567u;  // ~10.2044439f
constexpr uint32_t POISON_F32_B = 0x41765432u;  // ~15.3955555f
constexpr uint16_t POISON_U16_A = 0x4567u;      // finite FP16 (~5.402)
constexpr uint16_t POISON_U16_B = 0x4B21u;      // finite FP16 (~14.26)

// Exact line-for-line replica of df2_detail::AddInplaceK (src/dflash2.hpp:495-509, line 507: if (i < n) a[i] += b[i];).
struct IncAddInplaceK {
    static constexpr int WG = 128;
    float *a;
    const float *b;
    size_t n;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) a[i] += b[i];
    }
};

void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            wait_checked(q, skip_free);
        } catch (...) {
        }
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
        if (n > 0) {
            if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: byte size overflow");
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr;
        o.ptr = nullptr;
        o.count = 0;
        o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q;
            ptr = o.ptr;
            count = o.count;
            skip_free = o.skip_free;
            o.q = nullptr;
            o.ptr = nullptr;
            o.count = 0;
            o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try {
                    wait_checked(*q, skip_free);
                } catch (...) {
                    can_free = false;
                }
            }
            if (can_free) {
                try {
                    sycl::free(ptr, *q);
                } catch (...) {
                }
            }
        }
        q = nullptr;
        ptr = nullptr;
        count = 0;
        skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
        }
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    }
    return static_cast<int>(v);
}

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t total = count * sizeof(T);
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK) {
        const size_t n = std::min(UPLOAD_CHUNK, total - off);
        q.memcpy(db + off, sb + off, n);
        wait_checked(q, skip_free);
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    q.memcpy(dst, src, count * sizeof(T));
    wait_checked(q, skip_free);
}

struct KernelRes {
    bool ok = false;
    size_t priv = 0;
    size_t spill = 0;
    size_t max_wg = 0;
};

template <class KN>
KernelRes query_kernel_res(Device &d, const char *label) {
    KernelRes res{};
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        res.priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        res.max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-32s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-32s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-32s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

void test_plan_validation(int &pass, int &fail) {
    auto check = [&](bool cond, const char *what) {
        if (cond) ++pass;
        else {
            ++fail;
            std::fprintf(stderr, "PLAN FAIL: %s\n", what);
        }
    };
    alignas(64) std::array<float, 64> h{}, dyn{}, base{}, xres{};
    alignas(64) std::array<uint16_t, 64> h16{};

    df2cf::ConvSide0H16Input s0{};
    s0.block_size = 2; s0.hidden_size = 16; s0.kernel_size = 2; s0.group_size = 4; s0.side = 0;
    s0.hidden = h.data(); s0.hidden_elems = 32;
    s0.dynamic = dyn.data(); s0.dynamic_elems = 32;
    s0.base = base.data(); s0.base_elems = 64;
    s0.out_h16 = h16.data(); s0.out_h16_elems = 32;
    check(df2cf::ConvSide0H16Plan::validate(s0), "side0 valid");
    { auto b = s0; b.side = 1; check(!df2cf::ConvSide0H16Plan::validate(b), "side0 rejects side=1"); }
    { auto b = s0; b.out_h16 = nullptr; check(!df2cf::ConvSide0H16Plan::validate(b), "side0 rejects null out_h16"); }
    { auto b = s0; b.out_h16 = reinterpret_cast<uint16_t *>(h.data());
      check(!df2cf::ConvSide0H16Plan::validate(b), "side0 rejects out_h16 overlap hidden"); }
    { auto b = s0; b.out_h16_elems = 31; check(!df2cf::ConvSide0H16Plan::validate(b), "side0 rejects short out_h16"); }

    df2cf::ConvSide1AddInput s1{};
    s1.block_size = 2; s1.hidden_size = 16; s1.kernel_size = 2; s1.group_size = 4; s1.side = 1;
    s1.hidden = h.data(); s1.hidden_elems = 32;
    s1.dynamic = dyn.data(); s1.dynamic_elems = 32;
    s1.base = base.data(); s1.base_elems = 64;
    s1.x_res = xres.data(); s1.x_res_elems = 32;
    check(df2cf::ConvSide1AddPlan::validate(s1), "side1 valid");
    { auto b = s1; b.side = 0; check(!df2cf::ConvSide1AddPlan::validate(b), "side1 rejects side=0"); }
    { auto b = s1; b.x_res = nullptr; check(!df2cf::ConvSide1AddPlan::validate(b), "side1 rejects null x_res"); }
    { auto b = s1; b.x_res = h.data(); check(!df2cf::ConvSide1AddPlan::validate(b), "side1 rejects x_res overlap hidden"); }
    { auto b = s1; b.x_res_elems = 31; check(!df2cf::ConvSide1AddPlan::validate(b), "side1 rejects short x_res"); }
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: test_df2_conv_fuse [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;

        int pass = 0, fail = 0;
        test_plan_validation(pass, fail);

        Device d(card);
        bool skip_free = false;
        std::printf("test_df2_conv_fuse [%s] card=%d dev='%s'\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str());

        // Stage 0: Fail-hard resource gate
        std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / max_wg >= 128) ===\n");
        const KernelRes r_s0 = query_kernel_res<df2cf::ConvSide0H16K>(d, "df2cf::ConvSide0H16K");
        const KernelRes r_s1 = query_kernel_res<df2cf::ConvSide1AddK>(d, "df2cf::ConvSide1AddK");
        (void)query_kernel_res<dflash2::ConvK>(d, "inc::dflash2::ConvK");
        (void)query_kernel_res<IncAddInplaceK>(d, "inc::AddInplaceK");
        if (!r_s0.ok || r_s0.priv != 0u || r_s0.spill != 0u || r_s0.max_wg < 128u ||
            !r_s1.ok || r_s1.priv != 0u || r_s1.spill != 0u || r_s1.max_wg < 128u) {
            std::fprintf(stderr, "ABORT: resource gate failed!\n");
            return 2;
        }

        // Fail-closed live Sysman VRAM preflight
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: NOT LIVE");
        }
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t need = 16u * 1024u * 1024u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        // Explicit inner scope: all DevBufs and QueueDrainGuards destroy & drain BEFORE checking skip_free!
        {
            const size_t max_be = static_cast<size_t>(MAX_B_TEST) * static_cast<size_t>(E_DEF);
            const size_t max_ng = static_cast<size_t>(E_DEF / G_DEF);
            const size_t max_dyn = static_cast<size_t>(MAX_B_TEST) * 2u * static_cast<size_t>(MAX_K_TEST) * max_ng;
            const size_t max_base = 2u * static_cast<size_t>(MAX_K_TEST) * static_cast<size_t>(E_DEF);

            DevBuf<float> d_hidden(d.q, max_be, &skip_free);
            DevBuf<float> d_dyn(d.q, max_dyn, &skip_free);
            DevBuf<float> d_base(d.q, max_base, &skip_free);
            DevBuf<float> d_hh2_inc(d.q, GUARD + max_be + GUARD, &skip_free);
            DevBuf<float> d_hh2_canary(d.q, GUARD + max_be + GUARD, &skip_free);
            DevBuf<uint16_t> d_h16_inc(d.q, GUARD + max_be + GUARD, &skip_free);
            DevBuf<uint16_t> d_h16_cand(d.q, GUARD + max_be + GUARD, &skip_free);
            DevBuf<float> d_x_inc(d.q, GUARD + max_be + GUARD, &skip_free);
            DevBuf<float> d_x_cand(d.q, GUARD + max_be + GUARD, &skip_free);

            std::vector<float> h_hidden(max_be), h_dyn(max_dyn), h_base(max_base), h_x0(max_be);
            std::vector<float> h_f32_inc(GUARD + max_be + GUARD), h_f32_cand(GUARD + max_be + GUARD),
                h_f32_can(GUARD + max_be + GUARD), h_hh2_dl(GUARD + max_be + GUARD);
            std::vector<uint16_t> h_u16_inc(GUARD + max_be + GUARD), h_u16_cand(GUARD + max_be + GUARD);

            std::mt19937_64 rng(0x57b00001ull);
            std::normal_distribution<float> nd(0.0f, 1.25f);

            auto run_case = [&](int B, int E_cur, int K, bool edge_values, const char *label) {
                const size_t be = static_cast<size_t>(B) * static_cast<size_t>(E_cur);
                const size_t ng = static_cast<size_t>(E_cur / G_DEF);
                const size_t dyn_n = static_cast<size_t>(B) * 2u * static_cast<size_t>(K) * ng;
                const size_t base_n = 2u * static_cast<size_t>(K) * static_cast<size_t>(E_cur);

                for (size_t i = 0; i < be; ++i) {
                    h_hidden[i] = nd(rng);
                    h_x0[i] = nd(rng);
                }
                for (size_t i = 0; i < dyn_n; ++i) h_dyn[i] = nd(rng) * 0.4f;
                for (size_t i = 0; i < base_n; ++i) h_base[i] = nd(rng) * 0.4f;

                if (edge_values) {
                    // Deterministic unit weight (w = 1.0f at tap=0, 0.0f at tap>=1) for group g=0 (channels 0..15)
                    // so every special-value channel hits its exact literal IEEE-754 output bits!
                    for (int side = 0; side < 2; ++side) {
                        for (int tap = 0; tap < K; ++tap) {
                            const size_t bo =
                                (static_cast<size_t>(side) * static_cast<size_t>(K) + static_cast<size_t>(tap)) *
                                static_cast<size_t>(E_cur);
                            for (int c = 0; c < G_DEF; ++c) h_base[bo + static_cast<size_t>(c)] = (tap == 0) ? 1.0f : 0.0f;
                        }
                    }
                    for (size_t i = 0; i < dyn_n; ++i) {
                        if ((i % ng) == 0u) h_dyn[i] = 0.0f;
                    }
                    for (int t = 0; t < B; ++t) {
                        const size_t r = static_cast<size_t>(t) * static_cast<size_t>(E_cur);
                        h_hidden[r + 0] = -0.0f;                    // -0.0h (0x8000), -0.0f + -0.0f = -0.0f
                        h_hidden[r + 1] = +0.0f;                    // +0.0h (0x0000), -0.0f + +0.0f = +0.0f
                        h_hidden[r + 2] = 1.0e-40f;                 // FP32 subnormal -> 0x0000h, exact FP32
                        h_hidden[r + 3] = -1.0e-40f;                // neg FP32 subnormal -> 0x8000h, exact FP32
                        h_hidden[r + 4] = 0x1p-24f;                 // smallest +FP16 subnormal -> 0x0001u
                        h_hidden[r + 5] = -0x1p-24f;                // smallest -FP16 subnormal -> 0x8001u
                        h_hidden[r + 6] = 65504.0f;                 // max finite FP16 -> 0x7BFFu
                        h_hidden[r + 7] = 65520.0f;                 // exact FP16 overflow threshold -> +Inf (0x7C00u)
                        h_hidden[r + 8] = -65520.0f;                // neg overflow threshold -> -Inf (0xFC00u)
                        h_hidden[r + 9] = 70000.0f;                 // > max FP16 -> +Inf (0x7C00u)
                        h_hidden[r + 10] = -70000.0f;               // < -max FP16 -> -Inf (0xFC00u)
                        h_hidden[r + 11] = 1.0f + 0x1p-11f;         // RN-even tie -> 1.0h (0x3C00u)
                        h_hidden[r + 12] = 1.0f + 3.0f * 0x1p-11f;  // RN-even tie -> 0x3C02u

                        h_x0[r + 0] = -0.0f;
                        h_x0[r + 1] = -0.0f;
                        h_x0[r + 2] = 0.0f;
                        h_x0[r + 3] = 0.0f;
                        h_x0[r + 6] = 16.0f;
                        h_x0[r + 7] = 0.0f;
                    }
                }

                upload_chunked(d.q, d_hidden.data(), h_hidden.data(), be, &skip_free);
                upload_chunked(d.q, d_dyn.data(), h_dyn.data(), dyn_n, &skip_free);
                upload_chunked(d.q, d_base.data(), h_base.data(), base_n, &skip_free);

                // ---- Side 0: dflash2::ConvK (writes hh2 + h16) vs df2cf::ConvSide0H16K (writes ONLY h16) ----
                {
                    std::vector<float> pfa(d_hh2_inc.size(), std::bit_cast<float>(POISON_F32_A));
                    std::vector<float> pfb(d_hh2_canary.size(), std::bit_cast<float>(POISON_F32_B));
                    std::vector<uint16_t> pua(d_h16_inc.size(), POISON_U16_A);
                    std::vector<uint16_t> pub(d_h16_cand.size(), POISON_U16_B);
                    upload_chunked(d.q, d_hh2_inc.data(), pfa.data(), pfa.size(), &skip_free);
                    upload_chunked(d.q, d_hh2_canary.data(), pfb.data(), pfb.size(), &skip_free);
                    upload_chunked(d.q, d_h16_inc.data(), pua.data(), pua.size(), &skip_free);
                    upload_chunked(d.q, d_h16_cand.data(), pub.data(), pub.size(), &skip_free);

                    dflash2::ConvPlanInput ci{};
                    ci.block_size = B; ci.hidden_size = E_cur; ci.kernel_size = K; ci.group_size = G_DEF; ci.side = 0;
                    ci.hidden = d_hidden.data(); ci.hidden_elems = be;
                    ci.dynamic = d_dyn.data(); ci.dynamic_elems = dyn_n;
                    ci.base = d_base.data(); ci.base_elems = base_n;
                    ci.out = d_hh2_inc.data() + GUARD; ci.out_elems = be;
                    ci.out_h16 = d_h16_inc.data() + GUARD; ci.out_h16_elems = be;

                    df2cf::ConvSide0H16Input c0{};
                    c0.block_size = B; c0.hidden_size = E_cur; c0.kernel_size = K; c0.group_size = G_DEF; c0.side = 0;
                    c0.hidden = d_hidden.data(); c0.hidden_elems = be;
                    c0.dynamic = d_dyn.data(); c0.dynamic_elems = dyn_n;
                    c0.base = d_base.data(); c0.base_elems = base_n;
                    c0.out_h16 = d_h16_cand.data() + GUARD; c0.out_h16_elems = be;

                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci));
                        df2cf::launch_conv_side0_h16(d.q, df2cf::ConvSide0H16Plan::make(c0));
                        wait_checked(d.q, &skip_free);
                    }

                    download_sync(d.q, h_u16_inc.data(), d_h16_inc.data(), h_u16_inc.size(), &skip_free);
                    download_sync(d.q, h_u16_cand.data(), d_h16_cand.data(), h_u16_cand.size(), &skip_free);
                    download_sync(d.q, h_f32_can.data(), d_hh2_canary.data(), h_f32_can.size(), &skip_free);
                    download_sync(d.q, h_hh2_dl.data(), d_hh2_inc.data(), h_hh2_dl.size(), &skip_free);

                    std::vector<uint16_t> h_u16_cpu(be, POISON_U16_B);
                    df2cf::ConvSide0H16Input c0_cpu = c0;
                    c0_cpu.hidden = h_hidden.data(); c0_cpu.dynamic = h_dyn.data(); c0_cpu.base = h_base.data();
                    c0_cpu.out_h16 = h_u16_cpu.data();
                    df2cf::conv_side0_h16_host(df2cf::ConvSide0H16Plan::make(c0_cpu));

                    bool ok = true;
                    const char *why = "";
                    for (size_t i = 0; i < GUARD && ok; ++i) {
                        if (h_u16_inc[i] != POISON_U16_A || h_u16_cand[i] != POISON_U16_B) { ok = false; why = "side0 h16 prefix clobbered"; }
                        if (std::bit_cast<uint32_t>(h_hh2_dl[i]) != POISON_F32_A) { ok = false; why = "side0 hh2_inc prefix clobbered"; }
                    }
                    for (size_t i = GUARD + be; i < h_u16_cand.size() && ok; ++i) {
                        if (h_u16_inc[i] != POISON_U16_A || h_u16_cand[i] != POISON_U16_B) { ok = false; why = "side0 h16 tail/suffix clobbered"; }
                        if (std::bit_cast<uint32_t>(h_hh2_dl[i]) != POISON_F32_A) { ok = false; why = "side0 hh2_inc tail/suffix clobbered"; }
                    }
                    for (size_t i = 0; i < h_f32_can.size() && ok; ++i) {
                        if (std::bit_cast<uint32_t>(h_f32_can[i]) != POISON_F32_B) { ok = false; why = "side0 FP32 canary touched"; }
                    }
                    for (size_t i = 0; i < be && ok; ++i) {
                        if (h_u16_cand[GUARD + i] != h_u16_inc[GUARD + i]) { ok = false; why = "side0 GPU vs GPU bit mismatch"; }
                        if (h_u16_cand[GUARD + i] != h_u16_cpu[i]) { ok = false; why = "side0 GPU vs CPU bit mismatch"; }
                    }
                    if (ok && edge_values) {
                        // Assert literal expected FP16 bits at t=0 (channels 0..12).
                        // For ch0 (-0.0f): 1 effective tap preserves -0.0f (0x8000); >=2 taps add (+0.0f * +0.0f) -> +0.0f (0x0000).
                        const uint16_t ch0_h16 = (std::min(B, K) == 1) ? 0x8000u : 0x0000u;
                        const std::array<std::pair<int, uint16_t>, 13> exp_h16 = {{
                            {0, ch0_h16}, {1, 0x0000u}, {2, 0x0000u}, {3, 0x8000u},
                            {4, 0x0001u}, {5, 0x8001u}, {6, 0x7BFFu}, {7, 0x7C00u},
                            {8, 0xFC00u}, {9, 0x7C00u}, {10, 0xFC00u}, {11, 0x3C00u}, {12, 0x3C02u},
                        }};
                        for (auto [ch, want] : exp_h16) {
                            if (h_u16_cand[GUARD + static_cast<size_t>(ch)] != want) {
                                ok = false; why = "side0 literal edge FP16 bit mismatch"; break;
                            }
                        }
                    }
                    if (ok) ++pass;
                    else { ++fail; std::fprintf(stderr, "FAIL side0 %s: %s\n", label, why); }
                }

                // ---- Side 1: dflash2::ConvK + IncAddInplaceK vs df2cf::ConvSide1AddK ----
                {
                    std::vector<float> x_init_a(d_x_inc.size(), std::bit_cast<float>(POISON_F32_A));
                    std::vector<float> x_init_b(d_x_cand.size(), std::bit_cast<float>(POISON_F32_B));
                    std::memcpy(x_init_a.data() + GUARD, h_x0.data(), be * sizeof(float));
                    std::memcpy(x_init_b.data() + GUARD, h_x0.data(), be * sizeof(float));
                    std::vector<float> pfa(d_hh2_inc.size(), std::bit_cast<float>(POISON_F32_A));
                    upload_chunked(d.q, d_hh2_inc.data(), pfa.data(), pfa.size(), &skip_free);
                    upload_chunked(d.q, d_x_inc.data(), x_init_a.data(), x_init_a.size(), &skip_free);
                    upload_chunked(d.q, d_x_cand.data(), x_init_b.data(), x_init_b.size(), &skip_free);

                    dflash2::ConvPlanInput ci{};
                    ci.block_size = B; ci.hidden_size = E_cur; ci.kernel_size = K; ci.group_size = G_DEF; ci.side = 1;
                    ci.hidden = d_hidden.data(); ci.hidden_elems = be;
                    ci.dynamic = d_dyn.data(); ci.dynamic_elems = dyn_n;
                    ci.base = d_base.data(); ci.base_elems = base_n;
                    ci.out = d_hh2_inc.data() + GUARD; ci.out_elems = be;
                    ci.out_h16 = nullptr; ci.out_h16_elems = 0;

                    df2cf::ConvSide1AddInput c1{};
                    c1.block_size = B; c1.hidden_size = E_cur; c1.kernel_size = K; c1.group_size = G_DEF; c1.side = 1;
                    c1.hidden = d_hidden.data(); c1.hidden_elems = be;
                    c1.dynamic = d_dyn.data(); c1.dynamic_elems = dyn_n;
                    c1.base = d_base.data(); c1.base_elems = base_n;
                    c1.x_res = d_x_cand.data() + GUARD; c1.x_res_elems = be;

                    const size_t add_nwg = (be + IncAddInplaceK::WG - 1u) / IncAddInplaceK::WG;
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci));
                        d.q.submit([&](sycl::handler &hd) {
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(add_nwg * IncAddInplaceK::WG), sycl::range<1>(IncAddInplaceK::WG)),
                                IncAddInplaceK{d_x_inc.data() + GUARD, d_hh2_inc.data() + GUARD, be});
                        });
                        df2cf::launch_conv_side1_add(d.q, df2cf::ConvSide1AddPlan::make(c1));
                        wait_checked(d.q, &skip_free);
                    }

                    download_sync(d.q, h_f32_inc.data(), d_x_inc.data(), h_f32_inc.size(), &skip_free);
                    download_sync(d.q, h_f32_cand.data(), d_x_cand.data(), h_f32_cand.size(), &skip_free);
                    download_sync(d.q, h_hh2_dl.data(), d_hh2_inc.data(), h_hh2_dl.size(), &skip_free);

                    std::vector<float> h_x_cpu = h_x0;
                    df2cf::ConvSide1AddInput c1_cpu = c1;
                    c1_cpu.hidden = h_hidden.data(); c1_cpu.dynamic = h_dyn.data(); c1_cpu.base = h_base.data();
                    c1_cpu.x_res = h_x_cpu.data();
                    df2cf::conv_side1_add_host(df2cf::ConvSide1AddPlan::make(c1_cpu));

                    bool ok = true;
                    const char *why = "";
                    for (size_t i = 0; i < GUARD && ok; ++i) {
                        if (std::bit_cast<uint32_t>(h_f32_inc[i]) != POISON_F32_A ||
                            std::bit_cast<uint32_t>(h_f32_cand[i]) != POISON_F32_B) {
                            ok = false; why = "side1 x_res prefix clobbered";
                        }
                        if (std::bit_cast<uint32_t>(h_hh2_dl[i]) != POISON_F32_A) {
                            ok = false; why = "side1 hh2_inc prefix clobbered";
                        }
                    }
                    for (size_t i = GUARD + be; i < h_f32_cand.size() && ok; ++i) {
                        if (std::bit_cast<uint32_t>(h_f32_inc[i]) != POISON_F32_A ||
                            std::bit_cast<uint32_t>(h_f32_cand[i]) != POISON_F32_B) {
                            ok = false; why = "side1 x_res tail/suffix clobbered";
                        }
                        if (std::bit_cast<uint32_t>(h_hh2_dl[i]) != POISON_F32_A) {
                            ok = false; why = "side1 hh2_inc tail/suffix clobbered";
                        }
                    }
                    for (size_t i = 0; i < be && ok; ++i) {
                        const uint32_t bi = std::bit_cast<uint32_t>(h_f32_inc[GUARD + i]);
                        const uint32_t bc = std::bit_cast<uint32_t>(h_f32_cand[GUARD + i]);
                        const uint32_t bh = std::bit_cast<uint32_t>(h_x_cpu[i]);
                        if (bc != bi) { ok = false; why = "side1 GPU vs GPU bit mismatch"; }
                        if (bc != bh) { ok = false; why = "side1 GPU vs CPU bit mismatch"; }
                    }
                    if (ok && edge_values) {
                        // Assert literal expected FP32 residual bits at t=0:
                        //   ch0: 1 effective tap -> (-0.0f)+(-0.0f)=-0.0f (0x80000000u); >=2 taps -> (-0.0f)+(+0.0f)=+0.0f (0x00000000u)
                        //   ch1: (-0.0f) + (+0.0f) = +0.0f (0x00000000u)
                        //   ch2: (+0.0f) + 1e-40f  = 1e-40f
                        //   ch3: (+0.0f) + (-1e-40f) = -1e-40f
                        //   ch6: 16.0f + 65504.0f  = 65520.0f
                        //   ch7: 0.0f + 65520.0f   = 65520.0f
                        const uint32_t ch0_f32 = (std::min(B, K) == 1) ? 0x80000000u : 0x00000000u;
                        const std::array<std::pair<int, uint32_t>, 6> exp_f32 = {{
                            {0, ch0_f32},
                            {1, 0x00000000u},
                            {2, std::bit_cast<uint32_t>(1.0e-40f)},
                            {3, std::bit_cast<uint32_t>(-1.0e-40f)},
                            {6, std::bit_cast<uint32_t>(65520.0f)},
                            {7, std::bit_cast<uint32_t>(65520.0f)},
                        }};
                        for (auto [ch, want] : exp_f32) {
                            if (std::bit_cast<uint32_t>(h_f32_cand[GUARD + static_cast<size_t>(ch)]) != want) {
                                ok = false; why = "side1 literal edge FP32 bit mismatch"; break;
                            }
                        }
                    }
                    if (ok) ++pass;
                    else { ++fail; std::fprintf(stderr, "FAIL side1 %s: %s\n", label, why); }
                }
            };

            std::printf("\n=== Stage 1: GPU vs GPU Incumbent & CPU Reference 0-ULP Matrix (B=1..8, K=1,2,4, padded WG) ===\n");
            for (int B = 1; B <= MAX_B_TEST; ++B) {
                const std::string lbl = "B=" + std::to_string(B) + "_E=2304_K=2";
                run_case(B, E_DEF, 2, false, lbl.c_str());
            }
            run_case(8, E_DEF, 1, false, "B=8_E=2304_K=1");
            run_case(8, E_DEF, 4, false, "B=8_E=2304_K=4");
            run_case(1, 144, 2, false, "B=1_E=144_padded_wg_early_return"); // 144 % 128 != 0!
            run_case(8, E_DEF, 2, true, "B=8_E=2304_K=2_deterministic_edges");
            run_case(1, E_DEF, 2, true, "B=1_E=2304_K=2_causal_edges");

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE skip_free check!

        if (skip_free) return 1;
        std::printf("\ntest_df2_conv_fuse [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
        return fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
