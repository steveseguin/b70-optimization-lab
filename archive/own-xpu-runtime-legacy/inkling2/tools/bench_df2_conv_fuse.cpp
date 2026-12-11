// bench_df2_conv_fuse.cpp: Tier-1 Card-0 16-round cold-L2 paired-ABBA shootout + resource gate
// for Mega-Win #57B (src/df2_conv_fuse.hpp — 5-layer DFlash2 30->20 conv launches at B=8, E=2304).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_df2_conv_fuse.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_df2_conv_fuse.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_df2_conv_fuse [card=0]
//   Env: BENCH_ROUNDS=16
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, untimed 36 MiB L2 flush per ABBA half, ink::now_s() timing.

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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/df2_conv_fuse.hpp"

using namespace ink;

namespace {

constexpr int B_DEF = dflash2::DEFAULT_B;       // 8
constexpr int E_DEF = dflash2::DEFAULT_E;       // 2304
constexpr int K_DEF = dflash2::DEFAULT_CONV_K;  // 2
constexpr int G_DEF = dflash2::DEFAULT_CONV_G;  // 16
constexpr int NL_5 = 5;                         // 5 DFlash2 layers (2 conv pairs/layer -> 10 side-0 + 10 side-1)
constexpr int N_PAIRS = NL_5 * 2;               // 10 distinct (attn + ffn) conv pairs per draft
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;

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

struct L2FlushK {
    const uint32_t *buf;
    size_t nwords;
    uint32_t *sink;
    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        uint32_t acc = 0u;
        for (size_t i = gid; i < nwords; i += stride) acc ^= buf[i];
        if (acc == 0x9e3779b9u) sink[0] = acc;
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

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ull;
    }
    return h;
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

void run_l2_flush(sycl::queue &q, const DevBuf<uint32_t> &fbuf, DevBuf<uint32_t> &fsink, bool *skip_free) {
    constexpr size_t FLUSH_WI = 256u * 256u;
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(FLUSH_WI), sycl::range<1>(256u)),
                       L2FlushK{fbuf.data(), fbuf.size(), fsink.data()});
    });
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

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_df2_conv_fuse [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        const int nrounds = env_strict_int("BENCH_ROUNDS", 16, 1, 128);
        const char *diag_tag = (nrounds < 16) ? " [diagnostic]" : "";

        Device d(card);
        bool skip_free = false;
        std::printf("bench_df2_conv_fuse [%s]%s card=%d dev='%s' B=%d E=%d rounds=%d\n",
                    fma_tag, diag_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), B_DEF, E_DEF, nrounds);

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
        const size_t need = FLUSH_BYTES + 16u * 1024u * 1024u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        int status = 0;
        // Explicit inner scope: all DevBufs & QueueDrainGuards destroy & drain BEFORE skip_free check!
        {
            const size_t be = static_cast<size_t>(B_DEF) * static_cast<size_t>(E_DEF);
            const size_t ng = static_cast<size_t>(E_DEF / G_DEF);
            const size_t dyn_n = static_cast<size_t>(B_DEF) * 2u * static_cast<size_t>(K_DEF) * ng;
            const size_t base_n = 2u * static_cast<size_t>(K_DEF) * static_cast<size_t>(E_DEF);

            DevBuf<float> d_hh(d.q, static_cast<size_t>(N_PAIRS) * be, &skip_free);
            DevBuf<float> d_ao(d.q, static_cast<size_t>(N_PAIRS) * be, &skip_free);
            DevBuf<float> d_dyn(d.q, static_cast<size_t>(N_PAIRS) * dyn_n, &skip_free);
            DevBuf<float> d_base(d.q, static_cast<size_t>(N_PAIRS) * base_n, &skip_free);
            DevBuf<float> d_x0(d.q, be, &skip_free);
            DevBuf<float> d_x_inc(d.q, be, &skip_free);
            DevBuf<float> d_x_cand(d.q, be, &skip_free);
            DevBuf<float> d_hh2(d.q, be, &skip_free);
            DevBuf<uint16_t> d_h16_inc(d.q, be, &skip_free);
            DevBuf<uint16_t> d_h16_cand(d.q, be, &skip_free);
            DevBuf<uint32_t> d_flush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
            DevBuf<uint32_t> d_fsink(d.q, 1u, &skip_free);

            {
                std::mt19937_64 rng(0x57b2026ull);
                std::normal_distribution<float> nd(0.0f, 0.85f);
                auto fill_and_up = [&](DevBuf<float> &b, float scale) {
                    std::vector<float> h(b.size());
                    for (float &v : h) v = nd(rng) * scale;
                    upload_chunked(d.q, b.data(), h.data(), h.size(), &skip_free);
                };
                fill_and_up(d_hh, 1.0f);
                fill_and_up(d_ao, 1.0f);
                fill_and_up(d_dyn, 0.35f);
                fill_and_up(d_base, 0.35f);
                fill_and_up(d_x0, 1.0f);
                std::vector<uint32_t> hf(d_flush.size(), 0x13572468u);
                upload_chunked(d.q, d_flush.data(), hf.data(), hf.size(), &skip_free);
            }

            const size_t add_nwg = (be + IncAddInplaceK::WG - 1u) / IncAddInplaceK::WG;
            std::vector<float> h_x_inc(be), h_x_cand(be);
            std::vector<uint16_t> h_h16_inc(be), h_h16_cand(be);

            // Untimed per-step 0-ULP bit-exact gate across ALL 10 side-0 + ALL 10 side-1 steps BEFORE timing
            {
                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    d.q.memcpy(d_x_inc.data(), d_x0.data(), be * sizeof(float));
                    d.q.memcpy(d_x_cand.data(), d_x0.data(), be * sizeof(float));
                    wait_checked(d.q, &skip_free);
                }
                for (int p = 0; p < N_PAIRS && status == 0; ++p) {
                    const float *hh_p = d_hh.data() + static_cast<size_t>(p) * be;
                    const float *ao_p = d_ao.data() + static_cast<size_t>(p) * be;
                    const float *dyn_p = d_dyn.data() + static_cast<size_t>(p) * dyn_n;
                    const float *base_p = d_base.data() + static_cast<size_t>(p) * base_n;

                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        dflash2::ConvPlanInput ci0{B_DEF, E_DEF, K_DEF, G_DEF, 0, hh_p, be, dyn_p, dyn_n, base_p, base_n,
                                                   d_hh2.data(), be, d_h16_inc.data(), be};
                        dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci0));
                        df2cf::ConvSide0H16Input c0{B_DEF, E_DEF, K_DEF, G_DEF, 0, hh_p, be, dyn_p, dyn_n, base_p, base_n,
                                                    d_h16_cand.data(), be};
                        df2cf::launch_conv_side0_h16(d.q, df2cf::ConvSide0H16Plan::make(c0));

                        dflash2::ConvPlanInput ci1{B_DEF, E_DEF, K_DEF, G_DEF, 1, ao_p, be, dyn_p, dyn_n, base_p, base_n,
                                                   d_hh2.data(), be, nullptr, 0};
                        dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci1));
                        d.q.submit([&](sycl::handler &hd) {
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(add_nwg * IncAddInplaceK::WG),
                                                  sycl::range<1>(IncAddInplaceK::WG)),
                                IncAddInplaceK{d_x_inc.data(), d_hh2.data(), be});
                        });
                        df2cf::ConvSide1AddInput c1{B_DEF, E_DEF, K_DEF, G_DEF, 1, ao_p, be, dyn_p, dyn_n, base_p, base_n,
                                                    d_x_cand.data(), be};
                        df2cf::launch_conv_side1_add(d.q, df2cf::ConvSide1AddPlan::make(c1));
                        wait_checked(d.q, &skip_free);
                    }
                    download_sync(d.q, h_h16_inc.data(), d_h16_inc.data(), be, &skip_free);
                    download_sync(d.q, h_h16_cand.data(), d_h16_cand.data(), be, &skip_free);
                    download_sync(d.q, h_x_inc.data(), d_x_inc.data(), be, &skip_free);
                    download_sync(d.q, h_x_cand.data(), d_x_cand.data(), be, &skip_free);
                    if (std::memcmp(h_h16_inc.data(), h_h16_cand.data(), be * sizeof(uint16_t)) != 0 ||
                        std::memcmp(h_x_inc.data(), h_x_cand.data(), be * sizeof(float)) != 0) {
                        std::fprintf(stderr, "PRE-TIMING EXACT MISMATCH at step p=%d\n", p);
                        status = 1;
                    }
                }
                if (status == 0) std::printf("Pre-timing per-step 0-ULP check: 10/10 side-0 + 10/10 side-1 EXACT\n");
            }

            auto run_seq = [&](bool cand, int mode) -> double {
                QueueDrainGuard drain{d.q, &skip_free};
                d.q.memcpy(cand ? d_x_cand.data() : d_x_inc.data(), d_x0.data(), be * sizeof(float));
                wait_checked(d.q, &skip_free);
                run_l2_flush(d.q, d_flush, d_fsink, &skip_free);

                float *x_ptr = cand ? d_x_cand.data() : d_x_inc.data();
                uint16_t *h16_ptr = cand ? d_h16_cand.data() : d_h16_inc.data();
                const double t0 = ink::now_s();

                for (int p = 0; p < N_PAIRS; ++p) {
                    const float *hh_p = d_hh.data() + static_cast<size_t>(p) * be;
                    const float *ao_p = d_ao.data() + static_cast<size_t>(p) * be;
                    const float *dyn_p = d_dyn.data() + static_cast<size_t>(p) * dyn_n;
                    const float *base_p = d_base.data() + static_cast<size_t>(p) * base_n;

                    if (mode == 0 || mode == 1) {
                        if (cand) {
                            df2cf::ConvSide0H16Input c0{B_DEF, E_DEF, K_DEF, G_DEF, 0, hh_p, be, dyn_p, dyn_n,
                                                        base_p, base_n, h16_ptr, be};
                            df2cf::launch_conv_side0_h16(d.q, df2cf::ConvSide0H16Plan::make(c0));
                        } else {
                            dflash2::ConvPlanInput ci{B_DEF, E_DEF, K_DEF, G_DEF, 0, hh_p, be, dyn_p, dyn_n,
                                                      base_p, base_n, d_hh2.data(), be, h16_ptr, be};
                            dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci));
                        }
                    }
                    if (mode == 0 || mode == 2) {
                        if (cand) {
                            df2cf::ConvSide1AddInput c1{B_DEF, E_DEF, K_DEF, G_DEF, 1, ao_p, be, dyn_p, dyn_n,
                                                        base_p, base_n, x_ptr, be};
                            df2cf::launch_conv_side1_add(d.q, df2cf::ConvSide1AddPlan::make(c1));
                        } else {
                            dflash2::ConvPlanInput ci{B_DEF, E_DEF, K_DEF, G_DEF, 1, ao_p, be, dyn_p, dyn_n,
                                                      base_p, base_n, d_hh2.data(), be, nullptr, 0};
                            dflash2::launch_conv(d.q, dflash2::ConvPlan::make(ci));
                            d.q.submit([&](sycl::handler &hd) {
                                hd.parallel_for(
                                    sycl::nd_range<1>(sycl::range<1>(add_nwg * IncAddInplaceK::WG),
                                                      sycl::range<1>(IncAddInplaceK::WG)),
                                    IncAddInplaceK{x_ptr, d_hh2.data(), be});
                            });
                        }
                    }
                }
                wait_checked(d.q, &skip_free);
                return (ink::now_s() - t0) * 1e3;
            };

            auto digest_out = [&](bool cand, int mode) -> uint64_t {
                uint64_t h = 14695981039346656037ull;
                if (mode == 0 || mode == 1) {
                    auto &hv = cand ? h_h16_cand : h_h16_inc;
                    download_sync(d.q, hv.data(), cand ? d_h16_cand.data() : d_h16_inc.data(), be, &skip_free);
                    h = fnv1a_u64(hv.data(), be * sizeof(uint16_t), h);
                }
                if (mode == 0 || mode == 2) {
                    auto &xv = cand ? h_x_cand : h_x_inc;
                    download_sync(d.q, xv.data(), cand ? d_x_cand.data() : d_x_inc.data(), be, &skip_free);
                    h = fnv1a_u64(xv.data(), be * sizeof(float), h);
                }
                return h;
            };

            if (status == 0) {
                std::printf("\n=== Stage 1: %d-Round 4-Half Cold-L2 Paired-ABBA%s (36 MiB L2 flush/half, B=%d, E=%d) ===\n",
                            nrounds, diag_tag, B_DEF, E_DEF);
                std::printf("  %-26s  %9s  %9s  %9s  %8s  %9s  %8s  %s\n",
                            "Schedule", "Inc(ms)", "Fused(ms)", "Delta", "Saved%", "Speedup_x", "ABBA", "Checksum");

                struct Case { const char *name; int mode; };
                const std::array<Case, 3> cases = {{
                    {"5L_full (30->20 launches)", 0},
                    {"5L_side0_h16 (10->10)", 1},
                    {"5L_side1_add (20->10)", 2},
                }};

                for (const auto &cs : cases) {
                    (void)run_seq(false, cs.mode);
                    (void)run_seq(true, cs.mode);

                    std::vector<double> inc_ms, cand_ms;
                    inc_ms.reserve(static_cast<size_t>(nrounds));
                    cand_ms.reserve(static_cast<size_t>(nrounds));
                    int wins = 0;
                    bool csum_ok = true;

                    for (int r = 0; r < nrounds; ++r) {
                        const double ta1 = run_seq(false, cs.mode);
                        const uint64_t ha1 = digest_out(false, cs.mode);
                        const double tb1 = run_seq(true, cs.mode);
                        const uint64_t hb1 = digest_out(true, cs.mode);
                        const double tb2 = run_seq(true, cs.mode);
                        const uint64_t hb2 = digest_out(true, cs.mode);
                        const double ta2 = run_seq(false, cs.mode);
                        const uint64_t ha2 = digest_out(false, cs.mode);

                        if (ha1 != hb1 || ha2 != hb2) csum_ok = false;
                        const double ti = 0.5 * (ta1 + ta2);
                        const double tc = 0.5 * (tb1 + tb2);
                        inc_ms.push_back(ti);
                        cand_ms.push_back(tc);
                        if (tc < ti) ++wins;
                    }

                    const double med_i = median_val(inc_ms);
                    const double med_c = median_val(cand_ms);
                    const double delta = med_c - med_i;
                    const double saved_pct = (med_i > 0.0) ? ((med_i - med_c) / med_i * 100.0) : 0.0;
                    const double speedup_x = (med_c > 0.0) ? (med_i / med_c) : 0.0;
                    std::printf("  %-26s  %9.4f  %9.4f  %+9.4f  %+7.2f%%  %8.3fx  %2d/%-2d    %s\n",
                                cs.name, med_i, med_c, delta, saved_pct, speedup_x, wins, nrounds,
                                csum_ok ? "EXACT" : "MISMATCH");
                    if (!csum_ok) { status = 1; break; }
                }
            }
            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE skip_free check!

        if (skip_free) return 1;
        if (status != 0) return status;
        std::printf("\nDONE [%s]%s\n", fma_tag, diag_tag);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
