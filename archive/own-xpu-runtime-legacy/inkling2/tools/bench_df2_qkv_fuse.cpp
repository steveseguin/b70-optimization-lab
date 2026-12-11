// bench_df2_qkv_fuse.cpp: Tier-1 Card-0 resource gate + cold-L2 16-round paired ABBA shootout
// for Mega-Win #58B (src/df2_qkv_fuse.hpp — Fused DFlash2 Q+K+V Row-Dispatched FP16-DPAS Q8_0 Projection).
//
// Stages:
//   1. Fail-hard 0 B private & 0 B spill gate on df2qkv::DspFfnQkvRegK<8> (+ incumbent readout).
//   2. Fail-closed live Sysman free VRAM preflight covering rotating multi-bank 5-layer weights + 36 MiB L2 flush + 256 MiB.
//   3. Pre-timing untimed 5-layer per-layer raw uint32_t 0-ULP verification on ALL 5 x 3 outputs (Yq, Yk, Yv + guards)
//      vs live 15 x dspreg::launch_ks<8>.
//   4. 16-round 4-half cold-L2 (36 MiB L2 flush before EVERY timed half + rotating weight banks) paired ABBA
//      timing both:
//        * 5-layer DFlash2 step schedule (15 launches -> 5 launches, exact live count)
//        * 1-layer schedule (3 launches -> 1 launch)
//      using ink::now_s(), printing Incumbent, Candidate, MedDelta, Saved%, Speedup_x, ABBA Wins, and [diagnostic]
//      if rounds < 16.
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
#include "../src/df2_qkv_fuse.hpp"

using namespace ink;
namespace qkv = ink::df2qkv;

namespace {

constexpr int NLAYERS = 5;
constexpr size_t GUARD_EL = 32u;
constexpr uint32_t POISON_A = 0x41234567u;
constexpr uint32_t POISON_B = 0x41765432u;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

int parse_env_int_strict(const char *name, int def, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (v == nullptr) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < static_cast<long>(min_v) || x > static_cast<long>(max_v)) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "' (expected integer in [" +
                                    std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
    }
    return static_cast<int>(x);
}

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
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
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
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
    wait_event_checked(q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}), skip_free);
}

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dst), bits, n), skip_free);
}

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
            std::printf("[resource] %-38s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-38s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-38s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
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

void fill_repacked_fast(std::vector<uint8_t> &rep, int N, int K, uint64_t seed) {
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

bool check_buf_0ulp(const char *tag, int layer, const std::vector<float> &hr, const std::vector<float> &hc, size_t elems) {
    for (size_t g = 0; g < GUARD_EL; ++g) {
        const size_t tail = GUARD_EL + elems + g;
        if (fbits(hr[g]) != POISON_A || fbits(hr[tail]) != POISON_A ||
            fbits(hc[g]) != POISON_B || fbits(hc[tail]) != POISON_B) {
            std::fprintf(stderr, "SANITY_GUARD_FAIL L%d %s g=%zu\n", layer, tag, g);
            return false;
        }
    }
    for (size_t i = 0; i < elems; ++i) {
        if (fbits(hr[GUARD_EL + i]) != fbits(hc[GUARD_EL + i])) {
            std::fprintf(stderr, "SANITY_0ULP_FAIL L%d %s idx=%zu ref=0x%08x cand=0x%08x\n",
                         layer, tag, i, fbits(hr[GUARD_EL + i]), fbits(hc[GUARD_EL + i]));
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    bool skip_free = false;
    int rc = 1;
    try {
        const int rounds = parse_env_int_strict("DF2QKV_ROUNDS", 16, 1, 64);
        const int nbanks = parse_env_int_strict("DF2QKV_BANKS", 4, 1, 16);

        Device d(0);
        std::printf("=== bench_df2_qkv_fuse (#58B) on %s (rounds=%d, banks=%d)%s ===\n",
                    d.name().c_str(), rounds, nbanks, rounds < 16 ? " [diagnostic]" : "");

        // Stage 1: Fail-hard 0 B private & 0 B spill gate
        (void)query_kernel_spill<dspreg::DspFfnRegK<8>>(d, "incumbent DspFfnRegK<8>");
        const auto cand_res = query_kernel_spill<qkv::DspFfnQkvRegK<8>>(d, "candidate DspFfnQkvRegK<8>");
        if (!cand_res.has_value() || cand_res->first != 0u || cand_res->second != 0u) {
            std::fprintf(stderr, "RESOURCE_GATE_FAIL: DspFfnQkvRegK<8> requires 0 B private and 0 B spill\n");
            return 1;
        }

        // Stage 2: Live Sysman VRAM preflight
        const size_t wq_b = dspreg::repack_q8_bytes(qkv::DF2_NQ, qkv::DF2_K);
        const size_t wk_b = dspreg::repack_q8_bytes(qkv::DF2_NK, qkv::DF2_K);
        const size_t wv_b = dspreg::repack_q8_bytes(qkv::DF2_NV, qkv::DF2_K);
        const size_t x_el = static_cast<size_t>(qkv::SLOTS) * qkv::DF2_K;
        const size_t yq_el = static_cast<size_t>(qkv::SLOTS) * qkv::DF2_NQ;
        const size_t yk_el = static_cast<size_t>(qkv::SLOTS) * qkv::DF2_NK;
        const size_t yv_el = static_cast<size_t>(qkv::SLOTS) * qkv::DF2_NV;
        const size_t yq_tot = GUARD_EL + yq_el + GUARD_EL;
        const size_t yk_tot = GUARD_EL + yk_el + GUARD_EL;
        const size_t yv_tot = GUARD_EL + yv_el + GUARD_EL;

        const size_t bank_bytes = static_cast<size_t>(NLAYERS) * (wq_b + wk_b + wv_b + x_el * sizeof(uint16_t));
        const size_t out_bytes = 2u * static_cast<size_t>(NLAYERS) * (yq_tot + yk_tot + yv_tot) * sizeof(float);
        const size_t need_bytes = static_cast<size_t>(nbanks) * bank_bytes + out_bytes + L2_FLUSH_BYTES + (256ull << 20);
        size_t free_bytes = 0;
        if (!d.free_mem_opt(free_bytes) || free_bytes < need_bytes) {
            std::fprintf(stderr, "VRAM_PREFLIGHT_FAIL: free=%.1f MiB need=%.1f MiB\n",
                         static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(need_bytes) / (1024.0 * 1024.0));
            return 1;
        }
        std::printf("[vram] live Sysman free=%.1f MiB >= need=%.1f MiB (%.1f MiB/bank x %d) OK\n",
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(bank_bytes) / (1024.0 * 1024.0), nbanks);

        // Explicit inner cleanup scope: all DevBuf & QueueDrainGuard destroyed before skip_free check
        {
            // Host buffers declared BEFORE DevBufs & QueueDrainGuard
            std::vector<uint8_t> hwq, hwk, hwv;
            std::vector<uint16_t> hx(x_el);
            std::vector<float> hyq_r(yq_tot), hyk_r(yk_tot), hyv_r(yv_tot);
            std::vector<float> hyq_c(yq_tot), hyk_c(yk_tot), hyv_c(yv_tot);

            struct BankLayer {
                DevBuf<uint8_t> wq, wk, wv;
                DevBuf<uint16_t> x;
            };
            std::vector<std::array<BankLayer, NLAYERS>> banks(static_cast<size_t>(nbanks));
            std::array<DevBuf<float>, NLAYERS> dyq_r, dyk_r, dyv_r, dyq_c, dyk_c, dyv_c;
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg{d.q, &skip_free};

            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0xA5A55A5Au, L2_FLUSH_U32), &skip_free);

            for (int l = 0; l < NLAYERS; ++l) {
                dyq_r[l] = DevBuf<float>(d.q, yq_tot, &skip_free);
                dyk_r[l] = DevBuf<float>(d.q, yk_tot, &skip_free);
                dyv_r[l] = DevBuf<float>(d.q, yv_tot, &skip_free);
                dyq_c[l] = DevBuf<float>(d.q, yq_tot, &skip_free);
                dyk_c[l] = DevBuf<float>(d.q, yk_tot, &skip_free);
                dyv_c[l] = DevBuf<float>(d.q, yv_tot, &skip_free);
                fill_dev_u32_f32(d.q, dyq_r[l].data(), yq_tot, POISON_A, &skip_free);
                fill_dev_u32_f32(d.q, dyk_r[l].data(), yk_tot, POISON_A, &skip_free);
                fill_dev_u32_f32(d.q, dyv_r[l].data(), yv_tot, POISON_A, &skip_free);
                fill_dev_u32_f32(d.q, dyq_c[l].data(), yq_tot, POISON_B, &skip_free);
                fill_dev_u32_f32(d.q, dyk_c[l].data(), yk_tot, POISON_B, &skip_free);
                fill_dev_u32_f32(d.q, dyv_c[l].data(), yv_tot, POISON_B, &skip_free);
            }

            // Initialize bank 0 on host & upload; replicate to other banks via device memcpy with distinct X
            Rng xrng(0x58B12345ull);
            for (int l = 0; l < NLAYERS; ++l) {
                fill_repacked_fast(hwq, qkv::DF2_NQ, qkv::DF2_K, 0x58B1000ull + static_cast<uint64_t>(l) * 17u);
                fill_repacked_fast(hwk, qkv::DF2_NK, qkv::DF2_K, 0x58B2000ull + static_cast<uint64_t>(l) * 17u);
                fill_repacked_fast(hwv, qkv::DF2_NV, qkv::DF2_K, 0x58B3000ull + static_cast<uint64_t>(l) * 17u);
                for (size_t i = 0; i < x_el; ++i) hx[i] = dspreg::f32_to_f16_bits(xrng.next_f32(-1.5f, 1.5f));

                banks[0][l].wq = DevBuf<uint8_t>(d.q, wq_b, &skip_free);
                banks[0][l].wk = DevBuf<uint8_t>(d.q, wk_b, &skip_free);
                banks[0][l].wv = DevBuf<uint8_t>(d.q, wv_b, &skip_free);
                banks[0][l].x = DevBuf<uint16_t>(d.q, x_el, &skip_free);
                upload_sync(d.q, banks[0][l].wq.data(), hwq.data(), wq_b, &skip_free);
                upload_sync(d.q, banks[0][l].wk.data(), hwk.data(), wk_b, &skip_free);
                upload_sync(d.q, banks[0][l].wv.data(), hwv.data(), wv_b, &skip_free);
                upload_sync(d.q, banks[0][l].x.data(), hx.data(), x_el, &skip_free);
            }
            for (int b = 1; b < nbanks; ++b) {
                for (int l = 0; l < NLAYERS; ++l) {
                    banks[b][l].wq = DevBuf<uint8_t>(d.q, wq_b, &skip_free);
                    banks[b][l].wk = DevBuf<uint8_t>(d.q, wk_b, &skip_free);
                    banks[b][l].wv = DevBuf<uint8_t>(d.q, wv_b, &skip_free);
                    banks[b][l].x = DevBuf<uint16_t>(d.q, x_el, &skip_free);
                    wait_event_checked(d.q.memcpy(banks[b][l].wq.data(), banks[0][l].wq.data(), wq_b), &skip_free);
                    wait_event_checked(d.q.memcpy(banks[b][l].wk.data(), banks[0][l].wk.data(), wk_b), &skip_free);
                    wait_event_checked(d.q.memcpy(banks[b][l].wv.data(), banks[0][l].wv.data(), wv_b), &skip_free);
                    wait_event_checked(d.q.memcpy(banks[b][l].x.data(), banks[0][l].x.data(), x_el * sizeof(uint16_t)), &skip_free);
                }
            }

            // Build immutable plans per (bank, layer)
            struct LayerPlans {
                dspreg::Plan pq, pk, pv;
                qkv::QkvPlan fused;
            };
            std::vector<std::vector<LayerPlans>> plans(static_cast<size_t>(nbanks));
            for (int b = 0; b < nbanks; ++b) {
                plans[b].reserve(NLAYERS);
                for (int l = 0; l < NLAYERS; ++l) {
                    auto &bl = banks[b][l];
                    dspreg::Plan pq = dspreg::Plan::make(dspreg::PlanInput{
                        qkv::DF2_NQ, qkv::DF2_K, 8, bl.wq.data(), wq_b, bl.x.data(), x_el,
                        dyq_r[l].data() + GUARD_EL, yq_el});
                    dspreg::Plan pk = dspreg::Plan::make(dspreg::PlanInput{
                        qkv::DF2_NK, qkv::DF2_K, 8, bl.wk.data(), wk_b, bl.x.data(), x_el,
                        dyk_r[l].data() + GUARD_EL, yk_el});
                    dspreg::Plan pv = dspreg::Plan::make(dspreg::PlanInput{
                        qkv::DF2_NV, qkv::DF2_K, 8, bl.wv.data(), wv_b, bl.x.data(), x_el,
                        dyv_r[l].data() + GUARD_EL, yv_el});
                    qkv::QkvSpec fsp{};
                    fsp.Nq = qkv::DF2_NQ; fsp.Nk = qkv::DF2_NK; fsp.Nv = qkv::DF2_NV; fsp.K = qkv::DF2_K;
                    fsp.Wq = bl.wq.data(); fsp.wq_bytes = wq_b;
                    fsp.Wk = bl.wk.data(); fsp.wk_bytes = wk_b;
                    fsp.Wv = bl.wv.data(); fsp.wv_bytes = wv_b;
                    fsp.X = bl.x.data(); fsp.x_elems = x_el;
                    fsp.Yq = dyq_c[l].data() + GUARD_EL; fsp.yq_elems = yq_el;
                    fsp.Yk = dyk_c[l].data() + GUARD_EL; fsp.yk_elems = yk_el;
                    fsp.Yv = dyv_c[l].data() + GUARD_EL; fsp.yv_elems = yv_el;
                    plans[b].push_back(LayerPlans{pq, pk, pv, qkv::QkvPlan::make(fsp)});
                }
            }

            // Stage 3: Pre-timing untimed 5-layer 0-ULP check on ALL 5 x 3 outputs
            for (int l = 0; l < NLAYERS; ++l) {
                (void)dspreg::launch_ks<8>(d.q, plans[0][l].pq);
                (void)dspreg::launch_ks<8>(d.q, plans[0][l].pk);
                (void)dspreg::launch_ks<8>(d.q, plans[0][l].pv);
            }
            wait_checked(d.q, &skip_free);
            for (int l = 0; l < NLAYERS; ++l) {
                (void)qkv::launch(d.q, plans[0][l].fused);
            }
            wait_checked(d.q, &skip_free);

            for (int l = 0; l < NLAYERS; ++l) {
                download_sync(d.q, hyq_r.data(), dyq_r[l].data(), yq_tot, &skip_free);
                download_sync(d.q, hyk_r.data(), dyk_r[l].data(), yk_tot, &skip_free);
                download_sync(d.q, hyv_r.data(), dyv_r[l].data(), yv_tot, &skip_free);
                download_sync(d.q, hyq_c.data(), dyq_c[l].data(), yq_tot, &skip_free);
                download_sync(d.q, hyk_c.data(), dyk_c[l].data(), yk_tot, &skip_free);
                download_sync(d.q, hyv_c.data(), dyv_c[l].data(), yv_tot, &skip_free);
                if (!check_buf_0ulp("Yq", l, hyq_r, hyq_c, yq_el) ||
                    !check_buf_0ulp("Yk", l, hyk_r, hyk_c, yk_el) ||
                    !check_buf_0ulp("Yv", l, hyv_r, hyv_c, yv_el)) {
                    throw std::runtime_error("pre-timing 5-layer 0-ULP check failed");
                }
            }
            std::printf("[sanity] 5-layer 15/15 outputs (Yq,Yk,Yv + guards) 0-ULP PASS\n");

            // Stage 4: Cold-L2 16-round paired ABBA shootout
            uint32_t salt = 0x13579BDFu;
            auto run_abba = [&](const char *label, int nlayers) {
                check_not_poisoned(&skip_free);
                auto run_inc = [&](int bank) -> double {
                    flush_l2(d.q, d_flush, salt++, &skip_free);
                    const double t0 = ink::now_s();
                    for (int l = 0; l < nlayers; ++l) {
                        (void)dspreg::launch_ks<8>(d.q, plans[bank][l].pq);
                        (void)dspreg::launch_ks<8>(d.q, plans[bank][l].pk);
                        (void)dspreg::launch_ks<8>(d.q, plans[bank][l].pv);
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3; // ms
                };
                auto run_cand = [&](int bank) -> double {
                    flush_l2(d.q, d_flush, salt++, &skip_free);
                    const double t0 = ink::now_s();
                    for (int l = 0; l < nlayers; ++l) {
                        (void)qkv::launch(d.q, plans[bank][l].fused);
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3; // ms
                };

                // Warmup both kernels
                (void)run_inc(0);
                (void)run_cand(0);

                std::vector<double> inc_ms, cand_ms, delta_ms;
                inc_ms.reserve(static_cast<size_t>(rounds));
                cand_ms.reserve(static_cast<size_t>(rounds));
                delta_ms.reserve(static_cast<size_t>(rounds));
                int wins = 0;

                for (int r = 0; r < rounds; ++r) {
                    const int b0 = (r * 4 + 0) % nbanks;
                    const int b1 = (r * 4 + 1) % nbanks;
                    const int b2 = (r * 4 + 2) % nbanks;
                    const int b3 = (r * 4 + 3) % nbanks;
                    const double a1 = run_inc(b0);
                    const double c1 = run_cand(b1);
                    const double c2 = run_cand(b2);
                    const double a2 = run_inc(b3);
                    const double am = 0.5 * (a1 + a2);
                    const double cm = 0.5 * (c1 + c2);
                    inc_ms.push_back(am);
                    cand_ms.push_back(cm);
                    delta_ms.push_back(am - cm);
                    if (cm < am) ++wins;
                }
                const double med_inc = median_val(inc_ms);
                const double med_cand = median_val(cand_ms);
                const double med_delta = median_val(delta_ms);
                const double saved_pct = (med_inc > 0.0) ? (100.0 * med_delta / med_inc) : 0.0;
                const double speedup_x = (med_cand > 0.0) ? (med_inc / med_cand) : 0.0;
                std::printf("[ABBA] %-24s Incumbent=%6.3f ms  Candidate=%6.3f ms  MedDelta=%+7.4f ms  Saved=%+6.2f%%  Speedup=%.3fx  Wins=%2d/%d%s\n",
                            label, med_inc, med_cand, med_delta, saved_pct, speedup_x, wins, rounds,
                            rounds < 16 ? " [diagnostic]" : "");
            };

            run_abba("DF2 5-layer (15->5)", NLAYERS);
            run_abba("DF2 1-layer (3->1)", 1);
            rc = 0;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        rc = 1;
    }
    if (skip_free) {
        std::fprintf(stderr, "FATAL: queue drain failed; non-zero exit\n");
        return 1;
    }
    return rc;
}
