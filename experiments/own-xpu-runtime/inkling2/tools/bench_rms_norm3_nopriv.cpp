// bench_rms_norm3_nopriv.cpp: Tier-1 Card-0 resource gate + cold-L2 16-round paired ABBA shootout
// for Mega-Win #57D (src/rms_norm3_nopriv.hpp — Zero-Private-Stack 3-Job RMSNorm Kernel).
//
// Stages:
//   1. Fail-hard 0 B private & 0 B spill gate on RmsNorm3NoPrivK<true> and RmsNorm3NoPrivK<false>.
//   2. Fail-closed live Sysman free VRAM preflight covering the multi-bank 24-launch pool + 36 MiB L2 flush + 256 MiB.
//   3. GPU 0-ULP raw-uint32 sanity check vs live fz::rms_norm_multi (M=1, M=8, E=2304, y+yl).
//   4. 16-round cold-L2 (36 MiB L2 flush before EVERY timed half) paired ABBA across 24 launches/step
//      (matching live Engine::step() `rms_norm3` count) at M=1, M=4, and M=8 (E=2304, distinct weights & shared
//      weights w0==w1==w2, both y-only and y+yl; M=1 y+yl marked [diagnostic], rounds < 16 marked [shortened]).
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
#include "../src/fused.hpp"
#include "../src/rms_norm3_nopriv.hpp"

using namespace ink;
namespace r3 = ink::rms3np;

namespace {

constexpr int MODEL_E = 2304;
constexpr int LAUNCHES = 24; // 24 rms_norm3 launches per step on Inkling-2
constexpr float MODEL_EPS = 1e-6f;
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
    float next_f32(float lo = -2.0f, float hi = 2.0f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

void sanity_check_gpu(Device &d, bool *skip_free) {
    check_not_poisoned(skip_free);
    const size_t lxl = ink::xlane_floats(MODEL_E);
    for (int M : {1, 8}) {
        check_not_poisoned(skip_free);
        const size_t xy_el = static_cast<size_t>(M) * MODEL_E;
        const size_t yl_el = static_cast<size_t>(M) * lxl;
        const size_t y_tot = GUARD_EL + xy_el + GUARD_EL;
        const size_t yl_tot = GUARD_EL + yl_el + GUARD_EL;

        // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard so they outlive GPU drain!
        std::vector<float> hx(xy_el), hw(MODEL_E), hr(y_tot), hc(y_tot), hlr(yl_tot), hlc(yl_tot);

        std::array<DevBuf<float>, 3> dx, dw, dyr, dyc, dylr, dylc;
        for (int j = 0; j < 3; ++j) {
            dx[j] = DevBuf<float>(d.q, xy_el, skip_free);
            dw[j] = DevBuf<float>(d.q, MODEL_E, skip_free);
            dyr[j] = DevBuf<float>(d.q, y_tot, skip_free);
            dyc[j] = DevBuf<float>(d.q, y_tot, skip_free);
            dylr[j] = DevBuf<float>(d.q, yl_tot, skip_free);
            dylc[j] = DevBuf<float>(d.q, yl_tot, skip_free);
        }
        QueueDrainGuard qg{d.q, skip_free};

        Rng rng(0x57D000u + static_cast<uint64_t>(M * 31));
        for (int j = 0; j < 3; ++j) {
            for (float &v : hx) v = rng.next_f32(-2.0f, 2.0f);
            for (float &v : hw) v = rng.next_f32(-1.5f, 1.5f);
            upload_sync(d.q, dx[j].data(), hx.data(), xy_el, skip_free);
            upload_sync(d.q, dw[j].data(), hw.data(), MODEL_E, skip_free);
            fill_dev_u32_f32(d.q, dyr[j].data(), y_tot, POISON_A, skip_free);
            fill_dev_u32_f32(d.q, dyc[j].data(), y_tot, POISON_B, skip_free);
            fill_dev_u32_f32(d.q, dylr[j].data(), yl_tot, POISON_A, skip_free);
            fill_dev_u32_f32(d.q, dylc[j].data(), yl_tot, POISON_B, skip_free);
        }

        fz::NormJob jobs[3];
        for (int j = 0; j < 3; ++j) {
            jobs[j] = {dx[j].data(), dyr[j].data() + GUARD_EL, dw[j].data(), MODEL_E, MODEL_E, dylr[j].data() + GUARD_EL};
        }
        wait_event_checked(fz::rms_norm_multi(d.q, jobs, 3, MODEL_E, M, MODEL_EPS), skip_free);

        r3::Spec sp{};
        sp.n = MODEL_E; sp.nrows = M; sp.eps = MODEL_EPS;
        sp.j0 = {dx[0].data(), xy_el, dyc[0].data() + GUARD_EL, xy_el, dw[0].data(), MODEL_E, MODEL_E, MODEL_E, dylc[0].data() + GUARD_EL, yl_el};
        sp.j1 = {dx[1].data(), xy_el, dyc[1].data() + GUARD_EL, xy_el, dw[1].data(), MODEL_E, MODEL_E, MODEL_E, dylc[1].data() + GUARD_EL, yl_el};
        sp.j2 = {dx[2].data(), xy_el, dyc[2].data() + GUARD_EL, xy_el, dw[2].data(), MODEL_E, MODEL_E, MODEL_E, dylc[2].data() + GUARD_EL, yl_el};
        wait_event_checked(r3::launch(d.q, r3::Plan::make(sp)), skip_free);

        for (int j = 0; j < 3; ++j) {
            download_sync(d.q, hr.data(), dyr[j].data(), y_tot, skip_free);
            download_sync(d.q, hc.data(), dyc[j].data(), y_tot, skip_free);
            download_sync(d.q, hlr.data(), dylr[j].data(), yl_tot, skip_free);
            download_sync(d.q, hlc.data(), dylc[j].data(), yl_tot, skip_free);
            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (fbits(hr[i]) != POISON_A || fbits(hr[GUARD_EL + xy_el + i]) != POISON_A ||
                    fbits(hc[i]) != POISON_B || fbits(hc[GUARD_EL + xy_el + i]) != POISON_B ||
                    fbits(hlr[i]) != POISON_A || fbits(hlr[GUARD_EL + yl_el + i]) != POISON_A ||
                    fbits(hlc[i]) != POISON_B || fbits(hlc[GUARD_EL + yl_el + i]) != POISON_B) {
                    throw std::runtime_error("sanity_check_gpu: guard corrupted");
                }
            }
            for (size_t i = 0; i < xy_el; ++i) {
                if (fbits(hr[GUARD_EL + i]) != fbits(hc[GUARD_EL + i]) || fbits(hc[GUARD_EL + i]) == POISON_B)
                    throw std::runtime_error("sanity_check_gpu: y 0-ULP mismatch");
            }
            for (int r = 0; r < M; ++r) {
                for (int i = 0; i < MODEL_E; ++i) {
                    const size_t off = GUARD_EL + static_cast<size_t>(r) * lxl + ink::xlane_at(i);
                    if (fbits(hlr[off]) != fbits(hlc[off]) || fbits(hlc[off]) == POISON_B)
                        throw std::runtime_error("sanity_check_gpu: yl 0-ULP mismatch");
                }
            }
        }
    }
    check_not_poisoned(skip_free);
    std::printf("SANITY_EXACT: PASS (M=1,8 E=2304 y+yl 0-ULP)\n");
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *scenario,
                   int nbanks, int rounds, FInc &&run_inc, FCand &&run_cand) {
    check_not_poisoned(skip_free);
    flush_l2(q, fbuf, 0x11111111u, skip_free);
    run_inc(0);
    flush_l2(q, fbuf, 0x22222222u, skip_free);
    run_cand(0);

    std::vector<double> va, vb, vd;
    va.reserve(static_cast<size_t>(rounds));
    vb.reserve(static_cast<size_t>(rounds));
    vd.reserve(static_cast<size_t>(rounds));
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const size_t b0 = static_cast<size_t>(2 * r) % static_cast<size_t>(nbanks);
        const size_t b1 = static_cast<size_t>(2 * r + 1) % static_cast<size_t>(nbanks);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 1), skip_free);
        const double a1 = run_inc(b0);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 2), skip_free);
        const double b1t = run_cand(b0);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 3), skip_free);
        const double b2t = run_cand(b1);
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 4), skip_free);
        const double a2 = run_inc(b1);
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1t + b2t);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va);
    const double med_b = median_val(vb);
    const double med_d = median_val(vd); // +ms = faster
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0; // +% = faster
    std::printf("%-36s | %2dx | %6.3f ms | %6.3f ms | %+7.3f ms (%+5.1f%%) | %2d/%-2d\n",
                scenario, nbanks, med_a, med_b, med_d, pct, wins, rounds);
}

void bench_rms3_case(Device &d, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *label,
                     int M, bool with_yl, bool shared_w, int nbanks, int rounds) {
    check_not_poisoned(skip_free);
    const size_t xy_el = static_cast<size_t>(M) * MODEL_E;
    const size_t lxl = ink::xlane_floats(MODEL_E);
    const size_t yl_el = static_cast<size_t>(M) * lxl;
    const size_t nslots = static_cast<size_t>(nbanks) * LAUNCHES;

    // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard so they strictly outlive GPU drain!
    Rng rng(0x57DB00u + static_cast<uint64_t>(M * 17 + (with_yl ? 1 : 0) + (shared_w ? 100 : 0)));
    std::vector<float> hx(nslots * xy_el), hw(nslots * MODEL_E);

    // Contiguous pools per job index (0, 1, 2) indexed by bank * LAUNCHES + launch_idx
    std::array<DevBuf<float>, 3> px, pw, py, pyl;
    for (int j = 0; j < 3; ++j) {
        px[j] = DevBuf<float>(d.q, nslots * xy_el, skip_free);
        pw[j] = DevBuf<float>(d.q, nslots * MODEL_E, skip_free);
        py[j] = DevBuf<float>(d.q, nslots * xy_el, skip_free);
        if (with_yl) pyl[j] = DevBuf<float>(d.q, nslots * yl_el, skip_free);
    }
    QueueDrainGuard qg{d.q, skip_free};

    for (int j = 0; j < 3; ++j) {
        for (float &v : hx) v = rng.next_f32(-2.0f, 2.0f);
        for (float &v : hw) v = rng.next_f32(0.5f, 1.5f);
        upload_sync(d.q, px[j].data(), hx.data(), hx.size(), skip_free);
        upload_sync(d.q, pw[j].data(), hw.data(), hw.size(), skip_free);
    }

    // Pre-build NormJob[3] and rms3np::Plan for every (bank, launch)
    std::vector<std::array<fz::NormJob, 3>> inc_jobs(nslots);
    std::vector<r3::Plan> cand_pl;
    cand_pl.reserve(nslots);
    for (size_t s = 0; s < nslots; ++s) {
        for (int j = 0; j < 3; ++j) {
            const float *wp = shared_w ? (pw[0].data() + s * MODEL_E) : (pw[j].data() + s * MODEL_E);
            inc_jobs[s][j] = {px[j].data() + s * xy_el,
                              py[j].data() + s * xy_el,
                              wp,
                              MODEL_E, MODEL_E,
                              with_yl ? (pyl[j].data() + s * yl_el) : nullptr};
        }
        r3::Spec sp{};
        sp.n = MODEL_E; sp.nrows = M; sp.eps = MODEL_EPS;
        auto mk = [&](int j) {
            r3::Job jb{};
            jb.x = px[j].data() + s * xy_el; jb.x_cap = xy_el; jb.ldx = MODEL_E;
            jb.y = py[j].data() + s * xy_el; jb.y_cap = xy_el; jb.ldy = MODEL_E;
            jb.w = shared_w ? (pw[0].data() + s * MODEL_E) : (pw[j].data() + s * MODEL_E);
            jb.w_cap = MODEL_E;
            jb.yl = with_yl ? (pyl[j].data() + s * yl_el) : nullptr;
            jb.yl_cap = with_yl ? yl_el : 0u;
            return jb;
        };
        sp.j0 = mk(0); sp.j1 = mk(1); sp.j2 = mk(2);
        cand_pl.push_back(r3::Plan::make(sp));
    }

    auto run_inc = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            fz::rms_norm_multi(d.q, inc_jobs[s].data(), 3, MODEL_E, M, MODEL_EPS);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e3;
    };
    auto run_cand = [&](size_t b0) {
        const double t0 = ink::now_s();
        for (int l = 0; l < LAUNCHES; ++l) {
            const size_t s = b0 * LAUNCHES + static_cast<size_t>(l);
            r3::launch(d.q, cand_pl[s]);
        }
        wait_checked(d.q, skip_free);
        return (ink::now_s() - t0) * 1e3;
    };
    run_abba_cold(d.q, fbuf, skip_free, label, nbanks, rounds, run_inc, run_cand);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        const int rounds = parse_env_int_strict("BENCH_ROUNDS", 16, 1, 1000);
        const int nbanks = parse_env_int_strict("BENCH_BANKS", 8, 2, 32);

        Device d(card);
        bool skip_free = false;
        const char *short_tag = (rounds < 16) ? " [shortened]" : "";
        std::printf("[bench_rms_norm3_nopriv] card=%d mode=%s rounds=%d%s nbanks=%d\n", card,
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds, short_tag, nbanks);

        // Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate
        int spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *lbl) {
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s\n", lbl);
            }
        };
        req_zero(query_kernel_spill<r3::RmsNorm3NoPrivK<true>>(d, "CAND::RmsNorm3NoPrivK<UNROLLED=1>"), "UNROLLED=1");
        req_zero(query_kernel_spill<r3::RmsNorm3NoPrivK<false>>(d, "CAND::RmsNorm3NoPrivK<UNROLLED=0>"), "UNROLLED=0");
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/2 candidate kernels failed 0 B private & 0 B spill gate!\n", spill_fails);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (2/2 candidate kernels 0 B private & 0 B spill)\n");

        // Stage 2: Live Sysman Free VRAM Preflight
        {
            const size_t lxl = ink::xlane_floats(MODEL_E);
            const size_t nslots = static_cast<size_t>(nbanks) * LAUNCHES;
            const size_t per_job_bytes = nslots * (8ull * MODEL_E * 2ull + MODEL_E + 8ull * lxl) * sizeof(float);
            const size_t pool_bytes = 3ull * per_job_bytes;
            const size_t preflight_need = pool_bytes + L2_FLUSH_BYTES + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  peak_need=%zu MiB (pool=%.1f MiB + 36 MiB L2 flush)\n",
                        free_bytes >> 20, preflight_need >> 20, static_cast<double>(pool_bytes) / (1024.0 * 1024.0));
            if (free_bytes < preflight_need) throw std::runtime_error("insufficient free VRAM");
        }

        // Stage 3: GPU 0-ULP Sanity Check
        sanity_check_gpu(d, &skip_free);

        // Stage 4: 16-Round Cold-L2 Paired ABBA (24 launches/step, E=2304, M=1,4,8)
        {
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg_flush{d.q, &skip_free};
            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0xA5A5A5A5u, d_flush.size()), &skip_free);

            std::printf("\n=== Cold-L2 Paired ABBA (24x rms_norm3, E=2304, %d rounds%s, 36 MiB L2 flush/half) ===\n",
                        rounds, short_tag);
            std::printf("%-36s | %3s | %-9s | %-9s | %-19s | %s\n",
                        "Scenario", "Bnk", "Incumbent", "Candidate", "MedDelta (+faster)", "Wins");
            std::printf("-------------------------------------+-----+-----------+-----------+---------------------+------\n");

            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=1 (y only)",             1, false, false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=1 (y+yl) [diagnostic]",  1, true,  false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=1 (y+yl,shW) [diagnostic]", 1, true,  true,  nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=4 (y only)",             4, false, false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=4 (y+yl)",               4, true,  false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=8 (y only)",             8, false, false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=8 (y+yl)",               8, true,  false, nbanks, rounds);
            bench_rms3_case(d, d_flush, &skip_free, "RMS3 24L M=8 (y+yl,shW)",           8, true,  true,  nbanks, rounds);
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) {
            std::fprintf(stderr, "bench_rms_norm3_nopriv error: queue drain failed\n");
            return 1;
        }
        std::printf("QUEUE_DRAIN_OK\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_rms_norm3_nopriv error: %s\n", e.what());
        return 1;
    }
}
