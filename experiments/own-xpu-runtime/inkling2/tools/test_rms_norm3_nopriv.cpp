// test_rms_norm3_nopriv.cpp: GPU + CPU 0-ULP bit-exactness and fail-closed resource/Plan verification for
// Mega-Win #57D (src/rms_norm3_nopriv.hpp — Zero-Private-Stack 3-Job RMSNorm Kernel).
//
// Coverage:
//   - Fail-closed Plan::make validation (bounds, alignment, overlap, in-place, yl % 32, byte overflow, addr wrap).
//   - Strict oneAPI 2026.1 0 B private & 0 B spill gate on RmsNorm3NoPrivK<true> and RmsNorm3NoPrivK<false>.
//   - Live Sysman free VRAM preflight.
//   - Raw uint32_t 0-ULP bit-exactness vs BOTH live GPU fz::rms_norm_multi AND independent CPU reference
//     (rms3np::host_ref::eval) across:
//       * All M in {1, 2, 3, 4, 5, 6, 7, 8}
//       * E = 2304 (exact Inkling-2) + edge E in {32, 127, 512, 3072 (> 9*256 fallback)}
//       * Optional w (all on, all off, mixed per-job), optional yl (all on, all off, mixed per-job)
//       * Lane-only (y == nullptr, yl != nullptr) on BOTH E=2304 (UNROLLED=1) AND E=3072 (UNROLLED=0)
//       * Tight & padded ldx/ldy, exact in-place y == x on BOTH E=2304 AND E=3072 fallback
//       * Signed zeros (-0.0f / +0.0f), large (1e16f), tiny (1e-18f), subnormals
//       * Distinct finite non-NaN canary guard rings & unmapped xlane padding checked on BOTH incumbent & candidate
//   - Direct sycl::aligned_alloc_device / sycl::free, single shared skip_free, wait_checked / wait_event_checked,
//     QueueDrainGuard, ink::now_s().
#include <algorithm>
#include <array>
#include <bit>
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

constexpr size_t GUARD_EL = 32u;
constexpr uint32_t POISON_A = 0x41234567u; // distinct finite non-NaN
constexpr uint32_t POISON_B = 0x41765432u; // distinct finite non-NaN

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

// Device-only bit-exact sentinel fill (zero host staging buffer).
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

void test_plan_validation(int &checks, int &failures) {
    auto ok = [&](bool cond, const char *what) {
        ++checks;
        if (!cond) { ++failures; std::fprintf(stderr, "PLAN_FAIL: %s\n", what); }
    };
    auto must_throw = [&](auto &&fn, const char *what) {
        ++checks;
        try {
            fn();
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (expected invalid_argument): %s\n", what);
        } catch (const std::invalid_argument &) {
        } catch (const std::exception &e) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (wrong exc '%s'): %s\n", e.what(), what);
        }
    };

    constexpr int N = 256, NR = 4;
    const size_t lxl = ink::xlane_floats(N);
    std::vector<float> x0(NR * N), x1(NR * N), x2(NR * N);
    std::vector<float> y0(NR * N), y1(NR * N), y2(NR * N);
    std::vector<float> w0(N), w1(N), w2(N);
    std::vector<float> yl0(NR * lxl), yl1(NR * lxl), yl2(NR * lxl);

    auto base = [&]() {
        r3::Spec s{};
        s.n = N; s.nrows = NR; s.eps = 1e-6f;
        s.j0 = {x0.data(), x0.size(), y0.data(), y0.size(), w0.data(), w0.size(), N, N, yl0.data(), yl0.size()};
        s.j1 = {x1.data(), x1.size(), y1.data(), y1.size(), w1.data(), w1.size(), N, N, yl1.data(), yl1.size()};
        s.j2 = {x2.data(), x2.size(), y2.data(), y2.size(), w2.data(), w2.size(), N, N, yl2.data(), yl2.size()};
        return s;
    };

    ok(r3::Plan::make(base()).unrolled(), "valid unrolled plan");
    { auto s = base(); s.j0.y = x0.data(); s.j0.y_cap = x0.size(); ok(r3::Plan::make(s).spec().j0.y == x0.data(), "valid exact in-place"); }
    { auto s = base(); s.j1.y = nullptr; s.j1.y_cap = 0; s.j1.ldy = 0; ok(r3::Plan::make(s).spec().j1.y == nullptr, "valid yl-only job"); }
    { auto s = base(); s.j2.w = nullptr; s.j2.w_cap = 0; ok(r3::Plan::make(s).spec().j2.w == nullptr, "valid null w"); }

    // Negative cases
    { auto s = base(); s.n = 0; must_throw([&] { (void)r3::Plan::make(s); }, "n=0"); }
    { auto s = base(); s.nrows = 0; must_throw([&] { (void)r3::Plan::make(s); }, "nrows=0"); }
    { auto s = base(); s.eps = -1e-6f; must_throw([&] { (void)r3::Plan::make(s); }, "neg eps"); }
    { auto s = base(); s.eps = std::numeric_limits<float>::quiet_NaN(); must_throw([&] { (void)r3::Plan::make(s); }, "NaN eps"); }
    { auto s = base(); s.n = 127; must_throw([&] { (void)r3::Plan::make(s); }, "yl with n%32!=0"); }
    { auto s = base(); s.j0.x = nullptr; must_throw([&] { (void)r3::Plan::make(s); }, "x null"); }
    { auto s = base(); s.j1.y = nullptr; s.j1.yl = nullptr; must_throw([&] { (void)r3::Plan::make(s); }, "both y and yl null"); }
    { auto s = base(); s.j2.ldx = N - 1; must_throw([&] { (void)r3::Plan::make(s); }, "ldx < n"); }
    { auto s = base(); s.j2.ldy = N - 1; must_throw([&] { (void)r3::Plan::make(s); }, "ldy < n"); }
    { auto s = base(); s.j0.x_cap -= 1; must_throw([&] { (void)r3::Plan::make(s); }, "x_cap short"); }
    { auto s = base(); s.j0.y_cap -= 1; must_throw([&] { (void)r3::Plan::make(s); }, "y_cap short"); }
    { auto s = base(); s.j0.w_cap -= 1; must_throw([&] { (void)r3::Plan::make(s); }, "w_cap short"); }
    { auto s = base(); s.j0.yl_cap -= 1; must_throw([&] { (void)r3::Plan::make(s); }, "yl_cap short"); }
    // Misaligned pointer, capacity-to-byte overflow, and 64-bit address-space wrap
    { auto s = base(); s.j0.x = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(x0.data()) + 2u);
      must_throw([&] { (void)r3::Plan::make(s); }, "x misaligned"); }
    { auto s = base(); s.j0.x_cap = std::numeric_limits<size_t>::max() / sizeof(float) + 1u;
      must_throw([&] { (void)r3::Plan::make(s); }, "x_cap byte overflow"); }
    { auto s = base(); s.j0.x = reinterpret_cast<const float *>(static_cast<uintptr_t>(0) - 4096u);
      s.j0.x_cap = 2048u; // 2048 * 4 = 8192 B > 4096 B -> wraps UINTPTR_MAX
      must_throw([&] { (void)r3::Plan::make(s); }, "x 64-bit address wrap"); }
    // Partial in-place overlap & cross-job overlaps
    { auto s = base(); s.j0.y = x0.data() + 1; s.j0.y_cap = x0.size() - 1; s.nrows = 1;
      must_throw([&] { (void)r3::Plan::make(s); }, "partial y/x overlap"); }
    { auto s = base(); s.j0.y = y1.data(); must_throw([&] { (void)r3::Plan::make(s); }, "y0 overlaps y1"); }
    { auto s = base(); s.j0.y = x1.data(); must_throw([&] { (void)r3::Plan::make(s); }, "y0 overlaps x1"); }
    { auto s = base(); s.j0.yl = yl1.data(); must_throw([&] { (void)r3::Plan::make(s); }, "yl0 overlaps yl1"); }
    { auto s = base(); s.j0.y = const_cast<float *>(w0.data()); s.nrows = 1; s.j0.y_cap = w0.size();
      must_throw([&] { (void)r3::Plan::make(s); }, "y0 overlaps w0"); }
}

// val_mode: 0=random, 1=signed-zero, 2=large (1e16f), 3=tiny (1e-18f & subnormals)
// use_y[j] == false tests lane-only mode (candidate receives y=nullptr, yl!=nullptr; incumbent gets scratch y).
void run_exact_case(Device &d, bool *skip_free, int n, int nrows, int ldx, int ldy,
                    std::array<bool, 3> use_w, std::array<bool, 3> use_y, std::array<bool, 3> use_yl,
                    bool inplace_j0, int val_mode, uint64_t seed, int parity,
                    int &checks, int &failures, uint64_t &digest) {
    check_not_poisoned(skip_free);
    const float eps = 1e-6f;
    const size_t x_el = static_cast<size_t>(nrows) * static_cast<size_t>(ldx);
    const size_t y_el = static_cast<size_t>(nrows) * static_cast<size_t>(ldy);
    const size_t lxl = ink::xlane_floats(n);
    const size_t yl_el = static_cast<size_t>(nrows) * lxl;
    const size_t y_tot = GUARD_EL + y_el + GUARD_EL;
    const size_t yl_tot = GUARD_EL + yl_el + GUARD_EL;

    // Declare ALL host transfer buffers BEFORE DevBufs & QueueDrainGuard so they strictly outlive GPU drain!
    std::array<std::vector<float>, 3> hx, hw, h_cpu_y, h_cpu_yl, h_cpu_x;
    std::vector<float> hr(y_tot), hc(y_tot), hyl_r(yl_tot), hyl_c(yl_tot);

    Rng rng(seed);
    for (int j = 0; j < 3; ++j) {
        hx[j].assign(x_el, ffrom(0x41999999u)); // finite sentinel in x padding
        hw[j].resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) hw[j][(size_t)i] = rng.next_f32(-1.5f, 1.5f);
        for (int r = 0; r < nrows; ++r) {
            float *xr = hx[j].data() + static_cast<size_t>(r) * static_cast<size_t>(ldx);
            for (int i = 0; i < n; ++i) {
                if (val_mode == 1) {
                    xr[i] = ((j + r + i) & 1) ? -0.0f : +0.0f;
                } else if (val_mode == 2) {
                    xr[i] = rng.next_f32(-1.0f, 1.0f) * 1.0e16f;
                } else if (val_mode == 3) {
                    xr[i] = ((i & 3) == 0) ? ffrom(0x00000005u) : (rng.next_f32(-1.0f, 1.0f) * 1.0e-18f);
                } else {
                    xr[i] = rng.next_f32(-3.0f, 3.0f);
                }
            }
        }
    }

    std::array<DevBuf<float>, 3> d_x_inc, d_x_cand, d_w, d_y_inc, d_y_cand, d_yl_inc, d_yl_cand;
    for (int j = 0; j < 3; ++j) {
        d_x_inc[j] = DevBuf<float>(d.q, GUARD_EL + x_el + GUARD_EL, skip_free);
        d_x_cand[j] = DevBuf<float>(d.q, GUARD_EL + x_el + GUARD_EL, skip_free);
        d_w[j] = DevBuf<float>(d.q, static_cast<size_t>(n), skip_free);
        d_y_inc[j] = DevBuf<float>(d.q, y_tot, skip_free);
        d_y_cand[j] = DevBuf<float>(d.q, y_tot, skip_free);
        if (use_yl[j]) {
            d_yl_inc[j] = DevBuf<float>(d.q, yl_tot, skip_free);
            d_yl_cand[j] = DevBuf<float>(d.q, yl_tot, skip_free);
        }
    }
    QueueDrainGuard qg{d.q, skip_free};

    const uint32_t pr = (parity & 1) ? POISON_B : POISON_A;
    const uint32_t pc = (parity & 1) ? POISON_A : POISON_B;
    for (int j = 0; j < 3; ++j) {
        fill_dev_u32_f32(d.q, d_x_inc[j].data(), GUARD_EL + x_el + GUARD_EL, pr, skip_free);
        fill_dev_u32_f32(d.q, d_x_cand[j].data(), GUARD_EL + x_el + GUARD_EL, pc, skip_free);
        upload_sync(d.q, d_x_inc[j].data() + GUARD_EL, hx[j].data(), x_el, skip_free);
        upload_sync(d.q, d_x_cand[j].data() + GUARD_EL, hx[j].data(), x_el, skip_free);
        upload_sync(d.q, d_w[j].data(), hw[j].data(), static_cast<size_t>(n), skip_free);
        fill_dev_u32_f32(d.q, d_y_inc[j].data(), y_tot, pr, skip_free);
        fill_dev_u32_f32(d.q, d_y_cand[j].data(), y_tot, pc, skip_free);
        if (use_yl[j]) {
            fill_dev_u32_f32(d.q, d_yl_inc[j].data(), yl_tot, pr, skip_free);
            fill_dev_u32_f32(d.q, d_yl_cand[j].data(), yl_tot, pc, skip_free);
        }
    }

    // 1. Live GPU Incumbent: fz::rms_norm_multi (always receives a scratch y buffer even when use_y[j] == false)
    {
        fz::NormJob jobs[3];
        for (int j = 0; j < 3; ++j) {
            float *yp = (inplace_j0 && j == 0) ? (d_x_inc[0].data() + GUARD_EL) : (d_y_inc[j].data() + GUARD_EL);
            jobs[j] = {d_x_inc[j].data() + GUARD_EL, yp, use_w[j] ? d_w[j].data() : nullptr,
                       ldx, ldy, use_yl[j] ? (d_yl_inc[j].data() + GUARD_EL) : nullptr};
        }
        wait_event_checked(fz::rms_norm_multi(d.q, jobs, 3, n, nrows, eps), skip_free);
    }

    // 2. Live GPU Candidate: rms3np::launch (receives y == nullptr when use_y[j] == false!)
    {
        r3::Spec sp{};
        sp.n = n; sp.nrows = nrows; sp.eps = eps;
        auto mk_job = [&](int j) {
            r3::Job jb{};
            jb.x = d_x_cand[j].data() + GUARD_EL; jb.x_cap = x_el; jb.ldx = ldx;
            if (use_y[j]) {
                jb.y = (inplace_j0 && j == 0) ? (d_x_cand[0].data() + GUARD_EL) : (d_y_cand[j].data() + GUARD_EL);
                jb.y_cap = y_el; jb.ldy = ldy;
            } else {
                jb.y = nullptr; jb.y_cap = 0u; jb.ldy = 0;
            }
            jb.w = use_w[j] ? d_w[j].data() : nullptr; jb.w_cap = use_w[j] ? static_cast<size_t>(n) : 0u;
            jb.yl = use_yl[j] ? (d_yl_cand[j].data() + GUARD_EL) : nullptr; jb.yl_cap = use_yl[j] ? yl_el : 0u;
            return jb;
        };
        sp.j0 = mk_job(0); sp.j1 = mk_job(1); sp.j2 = mk_job(2);
        wait_event_checked(r3::launch(d.q, r3::Plan::make(sp)), skip_free);
    }

    // 3. Independent CPU Reference: rms3np::host_ref::eval
    h_cpu_x = hx;
    for (int j = 0; j < 3; ++j) {
        h_cpu_y[j].assign(y_el, ffrom(pr));
        if (use_yl[j]) h_cpu_yl[j].assign(yl_el, ffrom(pr));
    }
    {
        r3::Spec hs{};
        hs.n = n; hs.nrows = nrows; hs.eps = eps;
        auto mk_h = [&](int j) {
            r3::Job jb{};
            jb.x = h_cpu_x[j].data(); jb.x_cap = x_el; jb.ldx = ldx;
            if (use_y[j]) {
                jb.y = (inplace_j0 && j == 0) ? h_cpu_x[0].data() : h_cpu_y[j].data();
                jb.y_cap = y_el; jb.ldy = ldy;
            } else {
                jb.y = nullptr; jb.y_cap = 0u; jb.ldy = 0;
            }
            jb.w = use_w[j] ? hw[j].data() : nullptr; jb.w_cap = use_w[j] ? static_cast<size_t>(n) : 0u;
            jb.yl = use_yl[j] ? h_cpu_yl[j].data() : nullptr; jb.yl_cap = use_yl[j] ? yl_el : 0u;
            return jb;
        };
        hs.j0 = mk_h(0); hs.j1 = mk_h(1); hs.j2 = mk_h(2);
        r3::host_ref::eval(r3::Plan::make(hs));
    }

    // Build xlane written mask for padding verification
    std::vector<uint8_t> xl_written(lxl, 0u);
    if ((n % 32) == 0) {
        for (int i = 0; i < n; ++i) xl_written[ink::xlane_at(i)] = 1u;
    }

    // Compare ALL 3 jobs (GPU cand vs GPU inc bit-for-bit, GPU cand vs CPU ref bit-for-bit, plus guards & padding)
    int d_gpu = 0, d_cpu = 0, d_yl_gpu = 0, d_yl_cpu = 0, guard_err = 0, pad_err = 0, psurv = 0;
    for (int j = 0; j < 3; ++j) {
        if (use_y[j]) {
            const auto &ref_buf = (inplace_j0 && j == 0) ? d_x_inc[0] : d_y_inc[j];
            const auto &cand_buf = (inplace_j0 && j == 0) ? d_x_cand[0] : d_y_cand[j];
            const float *cpu_y = (inplace_j0 && j == 0) ? h_cpu_x[0].data() : h_cpu_y[j].data();
            download_sync(d.q, hr.data(), ref_buf.data(), y_tot, skip_free);
            download_sync(d.q, hc.data(), cand_buf.data(), y_tot, skip_free);

            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (fbits(hr[i]) != pr || fbits(hr[GUARD_EL + y_el + i]) != pr) ++guard_err;
                if (fbits(hc[i]) != pc || fbits(hc[GUARD_EL + y_el + i]) != pc) ++guard_err;
            }
            for (int r = 0; r < nrows; ++r) {
                for (int i = 0; i < n; ++i) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(ldy) + static_cast<size_t>(i);
                    const uint32_t br = fbits(hr[GUARD_EL + off]);
                    const uint32_t bc = fbits(hc[GUARD_EL + off]);
                    const uint32_t bh = fbits(cpu_y[off]);
                    if (br != bc) ++d_gpu;
                    if (bc != bh) ++d_cpu;
                    if (br == pr || bc == pc) ++psurv;
                    digest = fnv1a_u64(&bc, sizeof(bc), digest);
                }
                for (int i = n; i < ldy; ++i) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(ldy) + static_cast<size_t>(i);
                    const uint32_t expect_r = (inplace_j0 && j == 0) ? 0x41999999u : pr;
                    const uint32_t expect_c = (inplace_j0 && j == 0) ? 0x41999999u : pc;
                    if (fbits(hr[GUARD_EL + off]) != expect_r || fbits(hc[GUARD_EL + off]) != expect_c) ++pad_err;
                }
            }
        } else {
            // Lane-only mode: candidate's unused d_y_cand[j] must remain 100% untouched poison!
            download_sync(d.q, hc.data(), d_y_cand[j].data(), y_tot, skip_free);
            for (size_t i = 0; i < y_tot; ++i) {
                if (fbits(hc[i]) != pc) ++guard_err;
            }
        }

        if (use_yl[j]) {
            download_sync(d.q, hyl_r.data(), d_yl_inc[j].data(), yl_tot, skip_free);
            download_sync(d.q, hyl_c.data(), d_yl_cand[j].data(), yl_tot, skip_free);
            for (size_t i = 0; i < GUARD_EL; ++i) {
                if (fbits(hyl_r[i]) != pr || fbits(hyl_r[GUARD_EL + yl_el + i]) != pr) ++guard_err;
                if (fbits(hyl_c[i]) != pc || fbits(hyl_c[GUARD_EL + yl_el + i]) != pc) ++guard_err;
            }
            for (int r = 0; r < nrows; ++r) {
                for (size_t k = 0; k < lxl; ++k) {
                    const size_t off = static_cast<size_t>(r) * lxl + k;
                    const uint32_t br = fbits(hyl_r[GUARD_EL + off]);
                    const uint32_t bc = fbits(hyl_c[GUARD_EL + off]);
                    if (xl_written[k]) {
                        const uint32_t bh = fbits(h_cpu_yl[j][off]);
                        if (br != bc) ++d_yl_gpu;
                        if (bc != bh) ++d_yl_cpu;
                        if (br == pr || bc == pc) ++psurv;
                        digest = fnv1a_u64(&bc, sizeof(bc), digest);
                    } else {
                        if (br != pr || bc != pc) ++pad_err;
                    }
                }
            }
        }
    }

    ++checks;
    if (d_gpu != 0 || d_cpu != 0 || d_yl_gpu != 0 || d_yl_cpu != 0 || guard_err != 0 || pad_err != 0 || psurv != 0) {
        ++failures;
        std::fprintf(stderr,
                     "FAIL n=%d M=%d ldx=%d ldy=%d inpl=%d mode=%d d_gpu=%d d_cpu=%d d_yl_gpu=%d d_yl_cpu=%d guard=%d pad=%d psurv=%d\n",
                     n, nrows, ldx, ldy, (int)inplace_j0, val_mode,
                     d_gpu, d_cpu, d_yl_gpu, d_yl_cpu, guard_err, pad_err, psurv);
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const double t0 = ink::now_s();
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        Device d(card);
        bool skip_free = false;

        std::printf("[test_rms_norm3_nopriv] card=%d mode=%s\n", card,
#ifdef INK_NO_FMA
                    "NO_FMA"
#else
                    "FMA"
#endif
        );

        // Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate on BOTH template paths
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
            const size_t need_bytes = 128ull << 20;
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  need=%zu MiB\n", free_bytes >> 20, need_bytes >> 20);
            if (free_bytes < need_bytes) throw std::runtime_error("insufficient free VRAM");
        }

        // Stage 3: Plan Validation + Comprehensive GPU/CPU Bit-Exactness
        int checks = 0, failures = 0, parity = 0;
        uint64_t digest = 14695981039346656037ull;
        test_plan_validation(checks, failures);

        // 3a. Exact Inkling-2 E = 2304 across ALL M = 1..8 (y+yl, mixed w/yl, padded strides)
        for (int M = 1; M <= 8; ++M) {
            run_exact_case(d, &skip_free, 2304, M, 2304, 2304, {true, true, true}, {true, true, true}, {true, true, true},
                           false, 0, 1000u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
            run_exact_case(d, &skip_free, 2304, M, 2320, 2333, {true, false, true}, {true, true, true}, {false, true, false},
                           false, 0, 2000u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
        }
        // 3b. Lane-only (y == nullptr, yl != nullptr) on BOTH E=2304 (UNROLLED=1) AND E=3072 (UNROLLED=0)
        for (int M : {1, 4, 8}) {
            run_exact_case(d, &skip_free, 2304, M, 2304, 2304, {true, false, true}, {false, false, false}, {true, true, true},
                           false, 0, 2200u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
        }
        for (int M : {1, 4}) {
            run_exact_case(d, &skip_free, 3072, M, 3088, 3072, {true, true, false}, {false, true, false}, {true, true, true},
                           false, 0, 2300u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
        }
        // 3c. Exact in-place y == x on BOTH E=2304 (UNROLLED=1) AND E=3072 (UNROLLED=0 fallback!)
        run_exact_case(d, &skip_free, 2304, 1, 2304, 2304, {true, true, true}, {true, true, true}, {true, true, true},
                       true, 0, 2501u, parity++, checks, failures, digest);
        run_exact_case(d, &skip_free, 2304, 8, 2304, 2304, {false, false, false}, {true, true, true}, {false, false, false},
                       true, 0, 2508u, parity++, checks, failures, digest);
        run_exact_case(d, &skip_free, 3072, 1, 3072, 3072, {true, false, true}, {true, true, true}, {true, false, true},
                       true, 0, 2601u, parity++, checks, failures, digest);
        run_exact_case(d, &skip_free, 3072, 4, 3088, 3088, {false, true, false}, {true, true, true}, {false, true, false},
                       true, 0, 2604u, parity++, checks, failures, digest);

        // 3d. Edge E shapes: E=32, E=127 (non-32-mult), E=512, and E=3072 (> 9*256 fallback)
        for (int M : {1, 4, 8}) {
            run_exact_case(d, &skip_free, 32, M, 40, 48, {true, true, false}, {true, true, true}, {true, false, true},
                           false, 0, 3000u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
            run_exact_case(d, &skip_free, 127, M, 140, 151, {true, false, true}, {true, true, true}, {false, false, false},
                           false, 0, 3100u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
            run_exact_case(d, &skip_free, 512, M, 512, 512, {true, true, true}, {true, true, true}, {true, true, true},
                           false, 0, 3200u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
            run_exact_case(d, &skip_free, 3072, M, 3088, 3101, {true, false, true}, {true, true, true}, {true, true, false},
                           false, 0, 3300u + static_cast<uint64_t>(M), parity++, checks, failures, digest);
        }

        // 3e. Edge FP values: signed zero (1), large 1e16f (2), tiny 1e-18f + subnormals (3) on E=2304 and E=3072
        for (int vm : {1, 2, 3}) {
            run_exact_case(d, &skip_free, 2304, 4, 2304, 2304, {true, false, true}, {true, true, true}, {true, true, true},
                           false, vm, 4000u + static_cast<uint64_t>(vm), parity++, checks, failures, digest);
            run_exact_case(d, &skip_free, 3072, 2, 3072, 3072, {true, true, false}, {true, true, true}, {true, false, true},
                           false, vm, 4100u + static_cast<uint64_t>(vm), parity++, checks, failures, digest);
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) {
            std::fprintf(stderr, "test_rms_norm3_nopriv error: queue drain failed\n");
            return 1;
        }
        std::printf("TEST_RMS_NORM3_NOPRIV: %d/%d PASS (%d FAIL) digest=0x%016llx elapsed=%.2fs\n",
                    checks - failures, checks, failures, static_cast<unsigned long long>(digest), ink::now_s() - t0);
        std::printf("QUEUE_DRAIN_OK\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_rms_norm3_nopriv error: %s\n", e.what());
        return 1;
    }
}
