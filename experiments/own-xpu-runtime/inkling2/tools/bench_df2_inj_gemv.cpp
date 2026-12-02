// bench_df2_inj_gemv.cpp: Tier-1 Card-0 GPU correctness + resource gate + cold-cache paired ABBA shootout
// for Mega-Win #56A (src/df2_inj_gemv.hpp — zero-spill register-only Q8_0P multi-vector GEMV for DFlash2 injection).
//
// Stages:
//   1. Fail-hard 0 B private & 0 B spill gate on ALL selected candidate kernels (M=1..8 x selected arms),
//      plus diagnostic readout of incumbent GemvMR<Q8_0P, 2, M, false, false> (showing its 1024 B private spill!).
//   2. Live Sysman free VRAM preflight covering the full multi-bank 11-projection M=8 DFlash2 injection pool
//      + live activation buffers (~424 KiB) + 36 MiB L2 flush buffer + 256 MiB headroom (fail-closed).
//   3. Full GPU 0-ULP raw-uint32 bit-exactness suite:
//        * Even rows (including NaN/+-Inf/signed-zero/cancellation & all production DFlash2 1024/2304 shapes):
//          live GPU GemvMR<Q8_0P, 2, M, false, false> vs GPU df2inj candidate.
//        * Odd rows (65, 17): exact 0-ULP host reference df2inj::host_ref::eval_incumbent_gemvmr (avoiding legacy
//          GemvMR's uninitialized o[1] UB on odd rows) vs GPU df2inj candidate.
//      Distinct non-NaN sentinels checked on BOTH ref and cand (prefix/suffix guards, padding slots, and psurv).
//   4. 16-round cold-cache paired ABBA shootout (36 MiB L2 flush before EVERY timed half) over the exact
//      11-projection M=8 DFlash2 injection sequence (1x 9216->2304 FC + 10x 2304->1024 K/V), plus isolated FC,
//      isolated 10x K/V, and M=4 / M=2 partial-accept sequences.
#include "device.hpp"
#include "df2_inj_gemv.hpp"
#include "gemv2.hpp"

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

using namespace ink;
namespace df2 = ink::df2inj;

namespace {

constexpr int DF2_FC_COLS = 9216;
constexpr int DF2_FC_ROWS = 2304;
constexpr int DF2_KV_COLS = 2304;
constexpr int DF2_KV_ROWS = 1024;
constexpr int DF2_KV_COUNT = 10; // 5 layers x (wk + wv)
constexpr size_t GUARD_EL = 32u;
// Distinct finite non-NaN sentinels so no computed NaN can ever collide with an unwritten poison slot.
constexpr uint32_t POISON_A = 0x41234567u; // ~10.2044439f
constexpr uint32_t POISON_B = 0x41765432u; // ~15.3955555f
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t COLD_POOL_MIN_BYTES = 48ull << 20; // >= 2.67x 18 MiB L2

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
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try {
        ev.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

// Shared skip_free drain guard: waits on in-flight GPU work before any DevBuf releases USM;
// if wait fails, sets *skip_free = true so all DevBuf destructors skip sycl::free on potentially live USM.
struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            wait_checked(q, skip_free);
        } catch (...) {}
    }
};

// Direct device-USM RAII buffer (NOT registered in Device::owned):
// respects shared skip_free flag so Device::~Device() or DevBuf::~DevBuf() can never free in-flight USM.
template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: byte size overflow");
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
                try {
                    wait_checked(*q, skip_free);
                } catch (...) {
                    can_free = false;
                }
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
    size_t bytes() const noexcept { return count * sizeof(T); }
};

// 64B-aligned host buffer (guarantees 16B alignment for host_ref Plan::make).
template <class T>
struct HostAlignedBuf {
    T *ptr = nullptr;
    size_t count = 0;
    HostAlignedBuf() = default;
    explicit HostAlignedBuf(size_t n) : count(n) {
        const size_t raw = std::max<size_t>(1u, n) * sizeof(T);
        const size_t bytes = ((raw + 63u) / 64u) * 64u;
        ptr = static_cast<T *>(std::aligned_alloc(64u, bytes));
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
    }
    ~HostAlignedBuf() { std::free(ptr); }
    HostAlignedBuf(const HostAlignedBuf &) = delete;
    HostAlignedBuf &operator=(const HostAlignedBuf &) = delete;
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
    size_t bytes() const noexcept { return count * sizeof(T); }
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
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0u) return;
    wait_event_checked(q.memcpy(dst, src, count * sizeof(T)), skip_free);
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0u) return;
    wait_event_checked(q.memcpy(dst, src, count * sizeof(T)), skip_free);
}

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
    std::vector<float> tmp(n, ffrom(bits));
    upload_sync(q, dst, tmp.data(), n, skip_free);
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
            std::printf("[resource] %-36s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-36s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-36s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

size_t q8p_rb(int cols) noexcept {
    const size_t min_rb = static_cast<size_t>(cols / 32) * df2::Q8P_BLK_BYTES;
    return ((min_rb + df2::W_ALIGN - 1u) / df2::W_ALIGN) * df2::W_ALIGN;
}

uint16_t f32_to_f16_bits(float v) noexcept {
    const sycl::half h = static_cast<sycl::half>(v);
    return std::bit_cast<uint16_t>(h);
}

void fill_q8p_ptr(uint8_t *buf, int rows, int cols, size_t rb, uint64_t seed) noexcept {
    std::memset(buf, 0, static_cast<size_t>(rows) * rb);
    Rng rng(seed);
    const int nc = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf + static_cast<size_t>(r) * rb;
        for (int i = 0; i < cols; ++i) {
            row[i] = static_cast<uint8_t>(static_cast<int8_t>((int)(rng.next_u32() % 255u) - 127));
        }
        for (int c = 0; c < nc; ++c) {
            const float s = rng.next_f32(-0.5f, 0.5f);
            const uint16_t dh = f32_to_f16_bits(s);
            std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
        }
    }
}

void fill_x_ptr(float *buf, int M, int cols, int ldx, uint64_t seed) noexcept {
    Rng rng(seed);
    for (int m = 0; m < M; ++m) {
        float *xm = buf + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        for (int i = 0; i < cols; ++i) xm[i] = rng.next_f32(-2.0f, 2.0f);
        for (int i = cols; i < ldx; ++i) xm[i] = ffrom(0x7FC01234u); // poison padding (must never be read)
    }
}

// Launch exact incumbent GemvMR<pl::Q8_0P, 2, M, false, false> (sgw=2, matching Engine::tune_m for K_Q8_0P)
sycl::event launch_incumbent_gemvmr(sycl::queue &q, const uint8_t *W, size_t rb, int rows, int cols,
                                    const float *x, int ldx, float *y, int ldy, int M) {
    constexpr int R = 2;
    constexpr int SGW = 2;
    const int nsg = (rows + R - 1) / R;
    const int ngr = (nsg + SGW - 1) / SGW;
    const sycl::nd_range<2> nr2(sycl::range<2>(1u, static_cast<size_t>(ngr) * SGW * SG),
                                sycl::range<2>(1u, static_cast<size_t>(SGW) * SG));
    auto go = [&]<int Im>() {
        return q.parallel_for(nr2, GemvMR<pl::Q8_0P, R, Im, false, false>{W, rb, rows, cols, x, ldx, y, ldy, SGW});
    };
    switch (M) {
    case 1: return go.template operator()<1>();
    case 2: return go.template operator()<2>();
    case 3: return go.template operator()<3>();
    case 4: return go.template operator()<4>();
    case 5: return go.template operator()<5>();
    case 6: return go.template operator()<6>();
    case 7: return go.template operator()<7>();
    case 8: return go.template operator()<8>();
    default: throw std::invalid_argument("launch_incumbent_gemvmr: M must be 1..8");
    }
}

void run_exact_case(Device &d, bool *skip_free, int arms_mask, int rows, int cols, int M, int ldx, int ldy,
                    uint64_t seed, int edge_mode, int parity, int &checks, int &failures, uint64_t &digest) {
    const size_t rb = q8p_rb(cols);
    const size_t w_bytes = static_cast<size_t>(rows) * rb;
    const size_t x_el = static_cast<size_t>(M) * static_cast<size_t>(ldx);
    const size_t y_el = static_cast<size_t>(M) * static_cast<size_t>(ldy);
    const size_t y_tot = GUARD_EL + y_el + GUARD_EL;

    HostAlignedBuf<uint8_t> hW(w_bytes);
    HostAlignedBuf<float> hX(x_el);
    fill_q8p_ptr(hW.data(), rows, cols, rb, seed);
    fill_x_ptr(hX.data(), M, cols, ldx, seed + 17u);

    if (edge_mode == 1) {
        // Signed zero test
        const int nc = cols / 32;
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = hW.data() + static_cast<size_t>(r) * rb;
            std::memset(row, 0, static_cast<size_t>(cols));
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = (c & 1) ? 0x8000u : 0x0000u;
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < cols; ++i) {
                hX.data()[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(i)] =
                    ((m + i) & 1) ? -0.0f : +0.0f;
            }
        }
    } else if (edge_mode == 2) {
        // Subnormal, max finite -> Inf, +-Inf, qNaN (always paired with even rows -> live GPU vs live GPU)
        const int nc = cols / 32;
        const uint16_t special_d[8] = {0x0001u, 0x8001u, 0x03FFu, 0x83FFu, 0x7BFFu, 0xFBFFu, 0x7C00u, 0x7E01u};
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = hW.data() + static_cast<size_t>(r) * rb;
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = special_d[(r + c) & 7];
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            float *xm = hX.data() + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            xm[0] = std::numeric_limits<float>::infinity();
            xm[1] = -std::numeric_limits<float>::infinity();
            xm[2] = ffrom(0x7FC01337u);
            xm[3] = -0.0f;
        }
    } else if (edge_mode == 3) {
        // Cancellation stress distinguishing FMA vs NO_FMA
        const int nc = cols / 32;
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = hW.data() + static_cast<size_t>(r) * rb;
            for (int i = 0; i < cols; ++i) row[i] = static_cast<uint8_t>(static_cast<int8_t>((i & 1) ? -127 : 127));
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = 0x3C01u;
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            float *xm = hX.data() + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            for (int i = 0; i < cols; ++i) {
                xm[i] = (i & 1) ? (1.0f + 1e-6f * static_cast<float>((m + 1) * ((i & 7) + 1)))
                                : (1.0f - 1e-6f * static_cast<float>((m + 1) * ((i & 7) + 1)));
            }
        }
    }

    DevBuf<uint8_t> dW(d.q, w_bytes, skip_free);
    DevBuf<float> dX(d.q, x_el, skip_free);
    DevBuf<float> dYr(d.q, y_tot, skip_free), dYc(d.q, y_tot, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    upload_sync(d.q, dW.data(), hW.data(), w_bytes, skip_free);
    upload_sync(d.q, dX.data(), hX.data(), x_el, skip_free);

    const uint32_t pr = (parity & 1) ? POISON_B : POISON_A;
    const uint32_t pc = (parity & 1) ? POISON_A : POISON_B;

    HostAlignedBuf<float> hr(y_tot);
    std::vector<float> hc(y_tot);
    const bool use_host_ref = ((rows % 2) != 0);
    if (use_host_ref) {
        // Legacy GemvMR reads uninitialized o[1] when r0 + 1 == rows; use exact 0-ULP host reference on odd rows.
        for (size_t i = 0; i < y_tot; ++i) hr.data()[i] = ffrom(pr);
        df2::Spec rs{};
        rs.W = hW.data(); rs.rb = rb; rs.w_bytes = w_bytes;
        rs.rows = rows; rs.cols = cols; rs.M = M;
        rs.x = hX.data(); rs.ldx = ldx; rs.x_cap = x_el;
        rs.y = hr.data() + GUARD_EL; rs.ldy = ldy; rs.y_cap = y_el;
        const df2::Plan rp = df2::Plan::make(rs, df2::Arm::R1_SEQ_G128);
        df2::host_ref::eval_incumbent_gemvmr(rp);
    } else {
        fill_dev_u32_f32(d.q, dYr.data(), y_tot, pr, skip_free);
        launch_incumbent_gemvmr(d.q, dW.data(), rb, rows, cols, dX.data(), ldx, dYr.data() + GUARD_EL, ldy, M);
        wait_checked(d.q, skip_free);
        download_sync(d.q, hr.data(), dYr.data(), y_tot, skip_free);
    }

    // Verify prefix/suffix guards, padding slots, and poison non-survival on reference output too
    int ref_guard_err = 0, ref_pad_err = 0, ref_psurv = 0;
    for (size_t i = 0; i < GUARD_EL; ++i) {
        if (fbits(hr.data()[i]) != pr) ++ref_guard_err;
        if (fbits(hr.data()[GUARD_EL + y_el + i]) != pr) ++ref_guard_err;
    }
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < rows; ++r) {
            const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
            if (fbits(hr.data()[idx]) == pr) ++ref_psurv;
        }
        for (int r = rows; r < ldy; ++r) {
            const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
            if (fbits(hr.data()[idx]) != pr) ++ref_pad_err;
        }
    }

    for (int a = 0; a < df2::NUM_ARMS; ++a) {
        if ((arms_mask & (1 << a)) == 0) continue;
        const auto arm = static_cast<df2::Arm>(a);
        fill_dev_u32_f32(d.q, dYc.data(), y_tot, pc, skip_free);

        df2::Spec sp{};
        sp.W = dW.data(); sp.rb = rb; sp.w_bytes = dW.bytes();
        sp.rows = rows; sp.cols = cols; sp.M = M;
        sp.x = dX.data(); sp.ldx = ldx; sp.x_cap = dX.size();
        sp.y = dYc.data() + GUARD_EL; sp.ldy = ldy; sp.y_cap = y_el;
        const df2::Plan pl = df2::Plan::make(sp, arm);
        df2::launch(d.q, pl);
        wait_checked(d.q, skip_free);

        download_sync(d.q, hc.data(), dYc.data(), y_tot, skip_free);
        int diffs = 0, guard_err = ref_guard_err, pad_err = ref_pad_err, psurv = ref_psurv;
        for (size_t i = 0; i < GUARD_EL; ++i) {
            if (fbits(hc[i]) != pc) ++guard_err;
            if (fbits(hc[GUARD_EL + y_el + i]) != pc) ++guard_err;
        }
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                const uint32_t br = fbits(hr.data()[idx]);
                const uint32_t bc = fbits(hc[idx]);
                if (br != bc) ++diffs;
                if (bc == pc) ++psurv;
                digest = fnv1a_u64(&bc, sizeof(bc), digest);
            }
            for (int r = rows; r < ldy; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                if (fbits(hc[idx]) != pc) ++pad_err;
            }
        }
        ++checks;
        if (diffs != 0 || guard_err != 0 || pad_err != 0 || psurv != 0) {
            ++failures;
            std::fprintf(stderr,
                         "FAIL GPU arm=%s ref=%s rows=%d cols=%d M=%d ldx=%d ldy=%d edge=%d diffs=%d guard=%d pad=%d psurv=%d\n",
                         df2::arm_name(arm), use_host_ref ? "host_ref" : "GemvMR", rows, cols, M, ldx, ldy, edge_mode,
                         diffs, guard_err, pad_err, psurv);
        }
    }
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

int cold_bank_count(int min_banks, size_t bank_bytes) {
    const int need = (bank_bytes > 0u) ? static_cast<int>((COLD_POOL_MIN_BYTES + bank_bytes - 1u) / bank_bytes) : min_banks;
    return std::max({2, min_banks, need});
}

size_t inj11_act_bytes() noexcept {
    const size_t elems = static_cast<size_t>(df2::M_MAX) *
                         static_cast<size_t>(DF2_FC_COLS + DF2_FC_ROWS + DF2_KV_ROWS + DF2_KV_ROWS);
    return elems * sizeof(float);
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, bool *skip_free, const char *scenario, const char *arm_lbl,
                   int nbanks, int rounds, FInc &&run_inc, FCand &&run_cand) {
    // Untimed warmup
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
        const double ma = 0.5 * (a1 + a2);
        const double mb = 0.5 * (b1t + b2t);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va);
    const double med_b = median_val(vb);
    const double med_d = median_val(vd); // +ms means Candidate is faster than Incumbent
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0; // +% matches +ms (faster)
    std::printf("%-22s | %-11s | %2dx | %6.3f ms | %6.3f ms | %+7.3f ms (%+5.1f%%) | %2d/%-2d\n",
                scenario, arm_lbl, nbanks, med_a, med_b, med_d, pct, wins, rounds);
}

void bench_inj11_suite(Device &d, DevBuf<uint32_t> &fbuf, bool *skip_free, int arms_mask, int min_banks, int rounds) {
    const size_t fc_rb = q8p_rb(DF2_FC_COLS);
    const size_t kv_rb = q8p_rb(DF2_KV_COLS);
    const size_t fc_bytes = static_cast<size_t>(DF2_FC_ROWS) * fc_rb;
    const size_t kv_bytes = static_cast<size_t>(DF2_KV_ROWS) * kv_rb;
    const size_t bank_bytes = fc_bytes + static_cast<size_t>(DF2_KV_COUNT) * kv_bytes;
    const int nbanks = cold_bank_count(min_banks, bank_bytes);

    std::vector<DevBuf<uint8_t>> fc_banks;
    std::vector<DevBuf<uint8_t>> kv_banks; // nbanks * DF2_KV_COUNT
    fc_banks.reserve(static_cast<size_t>(nbanks));
    kv_banks.reserve(static_cast<size_t>(nbanks * DF2_KV_COUNT));
    for (int b = 0; b < nbanks; ++b) {
        fc_banks.emplace_back(d.q, fc_bytes, skip_free);
        for (int p = 0; p < DF2_KV_COUNT; ++p) kv_banks.emplace_back(d.q, kv_bytes, skip_free);
    }
    DevBuf<float> d_fcat(d.q, static_cast<size_t>(df2::M_MAX) * DF2_FC_COLS, skip_free);
    DevBuf<float> d_inpg(d.q, static_cast<size_t>(df2::M_MAX) * DF2_FC_ROWS, skip_free);
    DevBuf<float> d_kc(d.q, static_cast<size_t>(df2::M_MAX) * DF2_KV_ROWS, skip_free);
    DevBuf<float> d_vc(d.q, static_cast<size_t>(df2::M_MAX) * DF2_KV_ROWS, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    std::vector<uint8_t> hW(std::max(fc_bytes, kv_bytes));
    for (int b = 0; b < nbanks; ++b) {
        fill_q8p_ptr(hW.data(), DF2_FC_ROWS, DF2_FC_COLS, fc_rb, 0x56A000u + static_cast<uint64_t>(b * 31));
        upload_sync(d.q, fc_banks[(size_t)b].data(), hW.data(), fc_bytes, skip_free);
        for (int p = 0; p < DF2_KV_COUNT; ++p) {
            fill_q8p_ptr(hW.data(), DF2_KV_ROWS, DF2_KV_COLS, kv_rb, 0x56A100u + static_cast<uint64_t>(b * 31 + p * 7));
            upload_sync(d.q, kv_banks[(size_t)(b * DF2_KV_COUNT + p)].data(), hW.data(), kv_bytes, skip_free);
        }
    }
    std::vector<float> hX(static_cast<size_t>(df2::M_MAX) * DF2_FC_COLS);
    fill_x_ptr(hX.data(), df2::M_MAX, DF2_FC_COLS, DF2_FC_COLS, 0x56AF00u);
    upload_sync(d.q, d_fcat.data(), hX.data(), d_fcat.size(), skip_free);
    fill_x_ptr(hX.data(), df2::M_MAX, DF2_KV_COLS, DF2_KV_COLS, 0x56AF11u);
    upload_sync(d.q, d_inpg.data(), hX.data(), d_inpg.size(), skip_free);

    std::printf("\n=== Cold-Cache Paired ABBA (DFlash2 Q8_0P Inject: GemvMR<Q8_0P,2,M> vs df2inj, %d rounds, 36 MiB L2 flush/half) ===\n",
                rounds);
    std::printf("%-22s | %-11s | %3s | %-9s | %-9s | %-19s | %s\n",
                "Scenario", "Arm", "Bnk", "Incumbent", "Candidate", "MedDelta (+faster)", "Wins");
    std::printf("-----------------------+-------------+-----+-----------+-----------+---------------------+------\n");

    auto run_mode = [&](const char *scenario, int M, bool do_fc, bool do_kv) {
        for (int a = 0; a < df2::NUM_ARMS; ++a) {
            if ((arms_mask & (1 << a)) == 0) continue;
            const auto arm = static_cast<df2::Arm>(a);

            std::vector<df2::Plan> fc_pl, kv_pl;
            fc_pl.reserve(static_cast<size_t>(nbanks));
            kv_pl.reserve(static_cast<size_t>(nbanks * DF2_KV_COUNT));
            for (int b = 0; b < nbanks; ++b) {
                df2::Spec fs{};
                fs.W = fc_banks[(size_t)b].data(); fs.rb = fc_rb; fs.w_bytes = fc_bytes;
                fs.rows = DF2_FC_ROWS; fs.cols = DF2_FC_COLS; fs.M = M;
                fs.x = d_fcat.data(); fs.ldx = DF2_FC_COLS; fs.x_cap = d_fcat.size();
                fs.y = d_inpg.data(); fs.ldy = DF2_FC_ROWS; fs.y_cap = d_inpg.size();
                fc_pl.push_back(df2::Plan::make(fs, arm));

                for (int p = 0; p < DF2_KV_COUNT; ++p) {
                    df2::Spec ks{};
                    ks.W = kv_banks[(size_t)(b * DF2_KV_COUNT + p)].data(); ks.rb = kv_rb; ks.w_bytes = kv_bytes;
                    ks.rows = DF2_KV_ROWS; ks.cols = DF2_KV_COLS; ks.M = M;
                    ks.x = d_inpg.data(); ks.ldx = DF2_KV_COLS; ks.x_cap = d_inpg.size();
                    ks.y = (p & 1) ? d_vc.data() : d_kc.data();
                    ks.ldy = DF2_KV_ROWS;
                    ks.y_cap = (p & 1) ? d_vc.size() : d_kc.size();
                    kv_pl.push_back(df2::Plan::make(ks, arm));
                }
            }

            auto run_inc = [&](size_t b0) {
                const double t0 = ink::now_s();
                if (do_fc) {
                    launch_incumbent_gemvmr(d.q, fc_banks[b0].data(), fc_rb, DF2_FC_ROWS, DF2_FC_COLS,
                                            d_fcat.data(), DF2_FC_COLS, d_inpg.data(), DF2_FC_ROWS, M);
                }
                if (do_kv) {
                    for (int p = 0; p < DF2_KV_COUNT; ++p) {
                        const size_t idx = b0 * static_cast<size_t>(DF2_KV_COUNT) + static_cast<size_t>(p);
                        launch_incumbent_gemvmr(d.q, kv_banks[idx].data(), kv_rb, DF2_KV_ROWS, DF2_KV_COLS,
                                                d_inpg.data(), DF2_KV_COLS, (p & 1) ? d_vc.data() : d_kc.data(), DF2_KV_ROWS, M);
                    }
                }
                wait_checked(d.q, skip_free);
                return (ink::now_s() - t0) * 1e3;
            };
            auto run_cand = [&](size_t b0) {
                const double t0 = ink::now_s();
                if (do_fc) df2::launch(d.q, fc_pl[b0]);
                if (do_kv) {
                    for (int p = 0; p < DF2_KV_COUNT; ++p) {
                        df2::launch(d.q, kv_pl[b0 * static_cast<size_t>(DF2_KV_COUNT) + static_cast<size_t>(p)]);
                    }
                }
                wait_checked(d.q, skip_free);
                return (ink::now_s() - t0) * 1e3;
            };
            run_abba_cold(d.q, fbuf, skip_free, scenario, df2::arm_name(arm), nbanks, rounds, run_inc, run_cand);
        }
        std::printf("-----------------------+-------------+-----+-----------+-----------+---------------------+------\n");
    };

    run_mode("INJ11 M=8 (1FC+10KV)", 8, true, true);
    run_mode("FC    M=8 (9216->2304)", 8, true, false);
    run_mode("KV10  M=8 (2304->1024)", 8, false, true);
    run_mode("INJ11 M=4 (1FC+10KV)", 4, true, true);
    run_mode("INJ11 M=2 (1FC+10KV)", 2, true, true);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int card = (argc > 1) ? std::atoi(argv[1]) : 0;
        const int rounds = parse_env_int_strict("BENCH_ROUNDS", 16, 1, 1000);
        const int run_exact = parse_env_int_strict("BENCH_EXACT", 1, 0, 1);
        const int run_speed = parse_env_int_strict("BENCH_SPEED", 1, 0, 1);
        const int min_banks = parse_env_int_strict("BENCH_BANKS", 4, 2, 16);
        const int arms_mask = parse_env_int_strict("BENCH_ARMS_MASK", (1 << df2::NUM_ARMS) - 1, 1, (1 << df2::NUM_ARMS) - 1);

        Device d(card);
        bool skip_free = false;
        std::printf("[bench_df2_inj_gemv] card=%d mode=%s rounds=%d min_banks=%d arms_mask=0x%x\n",
                    card,
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds, min_banks, arms_mask);

        // ---- Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate across M=1..8 x selected arms --------------------
        (void)query_kernel_spill<GemvMR<pl::Q8_0P, 2, 2, false, false>>(d, "INC::GemvMR<Q8_0P,R=2,M=2>");
        (void)query_kernel_spill<GemvMR<pl::Q8_0P, 2, 4, false, false>>(d, "INC::GemvMR<Q8_0P,R=2,M=4>");
        (void)query_kernel_spill<GemvMR<pl::Q8_0P, 2, 8, false, false>>(d, "INC::GemvMR<Q8_0P,R=2,M=8>");

        int spill_checked = 0, spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *name) {
            ++spill_checked;
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s (priv/spill=%s)\n", name,
                             res.has_value() ? (std::to_string(res->first) + "/" + std::to_string(res->second)).c_str()
                                             : "UNSUPPORTED/ERR");
            }
        };

        auto check_arm_m = [&]<template <int> class KT>(const char *prefix) {
            df2::detail::unroll<df2::M_MAX>([&]<int Im>() {
                constexpr int M = Im + 1;
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "CAND::%s<M=%d>", prefix, M);
                req_zero(query_kernel_spill<KT<M>>(d, lbl), lbl);
            });
        };
        if (arms_mask & (1 << 0)) check_arm_m.template operator()<df2::Q8PR1SeqK>("R1_SEQ_G128");
        if (arms_mask & (1 << 1)) check_arm_m.template operator()<df2::Q8PR2Il4K>("R2_IL4_G128");
        if (arms_mask & (1 << 2)) check_arm_m.template operator()<df2::Q8PR2Seq128K>("R2_SEQ_G128");
        if (arms_mask & (1 << 3)) check_arm_m.template operator()<df2::Q8PR2Seq256K>("R2_SEQ_G256");

        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/%d candidate kernels failed strict 0 B private & 0 B spill gate!\n",
                         spill_fails, spill_checked);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (%d/%d candidate kernels 0 B private & 0 B spill)\n",
                    spill_checked, spill_checked);

        // ---- Stage 2: Live Sysman Free VRAM Preflight ---------------------------------------------------------
        {
            const size_t fc_bytes = static_cast<size_t>(DF2_FC_ROWS) * q8p_rb(DF2_FC_COLS);
            const size_t kv_bytes = static_cast<size_t>(DF2_KV_ROWS) * q8p_rb(DF2_KV_COLS);
            const size_t bank_bytes = fc_bytes + static_cast<size_t>(DF2_KV_COUNT) * kv_bytes;
            const int nbanks = cold_bank_count(min_banks, bank_bytes);
            const size_t pool_bytes = static_cast<size_t>(nbanks) * bank_bytes;
            const size_t act_bytes = inj11_act_bytes();
            const size_t preflight_need = pool_bytes + act_bytes + L2_FLUSH_BYTES + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  peak_need=%zu MiB (pool=%dx%.1f MiB + act=%.2f MiB + 36 MiB L2 flush)\n",
                        free_bytes >> 20, preflight_need >> 20, nbanks,
                        static_cast<double>(bank_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(act_bytes) / (1024.0 * 1024.0));
            if (free_bytes < preflight_need)
                throw std::runtime_error("insufficient free VRAM");
        }

        // ---- Stage 3: Full GPU 0-ULP Raw-Bit Exactness Suite --------------------------------------------------
        if (run_exact) {
            int checks = 0, failures = 0, parity = 0;
            uint64_t digest = 14695981039346656037ull;

            // Odd rows (rows=65, M=1..8, padded ldx/ldy): exact 0-ULP host reference vs GPU candidate (zero GemvMR odd-row UB)
            for (int M = 1; M <= 8; ++M) {
                run_exact_case(d, &skip_free, arms_mask, 65, 256, M, 272, 77, 1000u + static_cast<uint64_t>(M),
                               0, parity++, checks, failures, digest);
            }
            // Even rows (rows=16, padded ldx/ldy): live GPU GemvMR vs GPU candidate for signed-zero, Inf/NaN, cancellation
            for (int M : {1, 8}) {
                for (int edge : {1, 2, 3}) {
                    run_exact_case(d, &skip_free, arms_mask, 16, 256, M, 272, 23, 2000u + static_cast<uint64_t>(M * 10 + edge),
                                   edge, parity++, checks, failures, digest);
                }
            }
            // Odd rows edge (rows=17, signed-zero & cancellation): exact 0-ULP host reference vs GPU candidate
            for (int M : {1, 8}) {
                for (int edge : {1, 3}) {
                    run_exact_case(d, &skip_free, arms_mask, 17, 256, M, 272, 23, 2500u + static_cast<uint64_t>(M * 10 + edge),
                                   edge, parity++, checks, failures, digest);
                }
            }
            // Production DFlash2 shapes (K/V 2304->1024 and FC 9216->2304, even rows): live GPU GemvMR vs GPU candidate
            for (int M : {1, 2, 4, 7, 8}) {
                run_exact_case(d, &skip_free, arms_mask, DF2_KV_ROWS, DF2_KV_COLS, M, DF2_KV_COLS, DF2_KV_ROWS,
                               3000u + static_cast<uint64_t>(M), 0, parity++, checks, failures, digest);
                run_exact_case(d, &skip_free, arms_mask, DF2_FC_ROWS, DF2_FC_COLS, M, DF2_FC_COLS, DF2_FC_ROWS,
                               4000u + static_cast<uint64_t>(M), 0, parity++, checks, failures, digest);
            }
            // Cancellation stress on full FC 9216->2304 M=8 (live GPU GemvMR vs GPU candidate)
            run_exact_case(d, &skip_free, arms_mask, DF2_FC_ROWS, DF2_FC_COLS, 8, DF2_FC_COLS, DF2_FC_ROWS,
                           4999u, 3, parity++, checks, failures, digest);

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, static_cast<unsigned long long>(digest));
            if (failures != 0) return 1;
        } else {
            std::printf("Stage 3 (EXACT): SKIPPED (BENCH_EXACT=0)\n");
        }

        // ---- Stage 4: Cold-Cache Paired ABBA Shootout ---------------------------------------------------------
        if (run_speed) {
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard qg_flush{d.q, &skip_free};
            wait_event_checked(d.q.fill<uint32_t>(d_flush.data(), 0xA5A5A5A5u, d_flush.size()), &skip_free);
            bench_inj11_suite(d, d_flush, &skip_free, arms_mask, min_banks, rounds);
        } else {
            std::printf("Stage 4 (SPEED): SKIPPED (BENCH_SPEED=0)\n");
        }

        wait_checked(d.q, &skip_free);
        if (skip_free) {
            std::fprintf(stderr, "bench_df2_inj_gemv error: queue drain failed during execution\n");
            return 1;
        }
        std::printf("QUEUE_DRAIN_OK\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_df2_inj_gemv error: %s\n", e.what());
        return 1;
    }
}
