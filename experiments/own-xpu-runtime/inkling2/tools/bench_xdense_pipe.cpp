// bench_xdense_pipe.cpp: Win #53D (XDensePipe) Tier-1 GPU shootout on Intel Arc B70.
//
// Races 3 w:attn_output arms (WO_SCALE_COAL_TAIL, WO_PINGPONG_TAIL, WO_G1_COAL_TAIL) against incumbent
// xdr2::XWoG2M1 / XWoG2M28, and 2 w:attn_in_xe arms (IN_G1_PIPE, IN_G3_BALANCED) against incumbent
// xd::dgroupej<1> / q6c::dgroupej_c<1> (M=1) and xdm28::XDGroupEJFast<MR, STRM_1, true, PA_STEP> (M=2..8):
//   1. Fail-hard 0 B private & 0 B spill resource gate (oneAPI 2026.1 API) on ALL candidate kernels unconditionally.
//   2. Fail-hard live Sysman VRAM preflight (d.free_mem_opt) BEFORE any device allocation.
//   3. Full GPU 0-ULP bit-exactness across M in {1, 2, 4, 5, 8}, cols in {3072, 2304, 1536, 768, 256},
//      Q8E/Q6E/Q6C/BFE (incl. 8-row half-block tails), TAIL/res/in-place so==si/stok, directed FMA/NO_FMA tail,
//      distinct swapped quiet-NaN poisons, 256-float leading/trailing guards, std::isfinite, and FNV-1a/64 digest.
//   4. 16-round rotated cold-bank paired ABBA (48L-scaled ms/step, effective GB/s, matched b0 bank sequence per round).
//
// Usage:
//   bench_xdense_pipe [card=0]
//   Env: BENCH_EXACT=0|1 (1), BENCH_SPEED=0|1 (1), BENCH_ROUNDS=1..256 (16), BENCH_BANKS=1..64 (4),
//        BENCH_WO_ARMS=1..7 (7), BENCH_IN_ARMS=1..3 (3)

#include "../src/xmx_dense_pipe.hpp"
#include "../src/xmx_esimd_m28.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ink;
using xdp::InArm;
using xdp::WoArm;

namespace {

constexpr int E_MODEL = 2304;
constexpr int WO_COLS = xdp::WO_COLS; // 3072
constexpr int LAYERS_48 = 48;
constexpr size_t UPLOAD_CHUNK = 32u << 20;
constexpr size_t MIN_COLD_BYTES = 48u << 20; // >= 48 MiB rotating weights (> 2.6x B70 18 MiB L2)
constexpr size_t GUARD_EL = 256u;
constexpr uint32_t POISON_F32_A = 0x7fc0beefU;
constexpr uint32_t POISON_F32_B = 0x7fc0deadU;

struct QueueDrainGuard {
    sycl::queue &q;
    ~QueueDrainGuard() noexcept {
        try { q.wait(); } catch (...) {}
    }
};

template <class T>
struct DevBuf {
    Device *dev = nullptr;
    T *ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    DevBuf(Device &d, size_t n) : dev(&d), ptr(n ? d.alloc<T>(n) : nullptr), count(n) {}
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : dev(o.dev), ptr(o.ptr), count(o.count) {
        o.dev = nullptr; o.ptr = nullptr; o.count = 0;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            dev = o.dev; ptr = o.ptr; count = o.count;
            o.dev = nullptr; o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (dev && ptr) {
            try { dev->q.wait(); } catch (...) {}
            dev->release(ptr);
        }
        dev = nullptr; ptr = nullptr; count = 0;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t bytes() const noexcept { return count * sizeof(T); }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p)
        if (*p < '0' || *p > '9')
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + "='" + s + "': expected integer in [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

double bench_now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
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
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0) return;
    QueueDrainGuard drain{q};
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t total = count * sizeof(T);
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK) {
        const size_t n = std::min(UPLOAD_CHUNK, total - off);
        q.memcpy(db + off, sb + off, n).wait();
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0) return;
    QueueDrainGuard drain{q};
    q.memcpy(dst, src, count * sizeof(T)).wait();
}

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t count, uint32_t bits) {
    if (count == 0) return;
    std::vector<float> tmp(count, std::bit_cast<float>(bits));
    upload_chunked(q, dst, tmp.data(), count);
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
            std::printf("[resource] %-40s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-40s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::printf("[resource] %-40s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

uint16_t rand_fp16_normal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((10u + (rng() % 8u)) << 10) | (rng() & 0x3ffu));
}

uint16_t rand_fp16_subnormal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() % 1023u)));
}

void fill_q8e(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.resize(nrb * ng * xdp::TG_Q8);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdp::TG_Q8;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 255u) - 127);
        for (int j = 0; j < 8; ++j)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = (n % 5 == 0) ? rand_fp16_subnormal(rng) : rand_fp16_normal(rng);
                std::memcpy(o + 4096 + 32 * j + 2 * n, &h, 2);
            }
    }
}

void fill_q6e(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.resize(nrb * ng * xdp::TG_Q6E);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdp::TG_Q6E;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 64u) - 32);
        for (int st = 0; st < 16; ++st)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = (n & 1) ? rand_fp16_normal(rng) : rand_fp16_subnormal(rng);
                const int8_t sc = static_cast<int8_t>((int)(rng() % 63u) - 31);
                const float ds = q6c::scale_word(h, sc);
                std::memcpy(o + 4096 + 64 * st + 4 * n, &ds, 4);
            }
    }
}

void fill_q6c(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    const size_t nt = nrb * ng;
    buf.resize(nt * xdp::Q6C_TILE);
    const size_t db_base = nt * xdp::Q6C_BODY;
    for (size_t u = 0; u < nt; ++u) {
        uint8_t *o = buf.data() + u * xdp::Q6C_BODY;
        for (size_t i = 0; i < xdp::Q6C_SC_OFF; ++i) o[i] = static_cast<uint8_t>(rng() & 0xffu);
        for (size_t i = xdp::Q6C_SC_OFF; i < xdp::Q6C_BODY; ++i)
            o[i] = static_cast<uint8_t>((int)(rng() % 63u) - 31);
        uint8_t *dp = buf.data() + db_base + u * xdp::Q6C_DB;
        for (int n = 0; n < 16; ++n) {
            const uint16_t h = (n % 4 == 0) ? rand_fp16_normal(rng) : rand_fp16_subnormal(rng);
            std::memcpy(dp + 2 * n, &h, 2);
        }
    }
}

void fill_bfe(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const size_t nrb = (size_t)((rows + 15) / 16), ng = (size_t)(cols / 256);
    buf.assign(nrb * ng * xdp::TG_BF, 0u);
    for (size_t r16 = 0; r16 < nrb; ++r16)
        for (size_t g = 0; g < ng; ++g) {
            uint8_t *o = buf.data() + (r16 * ng + g) * xdp::TG_BF;
            for (int j = 0; j < 8; ++j)
                for (int s = 0; s < 2; ++s)
                    for (int n = 0; n < 16; ++n)
                        for (int k = 0; k < 16; ++k) {
                            const uint16_t bh = ((int)(r16 * 16u) + n < rows) ? xdr2::host_ref::bf16_rn(dist(rng)) : 0u;
                            const size_t off = (size_t)(1024 * j + 512 * s) + (size_t)(k / 2) * 64u +
                                               (size_t)n * 4u + (size_t)(k % 2) * 2u;
                            std::memcpy(o + off, &bh, 2);
                        }
        }
}

void pack_pe_host(const float *x, int mst, int mr, int cols, std::vector<uint16_t> &P) {
    const size_t ps = (size_t)cols * (size_t)mr;
    P.assign(3u * ps, 0u);
    const int nsteps = cols / 16;
    for (int st = 0; st < nsteps; ++st)
        for (int t = 0; t < mst; ++t)
            for (int k = 0; k < 16; ++k) {
                uint16_t a, b, c;
                xdr2::host_ref::split3_f32(x[(size_t)t * (size_t)cols + (size_t)st * 16u + (size_t)k], a, b, c);
                const size_t idx = (size_t)st * (size_t)mr * 16u + (size_t)t * 16u + (size_t)k;
                P[idx] = a; P[ps + idx] = b; P[2u * ps + idx] = c;
            }
}

int cold_bank_count(int min_banks, size_t bank_bytes) {
    const int need = (bank_bytes > 0) ? (int)((MIN_COLD_BYTES + bank_bytes - 1u) / bank_bytes) : 1;
    return std::max(min_banks, std::min(need, 64));
}

template <class Fn>
void for_each_wo_arm(int mask, Fn &&fn) {
    if (mask & (1 << 0)) fn(std::integral_constant<WoArm, WoArm::WO_SCALE_COAL_TAIL>{});
    if (mask & (1 << 1)) fn(std::integral_constant<WoArm, WoArm::WO_PINGPONG_TAIL>{});
    if (mask & (1 << 2)) fn(std::integral_constant<WoArm, WoArm::WO_G1_COAL_TAIL>{});
}

template <class Fn>
void for_each_in_arm(int mask, Fn &&fn) {
    if (mask & (1 << 0)) fn(std::integral_constant<InArm, InArm::IN_G1_PIPE>{});
    if (mask & (1 << 1)) fn(std::integral_constant<InArm, InArm::IN_G3_BALANCED>{});
}

struct GuardCheck {
    int diffs = 0, guard = 0, psurv = 0, nf = 0;
    bool ok() const noexcept { return diffs == 0 && guard == 0 && psurv == 0 && nf == 0; }
};

GuardCheck verify_guarded_1d(const std::vector<float> &hr, const std::vector<float> &hc, size_t live,
                             uint32_t pr, uint32_t pc, uint64_t &digest, size_t pre = GUARD_EL) {
    GuardCheck r{};
    for (size_t i = 0; i < pre; ++i)
        r.guard += (std::bit_cast<uint32_t>(hr[i]) != pr) + (std::bit_cast<uint32_t>(hc[i]) != pc);
    for (size_t i = 0; i < GUARD_EL; ++i)
        r.guard += (std::bit_cast<uint32_t>(hr[pre + live + i]) != pr) +
                   (std::bit_cast<uint32_t>(hc[pre + live + i]) != pc);
    const float *a = hr.data() + pre, *b = hc.data() + pre;
    for (size_t i = 0; i < live; ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(a[i]), bb = std::bit_cast<uint32_t>(b[i]);
        r.diffs += (ba != bb);
        r.psurv += (ba == pr) + (bb == pc);
        r.nf += !std::isfinite(b[i]);
    }
    digest = fnv1a_u64(b, live * sizeof(float), digest);
    return r;
}

GuardCheck verify_guarded_2d(const std::vector<float> &hr, const std::vector<float> &hc, int mst, int rows, int ldy,
                             size_t live, uint32_t pr, uint32_t pc, uint64_t &digest, size_t pre = GUARD_EL) {
    GuardCheck r{};
    for (size_t i = 0; i < pre; ++i)
        r.guard += (std::bit_cast<uint32_t>(hr[i]) != pr) + (std::bit_cast<uint32_t>(hc[i]) != pc);
    for (size_t i = 0; i < GUARD_EL; ++i)
        r.guard += (std::bit_cast<uint32_t>(hr[pre + live + i]) != pr) +
                   (std::bit_cast<uint32_t>(hc[pre + live + i]) != pc);
    const float *a = hr.data() + pre, *b = hc.data() + pre;
    for (int t = 0; t < mst; ++t) {
        for (int c = 0; c < ldy; ++c) {
            const size_t idx = (size_t)t * (size_t)ldy + (size_t)c;
            if (idx >= live) continue;
            const uint32_t ba = std::bit_cast<uint32_t>(a[idx]), bb = std::bit_cast<uint32_t>(b[idx]);
            if (c < rows) {
                r.diffs += (ba != bb);
                r.psurv += (ba == pr) + (bb == pc);
                r.nf += !std::isfinite(b[idx]);
            } else {
                r.guard += (ba != pr) + (bb != pc);
            }
        }
        digest = fnv1a_u64(b + (size_t)t * (size_t)ldy, (size_t)rows * sizeof(float), digest);
    }
    return r;
}

// ---- Exactness Suites -------------------------------------------------------------------------------------------

void run_exact_wo_m1(Device &d, int wo_mask, int rows, int cols, bool use_tail, bool use_res, bool inplace_so,
                     uint32_t seed, int parity, int &checks, int &failures, uint64_t &digest,
                     size_t tail_off_f = 0u) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<uint8_t> hW;
    fill_q8e(hW, rows, cols, seed + 1u);
    std::vector<float> hX((size_t)cols), hcv((size_t)rows * 4u), hsi((size_t)rows * 3u), hres((size_t)rows);
    for (float &v : hX) v = dist(rng);
    for (float &v : hcv) v = dist(rng) * 0.25f;
    for (float &v : hsi) v = dist(rng);
    for (float &v : hres) v = dist(rng);

    const size_t st_n = (size_t)rows * 3u;
    const size_t st_pre = GUARD_EL + tail_off_f;
    const size_t y_tot = GUARD_EL + (size_t)rows + GUARD_EL;
    const size_t st_tot = st_pre + st_n + GUARD_EL;
    const size_t cv_tot = tail_off_f + hcv.size();
    const uint32_t pr = (parity & 1) ? POISON_F32_B : POISON_F32_A;
    const uint32_t pc = (parity & 1) ? POISON_F32_A : POISON_F32_B;

    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, hX.size()), dcv(d, cv_tot), dsi_r(d, st_tot), dsi_c(d, st_tot),
        dso_r(d, st_tot), dso_c(d, st_tot), dres(d, hres.size()), dfo_r(d, y_tot), dfo_c(d, y_tot),
        dY_r(d, y_tot), dY_c(d, y_tot);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    if (tail_off_f) fill_dev_u32_f32(d.q, dcv.data(), tail_off_f, POISON_F32_A);
    upload_chunked(d.q, dcv.data() + tail_off_f, hcv.data(), hcv.size());
    upload_chunked(d.q, dres.data(), hres.data(), hres.size());

    // Reference: incumbent xdr2::XWoG2M1
    fill_dev_u32_f32(d.q, dY_r.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, dso_r.data(), st_tot, pr);
    fill_dev_u32_f32(d.q, dfo_r.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, dsi_r.data(), st_tot, pr);
    upload_chunked(d.q, dsi_r.data() + st_pre, hsi.data(), st_n);
    float *so_r_ptr = inplace_so ? (dsi_r.data() + st_pre) : (dso_r.data() + st_pre);
    {
        xdr2::TailSpec ts{};
        if (use_tail) {
            ts.cv = dcv.data() + tail_off_f; ts.cv_floats = hcv.size();
            ts.si = dsi_r.data() + st_pre; ts.si_floats = st_n;
            ts.so = so_r_ptr; ts.so_floats = st_n;
            if (use_res) { ts.res = dres.data(); ts.res_floats = (size_t)rows; ts.fo = dfo_r.data() + GUARD_EL; ts.fo_floats = (size_t)rows; }
            ts.sc = 0.375f;
        }
        auto pl_r = xdr2::WoG2M1Plan::make(rows, cols, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                           dY_r.data() + GUARD_EL, (size_t)rows * 4u, use_tail ? &ts : nullptr);
        if (use_tail) xdr2::launch_wo_g2_m1<true>(d.q, pl_r);
        else xdr2::launch_wo_g2_m1<false>(d.q, pl_r);
        d.q.wait_and_throw();
    }
    std::vector<float> hy_r(y_tot), hso_r(st_tot), hfo_r(y_tot), hy_c(y_tot), hso_c(st_tot), hfo_c(y_tot);
    download_sync(d.q, hy_r.data(), dY_r.data(), y_tot);
    download_sync(d.q, hso_r.data(), inplace_so ? dsi_r.data() : dso_r.data(), st_tot);
    download_sync(d.q, hfo_r.data(), dfo_r.data(), y_tot);

    for_each_wo_arm(wo_mask, [&](auto arm_tag) {
        constexpr WoArm A = decltype(arm_tag)::value;
        fill_dev_u32_f32(d.q, dY_c.data(), y_tot, pc);
        fill_dev_u32_f32(d.q, dso_c.data(), st_tot, pc);
        fill_dev_u32_f32(d.q, dfo_c.data(), y_tot, pc);
        fill_dev_u32_f32(d.q, dsi_c.data(), st_tot, pc);
        upload_chunked(d.q, dsi_c.data() + st_pre, hsi.data(), st_n);
        float *so_c_ptr = inplace_so ? (dsi_c.data() + st_pre) : (dso_c.data() + st_pre);

        xdp::TailSpec ts{};
        if (use_tail) {
            ts.cv = dcv.data() + tail_off_f; ts.cv_floats = hcv.size();
            ts.si = dsi_c.data() + st_pre; ts.si_floats = st_n;
            ts.so = so_c_ptr; ts.so_floats = st_n;
            if (use_res) { ts.res = dres.data(); ts.res_floats = (size_t)rows; ts.fo = dfo_c.data() + GUARD_EL; ts.fo_floats = (size_t)rows; }
            ts.sc = 0.375f;
        }
        auto pl_c = xdp::WoM1Plan::make(A, rows, cols, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                        dY_c.data() + GUARD_EL, (size_t)rows * 4u, use_tail ? &ts : nullptr);
        if (use_tail) xdp::launch_wo_m1<A, true>(d.q, pl_c);
        else xdp::launch_wo_m1<A, false>(d.q, pl_c);
        d.q.wait_and_throw();

        download_sync(d.q, hy_c.data(), dY_c.data(), y_tot);
        download_sync(d.q, hso_c.data(), inplace_so ? dsi_c.data() : dso_c.data(), st_tot);
        download_sync(d.q, hfo_c.data(), dfo_c.data(), y_tot);

        const GuardCheck cy = verify_guarded_1d(hy_r, hy_c, (size_t)rows, pr, pc, digest);
        const GuardCheck cso = use_tail ? verify_guarded_1d(hso_r, hso_c, st_n, pr, pc, digest, st_pre) : GuardCheck{};
        const GuardCheck cfo = (use_tail && use_res) ? verify_guarded_1d(hfo_r, hfo_c, (size_t)rows, pr, pc, digest) : GuardCheck{};
        ++checks;
        if (!cy.ok() || !cso.ok() || !cfo.ok()) {
            ++failures;
            std::fprintf(stderr, "FAIL WO_M1 arm=%s rows=%d cols=%d tail=%d res=%d ip=%d off=%zu y=%d/%d so=%d/%d fo=%d/%d\n",
                         xdp::wo_arm_name(A), rows, cols, (int)use_tail, (int)use_res, (int)inplace_so, tail_off_f,
                         cy.diffs, cy.guard, cso.diffs, cso.guard, cfo.diffs, cfo.guard);
        }
    });
}

void run_exact_wo_m1_directed_fma(Device &d, int wo_mask, int &checks, int &failures) {
    constexpr int ROWS = 64, COLS = WO_COLS;
    const size_t st_n = (size_t)ROWS * 3u;
    const size_t y_tot = GUARD_EL + ROWS + GUARD_EL;
    const size_t st_tot = GUARD_EL + st_n + GUARD_EL;
    std::vector<uint8_t> hW((size_t)(ROWS / 16) * (size_t)(COLS / 256) * xdp::TG_Q8, 0u);
    std::vector<float> hX(COLS, 0.0f), hcv((size_t)ROWS * 4u, 0.0f), hsi(st_n, 0.0f);
    const float p = 1.0f + std::ldexp(1.0f, -13), q = 1.0f - std::ldexp(1.0f, -13);
    for (int r = 0; r < ROWS; ++r) {
        hsi[3 * r + 0] = -1.0f; hsi[3 * r + 1] = p;
        hcv[4 * r + 0] = 1.0f;  hcv[4 * r + 1] = q;
    }
    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, COLS), dcv(d, hcv.size()), dsi(d, st_n), dso(d, st_tot), dY(d, y_tot);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
    upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());

    const uint32_t expected_bits =
#ifdef INK_NO_FMA
        0x00000000u;
#else
        std::bit_cast<uint32_t>(-std::ldexp(1.0f, -26));
#endif
    for_each_wo_arm(wo_mask, [&](auto arm_tag) {
        constexpr WoArm A = decltype(arm_tag)::value;
        fill_dev_u32_f32(d.q, dY.data(), y_tot, POISON_F32_A);
        fill_dev_u32_f32(d.q, dso.data(), st_tot, POISON_F32_B);
        xdp::TailSpec ts{};
        ts.cv = dcv.data(); ts.cv_floats = hcv.size();
        ts.si = dsi.data(); ts.si_floats = st_n;
        ts.so = dso.data() + GUARD_EL; ts.so_floats = st_n;
        ts.sc = 1.0f;
        auto pl = xdp::WoM1Plan::make(A, ROWS, COLS, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                      dY.data() + GUARD_EL, (size_t)ROWS * 4u, &ts);
        xdp::launch_wo_m1<A, true>(d.q, pl);
        d.q.wait_and_throw();
        std::vector<float> hy(y_tot), hso(st_tot);
        download_sync(d.q, hy.data(), dY.data(), y_tot);
        download_sync(d.q, hso.data(), dso.data(), st_tot);
        int diffs = 0, gerr = 0;
        for (size_t i = 0; i < GUARD_EL; ++i) {
            gerr += (std::bit_cast<uint32_t>(hy[i]) != POISON_F32_A) +
                    (std::bit_cast<uint32_t>(hy[GUARD_EL + ROWS + i]) != POISON_F32_A);
            gerr += (std::bit_cast<uint32_t>(hso[i]) != POISON_F32_B) +
                    (std::bit_cast<uint32_t>(hso[GUARD_EL + st_n + i]) != POISON_F32_B);
        }
        for (size_t i = 0; i < st_n; ++i)
            diffs += (std::bit_cast<uint32_t>(hso[GUARD_EL + i]) == POISON_F32_B);
        for (int r = 0; r < ROWS; ++r)
            diffs += (std::bit_cast<uint32_t>(hy[GUARD_EL + (size_t)r]) != expected_bits);
        ++checks;
        if (diffs != 0 || gerr != 0) {
            ++failures;
            std::fprintf(stderr, "FAIL WO_M1_DIRECTED_FMA arm=%s got=0x%08x exp=0x%08x diffs=%d guard=%d\n",
                         xdp::wo_arm_name(A), std::bit_cast<uint32_t>(hy[GUARD_EL]), expected_bits, diffs, gerr);
        }
    });
}

template <int MR>
void run_exact_wo_m28(Device &d, int wo_mask, int rows, int cols, int mst, int ldy, bool use_tail, bool use_res,
                      bool inplace_so, uint32_t seed, int parity, int &checks, int &failures, uint64_t &digest,
                      size_t tail_off_f = 0u, size_t sst_pad = 16u) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<uint8_t> hW;
    fill_q8e(hW, rows, cols, seed + 1u);
    std::vector<float> hX((size_t)mst * (size_t)cols);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);

    const size_t y_live = (size_t)(mst - 1) * (size_t)ldy + (size_t)rows;
    const size_t y_tot = GUARD_EL + y_live + GUARD_EL;
    const size_t st_n = (size_t)rows * 3u;
    const size_t st_pre = GUARD_EL + tail_off_f;
    const size_t st_tot = st_pre + st_n + GUARD_EL;
    const size_t sst = st_n + sst_pad;
    const size_t stok_n = (mst > 1) ? ((size_t)(mst - 2) * sst + st_n) : st_n;
    const size_t stok_tot = st_pre + stok_n + GUARD_EL;

    std::vector<float> hcv((size_t)rows * 4u), hsi(st_n), hres(y_live);
    for (float &v : hcv) v = dist(rng) * 0.25f;
    for (float &v : hsi) v = dist(rng);
    for (float &v : hres) v = dist(rng);
    const size_t cv_tot = tail_off_f + hcv.size();

    const uint32_t pr = (parity & 1) ? POISON_F32_B : POISON_F32_A;
    const uint32_t pc = (parity & 1) ? POISON_F32_A : POISON_F32_B;

    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<uint16_t> dP(d, hP.size());
    DevBuf<float> dcv(d, cv_tot), dsi_r(d, st_tot), dsi_c(d, st_tot), dso_r(d, st_tot), dso_c(d, st_tot),
        dstok_r(d, stok_tot), dstok_c(d, stok_tot), dres(d, y_live), dfo_r(d, y_tot), dfo_c(d, y_tot),
        dY_r(d, y_tot), dY_c(d, y_tot);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());
    if (tail_off_f) fill_dev_u32_f32(d.q, dcv.data(), tail_off_f, POISON_F32_A);
    upload_chunked(d.q, dcv.data() + tail_off_f, hcv.data(), hcv.size());
    upload_chunked(d.q, dres.data(), hres.data(), hres.size());

    // Reference: incumbent xdr2::XWoG2M28
    fill_dev_u32_f32(d.q, dY_r.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, dso_r.data(), st_tot, pr);
    fill_dev_u32_f32(d.q, dstok_r.data(), stok_tot, pr);
    fill_dev_u32_f32(d.q, dfo_r.data(), y_tot, pr);
    fill_dev_u32_f32(d.q, dsi_r.data(), st_tot, pr);
    upload_chunked(d.q, dsi_r.data() + st_pre, hsi.data(), st_n);
    float *so_r_ptr = inplace_so ? (dsi_r.data() + st_pre) : (dso_r.data() + st_pre);
    {
        xdr2::TailSpec ts{};
        if (use_tail) {
            ts.cv = dcv.data() + tail_off_f; ts.cv_floats = hcv.size();
            ts.si = dsi_r.data() + st_pre; ts.si_floats = st_n;
            ts.so = so_r_ptr; ts.so_floats = st_n;
            ts.stok = dstok_r.data() + st_pre; ts.stok_floats = stok_n; ts.sst = sst;
            if (use_res) { ts.res = dres.data(); ts.res_floats = y_live; ts.fo = dfo_r.data() + GUARD_EL; ts.fo_floats = y_live; }
            ts.sc = 0.25f;
        }
        auto pl_r = xdr2::WoG2M28Plan::make(MR, rows, cols, mst, ldy, dW.data(), dW.bytes(), dP.data(), dP.bytes(),
                                            dY_r.data() + GUARD_EL, y_live * 4u, use_tail ? &ts : nullptr);
#ifdef INK_NO_FMA
        xdr2::launch_wo_g2_m28<MR, false>(d.q, pl_r);
#else
        if (use_tail) xdr2::launch_wo_g2_m28<MR, true>(d.q, pl_r);
        else xdr2::launch_wo_g2_m28<MR, false>(d.q, pl_r);
#endif
        d.q.wait_and_throw();
    }
    std::vector<float> hy_r(y_tot), hso_r(st_tot), hstok_r(stok_tot), hfo_r(y_tot),
        hy_c(y_tot), hso_c(st_tot), hstok_c(stok_tot), hfo_c(y_tot);
    download_sync(d.q, hy_r.data(), dY_r.data(), y_tot);
    download_sync(d.q, hso_r.data(), inplace_so ? dsi_r.data() : dso_r.data(), st_tot);
    download_sync(d.q, hstok_r.data(), dstok_r.data(), stok_tot);
    download_sync(d.q, hfo_r.data(), dfo_r.data(), y_tot);

    for_each_wo_arm(wo_mask, [&](auto arm_tag) {
        constexpr WoArm A = decltype(arm_tag)::value;
        fill_dev_u32_f32(d.q, dY_c.data(), y_tot, pc);
        fill_dev_u32_f32(d.q, dso_c.data(), st_tot, pc);
        fill_dev_u32_f32(d.q, dstok_c.data(), stok_tot, pc);
        fill_dev_u32_f32(d.q, dfo_c.data(), y_tot, pc);
        fill_dev_u32_f32(d.q, dsi_c.data(), st_tot, pc);
        upload_chunked(d.q, dsi_c.data() + st_pre, hsi.data(), st_n);
        float *so_c_ptr = inplace_so ? (dsi_c.data() + st_pre) : (dso_c.data() + st_pre);

        xdp::TailSpec ts{};
        if (use_tail) {
            ts.cv = dcv.data() + tail_off_f; ts.cv_floats = hcv.size();
            ts.si = dsi_c.data() + st_pre; ts.si_floats = st_n;
            ts.so = so_c_ptr; ts.so_floats = st_n;
            ts.stok = dstok_c.data() + st_pre; ts.stok_floats = stok_n; ts.sst = sst;
            if (use_res) { ts.res = dres.data(); ts.res_floats = y_live; ts.fo = dfo_c.data() + GUARD_EL; ts.fo_floats = y_live; }
            ts.sc = 0.25f;
        }
        auto pl_c = xdp::WoM28Plan::make(A, MR, rows, cols, mst, ldy, dW.data(), dW.bytes(), dP.data(), dP.bytes(),
                                         dY_c.data() + GUARD_EL, y_live * 4u, use_tail ? &ts : nullptr);
#ifdef INK_NO_FMA
        xdp::launch_wo_m28<A, MR, false>(d.q, pl_c);
#else
        if (use_tail) xdp::launch_wo_m28<A, MR, true>(d.q, pl_c);
        else xdp::launch_wo_m28<A, MR, false>(d.q, pl_c);
#endif
        d.q.wait_and_throw();

        download_sync(d.q, hy_c.data(), dY_c.data(), y_tot);
        download_sync(d.q, hso_c.data(), inplace_so ? dsi_c.data() : dso_c.data(), st_tot);
        download_sync(d.q, hstok_c.data(), dstok_c.data(), stok_tot);
        download_sync(d.q, hfo_c.data(), dfo_c.data(), y_tot);

        const GuardCheck cy = verify_guarded_2d(hy_r, hy_c, mst, rows, ldy, y_live, pr, pc, digest);
        const GuardCheck cso = use_tail ? verify_guarded_1d(hso_r, hso_c, st_n, pr, pc, digest, st_pre) : GuardCheck{};
        const GuardCheck cfo = (use_tail && use_res) ? verify_guarded_2d(hfo_r, hfo_c, mst, rows, ldy, y_live, pr, pc, digest) : GuardCheck{};
        GuardCheck cstok{};
        if (use_tail && mst > 1) {
            cstok = verify_guarded_2d(hstok_r, hstok_c, mst - 1, (int)st_n, (int)sst, stok_n, pr, pc, digest, st_pre);
        }
        ++checks;
        if (!cy.ok() || !cso.ok() || !cfo.ok() || !cstok.ok()) {
            ++failures;
            std::fprintf(stderr, "FAIL WO_M28 arm=%s MR=%d mst=%d cols=%d tail=%d off=%zu sst_pad=%zu y=%d/%d so=%d/%d fo=%d/%d stok=%d/%d\n",
                         xdp::wo_arm_name(A), MR, mst, cols, (int)use_tail, tail_off_f, sst_pad,
                         cy.diffs, cy.guard, cso.diffs, cso.guard, cfo.diffs, cfo.guard, cstok.diffs, cstok.guard);
        }
    });
}

template <bool HAS_Q6C>
void run_exact_in_m1(Device &d, int in_mask, int cols, uint32_t seed, int parity, int &checks, int &failures, uint64_t &digest) {
    constexpr int NJ = 6;
    const int rows[NJ] = {512, 48, 24, 8, 40, 80};
    const int kinds[NJ] = {xdp::EK_Q8, xdp::EK_Q8, xdp::EK_BF, xdp::EK_BF, xdp::EK_BF, xdp::EK_Q6};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hX((size_t)cols);
    for (float &v : hX) v = dist(rng);
    DevBuf<float> dX(d, hX.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());

    const uint32_t pr = (parity & 1) ? POISON_F32_B : POISON_F32_A;
    const uint32_t pc = (parity & 1) ? POISON_F32_A : POISON_F32_B;

    std::vector<DevBuf<uint8_t>> dW;
    std::vector<DevBuf<float>> dY_r, dY_c;
    xd::EJobs jb_ref{};
    q6c::JobSpec js_q6c[NJ]{};
    xdp::JobSpecM1 js_r[NJ]{};
    for (int k = 0; k < NJ; ++k) {
        std::vector<uint8_t> hW;
        if (kinds[k] == xdp::EK_Q8) fill_q8e(hW, rows[k], cols, seed + 10u + (uint32_t)k);
        else if (kinds[k] == xdp::EK_BF) fill_bfe(hW, rows[k], cols, seed + 20u + (uint32_t)k);
        else if constexpr (HAS_Q6C) fill_q6c(hW, rows[k], cols, seed + 30u + (uint32_t)k);
        else fill_q6e(hW, rows[k], cols, seed + 40u + (uint32_t)k);
        dW.emplace_back(d, hW.size());
        upload_chunked(d.q, dW.back().data(), hW.data(), hW.size());

        const size_t y_tot = GUARD_EL + (size_t)rows[k] + GUARD_EL;
        dY_r.emplace_back(d, y_tot);
        dY_c.emplace_back(d, y_tot);
        fill_dev_u32_f32(d.q, dY_r.back().data(), y_tot, pr);
        xd::ejob_add(jb_ref, dW.back().data(), rows[k], reinterpret_cast<const uint16_t *>(dX.data()),
                     dY_r.back().data() + GUARD_EL, rows[k], kinds[k]);
        js_q6c[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                     dX.data(), dX.bytes(), dY_r.back().data() + GUARD_EL, (size_t)rows[k] * 4u, rows[k]};
        js_r[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                   dX.data(), dX.bytes(), dY_r.back().data() + GUARD_EL, (size_t)rows[k] * 4u, rows[k]};
    }
    if constexpr (HAS_Q6C) {
        auto pl_ref = q6c::Plan::make(q6c::V_Q6C, 1, true, cols, 1, js_q6c, NJ);
        q6c::dgroupej_c<1, 128, true, true, q6c::V_Q6C>(d.q, pl_ref);
    } else {
        xd::dgroupej<1, 128, true, true>(d.q, jb_ref, cols, 1);
    }
    d.q.wait_and_throw();

    std::vector<std::vector<float>> hr_all(NJ);
    for (int k = 0; k < NJ; ++k) {
        hr_all[(size_t)k].resize(dY_r[(size_t)k].count);
        download_sync(d.q, hr_all[(size_t)k].data(), dY_r[(size_t)k].data(), dY_r[(size_t)k].count);
    }

    for_each_in_arm(in_mask, [&](auto arm_tag) {
        constexpr InArm A = decltype(arm_tag)::value;
        xdp::JobSpecM1 js_c[NJ]{};
        for (int k = 0; k < NJ; ++k) {
            fill_dev_u32_f32(d.q, dY_c[(size_t)k].data(), dY_c[(size_t)k].count, pc);
            js_c[k] = js_r[k];
            js_c[k].y = dY_c[(size_t)k].data() + GUARD_EL;
        }
        auto pl_c = xdp::InM1Plan::make(A, HAS_Q6C, cols, js_c, NJ);
        xdp::launch_in_m1<A, HAS_Q6C>(d.q, pl_c);
        d.q.wait_and_throw();
        for (int k = 0; k < NJ; ++k) {
            std::vector<float> hc(dY_c[(size_t)k].count);
            download_sync(d.q, hc.data(), dY_c[(size_t)k].data(), hc.size());
            const GuardCheck gc = verify_guarded_1d(hr_all[(size_t)k], hc, (size_t)rows[k], pr, pc, digest);
            ++checks;
            if (!gc.ok()) {
                ++failures;
                std::fprintf(stderr, "FAIL IN_M1 arm=%s q6c=%d cols=%d job=%d diffs=%d guard=%d psurv=%d nf=%d\n",
                             xdp::in_arm_name(A), (int)HAS_Q6C, cols, k, gc.diffs, gc.guard, gc.psurv, gc.nf);
            }
        }
    });
}

template <int MR, bool HAS_Q6C>
void run_exact_in_m28(Device &d, int in_mask, int cols, int mst, uint32_t seed, int parity,
                      int &checks, int &failures, uint64_t &digest) {
    constexpr int NJ = 6;
    const int rows[NJ] = {512, 48, 24, 8, 40, 80};
    const int kinds[NJ] = {xdp::EK_Q8, xdp::EK_Q8, xdp::EK_BF, xdp::EK_BF, xdp::EK_BF, xdp::EK_Q6};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hX((size_t)mst * (size_t)cols);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);
    DevBuf<uint16_t> dP(d, hP.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());

    const uint32_t pr = (parity & 1) ? POISON_F32_B : POISON_F32_A;
    const uint32_t pc = (parity & 1) ? POISON_F32_A : POISON_F32_B;

    std::vector<DevBuf<uint8_t>> dW;
    std::vector<DevBuf<float>> dY_r, dY_c;
    xdm28::JobSpec js_inc[NJ]{};
    xdp::JobSpecM28 js_cand[NJ]{};
    size_t y_lives[NJ]{};
    int ldys[NJ]{};
    for (int k = 0; k < NJ; ++k) {
        std::vector<uint8_t> hW;
        if (kinds[k] == xdp::EK_Q8) fill_q8e(hW, rows[k], cols, seed + 10u + (uint32_t)k);
        else if (kinds[k] == xdp::EK_BF) fill_bfe(hW, rows[k], cols, seed + 20u + (uint32_t)k);
        else if constexpr (HAS_Q6C) fill_q6c(hW, rows[k], cols, seed + 30u + (uint32_t)k);
        else fill_q6e(hW, rows[k], cols, seed + 40u + (uint32_t)k);
        dW.emplace_back(d, hW.size());
        upload_chunked(d.q, dW.back().data(), hW.data(), hW.size());

        ldys[k] = rows[k] + 8;
        y_lives[k] = (size_t)(mst - 1) * (size_t)ldys[k] + (size_t)rows[k];
        const size_t y_tot = GUARD_EL + y_lives[k] + GUARD_EL;
        dY_r.emplace_back(d, y_tot);
        dY_c.emplace_back(d, y_tot);
        fill_dev_u32_f32(d.q, dY_r.back().data(), y_tot, pr);

        js_inc[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                     dP.data(), dP.bytes(), dY_r.back().data() + GUARD_EL, y_lives[k] * 4u, ldys[k]};
        js_cand[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                      dP.data(), dP.bytes(), dY_c.back().data() + GUARD_EL, y_lives[k] * 4u, ldys[k]};
    }
    auto pl_inc = xdm28::EjPlan::make(MR, HAS_Q6C, cols, mst, js_inc, NJ);
    xdm28::launch_ej_fast<MR, HAS_Q6C, false>(d.q, pl_inc);
    d.q.wait_and_throw();

    std::vector<std::vector<float>> hr_all(NJ);
    for (int k = 0; k < NJ; ++k) {
        hr_all[(size_t)k].resize(dY_r[(size_t)k].count);
        download_sync(d.q, hr_all[(size_t)k].data(), dY_r[(size_t)k].data(), dY_r[(size_t)k].count);
    }

    for_each_in_arm(in_mask, [&](auto arm_tag) {
        constexpr InArm A = decltype(arm_tag)::value;
        for (int k = 0; k < NJ; ++k) fill_dev_u32_f32(d.q, dY_c[(size_t)k].data(), dY_c[(size_t)k].count, pc);
        auto pl_c = xdp::InM28Plan::make(A, MR, HAS_Q6C, cols, mst, js_cand, NJ);
        xdp::launch_in_m28<A, MR, HAS_Q6C>(d.q, pl_c);
        d.q.wait_and_throw();
        for (int k = 0; k < NJ; ++k) {
            std::vector<float> hc(dY_c[(size_t)k].count);
            download_sync(d.q, hc.data(), dY_c[(size_t)k].data(), hc.size());
            const GuardCheck gc = verify_guarded_2d(hr_all[(size_t)k], hc, mst, rows[k], ldys[k], y_lives[k], pr, pc, digest);
            ++checks;
            if (!gc.ok()) {
                ++failures;
                std::fprintf(stderr, "FAIL IN_M28 arm=%s MR=%d mst=%d q6c=%d cols=%d job=%d diffs=%d guard=%d\n",
                             xdp::in_arm_name(A), MR, mst, (int)HAS_Q6C, cols, k, gc.diffs, gc.guard);
            }
        }
    });
}

// ---- Paired ABBA Timing Helpers (matched bank sequence b0 per round!) -------------------------------------------

template <class RunInc, class RunCand>
void run_abba_matched(const char *scenario, const char *arm_lbl, int rounds, int nbanks_row,
                      size_t total_w_bytes_48, RunInc &&run_inc, RunCand &&run_cand) {
    (void)run_inc(0);
    (void)run_cand(0);
    std::vector<double> va, vb, vd;
    va.reserve((size_t)rounds);
    vb.reserve((size_t)rounds);
    vd.reserve((size_t)rounds);
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const size_t b0 = (size_t)r % (size_t)nbanks_row;
        const double a1 = run_inc(b0), b1 = run_cand(b0), b2 = run_cand(b0), a2 = run_inc(b0);
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va), med_b = median_val(vb), med_d = median_val(vd);
    const double gb_a = (double)total_w_bytes_48 / (med_a * 1e6);
    const double gb_b = (double)total_w_bytes_48 / (med_b * 1e6);
    std::printf("%-24s | %-18s | %2dx | %6.3f ms (%5.1f) | %6.3f ms (%5.1f) | %+7.3f ms | %2d/%-2d\n",
                scenario, arm_lbl, nbanks_row, med_a, gb_a, med_b, gb_b, med_d, wins, rounds);
}

template <bool TAIL>
void bench_wo_m1_case(Device &d, int wo_mask, const char *label, int cols, int min_banks, int rounds) {
    constexpr int ROWS = E_MODEL;
    const size_t bank_bytes = (size_t)(ROWS / 16) * (size_t)(cols / 256) * xdp::TG_Q8;
    const int nbanks = cold_bank_count(min_banks, bank_bytes);

    std::mt19937 rng(0x53D901u + (uint32_t)cols);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hX((size_t)cols), hcv((size_t)ROWS * 4u), hsi((size_t)ROWS * 3u), hres((size_t)ROWS);
    for (float &v : hX) v = dist(rng);
    for (float &v : hcv) v = dist(rng) * 0.25f;
    for (float &v : hsi) v = dist(rng);
    for (float &v : hres) v = dist(rng);

    DevBuf<float> dX(d, hX.size()), dY(d, ROWS), dcv(d, hcv.size()), dsi(d, hsi.size()),
        dso(d, hsi.size()), dres(d, ROWS), dfo(d, ROWS);
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
    upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());
    upload_chunked(d.q, dres.data(), hres.data(), hres.size());

    xdp::TailSpec ts{};
    if constexpr (TAIL) {
        ts.cv = dcv.data(); ts.cv_floats = hcv.size();
        ts.si = dsi.data(); ts.si_floats = hsi.size();
        ts.so = dso.data(); ts.so_floats = hsi.size();
        ts.res = dres.data(); ts.res_floats = ROWS;
        ts.fo = dfo.data(); ts.fo_floats = ROWS;
        ts.sc = 0.25f;
    }

    std::vector<DevBuf<uint8_t>> banks;
    std::vector<xdr2::WoG2M1Plan> pl_inc;
    for (int b = 0; b < nbanks; ++b) {
        std::vector<uint8_t> hW;
        fill_q8e(hW, ROWS, cols, 0x53DA00u + (uint32_t)(b * 13 + cols));
        banks.emplace_back(d, hW.size());
        upload_chunked(d.q, banks.back().data(), hW.data(), hW.size());
        pl_inc.push_back(xdr2::WoG2M1Plan::make(ROWS, cols, banks.back().data(), bank_bytes, dX.data(), dX.bytes(),
                                                dY.data(), dY.bytes(), TAIL ? &ts : nullptr));
    }

    for_each_wo_arm(wo_mask, [&](auto arm_tag) {
        constexpr WoArm A = decltype(arm_tag)::value;
        std::vector<xdp::WoM1Plan> pl_c;
        for (int b = 0; b < nbanks; ++b)
            pl_c.push_back(xdp::WoM1Plan::make(A, ROWS, cols, banks[(size_t)b].data(), bank_bytes, dX.data(), dX.bytes(),
                                               dY.data(), dY.bytes(), TAIL ? &ts : nullptr));
        auto run_inc = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdr2::launch_wo_g2_m1<TAIL>(d.q, pl_inc[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        auto run_cand = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdp::launch_wo_m1<A, TAIL>(d.q, pl_c[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        run_abba_matched(label, xdp::wo_arm_name(A), rounds, nbanks, bank_bytes * (size_t)LAYERS_48, run_inc, run_cand);
    });
}

template <int MR, bool TAIL>
void bench_wo_m28_case(Device &d, int wo_mask, const char *label, int cols, int mst, int min_banks, int rounds) {
    constexpr int ROWS = E_MODEL;
    const size_t bank_bytes = (size_t)(ROWS / 16) * (size_t)(cols / 256) * xdp::TG_Q8;
    const int nbanks = cold_bank_count(min_banks, bank_bytes);
    const size_t st_n = (size_t)ROWS * 3u;
    const size_t y_n = (size_t)mst * (size_t)ROWS;
    const size_t stok_n = (size_t)std::max(1, mst - 1) * st_n;

    std::mt19937 rng(0x53D950u + (uint32_t)(cols + mst));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hX((size_t)mst * (size_t)cols), hcv((size_t)ROWS * 4u), hsi(st_n), hres(y_n);
    for (float &v : hX) v = dist(rng);
    for (float &v : hcv) v = dist(rng) * 0.25f;
    for (float &v : hsi) v = dist(rng);
    for (float &v : hres) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);

    DevBuf<uint16_t> dP(d, hP.size());
    DevBuf<float> dY(d, y_n), dcv(d, hcv.size()), dsi(d, st_n), dso(d, st_n), dstok(d, stok_n), dres(d, y_n), dfo(d, y_n);
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());
    upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
    upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());
    upload_chunked(d.q, dres.data(), hres.data(), hres.size());

    xdp::TailSpec ts{};
    if constexpr (TAIL) {
        ts.cv = dcv.data(); ts.cv_floats = hcv.size();
        ts.si = dsi.data(); ts.si_floats = st_n;
        ts.so = dso.data(); ts.so_floats = st_n;
        ts.stok = dstok.data(); ts.stok_floats = stok_n; ts.sst = st_n;
        ts.res = dres.data(); ts.res_floats = y_n;
        ts.fo = dfo.data(); ts.fo_floats = y_n;
        ts.sc = 0.25f;
    }

    std::vector<DevBuf<uint8_t>> banks;
    std::vector<xdr2::WoG2M28Plan> pl_inc;
    for (int b = 0; b < nbanks; ++b) {
        std::vector<uint8_t> hW;
        fill_q8e(hW, ROWS, cols, 0x53DB00u + (uint32_t)(b * 17 + cols));
        banks.emplace_back(d, hW.size());
        upload_chunked(d.q, banks.back().data(), hW.data(), hW.size());
        pl_inc.push_back(xdr2::WoG2M28Plan::make(MR, ROWS, cols, mst, ROWS, banks.back().data(), bank_bytes,
                                                 dP.data(), dP.bytes(), dY.data(), dY.bytes(), TAIL ? &ts : nullptr));
    }

    for_each_wo_arm(wo_mask, [&](auto arm_tag) {
        constexpr WoArm A = decltype(arm_tag)::value;
        std::vector<xdp::WoM28Plan> pl_c;
        for (int b = 0; b < nbanks; ++b)
            pl_c.push_back(xdp::WoM28Plan::make(A, MR, ROWS, cols, mst, ROWS, banks[(size_t)b].data(), bank_bytes,
                                                dP.data(), dP.bytes(), dY.data(), dY.bytes(), TAIL ? &ts : nullptr));
        auto run_inc = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdr2::launch_wo_g2_m28<MR, TAIL>(d.q, pl_inc[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        auto run_cand = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdp::launch_wo_m28<A, MR, TAIL>(d.q, pl_c[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        run_abba_matched(label, xdp::wo_arm_name(A), rounds, nbanks, bank_bytes * (size_t)LAYERS_48, run_inc, run_cand);
    });
}

template <bool HAS_Q6C>
void bench_in_m1_case(Device &d, int in_mask, const char *label, int min_banks, int rounds,
                      const std::array<int, 5> &rows, const std::array<int, 5> &kinds) {
    constexpr int NJ = 5, COLS = E_MODEL;
    std::mt19937 rng(0x53DC00u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hX(COLS);
    for (float &v : hX) v = dist(rng);
    DevBuf<float> dX(d, COLS);
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());

    std::vector<DevBuf<float>> dY;
    size_t bank_w = 0;
    for (int k = 0; k < NJ; ++k) {
        dY.emplace_back(d, (size_t)rows[(size_t)k]);
        const size_t nrb = (size_t)((rows[(size_t)k] + 15) / 16);
        bank_w += nrb * (size_t)(COLS / xdp::COLS_BLK) * xdr2::detail::unit_bytes(kinds[(size_t)k], HAS_Q6C);
    }
    const int nbanks = cold_bank_count(min_banks, bank_w);

    std::vector<std::vector<DevBuf<uint8_t>>> banks((size_t)nbanks);
    std::vector<xd::EJobs> jb_inc((size_t)nbanks);
    std::vector<q6c::Plan> pl_q6c_inc;
    std::vector<std::array<xdp::JobSpecM1, NJ>> jspecs((size_t)nbanks);
    for (int b = 0; b < nbanks; ++b) {
        q6c::JobSpec js_q6[NJ]{};
        for (int k = 0; k < NJ; ++k) {
            std::vector<uint8_t> hW;
            const uint32_t sd = 0x53DD00u + (uint32_t)(b * 31 + k);
            if (kinds[(size_t)k] == xdp::EK_Q8) fill_q8e(hW, rows[(size_t)k], COLS, sd);
            else if (kinds[(size_t)k] == xdp::EK_BF) fill_bfe(hW, rows[(size_t)k], COLS, sd);
            else if constexpr (HAS_Q6C) fill_q6c(hW, rows[(size_t)k], COLS, sd);
            else fill_q6e(hW, rows[(size_t)k], COLS, sd);
            banks[(size_t)b].emplace_back(d, hW.size());
            upload_chunked(d.q, banks[(size_t)b].back().data(), hW.data(), hW.size());

            xd::ejob_add(jb_inc[(size_t)b], banks[(size_t)b].back().data(), rows[(size_t)k],
                         reinterpret_cast<const uint16_t *>(dX.data()), dY[(size_t)k].data(),
                         rows[(size_t)k], kinds[(size_t)k]);
            js_q6[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                        dX.data(), dX.bytes(), dY[(size_t)k].data(), (size_t)rows[(size_t)k] * 4u, rows[(size_t)k]};
            jspecs[(size_t)b][(size_t)k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                                            dX.data(), dX.bytes(), dY[(size_t)k].data(), (size_t)rows[(size_t)k] * 4u, rows[(size_t)k]};
        }
        if constexpr (HAS_Q6C) pl_q6c_inc.push_back(q6c::Plan::make(q6c::V_Q6C, 1, true, COLS, 1, js_q6, NJ));
    }

    for_each_in_arm(in_mask, [&](auto arm_tag) {
        constexpr InArm A = decltype(arm_tag)::value;
        std::vector<xdp::InM1Plan> pl_c;
        for (int b = 0; b < nbanks; ++b)
            pl_c.push_back(xdp::InM1Plan::make(A, HAS_Q6C, COLS, jspecs[(size_t)b].data(), NJ));
        auto run_inc = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l) {
                const size_t bi = (b0 + (size_t)l) % (size_t)nbanks;
                if constexpr (HAS_Q6C) q6c::dgroupej_c<1, 128, true, true, q6c::V_Q6C>(d.q, pl_q6c_inc[bi]);
                else xd::dgroupej<1, 128, true, true>(d.q, jb_inc[bi], COLS, 1);
            }
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        auto run_cand = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdp::launch_in_m1<A, HAS_Q6C>(d.q, pl_c[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        run_abba_matched(label, xdp::in_arm_name(A), rounds, nbanks, bank_w * (size_t)LAYERS_48, run_inc, run_cand);
    });
}

template <int MR, bool HAS_Q6C>
void bench_in_m28_case(Device &d, int in_mask, const char *label, int mst, int min_banks, int rounds,
                       const std::array<int, 5> &rows, const std::array<int, 5> &kinds) {
    constexpr int NJ = 5, COLS = E_MODEL;
    std::mt19937 rng(0x53DE00u + (uint32_t)mst);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hX((size_t)mst * COLS);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, COLS, hP);
    DevBuf<uint16_t> dP(d, hP.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());

    std::vector<DevBuf<float>> dY;
    size_t bank_w = 0;
    for (int k = 0; k < NJ; ++k) {
        dY.emplace_back(d, (size_t)mst * (size_t)rows[(size_t)k]);
        const size_t nrb = (size_t)((rows[(size_t)k] + 15) / 16);
        bank_w += nrb * (size_t)(COLS / xdp::COLS_BLK) * xdr2::detail::unit_bytes(kinds[(size_t)k], HAS_Q6C);
    }
    const int nbanks = cold_bank_count(min_banks, bank_w);

    std::vector<std::vector<DevBuf<uint8_t>>> banks((size_t)nbanks);
    std::vector<xdm28::EjPlan> pl_inc;
    std::vector<std::array<xdp::JobSpecM28, NJ>> jspecs((size_t)nbanks);
    for (int b = 0; b < nbanks; ++b) {
        xdm28::JobSpec js_inc[NJ]{};
        for (int k = 0; k < NJ; ++k) {
            std::vector<uint8_t> hW;
            const uint32_t sd = 0x53DF00u + (uint32_t)(b * 37 + k);
            if (kinds[(size_t)k] == xdp::EK_Q8) fill_q8e(hW, rows[(size_t)k], COLS, sd);
            else if (kinds[(size_t)k] == xdp::EK_BF) fill_bfe(hW, rows[(size_t)k], COLS, sd);
            else if constexpr (HAS_Q6C) fill_q6c(hW, rows[(size_t)k], COLS, sd);
            else fill_q6e(hW, rows[(size_t)k], COLS, sd);
            banks[(size_t)b].emplace_back(d, hW.size());
            upload_chunked(d.q, banks[(size_t)b].back().data(), hW.data(), hW.size());

            const size_t ybytes = (size_t)mst * (size_t)rows[(size_t)k] * 4u;
            js_inc[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                         dP.data(), dP.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
            jspecs[(size_t)b][(size_t)k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                                            dP.data(), dP.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
        }
        pl_inc.push_back(xdm28::EjPlan::make(MR, HAS_Q6C, COLS, mst, js_inc, NJ));
    }

    for_each_in_arm(in_mask, [&](auto arm_tag) {
        constexpr InArm A = decltype(arm_tag)::value;
        std::vector<xdp::InM28Plan> pl_c;
        for (int b = 0; b < nbanks; ++b)
            pl_c.push_back(xdp::InM28Plan::make(A, MR, HAS_Q6C, COLS, mst, jspecs[(size_t)b].data(), NJ));
        auto run_inc = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdm28::launch_ej_fast<MR, HAS_Q6C, false>(d.q, pl_inc[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        auto run_cand = [&](size_t b0) {
            const double t0 = bench_now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                xdp::launch_in_m28<A, MR, HAS_Q6C>(d.q, pl_c[(b0 + (size_t)l) % (size_t)nbanks]);
            d.q.wait_and_throw();
            return (bench_now_s() - t0) * 1e3;
        };
        run_abba_matched(label, xdp::in_arm_name(A), rounds, nbanks, bank_w * (size_t)LAYERS_48, run_inc, run_cand);
    });
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_xdense_pipe [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);
        const int min_banks = env_strict_int("BENCH_BANKS", 4, 1, 64);
        const int wo_mask = env_strict_int("BENCH_WO_ARMS", (1 << xdp::NUM_WO_ARMS) - 1, 1, (1 << xdp::NUM_WO_ARMS) - 1);
        const int in_mask = env_strict_int("BENCH_IN_ARMS", (1 << xdp::NUM_IN_ARMS) - 1, 1, (1 << xdp::NUM_IN_ARMS) - 1);

        Device d(card);
        std::printf("[bench_xdense_pipe] card=%d (%s) mode=%s min_banks=%d rounds=%d wo_mask=0x%x in_mask=0x%x\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    min_banks, rounds, wo_mask, in_mask);

        // ---- Stage 1: Fail-Hard 0 B Private & 0 B Spill Gate on ALL Candidate Kernels Unconditionally ----------
        (void)query_kernel_spill<xdr2::XWoG2M1<true>>(d, "INC::XWoG2M1<true>");
#ifndef INK_NO_FMA
        (void)query_kernel_spill<xdr2::XWoG2M28<8, true>>(d, "INC::XWoG2M28<8,true>");
#endif
        const auto inc_in_res = query_kernel_spill<xdm28::XDGroupEJFast<8, xdm28::STRM_1, true, xdm28::PA_STEP, true, false>>(
            d, "INC::XDGroupEJFast<8,Q6C>");
        const size_t inc_in_priv = inc_in_res.has_value() ? inc_in_res->first : 0u;

        int spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *name, size_t max_priv = 0u) {
            if (!res.has_value() || res->first > max_priv || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s (priv/spill=%s, max_priv=%zu)\n", name,
                             res.has_value() ? (std::to_string(res->first) + "/" + std::to_string(res->second)).c_str()
                                             : "UNSUPPORTED/ERR",
                             max_priv);
            }
        };

        constexpr int ALL_WO_MASK = (1 << xdp::NUM_WO_ARMS) - 1;
        constexpr int ALL_IN_MASK = (1 << xdp::NUM_IN_ARMS) - 1;
        for_each_wo_arm(ALL_WO_MASK, [&](auto arm_tag) {
            constexpr WoArm A = decltype(arm_tag)::value;
            const std::string p = std::string(xdp::wo_arm_name(A));
            req_zero(query_kernel_spill<xdp::XWoPipeM1<A, false>>(d, (p + "::M1_noT").c_str()), (p + "::M1_noT").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM1<A, true>>(d, (p + "::M1_TAIL").c_str()), (p + "::M1_TAIL").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 2, false>>(d, (p + "::M2_noT").c_str()), (p + "::M2_noT").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 4, false>>(d, (p + "::M4_noT").c_str()), (p + "::M4_noT").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 8, false>>(d, (p + "::M8_noT").c_str()), (p + "::M8_noT").c_str());
#ifndef INK_NO_FMA
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 2, true>>(d, (p + "::M2_TAIL").c_str()), (p + "::M2_TAIL").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 4, true>>(d, (p + "::M4_TAIL").c_str()), (p + "::M4_TAIL").c_str());
            req_zero(query_kernel_spill<xdp::XWoPipeM28<A, 8, true>>(d, (p + "::M8_TAIL").c_str()), (p + "::M8_TAIL").c_str());
#endif
        });
        for_each_in_arm(ALL_IN_MASK, [&](auto arm_tag) {
            constexpr InArm A = decltype(arm_tag)::value;
            const std::string p = std::string(xdp::in_arm_name(A));
            req_zero(query_kernel_spill<xdp::XInPipeM1<A, false>>(d, (p + "::M1_Q6E").c_str()), (p + "::M1_Q6E").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM1<A, true>>(d, (p + "::M1_Q6C").c_str()), (p + "::M1_Q6C").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 2, false>>(d, (p + "::M2_Q6E").c_str()), (p + "::M2_Q6E").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 4, false>>(d, (p + "::M4_Q6E").c_str()), (p + "::M4_Q6E").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 8, false>>(d, (p + "::M8_Q6E").c_str()), (p + "::M8_Q6E").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 2, true>>(d, (p + "::M2_Q6C").c_str()), (p + "::M2_Q6C").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 4, true>>(d, (p + "::M4_Q6C").c_str()), (p + "::M4_Q6C").c_str(), inc_in_priv);
            req_zero(query_kernel_spill<xdp::XInPipeM28<A, 8, true>>(d, (p + "::M8_Q6C").c_str()), (p + "::M8_Q6C").c_str(), inc_in_priv);
        });
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d candidate kernels failed resource gate!\n", spill_fails);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (WO: 0 B priv & 0 B spill; IN: <=%zu B EjJobs priv & 0 B spill)\n", inc_in_priv);

        // ---- Stage 2: Fail-Hard Live Sysman VRAM Preflight BEFORE any device allocation ------------------------
        {
            // Peak simultaneous allocation: 1xB70 EJ Q8+BF cold banks (rows={3072,512,512,3072,48}, cols=2304)
            const size_t peak_bank = ((size_t)(3072 + 512 + 512 + 3072) / 16u) * 9u * xdp::TG_Q8 +
                                     (48u / 16u) * 9u * xdp::TG_BF;
            const int peak_nb = cold_bank_count(min_banks, peak_bank);
            const size_t alloc_need_bytes = (size_t)peak_nb * peak_bank + (16ull << 20);
            const size_t preflight_need = alloc_need_bytes + (256ull << 20);
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes)) {
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            }
            std::printf("[vram_preflight] free=%zu MiB  peak_need_with_headroom=%zu MiB (peak_banks=%dx%.1f MiB)\n",
                        free_bytes >> 20, preflight_need >> 20, peak_nb, (double)peak_bank / (1024.0 * 1024.0));
            if (free_bytes < preflight_need) {
                throw std::runtime_error("insufficient free VRAM: free=" + std::to_string(free_bytes >> 20) +
                                         " MiB < required=" + std::to_string(preflight_need >> 20) + " MiB");
            }
        }

        // ---- Stage 3: Full GPU 0-ULP Bit-Exactness Suite -------------------------------------------------------
        if (run_exact) {
            int checks = 0, failures = 0, parity = 0;
            uint64_t digest = 14695981039346656037ull;

            // Suite A: XWoPipeM1 (cols in {3072, 1536, 768, 256}, TAIL, res, in-place so==si, 4B-aligned tail, directed FMA/NO_FMA)
            for (int cols : {3072, 1536, 768, 256}) {
                const int r = (cols == 256) ? 48 : E_MODEL;
                run_exact_wo_m1(d, wo_mask, r, cols, false, false, false, 100u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m1(d, wo_mask, r, cols, true, true, false, 110u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m1(d, wo_mask, r, cols, true, false, true, 120u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m1(d, wo_mask, r, cols, true, true, true, 130u + (uint32_t)cols, parity++, checks, failures, digest);
            }
            // Explicit 4-byte-aligned (non-16B) cv/si/so exactness coverage
            run_exact_wo_m1(d, wo_mask, E_MODEL, 3072, true, true, false, 145u, parity++, checks, failures, digest, 1u);
            run_exact_wo_m1_directed_fma(d, wo_mask, checks, failures);

            // Suite B: XWoPipeM28 (MR in {2, 4, 8}, mst in {2, 3, 4, 5, 8}, cols in {3072, 1536, 768, 256})
            for (int cols : {3072, 1536, 768, 256}) {
                const int r = (cols == 256) ? 48 : E_MODEL;
                const int ldy = r + 16;
                run_exact_wo_m28<2>(d, wo_mask, r, cols, 2, ldy, false, false, false, 200u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<4>(d, wo_mask, r, cols, 4, ldy, false, false, false, 210u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<8>(d, wo_mask, r, cols, 5, ldy, false, false, false, 220u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<8>(d, wo_mask, r, cols, 8, r, false, false, false, 230u + (uint32_t)cols, parity++, checks, failures, digest);
#ifndef INK_NO_FMA
                run_exact_wo_m28<2>(d, wo_mask, r, cols, 2, ldy, true, true, false, 240u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<4>(d, wo_mask, r, cols, 3, ldy, true, false, false, 250u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<4>(d, wo_mask, r, cols, 4, ldy, true, true, true, 255u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<8>(d, wo_mask, r, cols, 5, ldy, true, true, false, 260u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_wo_m28<8>(d, wo_mask, r, cols, 8, r, true, true, true, 270u + (uint32_t)cols, parity++, checks, failures, digest);
#endif
            }
#ifndef INK_NO_FMA
            // Explicit 4-byte-aligned (non-16B) cv/si/so/stok + odd sst (3*rows + 1) exactness coverage
            run_exact_wo_m28<8>(d, wo_mask, E_MODEL, 3072, 5, E_MODEL + 16, true, true, false, 285u, parity++, checks, failures, digest, 1u, 1u);
#endif

            // Suite C: XInPipeM1 (cols in {2304, 3072, 768, 256}, Q6E & Q6C + Q8E + BFE 8-row tails)
            for (int cols : {2304, 3072, 768, 256}) {
                run_exact_in_m1<false>(d, in_mask, cols, 300u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m1<true>(d, in_mask, cols, 310u + (uint32_t)cols, parity++, checks, failures, digest);
            }

            // Suite D: XInPipeM28 (MR in {2, 4, 8}, mst in {2, 3, 4, 5, 8}, cols in {2304, 3072, 768, 256}, Q6E & Q6C)
            for (int cols : {2304, 3072, 768, 256}) {
                run_exact_in_m28<2, false>(d, in_mask, cols, 2, 400u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<4, false>(d, in_mask, cols, 4, 410u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<8, false>(d, in_mask, cols, 5, 420u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<8, false>(d, in_mask, cols, 8, 430u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<2, true>(d, in_mask, cols, 2, 440u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<4, true>(d, in_mask, cols, 3, 450u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<8, true>(d, in_mask, cols, 5, 460u + (uint32_t)cols, parity++, checks, failures, digest);
                run_exact_in_m28<8, true>(d, in_mask, cols, 8, 470u + (uint32_t)cols, parity++, checks, failures, digest);
            }

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, (unsigned long long)digest);
            if (failures != 0) return 1;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\n");
        }

        // ---- Stage 4: 16-Round Cold-Bank Paired ABBA Shootout (48L-scaled ms/step, GB/s) -----------------------
        if (run_speed) {
            std::printf("\n=== Paired ABBA Timing (48L-scaled ms/step, effective GB/s, %d rounds, matched bank seq) ===\n", rounds);
            std::printf("%-24s | %-18s | %3s | %-17s | %-17s | %-10s | %s\n",
                        "Scenario", "Arm", "Bnk", "Incumbent (GB/s)", "Candidate (GB/s)", "MedDelta", "Wins");
            std::printf("-------------------------+--------------------+-----+-------------------+-------------------+------------+------\n");

            // Part 1: w:attn_output (M=1, 2, 4, 5, 8 across 1xB70 3072, TP=2 1536, TP=4 768)
            bench_wo_m1_case<true>(d, wo_mask, "WO M=1 1xB70 3072 TAIL", 3072, min_banks, rounds);
            bench_wo_m1_case<false>(d, wo_mask, "WO M=1 1xB70 3072 noT", 3072, min_banks, rounds);
            bench_wo_m1_case<false>(d, wo_mask, "WO M=1 TP=2  1536 noT", 1536, min_banks, rounds);
            bench_wo_m1_case<false>(d, wo_mask, "WO M=1 TP=4   768 noT", 768, min_banks, rounds);

#ifndef INK_NO_FMA
            bench_wo_m28_case<2, true>(d, wo_mask, "WO M=2 1xB70 3072 TAIL", 3072, 2, min_banks, rounds);
            bench_wo_m28_case<4, true>(d, wo_mask, "WO M=4 1xB70 3072 TAIL", 3072, 4, min_banks, rounds);
            bench_wo_m28_case<8, true>(d, wo_mask, "WO M=5 1xB70 3072 TAIL", 3072, 5, min_banks, rounds);
            bench_wo_m28_case<8, true>(d, wo_mask, "WO M=8 1xB70 3072 TAIL", 3072, 8, min_banks, rounds);
#endif
            bench_wo_m28_case<8, false>(d, wo_mask, "WO M=8 1xB70 3072 noT", 3072, 8, min_banks, rounds);
            bench_wo_m28_case<8, false>(d, wo_mask, "WO M=8 TP=2  1536 noT", 1536, 8, min_banks, rounds);
            bench_wo_m28_case<8, false>(d, wo_mask, "WO M=8 TP=4   768 noT", 768, 8, min_banks, rounds);

            // Part 2: w:attn_in_xe (1xB70, TP=2, TP=4 across Q8+BF & Q6C+Q8 at M=1, 2, 4, 5, 8)
            const std::array<int, 5> r_1x = {3072, 512, 512, 3072, 48};
            const std::array<int, 5> r_tp2 = {1536, 256, 256, 1536, 24};
            const std::array<int, 5> r_tp4 = {768, 128, 128, 768, 16};
            const std::array<int, 5> k_q8 = {xdp::EK_Q8, xdp::EK_Q8, xdp::EK_Q8, xdp::EK_Q8, xdp::EK_BF};
            const std::array<int, 5> k_q6 = {xdp::EK_Q6, xdp::EK_Q8, xdp::EK_Q8, xdp::EK_Q6, xdp::EK_BF};

            bench_in_m1_case<false>(d, in_mask, "IN M=1 1xB70 Q8+BF", min_banks, rounds, r_1x, k_q8);
            bench_in_m1_case<true>(d, in_mask, "IN M=1 1xB70 Q6C+Q8", min_banks, rounds, r_1x, k_q6);
            bench_in_m1_case<false>(d, in_mask, "IN M=1 TP=2  Q8+BF", min_banks, rounds, r_tp2, k_q8);
            bench_in_m1_case<false>(d, in_mask, "IN M=1 TP=4  Q8+BF", min_banks, rounds, r_tp4, k_q8);

            bench_in_m28_case<2, false>(d, in_mask, "IN M=2 1xB70 Q8+BF", 2, min_banks, rounds, r_1x, k_q8);
            bench_in_m28_case<4, false>(d, in_mask, "IN M=4 1xB70 Q8+BF", 4, min_banks, rounds, r_1x, k_q8);
            bench_in_m28_case<8, false>(d, in_mask, "IN M=5 1xB70 Q8+BF", 5, min_banks, rounds, r_1x, k_q8);
            bench_in_m28_case<8, false>(d, in_mask, "IN M=8 1xB70 Q8+BF", 8, min_banks, rounds, r_1x, k_q8);
            bench_in_m28_case<8, true>(d, in_mask, "IN M=8 1xB70 Q6C+Q8", 8, min_banks, rounds, r_1x, k_q6);
            bench_in_m28_case<8, false>(d, in_mask, "IN M=8 TP=2  Q8+BF", 8, min_banks, rounds, r_tp2, k_q8);
            bench_in_m28_case<8, true>(d, in_mask, "IN M=8 TP=2  Q6C+Q8", 8, min_banks, rounds, r_tp2, k_q6);
            bench_in_m28_case<8, false>(d, in_mask, "IN M=8 TP=4  Q8+BF", 8, min_banks, rounds, r_tp4, k_q8);
            bench_in_m28_case<8, true>(d, in_mask, "IN M=8 TP=4  Q6C+Q8", 8, min_banks, rounds, r_tp4, k_q6);
        } else {
            std::printf("SPEED: SKIPPED (BENCH_SPEED=0)\n");
        }

        d.q.wait_and_throw();
        std::printf("QUEUE_DRAIN_OK\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_xdense_pipe error: %s\n", e.what());
        return 1;
    }
}
