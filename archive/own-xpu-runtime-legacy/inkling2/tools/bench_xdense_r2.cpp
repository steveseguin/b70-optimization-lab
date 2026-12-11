// bench_xdense_r2.cpp: Standalone Tier-1 GPU exactness, strict 0-spill verification, and 16-round rotated-bank
// paired-ABBA microbenchmark for Win #50B-v2 (src/xmx_dense_r2.hpp: XWoG2M1, XDenseG2M1, XWoG2M28, XDenseG2M28).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_xdense_r2.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_xdense_r2.cpp
//
// Usage (after AOT build):
//   bench_xdense_r2 [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16 BENCH_BANKS=4

#include "../src/xmx_dense_r2.hpp"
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
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int E_MODEL = 2304;
constexpr int WO_COLS = xdr2::WO_COLS; // 3072
constexpr int LAYERS_48 = 48;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t MIN_COLD_BYTES = 48u * 1024u * 1024u; // >= 48 MiB rotating weights (> 2.5x B70 18 MiB L2)
constexpr uint32_t POISON_F32 = 0x7fc0deadU;
constexpr size_t CANARY_F32 = 32u;

struct QueueDrainGuard {
    sycl::queue &q;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait();
        } catch (...) {
        }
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
        o.dev = nullptr;
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            dev = o.dev;
            ptr = o.ptr;
            count = o.count;
            o.dev = nullptr;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (dev && ptr) {
            try {
                dev->q.wait();
            } catch (...) {
            }
            dev->release(ptr);
        }
        dev = nullptr;
        ptr = nullptr;
        count = 0;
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
    return (int)v;
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

double now_s() {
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
        h ^= (uint64_t)b[i];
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
        q.memcpy(db + off, sb + off, n);
        q.wait_and_throw();
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0) return;
    QueueDrainGuard drain{q};
    q.memcpy(dst, src, count * sizeof(T));
    q.wait_and_throw();
}

template <class KN>
std::optional<size_t> query_kernel_spill(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        std::optional<size_t> priv;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        try { priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev); } catch (...) {}
        const std::string priv_s = priv ? (std::to_string(*priv) + " B") : "UNAVAIL";
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-34s args=%2u  private=%7s  spill=UNSUPPORTED\n", label, nargs, priv_s.c_str());
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-34s args=%2u  private=%7s  spill=%zu B\n", label, nargs, priv_s.c_str(), spill);
        return spill;
    } catch (const std::exception &e) {
        std::printf("R. %-34s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

// ---- Host Weight & Activation Generators -----------------------------------------------------------------------

uint16_t rand_fp16_normal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((10u + (rng() % 8u)) << 10) | (rng() & 0x3ffu));
}

uint16_t rand_fp16_subnormal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() % 1023u)));
}

void fill_q8e(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.resize(nrb * ng * xdr2::TG_Q8);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdr2::TG_Q8;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 255u) - 127);
        for (int j = 0; j < 8; ++j)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = rand_fp16_normal(rng);
                std::memcpy(o + 4096 + 32 * j + 2 * n, &h, 2);
            }
    }
}

void fill_q6e(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.resize(nrb * ng * xdr2::TG_Q6E);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdr2::TG_Q6E;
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
    buf.resize(nt * xdr2::Q6C_TILE);
    const size_t db_base = nt * xdr2::Q6C_BODY;
    for (size_t u = 0; u < nt; ++u) {
        uint8_t *o = buf.data() + u * xdr2::Q6C_BODY;
        for (size_t i = 0; i < xdr2::Q6C_SC_OFF; ++i) o[i] = static_cast<uint8_t>(rng() & 0xffu);
        for (size_t i = xdr2::Q6C_SC_OFF; i < xdr2::Q6C_BODY; ++i)
            o[i] = static_cast<uint8_t>((int)(rng() % 63u) - 31);
        uint8_t *dp = buf.data() + db_base + u * xdr2::Q6C_DB;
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
    buf.assign(nrb * ng * xdr2::TG_BF, 0);
    for (size_t r16 = 0; r16 < nrb; ++r16)
        for (size_t g = 0; g < ng; ++g) {
            uint8_t *o = buf.data() + (r16 * ng + g) * xdr2::TG_BF;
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
    const int steps = cols / 16;
    P.assign(3u * ps, 0u);
    for (int st = 0; st < steps; ++st)
        for (int t = 0; t < mr; ++t)
            for (int k = 0; k < 16; ++k) {
                const float v = (t < mst) ? x[(size_t)t * (size_t)cols + (size_t)st * 16u + (size_t)k] : 0.0f;
                uint16_t a = 0, b = 0, c = 0;
                xdr2::host_ref::split3_f32(v, a, b, c);
                const size_t off = (size_t)st * (size_t)mr * 16u + (size_t)t * 16u + (size_t)k;
                P[0 * ps + off] = a;
                P[1 * ps + off] = b;
                P[2 * ps + off] = c;
            }
}

void poison_dev_f32(sycl::queue &q, float *dst, size_t n) {
    std::vector<float> h(n, std::bit_cast<float>(POISON_F32));
    upload_chunked(q, dst, h.data(), n);
}

struct VecCheck {
    int diffs = 0;
    int canary = 0;
    int live_poison = 0;
    bool ok() const noexcept { return diffs == 0 && canary == 0 && live_poison == 0; }
};

VecCheck verify_vec_with_canary(const std::vector<float> &ref, const std::vector<float> &cand, size_t live_n) {
    VecCheck r{};
    for (size_t i = 0; i < live_n; ++i) {
        const uint32_t br = std::bit_cast<uint32_t>(ref[i]);
        const uint32_t bc = std::bit_cast<uint32_t>(cand[i]);
        r.diffs += (br != bc);
        r.live_poison += (bc == POISON_F32);
    }
    for (size_t i = live_n; i < cand.size(); ++i) r.canary += (std::bit_cast<uint32_t>(cand[i]) != POISON_F32);
    return r;
}

VecCheck verify_stok_with_canaries(const std::vector<float> &ref, const std::vector<float> &cand,
                                   int nsnap, size_t st_n, size_t sst) {
    VecCheck r{};
    for (int t = 0; t < nsnap; ++t) {
        const size_t base = (size_t)t * sst;
        for (size_t i = 0; i < st_n; ++i) {
            const uint32_t br = std::bit_cast<uint32_t>(ref[base + i]);
            const uint32_t bc = std::bit_cast<uint32_t>(cand[base + i]);
            r.diffs += (br != bc);
            r.live_poison += (bc == POISON_F32);
        }
        if (t + 1 < nsnap) {
            for (size_t i = st_n; i < sst; ++i)
                r.canary += (std::bit_cast<uint32_t>(cand[base + i]) != POISON_F32);
        }
    }
    const size_t live_end = (nsnap > 0) ? ((size_t)(nsnap - 1) * sst + st_n) : 0u;
    for (size_t i = live_end; i < cand.size(); ++i) r.canary += (std::bit_cast<uint32_t>(cand[i]) != POISON_F32);
    return r;
}

struct MatCheck {
    int live_diffs = 0;
    int pad_errs = 0;
    int inactive_errs = 0;
    int tail_canary_errs = 0;
    int live_poison = 0;
    bool ok() const noexcept {
        return live_diffs == 0 && pad_errs == 0 && inactive_errs == 0 && tail_canary_errs == 0 && live_poison == 0;
    }
};

MatCheck verify_matrix_with_canaries(const std::vector<float> &ref, const std::vector<float> &cand,
                                     int mst, int mr, int rows, int ldy) {
    MatCheck mc{};
    for (int t = 0; t < mst; ++t) {
        for (int r = 0; r < rows; ++r) {
            const size_t idx = (size_t)t * (size_t)ldy + (size_t)r;
            const uint32_t br = std::bit_cast<uint32_t>(ref[idx]);
            const uint32_t bc = std::bit_cast<uint32_t>(cand[idx]);
            mc.live_diffs += (br != bc);
            mc.live_poison += (bc == POISON_F32);
        }
        for (int r = rows; r < ldy; ++r)
            mc.pad_errs += (std::bit_cast<uint32_t>(cand[(size_t)t * (size_t)ldy + (size_t)r]) != POISON_F32);
    }
    for (int t = mst; t < mr; ++t)
        for (int r = 0; r < ldy; ++r)
            mc.inactive_errs += (std::bit_cast<uint32_t>(cand[(size_t)t * (size_t)ldy + (size_t)r]) != POISON_F32);
    for (size_t i = (size_t)mr * (size_t)ldy; i < cand.size(); ++i)
        mc.tail_canary_errs += (std::bit_cast<uint32_t>(cand[i]) != POISON_F32);
    return mc;
}

void apply_m1_tail_host_oracle(int rows, const float *tot, const float *cv, const float *si, float *so,
                               const float *res, float *fo, float sc, float *y) noexcept {
    auto indep_mac = [](float acc, float a, float b) noexcept -> float {
#ifdef INK_NO_FMA
        const float p = a * b;
        return acc + p;
#else
        return std::fmaf(a, b, acc);
#endif
    };
    for (int c = 0; c < rows; ++c) {
        const float a0 = si[3 * c + 0], a1 = si[3 * c + 1], a2 = si[3 * c + 2];
        const float w0 = cv[4 * c + 0], w1 = cv[4 * c + 1], w2 = cv[4 * c + 2], w3 = cv[4 * c + 3];
        const float x3 = tot[c];
        float s = indep_mac(0.0f, a0, w0);
        s = indep_mac(s, a1, w1);
        s = indep_mac(s, a2, w2);
        s = indep_mac(s, x3, w3);
        const float o = (x3 + s) * sc;
        y[c] = o;
        if (res) fo[c] = res[c] + o;
        so[3 * c + 0] = a1;
        so[3 * c + 1] = a2;
        so[3 * c + 2] = x3;
    }
}

// ---- Exactness Helpers (all 4 G2 families) ---------------------------------------------------------------------

void run_exact_wo_g2_m1(Device &d, int rows, int cols, bool use_tail, bool use_res, bool inplace_so,
                        bool neg_zero_x, uint32_t seed, int &checks, int &failures, uint64_t &digest) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint8_t> hW;
    fill_q8e(hW, rows, cols, seed + 1u);
    std::vector<float> hX((size_t)cols, -0.0f);
    if (!neg_zero_x)
        for (float &v : hX) v = dist(rng);

    const size_t y_live = (size_t)rows;
    const size_t y_tot = y_live + CANARY_F32;
    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, hX.size()), dY_ref(d, y_tot), dY_cand(d, y_tot);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    poison_dev_f32(d.q, dY_ref.data(), y_tot);
    poison_dev_f32(d.q, dY_cand.data(), y_tot);

    if (!use_tail) {
        if (cols == WO_COLS) {
            xd::wo_q8<false>(d.q, dW.data(), rows, dX.data(), dY_ref.data());
        } else {
            xd::EJobs jb{};
            xd::ejob_add(jb, dW.data(), rows, reinterpret_cast<const uint16_t *>(dX.data()), dY_ref.data(), rows,
                         xd::EK_Q8);
            xd::dgroupej<1, 128, true, true>(d.q, jb, cols, 1);
        }
        auto pl = xdr2::WoG2M1Plan::make(rows, cols, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                         dY_cand.data(), y_live * sizeof(float));
        xdr2::launch_wo_g2_m1<false>(d.q, pl);
        d.q.wait_and_throw();

        std::vector<float> h_ref(y_tot), h_cand(y_tot);
        download_sync(d.q, h_ref.data(), dY_ref.data(), y_tot);
        download_sync(d.q, h_cand.data(), dY_cand.data(), y_tot);
        const VecCheck vc = verify_vec_with_canary(h_ref, h_cand, y_live);
        ++checks;
        if (!vc.ok()) {
            ++failures;
            std::fprintf(stderr, "FAIL WO_G2_M1 rows=%d cols=%d nz=%d diffs=%d canary=%d livep=%d\n",
                         rows, cols, (int)neg_zero_x, vc.diffs, vc.canary, (int)vc.live_poison);
        }
        digest = fnv1a_u64(h_cand.data(), y_live * sizeof(float), digest);
    } else {
        const size_t st_n = (size_t)rows * 3u;
        std::vector<float> hcv((size_t)rows * 4u), hsi(st_n), hres(y_live);
        for (float &v : hcv) v = dist(rng);
        for (float &v : hsi) v = dist(rng);
        for (float &v : hres) v = dist(rng);

        DevBuf<float> dcv(d, hcv.size()), dsi_r(d, st_n + CANARY_F32), dsi_c(d, st_n + CANARY_F32), dres(d, y_live);
        DevBuf<float> dso_r(d, st_n + CANARY_F32), dso_c(d, st_n + CANARY_F32);
        DevBuf<float> dfo_r(d, y_tot), dfo_c(d, y_tot);
        upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
        poison_dev_f32(d.q, dsi_r.data(), dsi_r.count);
        poison_dev_f32(d.q, dsi_c.data(), dsi_c.count);
        upload_chunked(d.q, dsi_r.data(), hsi.data(), st_n);
        upload_chunked(d.q, dsi_c.data(), hsi.data(), st_n);
        upload_chunked(d.q, dres.data(), hres.data(), y_live);
        poison_dev_f32(d.q, dso_r.data(), dso_r.count);
        poison_dev_f32(d.q, dso_c.data(), dso_c.count);
        poison_dev_f32(d.q, dfo_r.data(), y_tot);
        poison_dev_f32(d.q, dfo_c.data(), y_tot);

        const float sc = 0.375f;
        float *so_r_ptr = inplace_so ? dsi_r.data() : dso_r.data();
        float *so_c_ptr = inplace_so ? dsi_c.data() : dso_c.data();

        // Under FMA + cols==3072: direct GPU comparison vs xd::wo_q8<true>.
        // Under INK_NO_FMA (where engine disables xd::wo_q8<true> due to VC mad contraction) or cols!=3072:
        // compare against uncontracted GEMV (xd::wo_q8<false> / xd::dgroupej<1>) + independent host tail oracle!
#ifdef INK_NO_FMA
        const bool use_gpu_wo_tail_ref = false;
#else
        const bool use_gpu_wo_tail_ref = (cols == WO_COLS);
#endif
        if (use_gpu_wo_tail_ref) {
            xd::wo_q8<true>(d.q, dW.data(), rows, dX.data(), dY_ref.data(), dcv.data(), dsi_r.data(), so_r_ptr,
                            use_res ? dres.data() : nullptr, use_res ? dfo_r.data() : nullptr, sc);
        } else if (cols == WO_COLS) {
            xd::wo_q8<false>(d.q, dW.data(), rows, dX.data(), dY_ref.data());
        } else {
            xd::EJobs jb{};
            xd::ejob_add(jb, dW.data(), rows, reinterpret_cast<const uint16_t *>(dX.data()), dY_ref.data(), rows,
                         xd::EK_Q8);
            xd::dgroupej<1, 128, true, true>(d.q, jb, cols, 1);
        }

        xdr2::TailSpec ts{};
        ts.cv = dcv.data(); ts.cv_floats = hcv.size();
        ts.si = dsi_c.data(); ts.si_floats = st_n;
        ts.so = so_c_ptr; ts.so_floats = st_n;
        if (use_res) { ts.res = dres.data(); ts.res_floats = y_live; ts.fo = dfo_c.data(); ts.fo_floats = y_live; }
        ts.sc = sc;

        auto pl = xdr2::WoG2M1Plan::make(rows, cols, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                         dY_cand.data(), y_live * sizeof(float), &ts);
        xdr2::launch_wo_g2_m1<true>(d.q, pl);
        d.q.wait_and_throw();

        std::vector<float> hy_r(y_tot), hy_c(y_tot), hso_r(st_n + CANARY_F32), hso_c(st_n + CANARY_F32),
            hfo_r(y_tot), hfo_c(y_tot);
        download_sync(d.q, hy_c.data(), dY_cand.data(), y_tot);
        download_sync(d.q, hso_c.data(), so_c_ptr, st_n + CANARY_F32);
        download_sync(d.q, hfo_c.data(), dfo_c.data(), y_tot);

        if (use_gpu_wo_tail_ref) {
            download_sync(d.q, hy_r.data(), dY_ref.data(), y_tot);
            download_sync(d.q, hso_r.data(), so_r_ptr, st_n + CANARY_F32);
            download_sync(d.q, hfo_r.data(), dfo_r.data(), y_tot);
        } else {
            std::vector<float> h_tot(y_live);
            download_sync(d.q, h_tot.data(), dY_ref.data(), y_live);
            apply_m1_tail_host_oracle(rows, h_tot.data(), hcv.data(), hsi.data(), hso_r.data(),
                                      use_res ? hres.data() : nullptr, use_res ? hfo_r.data() : nullptr, sc, hy_r.data());
        }

        const VecCheck vy = verify_vec_with_canary(hy_r, hy_c, y_live);
        const VecCheck vso = verify_vec_with_canary(hso_r, hso_c, st_n);
        const VecCheck vfo = use_res ? verify_vec_with_canary(hfo_r, hfo_c, y_live) : VecCheck{};
        ++checks;
        if (!vy.ok() || !vso.ok() || (use_res && !vfo.ok())) {
            ++failures;
            std::fprintf(stderr, "FAIL WO_G2_M1_TAIL rows=%d cols=%d res=%d ip=%d dy=%d/%d dso=%d/%d dfo=%d/%d\n",
                         rows, cols, (int)use_res, (int)inplace_so, vy.diffs, vy.canary, vso.diffs, vso.canary,
                         vfo.diffs, vfo.canary);
        }
        digest = fnv1a_u64(hy_c.data(), y_live * sizeof(float), digest);
        digest = fnv1a_u64(hso_c.data(), st_n * sizeof(float), digest);
        if (use_res) digest = fnv1a_u64(hfo_c.data(), y_live * sizeof(float), digest);
    }
}

void run_exact_m1_directed_fma_tail(Device &d, int &checks, int &failures) {
    constexpr int ROWS = 64, COLS = WO_COLS;
    const size_t st_n = (size_t)ROWS * 3u;
    std::vector<uint8_t> hW((size_t)(ROWS / 16) * (size_t)(COLS / 256) * xdr2::TG_Q8, 0u);
    std::vector<float> hX(COLS, 0.0f), hcv((size_t)ROWS * 4u, 0.0f), hsi(st_n, 0.0f);
    const float p = 1.0f + std::ldexp(1.0f, -13), q = 1.0f - std::ldexp(1.0f, -13);
    for (int r = 0; r < ROWS; ++r) {
        hsi[3 * r + 0] = -1.0f; hsi[3 * r + 1] = p;
        hcv[4 * r + 0] = 1.0f;  hcv[4 * r + 1] = q;
    }
    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, COLS), dcv(d, hcv.size()), dsi(d, st_n), dso(d, st_n), dY(d, ROWS + CANARY_F32);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
    upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());
    poison_dev_f32(d.q, dY.data(), ROWS + CANARY_F32);

    xdr2::TailSpec ts{};
    ts.cv = dcv.data(); ts.cv_floats = hcv.size();
    ts.si = dsi.data(); ts.si_floats = st_n;
    ts.so = dso.data(); ts.so_floats = st_n;
    ts.sc = 1.0f;
    auto pl = xdr2::WoG2M1Plan::make(ROWS, COLS, dW.data(), dW.bytes(), dX.data(), dX.bytes(),
                                     dY.data(), (size_t)ROWS * sizeof(float), &ts);
    xdr2::launch_wo_g2_m1<true>(d.q, pl);
    d.q.wait_and_throw();

    std::vector<float> hy(ROWS + CANARY_F32);
    download_sync(d.q, hy.data(), dY.data(), ROWS + CANARY_F32);
    const uint32_t expected_bits =
#ifdef INK_NO_FMA
        0x00000000u; // true uncontracted mul-then-add via zmask bit-barrier!
#else
        std::bit_cast<uint32_t>(-std::ldexp(1.0f, -26)); // FMA!
#endif
    int diffs = 0, cerr = 0;
    for (int r = 0; r < ROWS; ++r) diffs += (std::bit_cast<uint32_t>(hy[(size_t)r]) != expected_bits);
    for (size_t i = ROWS; i < hy.size(); ++i) cerr += (std::bit_cast<uint32_t>(hy[i]) != POISON_F32);
    ++checks;
    if (diffs != 0 || cerr != 0) {
        ++failures;
        std::fprintf(stderr, "FAIL M1_DIRECTED_FMA_TAIL got=0x%08x exp=0x%08x diffs=%d canary=%d\n",
                     std::bit_cast<uint32_t>(hy[0]), expected_bits, diffs, cerr);
    }
}

template <bool HAS_Q6C>
void run_exact_ej_g2_m1(Device &d, int cols, uint32_t seed, int &checks, int &failures, uint64_t &digest) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    constexpr int NJ = 6;
    const int rows[NJ] = {512, 48, 24, 8, 40, 80};
    const int kinds[NJ] = {xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_BF, xdr2::EK_BF, xdr2::EK_BF, xdr2::EK_Q6};

    std::vector<float> hX((size_t)cols);
    for (float &v : hX) v = dist(rng);
    DevBuf<float> dX(d, (size_t)cols);
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());

    std::vector<DevBuf<uint8_t>> dW;
    std::vector<DevBuf<float>> dY_ref, dY_cand;
    xd::EJobs jb_ref{};
    q6c::JobSpec js_q6c[NJ]{};
    xdr2::JobSpecM1 js_cand[NJ]{};

    for (int k = 0; k < NJ; ++k) {
        std::vector<uint8_t> hW;
        if (kinds[k] == xdr2::EK_Q8) fill_q8e(hW, rows[k], cols, seed + 10u + (uint32_t)k);
        else if (kinds[k] == xdr2::EK_BF) fill_bfe(hW, rows[k], cols, seed + 20u + (uint32_t)k);
        else if constexpr (HAS_Q6C) fill_q6c(hW, rows[k], cols, seed + 30u + (uint32_t)k);
        else fill_q6e(hW, rows[k], cols, seed + 40u + (uint32_t)k);

        dW.emplace_back(d, hW.size());
        upload_chunked(d.q, dW.back().data(), hW.data(), hW.size());

        const size_t y_tot = (size_t)rows[k] + CANARY_F32;
        dY_ref.emplace_back(d, y_tot);
        dY_cand.emplace_back(d, y_tot);
        poison_dev_f32(d.q, dY_ref.back().data(), y_tot);
        poison_dev_f32(d.q, dY_cand.back().data(), y_tot);

        xd::ejob_add(jb_ref, dW.back().data(), rows[k], reinterpret_cast<const uint16_t *>(dX.data()),
                     dY_ref.back().data(), rows[k], kinds[k]);
        js_q6c[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                     dX.data(), dX.bytes(), dY_ref.back().data(), (size_t)rows[k] * sizeof(float), rows[k]};
        js_cand[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k],
                      dX.data(), dX.bytes(), dY_cand.back().data(), (size_t)rows[k] * sizeof(float), rows[k]};
    }

    if constexpr (HAS_Q6C) {
        auto pl_ref = q6c::Plan::make(q6c::V_Q6C, 1, true, cols, 1, js_q6c, NJ);
        q6c::dgroupej_c<1, 128, true, true, q6c::V_Q6C>(d.q, pl_ref);
    } else {
        xd::dgroupej<1, 128, true, true>(d.q, jb_ref, cols, 1);
    }
    auto pl_cand = xdr2::EjG2M1Plan::make(HAS_Q6C, cols, js_cand, NJ);
    xdr2::launch_ej_g2_m1<HAS_Q6C>(d.q, pl_cand);
    d.q.wait_and_throw();

    for (int k = 0; k < NJ; ++k) {
        const size_t y_tot = (size_t)rows[k] + CANARY_F32;
        std::vector<float> h_ref(y_tot), h_cand(y_tot);
        download_sync(d.q, h_ref.data(), dY_ref[(size_t)k].data(), y_tot);
        download_sync(d.q, h_cand.data(), dY_cand[(size_t)k].data(), y_tot);
        const VecCheck vc = verify_vec_with_canary(h_ref, h_cand, (size_t)rows[k]);
        ++checks;
        if (!vc.ok()) {
            ++failures;
            std::fprintf(stderr, "FAIL EJ_G2_M1 q6c=%d cols=%d job=%d(kind=%d rows=%d) diffs=%d canary=%d livep=%d\n",
                         (int)HAS_Q6C, cols, k, kinds[k], rows[k], vc.diffs, vc.canary, (int)vc.live_poison);
        }
        digest = fnv1a_u64(h_cand.data(), (size_t)rows[k] * sizeof(float), digest);
    }
}

template <int MR>
void run_exact_wo_g2_m28(Device &d, int rows, int cols, int mst, int ldy, bool use_tail, bool use_res,
                         bool inplace_so, uint32_t seed, int &checks, int &failures, uint64_t &digest) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint8_t> hW;
    fill_q8e(hW, rows, cols, seed + 1u);
    std::vector<float> hX((size_t)mst * cols);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);

    const size_t y_live = (size_t)(mst - 1) * (size_t)ldy + (size_t)rows;
    const size_t y_backing = (size_t)MR * (size_t)ldy + CANARY_F32;

    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<uint16_t> dP(d, hP.size());
    DevBuf<float> dY_ref(d, y_backing), dY_cand(d, y_backing);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());
    poison_dev_f32(d.q, dY_ref.data(), y_backing);
    poison_dev_f32(d.q, dY_cand.data(), y_backing);

    if (!use_tail) {
        if (cols == WO_COLS) {
            auto pl_ref = xdm28::WoPlan::make(MR, rows, mst, ldy, dW.data(), dW.bytes(), dP.data(), dP.bytes(),
                                              dY_ref.data(), y_live * sizeof(float));
            xdm28::launch_wo_fast<MR, false>(d.q, pl_ref);
        } else {
            xdm28::JobSpec js{dW.data(), dW.bytes(), xd::EK_Q8, rows, dP.data(), dP.bytes(),
                              dY_ref.data(), y_live * sizeof(float), ldy};
            auto pl_ref = xdm28::EjPlan::make(MR, false, cols, mst, &js, 1);
            xdm28::launch_ej_fast<MR, false, false>(d.q, pl_ref);
        }
        auto pl_cand = xdr2::WoG2M28Plan::make(MR, rows, cols, mst, ldy, dW.data(), dW.bytes(), dP.data(),
                                               dP.bytes(), dY_cand.data(), y_live * sizeof(float));
        xdr2::launch_wo_g2_m28<MR, false>(d.q, pl_cand);
        d.q.wait_and_throw();

        std::vector<float> h_ref(y_backing), h_cand(y_backing);
        download_sync(d.q, h_ref.data(), dY_ref.data(), y_backing);
        download_sync(d.q, h_cand.data(), dY_cand.data(), y_backing);
        const MatCheck mc = verify_matrix_with_canaries(h_ref, h_cand, mst, MR, rows, ldy);
        ++checks;
        if (!mc.ok()) {
            ++failures;
            std::fprintf(stderr,
                         "FAIL WO_G2_M28 MR=%d mst=%d rows=%d cols=%d ldy=%d diffs=%d pad=%d inact=%d tailc=%d livep=%d\n",
                         MR, mst, rows, cols, ldy, mc.live_diffs, mc.pad_errs, mc.inactive_errs,
                         mc.tail_canary_errs, (int)mc.live_poison);
        }
        digest = fnv1a_u64(h_cand.data(), y_live * sizeof(float), digest);
    } else {
#ifdef INK_NO_FMA
        (void)use_res;
        (void)inplace_so;
        throw std::invalid_argument("run_exact_wo_g2_m28: M>1 tail unsupported in INK_NO_FMA");
#else
        const size_t st_n = (size_t)rows * 3u;
        const size_t sst = st_n + 16u;
        const size_t stok_live = (mst > 1) ? ((size_t)(mst - 2) * sst + st_n) : st_n;
        std::vector<float> hcv((size_t)rows * 4u), hsi(st_n), hres(y_live);
        for (float &v : hcv) v = dist(rng);
        for (float &v : hsi) v = dist(rng);
        for (float &v : hres) v = dist(rng);

        DevBuf<float> dcv(d, hcv.size()), dsi_r(d, st_n + CANARY_F32), dsi_c(d, st_n + CANARY_F32), dres(d, y_live);
        DevBuf<float> dso_ref(d, st_n + CANARY_F32), dso_cand(d, st_n + CANARY_F32);
        DevBuf<float> dstok_ref(d, stok_live + CANARY_F32), dstok_cand(d, stok_live + CANARY_F32);
        DevBuf<float> dfo_ref(d, y_backing), dfo_cand(d, y_backing);
        upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
        poison_dev_f32(d.q, dsi_r.data(), dsi_r.count);
        poison_dev_f32(d.q, dsi_c.data(), dsi_c.count);
        upload_chunked(d.q, dsi_r.data(), hsi.data(), st_n);
        upload_chunked(d.q, dsi_c.data(), hsi.data(), st_n);
        upload_chunked(d.q, dres.data(), hres.data(), y_live);
        poison_dev_f32(d.q, dso_ref.data(), dso_ref.count);
        poison_dev_f32(d.q, dso_cand.data(), dso_cand.count);
        poison_dev_f32(d.q, dstok_ref.data(), dstok_ref.count);
        poison_dev_f32(d.q, dstok_cand.data(), dstok_cand.count);
        poison_dev_f32(d.q, dfo_ref.data(), y_backing);
        poison_dev_f32(d.q, dfo_cand.data(), y_backing);

        const float sc = 0.4375f;
        float *so_r_ptr = inplace_so ? dsi_r.data() : dso_ref.data();
        float *so_c_ptr = inplace_so ? dsi_c.data() : dso_cand.data();

        xdm28::TailSpec ts_ref{};
        ts_ref.cv = dcv.data(); ts_ref.cv_floats = hcv.size();
        ts_ref.si = dsi_r.data(); ts_ref.si_floats = st_n;
        ts_ref.so = so_r_ptr; ts_ref.so_floats = st_n;
        ts_ref.stok = dstok_ref.data(); ts_ref.stok_floats = stok_live; ts_ref.sst = sst;
        if (use_res) { ts_ref.res = dres.data(); ts_ref.res_floats = y_live; ts_ref.fo = dfo_ref.data(); ts_ref.fo_floats = y_live; }
        ts_ref.sc = sc;

        if (cols == WO_COLS) {
            auto pl_ref = xdm28::WoPlan::make(MR, rows, mst, ldy, dW.data(), dW.bytes(), dP.data(), dP.bytes(),
                                              dY_ref.data(), y_live * sizeof(float), &ts_ref);
            xdm28::launch_wo_fast<MR, true>(d.q, pl_ref);
        } else {
            xdm28::JobSpec js{dW.data(), dW.bytes(), xd::EK_Q8, rows, dP.data(), dP.bytes(),
                              dY_ref.data(), y_live * sizeof(float), ldy};
            auto pl_ref = xdm28::EjPlan::make(MR, false, cols, mst, &js, 1, &ts_ref);
            xdm28::launch_ej_fast<MR, false, true>(d.q, pl_ref);
        }

        xdr2::TailSpec ts_cand{};
        ts_cand.cv = dcv.data(); ts_cand.cv_floats = hcv.size();
        ts_cand.si = dsi_c.data(); ts_cand.si_floats = st_n;
        ts_cand.so = so_c_ptr; ts_cand.so_floats = st_n;
        ts_cand.stok = dstok_cand.data(); ts_cand.stok_floats = stok_live; ts_cand.sst = sst;
        if (use_res) { ts_cand.res = dres.data(); ts_cand.res_floats = y_live; ts_cand.fo = dfo_cand.data(); ts_cand.fo_floats = y_live; }
        ts_cand.sc = sc;

        auto pl_cand = xdr2::WoG2M28Plan::make(MR, rows, cols, mst, ldy, dW.data(), dW.bytes(), dP.data(),
                                               dP.bytes(), dY_cand.data(), y_live * sizeof(float), &ts_cand);
        xdr2::launch_wo_g2_m28<MR, true>(d.q, pl_cand);
        d.q.wait_and_throw();

        std::vector<float> hy_r(y_backing), hy_c(y_backing), hfo_r(y_backing), hfo_c(y_backing);
        std::vector<float> hso_r(st_n + CANARY_F32), hso_c(st_n + CANARY_F32);
        std::vector<float> hsk_r(dstok_ref.count), hsk_c(dstok_cand.count);
        download_sync(d.q, hy_r.data(), dY_ref.data(), y_backing);
        download_sync(d.q, hy_c.data(), dY_cand.data(), y_backing);
        download_sync(d.q, hso_r.data(), so_r_ptr, st_n + CANARY_F32);
        download_sync(d.q, hso_c.data(), so_c_ptr, st_n + CANARY_F32);
        download_sync(d.q, hsk_r.data(), dstok_ref.data(), dstok_ref.count);
        download_sync(d.q, hsk_c.data(), dstok_cand.data(), dstok_cand.count);
        download_sync(d.q, hfo_r.data(), dfo_ref.data(), y_backing);
        download_sync(d.q, hfo_c.data(), dfo_cand.data(), y_backing);

        const MatCheck my = verify_matrix_with_canaries(hy_r, hy_c, mst, MR, rows, ldy);
        const MatCheck mfo = use_res ? verify_matrix_with_canaries(hfo_r, hfo_c, mst, MR, rows, ldy) : MatCheck{};
        const VecCheck vso = verify_vec_with_canary(hso_r, hso_c, st_n);
        const VecCheck vsk = (mst > 1) ? verify_stok_with_canaries(hsk_r, hsk_c, mst - 1, st_n, sst) : VecCheck{};
        ++checks;
        if (!my.ok() || (use_res && !mfo.ok()) || !vso.ok() || (mst > 1 && !vsk.ok())) {
            ++failures;
            std::fprintf(stderr,
                         "FAIL WO_G2_M28_TAIL MR=%d mst=%d rows=%d cols=%d res=%d ip=%d y_ok=%d fo_ok=%d dso=%d/%d dsk=%d/%d\n",
                         MR, mst, rows, cols, (int)use_res, (int)inplace_so, (int)my.ok(), (int)mfo.ok(),
                         vso.diffs, vso.canary, vsk.diffs, vsk.canary);
        }
        digest = fnv1a_u64(hy_c.data(), y_live * sizeof(float), digest);
        digest = fnv1a_u64(hso_c.data(), st_n * sizeof(float), digest);
        if (mst > 1) digest = fnv1a_u64(hsk_c.data(), stok_live * sizeof(float), digest);
        if (use_res) digest = fnv1a_u64(hfo_c.data(), y_live * sizeof(float), digest);
#endif
    }
}

template <int MR, bool HAS_Q6C>
void run_exact_ej_g2_m28(Device &d, int cols, int mst, uint32_t seed, int &checks, int &failures, uint64_t &digest) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    constexpr int NJ = 6;
    const int rows[NJ] = {512, 48, 24, 8, 40, 80};
    const int kinds[NJ] = {xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_BF, xdr2::EK_BF, xdr2::EK_BF, xdr2::EK_Q6};
    const int ldys[NJ] = {528, 64, 32, 16, 48, 96};

    std::vector<float> hX((size_t)mst * cols);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);
    DevBuf<uint16_t> dP(d, hP.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());

    std::vector<DevBuf<uint8_t>> dW;
    std::vector<DevBuf<float>> dY_ref, dY_cand;
    xdm28::JobSpec js_ref[NJ]{};
    xdr2::JobSpecM28 js_cand[NJ]{};
    size_t y_live[NJ]{}, y_backing[NJ]{};

    for (int k = 0; k < NJ; ++k) {
        std::vector<uint8_t> hW;
        if (kinds[k] == xdr2::EK_Q8) fill_q8e(hW, rows[k], cols, seed + 10u + (uint32_t)k);
        else if (kinds[k] == xdr2::EK_BF) fill_bfe(hW, rows[k], cols, seed + 20u + (uint32_t)k);
        else if constexpr (HAS_Q6C) fill_q6c(hW, rows[k], cols, seed + 30u + (uint32_t)k);
        else fill_q6e(hW, rows[k], cols, seed + 40u + (uint32_t)k);

        dW.emplace_back(d, hW.size());
        upload_chunked(d.q, dW.back().data(), hW.data(), hW.size());

        y_live[k] = (size_t)(mst - 1) * (size_t)ldys[k] + (size_t)rows[k];
        y_backing[k] = (size_t)MR * (size_t)ldys[k] + CANARY_F32;
        dY_ref.emplace_back(d, y_backing[k]);
        dY_cand.emplace_back(d, y_backing[k]);
        poison_dev_f32(d.q, dY_ref.back().data(), y_backing[k]);
        poison_dev_f32(d.q, dY_cand.back().data(), y_backing[k]);

        js_ref[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k], dP.data(), dP.bytes(),
                     dY_ref.back().data(), y_live[k] * sizeof(float), ldys[k]};
        js_cand[k] = {dW.back().data(), dW.back().bytes(), kinds[k], rows[k], dP.data(), dP.bytes(),
                      dY_cand.back().data(), y_live[k] * sizeof(float), ldys[k]};
    }

    auto pl_ref = xdm28::EjPlan::make(MR, HAS_Q6C, cols, mst, js_ref, NJ);
    xdm28::launch_ej_fast<MR, HAS_Q6C, false>(d.q, pl_ref);

    auto pl_cand = xdr2::EjG2M28Plan::make(MR, HAS_Q6C, cols, mst, js_cand, NJ);
    xdr2::launch_ej_g2_m28<MR, HAS_Q6C>(d.q, pl_cand);
    d.q.wait_and_throw();

    for (int k = 0; k < NJ; ++k) {
        std::vector<float> h_ref(y_backing[k]), h_cand(y_backing[k]);
        download_sync(d.q, h_ref.data(), dY_ref[(size_t)k].data(), y_backing[k]);
        download_sync(d.q, h_cand.data(), dY_cand[(size_t)k].data(), y_backing[k]);
        const MatCheck mc = verify_matrix_with_canaries(h_ref, h_cand, mst, MR, rows[k], ldys[k]);
        ++checks;
        if (!mc.ok()) {
            ++failures;
            std::fprintf(stderr,
                         "FAIL EJ_G2_M28 MR=%d q6c=%d cols=%d mst=%d job=%d(kind=%d rows=%d) diffs=%d pad=%d inact=%d tailc=%d livep=%d\n",
                         MR, (int)HAS_Q6C, cols, mst, k, kinds[k], rows[k],
                         mc.live_diffs, mc.pad_errs, mc.inactive_errs, mc.tail_canary_errs, (int)mc.live_poison);
        }
        digest = fnv1a_u64(h_cand.data(), y_live[k] * sizeof(float), digest);
    }
}

// ---- Paired ABBA Helper (enforces cold >= 48 MiB rotating banks + monotonic cursor) ----------------------------

int cold_bank_count(int base_nbanks, size_t bank_bytes) {
    if (bank_bytes == 0) return std::max(1, base_nbanks);
    const int need = (int)((MIN_COLD_BYTES + bank_bytes - 1u) / bank_bytes);
    return std::max(std::max(1, base_nbanks), need);
}

template <class FnA, class FnB>
void run_abba_row(const char *label, int rounds, size_t bytes_per_step, int nbanks_used, size_t bank_bytes,
                  FnA &&run_a, FnB &&run_b) {
    (void)run_a();
    (void)run_b();
    std::vector<double> va, vb, vd;
    va.reserve((size_t)rounds);
    vb.reserve((size_t)rounds);
    vd.reserve((size_t)rounds);
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        const double a1 = run_a(), b1 = run_b(), b2 = run_b(), a2 = run_a();
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
        va.push_back(ma);
        vb.push_back(mb);
        vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va), med_b = median_val(vb), med_d = median_val(vd);
    const double gbs_a = (bytes_per_step / 1e9) / (med_a / 1e3);
    const double gbs_b = (bytes_per_step / 1e9) / (med_b / 1e3);
    const double rot_mb = ((double)nbanks_used * (double)bank_bytes) / (1024.0 * 1024.0);
    const char *warm_tag = ((size_t)nbanks_used * bank_bytes < MIN_COLD_BYTES) ? " [WARM_BANKS]" : "";
    std::printf("%-32s | %2dx(%4.0fM) | %7.3f ms (%5.1f GB/s) | %7.3f ms (%5.1f GB/s) | %+7.3f ms | %2d/%-2d%s\n",
                label, nbanks_used, rot_mb, med_a, gbs_a, med_b, gbs_b, med_d, wins, rounds, warm_tag);
}

template <bool TAIL>
void bench_wo_m1_scenario(Device &d, const char *label, int cols, int nbanks, int rounds) {
    constexpr int ROWS = E_MODEL;
    std::mt19937 rng(0x50B400u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> hX((size_t)cols);
    for (float &v : hX) v = dist(rng);
    DevBuf<float> dX(d, (size_t)cols), dY(d, ROWS), dcv(d, (size_t)ROWS * 4u),
        dsi(d, (size_t)ROWS * 3u), dso(d, (size_t)ROWS * 3u), dres(d, ROWS), dfo(d, ROWS);
    upload_chunked(d.q, dX.data(), hX.data(), (size_t)cols);
    if constexpr (TAIL) {
        std::vector<float> hcv(dcv.count), hsi(dsi.count), hres(ROWS);
        for (float &v : hcv) v = dist(rng);
        for (float &v : hsi) v = dist(rng);
        for (float &v : hres) v = dist(rng);
        upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
        upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());
        upload_chunked(d.q, dres.data(), hres.data(), hres.size());
    }

    const size_t bank_bytes = (size_t)(ROWS / 16) * (size_t)(cols / xdr2::COLS_BLK) * xdr2::TG_Q8;
    const int nbanks_row = cold_bank_count(nbanks, bank_bytes);

    std::vector<DevBuf<uint8_t>> banks;
    std::vector<xd::EJobs> jb_inc;
    std::vector<xdr2::WoG2M1Plan> pl_cand;

    for (int b = 0; b < nbanks_row; ++b) {
        std::vector<uint8_t> hW;
        fill_q8e(hW, ROWS, cols, 0x9000u + (uint32_t)b);
        banks.emplace_back(d, hW.size());
        upload_chunked(d.q, banks.back().data(), hW.data(), hW.size());

        xd::EJobs jb{};
        xd::ejob_add(jb, banks.back().data(), ROWS, reinterpret_cast<const uint16_t *>(dX.data()), dY.data(), ROWS,
                     xd::EK_Q8);
        jb_inc.push_back(jb);

        xdr2::TailSpec ts{};
        if constexpr (TAIL) {
            ts.cv = dcv.data(); ts.cv_floats = dcv.count;
            ts.si = dsi.data(); ts.si_floats = dsi.count;
            ts.so = dso.data(); ts.so_floats = dso.count;
            ts.res = dres.data(); ts.res_floats = ROWS;
            ts.fo = dfo.data(); ts.fo_floats = ROWS;
            ts.sc = 0.25f;
        }
        pl_cand.push_back(xdr2::WoG2M1Plan::make(ROWS, cols, banks.back().data(), bank_bytes,
                                                 dX.data(), dX.bytes(), dY.data(), dY.bytes(), TAIL ? &ts : nullptr));
    }

    size_t bank_cursor = 0;
    auto run_inc = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l) {
            const size_t bi = (bank_cursor++) % (size_t)nbanks_row;
            if (cols == WO_COLS) {
                xd::wo_q8<TAIL>(d.q, banks[bi].data(), ROWS, dX.data(), dY.data(),
                                TAIL ? dcv.data() : nullptr, TAIL ? dsi.data() : nullptr, TAIL ? dso.data() : nullptr,
                                TAIL ? dres.data() : nullptr, TAIL ? dfo.data() : nullptr, 0.25f);
            } else {
                xd::dgroupej<1, 128, true, true>(d.q, jb_inc[bi], cols, 1);
            }
        }
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };
    auto run_cand = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l)
            xdr2::launch_wo_g2_m1<TAIL>(d.q, pl_cand[(bank_cursor++) % (size_t)nbanks_row]);
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };

    run_abba_row(label, rounds, bank_bytes * (size_t)LAYERS_48, nbanks_row, bank_bytes, run_inc, run_cand);
}

template <bool HAS_Q6C>
void bench_ej_m1_scenario(Device &d, const char *label, int nbanks, int rounds,
                          const std::array<int, 5> &rows, const std::array<int, 5> &kinds) {
    constexpr int NJ = 5;
    constexpr int COLS = E_MODEL;
    std::mt19937 rng(0x50B500u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> hX((size_t)COLS);
    for (float &v : hX) v = dist(rng);
    DevBuf<float> dX(d, (size_t)COLS);
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());

    std::vector<DevBuf<float>> dY;
    size_t bank_w_bytes = 0;
    for (int k = 0; k < NJ; ++k) {
        dY.emplace_back(d, (size_t)rows[(size_t)k]);
        const size_t nrb = (size_t)((rows[(size_t)k] + 15) / 16);
        const size_t ng = (size_t)(COLS / xdr2::COLS_BLK);
        bank_w_bytes += nrb * ng * xdr2::detail::unit_bytes(kinds[(size_t)k], HAS_Q6C);
    }
    const int nbanks_row = cold_bank_count(nbanks, bank_w_bytes);

    std::vector<std::vector<DevBuf<uint8_t>>> banks((size_t)nbanks_row);
    std::vector<xd::EJobs> jb_inc;
    std::vector<q6c::Plan> pl_q6c_inc;
    std::vector<xdr2::EjG2M1Plan> pl_cand;

    for (int b = 0; b < nbanks_row; ++b) {
        xd::EJobs jb{};
        q6c::JobSpec js_q6c[NJ]{};
        xdr2::JobSpecM1 js_cand[NJ]{};
        for (int k = 0; k < NJ; ++k) {
            std::vector<uint8_t> hW;
            const uint32_t sd = 0x6000u + (uint32_t)(b * 32 + k);
            if (kinds[(size_t)k] == xdr2::EK_Q8) fill_q8e(hW, rows[(size_t)k], COLS, sd);
            else if (kinds[(size_t)k] == xdr2::EK_BF) fill_bfe(hW, rows[(size_t)k], COLS, sd);
            else if constexpr (HAS_Q6C) fill_q6c(hW, rows[(size_t)k], COLS, sd);
            else fill_q6e(hW, rows[(size_t)k], COLS, sd);
            banks[(size_t)b].emplace_back(d, hW.size());
            upload_chunked(d.q, banks[(size_t)b].back().data(), hW.data(), hW.size());

            const size_t ybytes = (size_t)rows[(size_t)k] * sizeof(float);
            xd::ejob_add(jb, banks[(size_t)b].back().data(), rows[(size_t)k],
                         reinterpret_cast<const uint16_t *>(dX.data()), dY[(size_t)k].data(), rows[(size_t)k],
                         kinds[(size_t)k]);
            js_q6c[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                         dX.data(), dX.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
            js_cand[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                          dX.data(), dX.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
        }
        jb_inc.push_back(jb);
        if constexpr (HAS_Q6C) pl_q6c_inc.push_back(q6c::Plan::make(q6c::V_Q6C, 1, true, COLS, 1, js_q6c, NJ));
        pl_cand.push_back(xdr2::EjG2M1Plan::make(HAS_Q6C, COLS, js_cand, NJ));
    }

    size_t bank_cursor = 0;
    auto run_inc = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l) {
            const size_t bi = (bank_cursor++) % (size_t)nbanks_row;
            if constexpr (HAS_Q6C) q6c::dgroupej_c<1, 128, true, true, q6c::V_Q6C>(d.q, pl_q6c_inc[bi]);
            else xd::dgroupej<1, 128, true, true>(d.q, jb_inc[bi], COLS, 1);
        }
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };
    auto run_cand = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l)
            xdr2::launch_ej_g2_m1<HAS_Q6C>(d.q, pl_cand[(bank_cursor++) % (size_t)nbanks_row]);
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };

    run_abba_row(label, rounds, bank_w_bytes * (size_t)LAYERS_48, nbanks_row, bank_w_bytes, run_inc, run_cand);
}

template <int MR, bool TAIL>
void bench_wo_m28_scenario(Device &d, const char *label, int cols, int mst, int nbanks, int rounds) {
    constexpr int ROWS = E_MODEL;
    std::mt19937 rng(0x50B300u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> hX((size_t)mst * cols);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, cols, hP);
    DevBuf<uint16_t> dP(d, hP.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());

    const size_t y_n = (size_t)mst * ROWS;
    const size_t st_n = (size_t)ROWS * 3u;
    const size_t stok_n = (mst > 1) ? (size_t)(mst - 1) * st_n : st_n;
    DevBuf<float> dY(d, y_n), dcv(d, (size_t)ROWS * 4u), dsi(d, st_n), dso(d, st_n),
        dstok(d, stok_n), dres(d, y_n), dfo(d, y_n);
    if constexpr (TAIL) {
        std::vector<float> hcv(dcv.count), hsi(st_n), hres(y_n);
        for (float &v : hcv) v = dist(rng);
        for (float &v : hsi) v = dist(rng);
        for (float &v : hres) v = dist(rng);
        upload_chunked(d.q, dcv.data(), hcv.data(), hcv.size());
        upload_chunked(d.q, dsi.data(), hsi.data(), hsi.size());
        upload_chunked(d.q, dres.data(), hres.data(), hres.size());
    }

    const size_t bank_bytes = (size_t)(ROWS / 16) * (size_t)(cols / xdr2::COLS_BLK) * xdr2::TG_Q8;
    const int nbanks_row = cold_bank_count(nbanks, bank_bytes);

    std::vector<DevBuf<uint8_t>> banks;
    std::vector<xdm28::WoPlan> pl_wo_inc;
    std::vector<xdm28::EjPlan> pl_ej_inc;
    std::vector<xdr2::WoG2M28Plan> pl_cand;

    for (int b = 0; b < nbanks_row; ++b) {
        std::vector<uint8_t> hW;
        fill_q8e(hW, ROWS, cols, 0x8000u + (uint32_t)b);
        banks.emplace_back(d, hW.size());
        upload_chunked(d.q, banks.back().data(), hW.data(), hW.size());

        xdm28::TailSpec ts_inc{};
        xdr2::TailSpec ts_cand{};
        if constexpr (TAIL) {
            ts_inc.cv = dcv.data(); ts_inc.cv_floats = dcv.count;
            ts_inc.si = dsi.data(); ts_inc.si_floats = st_n;
            ts_inc.so = dso.data(); ts_inc.so_floats = st_n;
            ts_inc.stok = dstok.data(); ts_inc.stok_floats = stok_n; ts_inc.sst = st_n;
            ts_inc.res = dres.data(); ts_inc.res_floats = y_n;
            ts_inc.fo = dfo.data(); ts_inc.fo_floats = y_n;
            ts_inc.sc = 0.25f;

            ts_cand.cv = dcv.data(); ts_cand.cv_floats = dcv.count;
            ts_cand.si = dsi.data(); ts_cand.si_floats = st_n;
            ts_cand.so = dso.data(); ts_cand.so_floats = st_n;
            ts_cand.stok = dstok.data(); ts_cand.stok_floats = stok_n; ts_cand.sst = st_n;
            ts_cand.res = dres.data(); ts_cand.res_floats = y_n;
            ts_cand.fo = dfo.data(); ts_cand.fo_floats = y_n;
            ts_cand.sc = 0.25f;
        }
        if (cols == WO_COLS) {
            pl_wo_inc.push_back(xdm28::WoPlan::make(MR, ROWS, mst, ROWS, banks.back().data(), bank_bytes, dP.data(),
                                                    dP.bytes(), dY.data(), dY.bytes(), TAIL ? &ts_inc : nullptr));
        } else {
            xdm28::JobSpec js{banks.back().data(), bank_bytes, xd::EK_Q8, ROWS, dP.data(), dP.bytes(),
                              dY.data(), dY.bytes(), ROWS};
            pl_ej_inc.push_back(xdm28::EjPlan::make(MR, false, cols, mst, &js, 1, TAIL ? &ts_inc : nullptr));
        }
        pl_cand.push_back(xdr2::WoG2M28Plan::make(MR, ROWS, cols, mst, ROWS, banks.back().data(), bank_bytes,
                                                 dP.data(), dP.bytes(), dY.data(), dY.bytes(),
                                                 TAIL ? &ts_cand : nullptr));
    }

    size_t bank_cursor = 0;
    auto run_inc = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l) {
            const size_t bi = (bank_cursor++) % (size_t)nbanks_row;
            if (cols == WO_COLS) xdm28::launch_wo_fast<MR, TAIL>(d.q, pl_wo_inc[bi]);
            else xdm28::launch_ej_fast<MR, false, TAIL>(d.q, pl_ej_inc[bi]);
        }
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };
    auto run_cand = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l)
            xdr2::launch_wo_g2_m28<MR, TAIL>(d.q, pl_cand[(bank_cursor++) % (size_t)nbanks_row]);
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };

    run_abba_row(label, rounds, bank_bytes * (size_t)LAYERS_48, nbanks_row, bank_bytes, run_inc, run_cand);
}

template <int MR, bool HAS_Q6C>
void bench_ej_m28_scenario(Device &d, const char *label, int mst, int nbanks, int rounds,
                           const std::array<int, 5> &rows, const std::array<int, 5> &kinds) {
    constexpr int NJ = 5;
    constexpr int COLS = E_MODEL;
    std::mt19937 rng(0x50B200u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> hX((size_t)mst * COLS);
    for (float &v : hX) v = dist(rng);
    std::vector<uint16_t> hP;
    pack_pe_host(hX.data(), mst, MR, COLS, hP);
    DevBuf<uint16_t> dP(d, hP.size());
    upload_chunked(d.q, dP.data(), hP.data(), hP.size());

    std::vector<DevBuf<float>> dY;
    size_t bank_w_bytes = 0;
    for (int k = 0; k < NJ; ++k) {
        dY.emplace_back(d, (size_t)mst * (size_t)rows[(size_t)k]);
        const size_t nrb = (size_t)((rows[(size_t)k] + 15) / 16);
        const size_t ng = (size_t)(COLS / xdr2::COLS_BLK);
        bank_w_bytes += nrb * ng * xdr2::detail::unit_bytes(kinds[(size_t)k], HAS_Q6C);
    }
    const int nbanks_row = cold_bank_count(nbanks, bank_w_bytes);

    std::vector<std::vector<DevBuf<uint8_t>>> banks((size_t)nbanks_row);
    std::vector<xdm28::EjPlan> pl_inc;
    std::vector<xdr2::EjG2M28Plan> pl_cand;

    for (int b = 0; b < nbanks_row; ++b) {
        xdm28::JobSpec js_inc[NJ]{};
        xdr2::JobSpecM28 js_cand[NJ]{};
        for (int k = 0; k < NJ; ++k) {
            std::vector<uint8_t> hW;
            const uint32_t sd = 0x7000u + (uint32_t)(b * 32 + k);
            if (kinds[(size_t)k] == xdr2::EK_Q8) fill_q8e(hW, rows[(size_t)k], COLS, sd);
            else if (kinds[(size_t)k] == xdr2::EK_BF) fill_bfe(hW, rows[(size_t)k], COLS, sd);
            else if constexpr (HAS_Q6C) fill_q6c(hW, rows[(size_t)k], COLS, sd);
            else fill_q6e(hW, rows[(size_t)k], COLS, sd);
            banks[(size_t)b].emplace_back(d, hW.size());
            upload_chunked(d.q, banks[(size_t)b].back().data(), hW.data(), hW.size());

            const size_t ybytes = (size_t)mst * (size_t)rows[(size_t)k] * sizeof(float);
            js_inc[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                         dP.data(), dP.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
            js_cand[k] = {banks[(size_t)b].back().data(), hW.size(), kinds[(size_t)k], rows[(size_t)k],
                          dP.data(), dP.bytes(), dY[(size_t)k].data(), ybytes, rows[(size_t)k]};
        }
        pl_inc.push_back(xdm28::EjPlan::make(MR, HAS_Q6C, COLS, mst, js_inc, NJ));
        pl_cand.push_back(xdr2::EjG2M28Plan::make(MR, HAS_Q6C, COLS, mst, js_cand, NJ));
    }

    size_t bank_cursor = 0;
    auto run_inc = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l)
            xdm28::launch_ej_fast<MR, HAS_Q6C, false>(d.q, pl_inc[(bank_cursor++) % (size_t)nbanks_row]);
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };
    auto run_cand = [&]() {
        const double t0 = now_s();
        for (int l = 0; l < LAYERS_48; ++l)
            xdr2::launch_ej_g2_m28<MR, HAS_Q6C>(d.q, pl_cand[(bank_cursor++) % (size_t)nbanks_row]);
        d.q.wait_and_throw();
        return (now_s() - t0) * 1e3;
    };

    run_abba_row(label, rounds, bank_w_bytes * (size_t)LAYERS_48, nbanks_row, bank_w_bytes, run_inc, run_cand);
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_xdense_r2 [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);
        const int nbanks = env_strict_int("BENCH_BANKS", 4, 1, 64);

        Device d(card);
        std::printf("[bench_xdense_r2 G2] card=%d (%s) mode=%s min_banks=%d rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    nbanks, rounds);

        // ---- Stage 1: Strict Fail-Hard 0-Spill Verification for EVERY G2 Candidate Kernel ----------------------
        int spill_fails = 0;
        auto check_spill = [&](const std::optional<size_t> &sp, const char *name) {
            if (!sp.has_value() || *sp != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "SPILL_FAIL: %s (spill=%s)\n", name,
                             sp.has_value() ? std::to_string(*sp).c_str() : "UNSUPPORTED/ERR");
            }
        };

        check_spill(query_kernel_spill<xdr2::XWoG2M1<false>>(d, "XWoG2M1<false>"), "XWoG2M1<false>");
        check_spill(query_kernel_spill<xdr2::XWoG2M1<true>>(d, "XWoG2M1<true>"), "XWoG2M1<true>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M1<false>>(d, "XDenseG2M1<Q6E>"), "XDenseG2M1<Q6E>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M1<true>>(d, "XDenseG2M1<Q6C>"), "XDenseG2M1<Q6C>");

        check_spill(query_kernel_spill<xdr2::XWoG2M28<2, false>>(d, "XWoG2M28<2,false>"), "XWoG2M28<2,false>");
        check_spill(query_kernel_spill<xdr2::XWoG2M28<4, false>>(d, "XWoG2M28<4,false>"), "XWoG2M28<4,false>");
        check_spill(query_kernel_spill<xdr2::XWoG2M28<8, false>>(d, "XWoG2M28<8,false>"), "XWoG2M28<8,false>");
#ifndef INK_NO_FMA
        check_spill(query_kernel_spill<xdr2::XWoG2M28<2, true>>(d, "XWoG2M28<2,true>"), "XWoG2M28<2,true>");
        check_spill(query_kernel_spill<xdr2::XWoG2M28<4, true>>(d, "XWoG2M28<4,true>"), "XWoG2M28<4,true>");
        check_spill(query_kernel_spill<xdr2::XWoG2M28<8, true>>(d, "XWoG2M28<8,true>"), "XWoG2M28<8,true>");
#endif
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<2, false>>(d, "XDenseG2M28<2,Q6E>"), "XDenseG2M28<2,Q6E>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<4, false>>(d, "XDenseG2M28<4,Q6E>"), "XDenseG2M28<4,Q6E>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<8, false>>(d, "XDenseG2M28<8,Q6E>"), "XDenseG2M28<8,Q6E>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<2, true>>(d, "XDenseG2M28<2,Q6C>"), "XDenseG2M28<2,Q6C>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<4, true>>(d, "XDenseG2M28<4,Q6C>"), "XDenseG2M28<4,Q6C>");
        check_spill(query_kernel_spill<xdr2::XDenseG2M28<8, true>>(d, "XDenseG2M28<8,Q6C>"), "XDenseG2M28<8,Q6C>");

        if (spill_fails != 0) {
            std::fprintf(stderr, "ABORT: %d candidate kernels failed strict 0-spill gate!\n", spill_fails);
            return 2;
        }
        std::printf("SPILL_GATE: PASS (all candidate kernels 0 B spill)\n");

        // ---- Stage 2: Full GPU 0-ULP Bit-Exactness Suite across ALL 4 G2 families ------------------------------
        if (run_exact) {
            int checks = 0, failures = 0;
            uint64_t digest = 14695981039346656037ull;

            // Suite A: XWoG2M1 across TP=1/2/4, ng=1, odd nrb, signed-zero, TAIL (+in-place so==si), directed FMA/NO_FMA
            run_exact_wo_g2_m1(d, E_MODEL, 3072, false, false, false, false, 101, checks, failures, digest);
            run_exact_wo_g2_m1(d, E_MODEL, 3072, false, false, false, true, 102, checks, failures, digest);
            for (bool res : {false, true})
                for (bool ip : {false, true})
                    run_exact_wo_g2_m1(d, E_MODEL, 3072, true, res, ip, false, 110 + res * 2 + ip, checks, failures, digest);
            run_exact_wo_g2_m1(d, 48, 3072, true, true, false, false, 120, checks, failures, digest);
            run_exact_wo_g2_m1(d, E_MODEL, 1536, false, false, false, false, 121, checks, failures, digest);
            run_exact_wo_g2_m1(d, E_MODEL, 768, false, false, false, false, 122, checks, failures, digest);
            run_exact_wo_g2_m1(d, 48, 256, false, false, false, false, 123, checks, failures, digest);
            run_exact_wo_g2_m1(d, 48, 256, true, true, false, false, 124, checks, failures, digest);
            run_exact_wo_g2_m1(d, 64, 256, true, true, true, false, 125, checks, failures, digest);
            run_exact_wo_g2_m1(d, 48, 768, true, false, true, false, 126, checks, failures, digest);
            run_exact_m1_directed_fma_tail(d, checks, failures);

            // Suite B: XDenseG2M1 (multi-job M=1 Q8E + BFE incl. 8-row tails + Q6E / Q6C)
            for (int cols : {2304, 3072, 768, 256}) {
                run_exact_ej_g2_m1<false>(d, cols, 150 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m1<true>(d, cols, 160 + (uint32_t)cols, checks, failures, digest);
            }

            // Suite C: XWoG2M28 across MR in {2,4,8}, mst in {2,3,4,5,8}, cols in {3072,1536,768,256}, in-place so==si
            for (int cols : {3072, 1536, 768, 256}) {
                const int r = (cols == 256) ? 48 : E_MODEL;
                const int ldy = r + 16;
                run_exact_wo_g2_m28<2>(d, r, cols, 2, ldy, false, false, false, 200 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<4>(d, r, cols, 3, ldy, false, false, false, 210 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<4>(d, r, cols, 4, ldy, false, false, false, 215 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<8>(d, r, cols, 5, ldy, false, false, false, 220 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<8>(d, r, cols, 8, r, false, false, false, 230 + (uint32_t)cols, checks, failures, digest);
#ifndef INK_NO_FMA
                run_exact_wo_g2_m28<2>(d, r, cols, 2, ldy, true, true, false, 240 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<4>(d, r, cols, 3, ldy, true, false, false, 250 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<4>(d, r, cols, 4, ldy, true, true, true, 255 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<8>(d, r, cols, 5, ldy, true, true, false, 260 + (uint32_t)cols, checks, failures, digest);
                run_exact_wo_g2_m28<8>(d, r, cols, 8, r, true, true, true, 270 + (uint32_t)cols, checks, failures, digest);
#endif
            }
#ifndef INK_NO_FMA
            run_exact_wo_g2_m28<8>(d, 48, 3072, 5, 64, true, true, true, 299, checks, failures, digest);
#endif

            // Suite D: XDenseG2M28 across MR in {2,4,8}, mst in {2,3,4,5,8}, Q6E & Q6C, cols in {2304,3072,768,256}
            for (int cols : {2304, 3072, 768, 256}) {
                run_exact_ej_g2_m28<2, false>(d, cols, 2, 300 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<4, false>(d, cols, 3, 310 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<4, false>(d, cols, 4, 315 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<8, false>(d, cols, 5, 320 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<8, false>(d, cols, 8, 330 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<2, true>(d, cols, 2, 340 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<4, true>(d, cols, 3, 350 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<4, true>(d, cols, 4, 355 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<8, true>(d, cols, 5, 360 + (uint32_t)cols, checks, failures, digest);
                run_exact_ej_g2_m28<8, true>(d, cols, 8, 370 + (uint32_t)cols, checks, failures, digest);
            }

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, (unsigned long long)digest);
            if (failures != 0) return 3;
        } else {
            std::printf("WARNING: UNCHECKED_EXACTNESS (BENCH_EXACT=0; timings below are NOT exactness-verified in this run!)\n");
        }

        // ---- Stage 3: 16-Round Cold-Bank Paired ABBA Microbenchmark (48L-scaled ms/step) -----------------------
        if (run_speed) {
            std::printf("\n%-32s | %-10s | %-21s | %-21s | %-10s | %s\n",
                        "Scenario (48L-scaled)", "ColdBanks", "Incumbent", "Candidate", "MedDelta", "Wins");
            std::printf("---------------------------------+------------+-----------------------+-----------------------+------------+------\n");

            // 1. w:attn_output M=1 (XWoG2M1)
#ifdef INK_NO_FMA
            std::printf("%-32s | SKIPPED (NO_FMA: incumbent xd::wo_q8<true> disabled in engine.hpp:5452)\n",
                        "WO M=1 1xB70 3072 TAIL [G2]");
#else
            bench_wo_m1_scenario<true>(d, "WO M=1 1xB70 3072 TAIL [G2]", 3072, nbanks, rounds);
#endif
            bench_wo_m1_scenario<false>(d, "WO M=1 1xB70 3072 noT  [G2]", 3072, nbanks, rounds);
            bench_wo_m1_scenario<false>(d, "WO M=1 TP=2  1536 noT  [G2]", 1536, nbanks, rounds);
            bench_wo_m1_scenario<false>(d, "WO M=1 TP=4   768 noT  [G2]", 768, nbanks, rounds);

            // 2. w:attn_in_xe M=1 (XDenseG2M1)
            const std::array<int, 5> r_1x = {3072, 512, 512, 3072, 48};
            const std::array<int, 5> r_tp2 = {1536, 256, 256, 1536, 24};
            const std::array<int, 5> r_tp4 = {768, 128, 128, 768, 16};
            const std::array<int, 5> k_q8 = {xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_BF};
            const std::array<int, 5> k_q6 = {xdr2::EK_Q6, xdr2::EK_Q8, xdr2::EK_Q8, xdr2::EK_Q6, xdr2::EK_BF};

            bench_ej_m1_scenario<false>(d, "EJ M=1 1xB70 Q8+BF  [G2]", nbanks, rounds, r_1x, k_q8);
            bench_ej_m1_scenario<true>(d, "EJ M=1 1xB70 Q6C+Q8 [G2]", nbanks, rounds, r_1x, k_q6);
            bench_ej_m1_scenario<false>(d, "EJ M=1 TP=2  Q8+BF  [G2]", nbanks, rounds, r_tp2, k_q8);
            bench_ej_m1_scenario<true>(d, "EJ M=1 TP=2  Q6C+Q8 [G2]", nbanks, rounds, r_tp2, k_q6);
            bench_ej_m1_scenario<false>(d, "EJ M=1 TP=4  Q8+BF  [G2]", nbanks, rounds, r_tp4, k_q8);
            bench_ej_m1_scenario<true>(d, "EJ M=1 TP=4  Q6C+Q8 [G2]", nbanks, rounds, r_tp4, k_q6);

            // 3. w:attn_output M=2..8 (XWoG2M28)
#ifndef INK_NO_FMA
            bench_wo_m28_scenario<8, true>(d, "WO M=8 1xB70 3072 TAIL [G2]", 3072, 8, nbanks, rounds);
            bench_wo_m28_scenario<8, true>(d, "WO M=5 1xB70 3072 TAIL [G2]", 3072, 5, nbanks, rounds);
            bench_wo_m28_scenario<4, true>(d, "WO M=4 1xB70 3072 TAIL [G2]", 3072, 4, nbanks, rounds);
#endif
            bench_wo_m28_scenario<8, false>(d, "WO M=8 1xB70 3072 noT  [G2]", 3072, 8, nbanks, rounds);
            bench_wo_m28_scenario<8, false>(d, "WO M=8 TP=2  1536 noT  [G2]", 1536, 8, nbanks, rounds);
            bench_wo_m28_scenario<8, false>(d, "WO M=8 TP=4   768 noT  [G2]", 768, 8, nbanks, rounds);

            // 4. w:attn_in_xe M=2..8 (XDenseG2M28)
            bench_ej_m28_scenario<8, false>(d, "EJ M=8 1xB70 Q8+BF  [G2]", 8, nbanks, rounds, r_1x, k_q8);
            bench_ej_m28_scenario<8, true>(d, "EJ M=8 1xB70 Q6C+Q8 [G2]", 8, nbanks, rounds, r_1x, k_q6);
            bench_ej_m28_scenario<8, false>(d, "EJ M=5 1xB70 Q8+BF  [G2]", 5, nbanks, rounds, r_1x, k_q8);
            bench_ej_m28_scenario<4, false>(d, "EJ M=4 1xB70 Q8+BF  [G2]", 4, nbanks, rounds, r_1x, k_q8);
            bench_ej_m28_scenario<8, false>(d, "EJ M=8 TP=2  Q8+BF  [G2]", 8, nbanks, rounds, r_tp2, k_q8);
            bench_ej_m28_scenario<8, true>(d, "EJ M=8 TP=2  Q6C+Q8 [G2]", 8, nbanks, rounds, r_tp2, k_q6);
            bench_ej_m28_scenario<8, false>(d, "EJ M=8 TP=4  Q8+BF  [G2]", 8, nbanks, rounds, r_tp4, k_q8);
            bench_ej_m28_scenario<8, true>(d, "EJ M=8 TP=4  Q6C+Q8 [G2]", 8, nbanks, rounds, r_tp4, k_q6);
        }

        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_xdense_r2 error: %s\n", e.what());
        return 1;
    }
}
