// bench_router_m8.cpp: Standalone Tier-1 GPU exactness, strict 0-spill verification, and 16-round cold-bank
// paired-ABBA microbenchmark for Win #51D (src/router_m8_ksplit.hpp: RouterKSplitKernel<1..8>).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_router_m8.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_router_m8.cpp
//
// Usage (after AOT build):
//   bench_router_m8 [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16 BENCH_BANKS=86

#include "../src/router_m8_ksplit.hpp"
#include "../src/router_wide_plan.hpp"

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

constexpr int R_ROWS = rwp::ROUTER_ROWS; // 128
constexpr int R_COLS = rwp::ROUTER_COLS; // 2304
constexpr int LAYERS_48 = 48;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t MIN_COLD_BYTES = 48u * 1024u * 1024u; // >= 48 MiB rotating banks (> 2.5x B70 18 MiB L2)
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
        size_t priv = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        try { priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev); } catch (...) {}
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-30s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-30s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return spill;
    } catch (const std::exception &e) {
        std::printf("R. %-30s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

uint16_t f32_hi16_trunc(float f) noexcept {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
}

void fill_f32h(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed, bool with_subnormals = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    buf.resize((size_t)rows * (size_t)cols * 2u);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            uint16_t h = f32_hi16_trunc(dist(rng));
            if (with_subnormals && ((r + c) % 37 == 0))
                h = static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() & 0x7fu)));
            std::memcpy(buf.data() + ((size_t)r * (size_t)cols + (size_t)c) * 2u, &h, 2u);
        }
}

void poison_dev_f32(sycl::queue &q, float *dst, size_t n) {
    std::vector<float> h(n, std::bit_cast<float>(POISON_F32));
    upload_chunked(q, dst, h.data(), n);
}

Tensor make_f32_tensor(int rows, int cols) {
    Tensor t{};
    t.name = "ffn_gate_inp.weight";
    t.type = G_F32;
    t.ne = {cols, rows, 1, 1};
    t.n_dims = 2;
    t.bytes = (uint64_t)rows * (uint64_t)cols * 4u;
    return t;
}

// Pack a plain contiguous M=1 activation row x[cols] into ink::xlane layout (xlane.hpp).
void pack_xlane_host(const float *x, int cols, std::vector<float> &out) {
    out.assign(xlane_floats(cols), 0.0f);
    for (int i = 0; i < cols; ++i) out[xlane_at(i)] = x[i];
}

// Exact incumbent engine.hpp:5610-5627 dispatch for K_F32H w:ffn_gate_inp:
//   M == 1:    When fxl1 is enabled (default M=1), engine.hpp:5607 writes lane-ordered fxl1 (NOT contiguous fx)
//              and calls gemv_v(..., true) -> Gemv1R<pl::F32H, 1, true>. Thus RouterKSplit (which reads contiguous fx)
//              targets M=2..8 in production (where fxl1==nullptr and fx is always written), or M=1 only when fx is
//              already present. Here M=1 incumbent uses real xlane Gemv1R<pl::F32H, 1, true> on x_lane!
//   M in 2..4: mm() -> GemvMR<pl::F32H, 1, M, true>
//   M in 5..7: router_wide_on -> GemvMR<pl::F32H, 1, M, true> (rwp::router_wide_tune)
//   M == 8:    mm() fallback -> GemvMR<pl::F32H, 1, 4, true> (nb=2 blocks of 4, reading W twice!)
void launch_incumbent_router(sycl::queue &q, const WView &wv, const float *x, const float *x_lane, int ldx,
                             float *y, int ldy, int M) {
    if (M == 1) {
        if (x_lane) gemv_v(q, wv, x_lane, ldx, y, ldy, 1, Tune{1, 4, false, 0, false}, true);
        else gemv_v(q, wv, x, ldx, y, ldy, 1, Tune{1, 4, false, 0, false}, false);
    } else if (M >= rwp::MIN_WIDE_M && M <= 7 &&
               rwp::router_wide_ok(wv.kind, (int)wv.t->rows(), (int)wv.t->ne[0], M, 7)) {
        gemv_v(q, wv, x, ldx, y, ldy, M, rwp::router_wide_tune(M, rwp::DEFAULT_SGW, true).to<Tune>());
    } else {
        const Tune tm{1, 4, false, 4, true}; // tune_m(K_F32H)
        const int nfull = (M / tm.mr) * tm.mr;
        const int rem = M - nfull;
        if (nfull) gemv_v(q, wv, x, ldx, y, ldy, nfull, tm);
        if (rem) {
            Tune tr = tm;
            tr.mr = rem;
            gemv_v(q, wv, x + (size_t)nfull * (size_t)ldx, ldx, y + (size_t)nfull * (size_t)ldy, ldy, rem, tr);
        }
    }
}

struct MatCheck {
    int live_diffs = 0;
    int live_poison = 0;
    int pad_errs = 0;
    int inactive_errs = 0;
    int tail_canary_errs = 0;
    bool ok() const noexcept {
        return live_diffs == 0 && live_poison == 0 && pad_errs == 0 && inactive_errs == 0 && tail_canary_errs == 0;
    }
};

MatCheck verify_matrix_with_canaries(const std::vector<float> &ref, const std::vector<float> &cand,
                                     int M, int max_m, int rows, int ldy) {
    MatCheck mc{};
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < rows; ++r) {
            const size_t idx = (size_t)m * (size_t)ldy + (size_t)r;
            const uint32_t br = std::bit_cast<uint32_t>(ref[idx]);
            const uint32_t bc = std::bit_cast<uint32_t>(cand[idx]);
            mc.live_diffs += (br != bc);
            mc.live_poison += (bc == POISON_F32);
        }
        for (int r = rows; r < ldy; ++r)
            mc.pad_errs += (std::bit_cast<uint32_t>(cand[(size_t)m * (size_t)ldy + (size_t)r]) != POISON_F32);
    }
    for (int m = M; m < max_m; ++m)
        for (int r = 0; r < ldy; ++r)
            mc.inactive_errs += (std::bit_cast<uint32_t>(cand[(size_t)m * (size_t)ldy + (size_t)r]) != POISON_F32);
    for (size_t i = (size_t)max_m * (size_t)ldy; i < cand.size(); ++i)
        mc.tail_canary_errs += (std::bit_cast<uint32_t>(cand[i]) != POISON_F32);
    return mc;
}

void run_exact_case(Device &d, int rows, int cols, int ldx, int ldy, int M, rks::Arm arm,
                    bool neg_zero, uint32_t seed, int &checks, int &failures, uint64_t &digest) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint8_t> hW;
    if (neg_zero) {
        hW.resize((size_t)rows * (size_t)cols * 2u);
        const uint16_t nz = 0x8000u;
        for (size_t i = 0; i < (size_t)rows * (size_t)cols; ++i) std::memcpy(hW.data() + 2u * i, &nz, 2u);
    } else {
        fill_f32h(hW, rows, cols, seed + 1u, /*with_subnormals=*/true);
    }

    const size_t x_live = (size_t)(M - 1) * (size_t)ldx + (size_t)cols;
    std::vector<float> hX(x_live, -0.0f);
    if (!neg_zero) {
        for (size_t i = 0; i < x_live; ++i) {
            hX[i] = dist(rng);
            if (i % 97 == 0) hX[i] = std::ldexp(1.0f, -140);
        }
    }

    const size_t y_live = (size_t)(M - 1) * (size_t)ldy + (size_t)rows;
    const size_t y_backing = (size_t)rks::MAX_M * (size_t)ldy + CANARY_F32;

    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, x_live), dY_m1(d, y_backing), dY_inc(d, y_backing), dY_cand(d, y_backing);
    DevBuf<float> dX_lane(d, (M == 1) ? xlane_floats(cols) : 0u);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    if (M == 1) {
        std::vector<float> hX_lane;
        pack_xlane_host(hX.data(), cols, hX_lane);
        upload_chunked(d.q, dX_lane.data(), hX_lane.data(), hX_lane.size());
    }
    poison_dev_f32(d.q, dY_m1.data(), y_backing);
    poison_dev_f32(d.q, dY_inc.data(), y_backing);
    poison_dev_f32(d.q, dY_cand.data(), y_backing);

    Tensor t = make_f32_tensor(rows, cols);
    const WView wv{&t, dW.data(), (size_t)cols * 2u, K_F32H};

    // Oracle 1: M separate 1-token plain baseline Gemv1R<pl::F32H, 1, false> calls!
    for (int m = 0; m < M; ++m)
        gemv_v(d.q, wv, dX.data() + (size_t)m * (size_t)ldx, ldx, dY_m1.data() + (size_t)m * (size_t)ldy, ldy, 1,
               Tune{1, 4, false, 0, false}, false);

    // Oracle 2: Exact incumbent engine.hpp:5610-5627 dispatch (uses real xlane Gemv1R<..., true> at M=1!)
    launch_incumbent_router(d.q, wv, dX.data(), dX_lane.data(), ldx, dY_inc.data(), ldy, M);

    // Candidate: RouterKSplitKernel<M>
    rks::Spec sp{dW.data(), dW.bytes(), dX.data(), x_live, ldx, dY_cand.data(), y_live, ldy, rows, cols, M};
    const auto pl = rks::RouterKSplitPlan::make(sp, arm);
    rks::launch(d.q, pl);
    d.q.wait_and_throw();

    std::vector<float> h_m1(y_backing), h_inc(y_backing), h_cand(y_backing);
    download_sync(d.q, h_m1.data(), dY_m1.data(), y_backing);
    download_sync(d.q, h_inc.data(), dY_inc.data(), y_backing);
    download_sync(d.q, h_cand.data(), dY_cand.data(), y_backing);

    const MatCheck mc_m1 = verify_matrix_with_canaries(h_m1, h_cand, M, rks::MAX_M, rows, ldy);
    const MatCheck mc_inc = verify_matrix_with_canaries(h_inc, h_cand, M, rks::MAX_M, rows, ldy);
    ++checks;
    if (!mc_m1.ok() || !mc_inc.ok()) {
        ++failures;
        std::fprintf(stderr,
                     "FAIL RKS arm=%d M=%d rows=%d cols=%d nz=%d vs_m1=(%d,%d,%d,%d,%d) vs_inc=(%d,%d,%d,%d,%d)\n",
                     static_cast<int>(arm), M, rows, cols, (int)neg_zero,
                     mc_m1.live_diffs, mc_m1.live_poison, mc_m1.pad_errs, mc_m1.inactive_errs, mc_m1.tail_canary_errs,
                     mc_inc.live_diffs, mc_inc.live_poison, mc_inc.pad_errs, mc_inc.inactive_errs, mc_inc.tail_canary_errs);
    }
    digest = fnv1a_u64(h_cand.data(), y_live * sizeof(float), digest);
}

// Directed GPU FMA vs INK_NO_FMA check: -(1+2^-7)*1 + (1+2^-7)*(1+2^-20)
// -> MUST be 2^-20 in INK_NO_FMA and 2^-20 + 2^-27 in FMA!
void run_exact_directed_fma(Device &d, rks::Arm arm, int &checks, int &failures) {
    constexpr int ROWS = 32, COLS = 64, M = 4;
    std::vector<uint8_t> hW((size_t)ROWS * COLS * 2u, 0u);
    std::vector<float> hX((size_t)M * COLS, 0.0f);
    const float a = 1.0f + std::ldexp(1.0f, -7);
    const uint16_t neg_h = f32_hi16_trunc(-a), pos_h = f32_hi16_trunc(a);
    for (int r = 0; r < ROWS; ++r) {
        std::memcpy(hW.data() + ((size_t)r * COLS + 0u) * 2u, &neg_h, 2u);
        std::memcpy(hW.data() + ((size_t)r * COLS + 1u) * 2u, &pos_h, 2u);
    }
    for (int m = 0; m < M; ++m) {
        hX[(size_t)m * COLS + 0u] = 1.0f;
        hX[(size_t)m * COLS + 1u] = 1.0f + std::ldexp(1.0f, -20);
    }

    DevBuf<uint8_t> dW(d, hW.size());
    DevBuf<float> dX(d, hX.size()), dY(d, (size_t)M * ROWS + CANARY_F32);
    upload_chunked(d.q, dW.data(), hW.data(), hW.size());
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    poison_dev_f32(d.q, dY.data(), dY.count);

    rks::Spec sp{dW.data(), dW.bytes(), dX.data(), hX.size(), COLS, dY.data(), (size_t)M * ROWS, ROWS, ROWS, COLS, M};
    rks::launch(d.q, rks::RouterKSplitPlan::make(sp, arm));
    d.q.wait_and_throw();

    std::vector<float> hY(dY.count);
    download_sync(d.q, hY.data(), dY.data(), dY.count);
    const uint32_t exp_bits =
#ifdef INK_NO_FMA
        std::bit_cast<uint32_t>(std::ldexp(1.0f, -20));
#else
        std::bit_cast<uint32_t>(std::ldexp(1.0f, -20) + std::ldexp(1.0f, -27));
#endif
    int diffs = 0, cerr = 0;
    for (size_t i = 0; i < (size_t)M * ROWS; ++i) diffs += (std::bit_cast<uint32_t>(hY[i]) != exp_bits);
    for (size_t i = (size_t)M * ROWS; i < hY.size(); ++i) cerr += (std::bit_cast<uint32_t>(hY[i]) != POISON_F32);
    ++checks;
    if (diffs || cerr) {
        ++failures;
        std::fprintf(stderr, "FAIL RKS_DIRECTED_FMA arm=%d got=0x%08x exp=0x%08x diffs=%d canary=%d\n",
                     static_cast<int>(arm), std::bit_cast<uint32_t>(hY[0]), exp_bits, diffs, cerr);
    }
}

int cold_bank_count(int base_nbanks, size_t bank_bytes) {
    const int need = (int)((MIN_COLD_BYTES + bank_bytes - 1u) / bank_bytes);
    return std::max(std::max(1, base_nbanks), need);
}

void bench_router_m(Device &d, int M, int nbanks, int rounds) {
    const size_t bank_bytes = (size_t)R_ROWS * (size_t)R_COLS * 2u; // 589,824 B
    const int nbanks_row = cold_bank_count(nbanks, bank_bytes);

    std::mt19937 rng(0x51D100u + (uint32_t)M);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hX((size_t)M * R_COLS);
    for (float &v : hX) v = dist(rng);

    DevBuf<float> dX(d, hX.size()), dY(d, (size_t)M * R_ROWS);
    DevBuf<float> dX_lane(d, (M == 1) ? xlane_floats(R_COLS) : 0u);
    upload_chunked(d.q, dX.data(), hX.data(), hX.size());
    if (M == 1) {
        std::vector<float> hX_lane;
        pack_xlane_host(hX.data(), R_COLS, hX_lane);
        upload_chunked(d.q, dX_lane.data(), hX_lane.data(), hX_lane.size());
    }

    Tensor t = make_f32_tensor(R_ROWS, R_COLS);
    std::vector<DevBuf<uint8_t>> banks;
    std::vector<WView> wvs;
    std::vector<rks::RouterKSplitPlan> pl4, pl5;
    banks.reserve((size_t)nbanks_row);

    for (int b = 0; b < nbanks_row; ++b) {
        std::vector<uint8_t> hW;
        fill_f32h(hW, R_ROWS, R_COLS, 0xA000u + (uint32_t)b);
        banks.emplace_back(d, hW.size());
        upload_chunked(d.q, banks.back().data(), hW.data(), hW.size());
        wvs.push_back(WView{&t, banks.back().data(), (size_t)R_COLS * 2u, K_F32H});
        rks::Spec sp{banks.back().data(), bank_bytes, dX.data(), hX.size(), R_COLS,
                     dY.data(), (size_t)M * R_ROWS, R_ROWS, R_ROWS, R_COLS, M};
        pl4.push_back(rks::RouterKSplitPlan::make(sp, rks::Arm::KSPLIT4));
        pl5.push_back(rks::RouterKSplitPlan::make(sp, rks::Arm::KSPLIT5));
    }

    const size_t step_bytes = bank_bytes * (size_t)LAYERS_48;
    const double rot_mb = ((double)nbanks_row * (double)bank_bytes) / (1024.0 * 1024.0);
    const char *warm_tag = ((size_t)nbanks_row * bank_bytes < MIN_COLD_BYTES) ? " [WARM_BANKS]" : "";

    auto run_pair = [&](const char *arm_lbl, const std::vector<rks::RouterKSplitPlan> &pls) {
        size_t cursor = 0;
        auto run_inc = [&]() {
            const double t0 = now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                launch_incumbent_router(d.q, wvs[(cursor++) % (size_t)nbanks_row], dX.data(), dX_lane.data(),
                                        R_COLS, dY.data(), R_ROWS, M);
            d.q.wait_and_throw();
            return (now_s() - t0) * 1e3;
        };
        auto run_cand = [&]() {
            const double t0 = now_s();
            for (int l = 0; l < LAYERS_48; ++l)
                rks::launch(d.q, pls[(cursor++) % (size_t)nbanks_row]);
            d.q.wait_and_throw();
            return (now_s() - t0) * 1e3;
        };
        (void)run_inc();
        (void)run_cand();
        std::vector<double> va, vb, vd;
        int wins = 0;
        for (int r = 0; r < rounds; ++r) {
            const double a1 = run_inc(), b1 = run_cand(), b2 = run_cand(), a2 = run_inc();
            const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
            va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
            if (mb < ma) ++wins;
        }
        const double med_a = median_val(va), med_b = median_val(vb), med_d = median_val(vd);
        const double gbs_a = (step_bytes / 1e9) / (med_a / 1e3);
        const double gbs_b = (step_bytes / 1e9) / (med_b / 1e3);
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "Router M=%d 128x2304 [%s]", M, arm_lbl);
        std::printf("%-30s | %2dx(%4.0fM) | %7.3f ms (%5.1f GB/s) | %7.3f ms (%5.1f GB/s) | %+7.3f ms | %2d/%-2d%s\n",
                    lbl, nbanks_row, rot_mb, med_a, gbs_a, med_b, gbs_b, med_d, wins, rounds, warm_tag);
    };

    run_pair("KSPLIT4", pl4);
    run_pair("KSPLIT5", pl5);
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_router_m8 [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);
        const int nbanks = env_strict_int("BENCH_BANKS", 86, 1, 256);

        Device d(card);
        std::printf("[bench_router_m8] card=%d (%s) mode=%s min_banks=%d rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    nbanks, rounds);

        // ---- Stage 1: Strict Fail-Hard 0-Spill Verification across M = 1..8 ------------------------------------
        int spill_fails = 0;
        auto check_spill = [&](const std::optional<size_t> &sp, const char *name) {
            if (!sp.has_value() || *sp != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "SPILL_FAIL: %s (spill=%s)\n", name,
                             sp.has_value() ? std::to_string(*sp).c_str() : "UNSUPPORTED/ERR");
            }
        };
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<1>>(d, "RouterKSplitKernel<1>"), "RouterKSplitKernel<1>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<2>>(d, "RouterKSplitKernel<2>"), "RouterKSplitKernel<2>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<3>>(d, "RouterKSplitKernel<3>"), "RouterKSplitKernel<3>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<4>>(d, "RouterKSplitKernel<4>"), "RouterKSplitKernel<4>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<5>>(d, "RouterKSplitKernel<5>"), "RouterKSplitKernel<5>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<6>>(d, "RouterKSplitKernel<6>"), "RouterKSplitKernel<6>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<7>>(d, "RouterKSplitKernel<7>"), "RouterKSplitKernel<7>");
        check_spill(query_kernel_spill<rks::RouterKSplitKernel<8>>(d, "RouterKSplitKernel<8>"), "RouterKSplitKernel<8>");

        if (spill_fails != 0) {
            std::fprintf(stderr, "ABORT: %d candidate kernels failed strict 0-spill gate!\n", spill_fails);
            return 2;
        }
        std::printf("SPILL_GATE: PASS (all 8 RouterKSplitKernel<1..8> kernels 0 B spill)\n");

        // ---- Stage 2: Full GPU 0-ULP Bit-Exactness vs M=1 Gemv1R & Incumbent Multi-Token Dispatch --------------
        if (run_exact) {
            int checks = 0, failures = 0;
            uint64_t digest = 14695981039346656037ull;

            for (int M = 1; M <= rks::MAX_M; ++M) {
                run_exact_case(d, R_ROWS, R_COLS, R_COLS + 16, R_ROWS + 16, M, rks::Arm::KSPLIT4, false,
                               100u + (uint32_t)M, checks, failures, digest);
                run_exact_case(d, R_ROWS, R_COLS, R_COLS, R_ROWS, M, rks::Arm::KSPLIT5, false,
                               200u + (uint32_t)M, checks, failures, digest);
            }
            // Signed-zero + edge widths (64, 512, 1024, 4096) + odd row count (17) + directed FMA/NO_FMA
            run_exact_case(d, R_ROWS, R_COLS, R_COLS, R_ROWS, 8, rks::Arm::KSPLIT4, true, 300, checks, failures, digest);
            run_exact_case(d, R_ROWS, R_COLS, R_COLS, R_ROWS, 8, rks::Arm::KSPLIT5, true, 301, checks, failures, digest);
            for (int cols : {64, 512, 1024, 4096}) {
                run_exact_case(d, 17, cols, cols + 8, 24, 8, rks::Arm::KSPLIT4, false, 400u + (uint32_t)cols, checks, failures, digest);
                run_exact_case(d, 17, cols, cols, 17, 5, rks::Arm::KSPLIT5, false, 500u + (uint32_t)cols, checks, failures, digest);
            }
            run_exact_directed_fma(d, rks::Arm::KSPLIT4, checks, failures);
            run_exact_directed_fma(d, rks::Arm::KSPLIT5, checks, failures);

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, (unsigned long long)digest);
            if (failures != 0) return 3;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\n");
            std::printf("WARNING: UNCHECKED_EXACTNESS (BENCH_EXACT=0; timings below are NOT exactness-verified in this run!)\n");
        }

        // ---- Stage 3: 16-Round Cold-Bank Paired ABBA Microbenchmark (48L-scaled ms/step) -----------------------
        if (run_speed) {
            std::printf("\n%-30s | %-10s | %-21s | %-21s | %-10s | %s\n",
                        "Scenario (48L-scaled)", "ColdBanks", "Incumbent", "Candidate", "MedDelta", "Wins");
            std::printf("-------------------------------+------------+-----------------------+-----------------------+------------+------\n");
            for (int M : {1, 2, 4, 5, 6, 7, 8}) bench_router_m(d, M, nbanks, rounds);
        } else {
            std::printf("SPEED: SKIPPED (BENCH_SPEED=0)\n");
        }

        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_router_m8 error: %s\n", e.what());
        return 1;
    }
}
