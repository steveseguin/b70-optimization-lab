// bench_out_q6_m28.cpp: Tier-1 GPU fail-hard 0-spill/0-private verification, 0-ULP exactness vs incumbent GemvMultiM,
// and 16-round large-footprint streaming-weight paired ABBA microbenchmark for Win #51B + Win #52A
// (src/out_q6_m28.hpp: OutQ6StreamK<M>, OutQ6SlmK<M>, & OutQ6StreamR4K<M>).
//
// Build (ALWAYS use scripts/build.sh so GemvMultiM compiles with ink_run's exact -O2 -fp-model=precise flags):
//   scripts/build.sh bench_out_q6_m28
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -O2 -Isrc -Wall -Wextra -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_out_q6_m28.cpp
//   icpx -fsycl -std=c++20 -O2 -Isrc -Wall -Wextra -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_out_q6_m28.cpp
//
// Usage (after AOT build):
//   bench_out_q6_m28 [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16

#include "../src/out_q6_m28.hpp"
#include "../src/multi.hpp"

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
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int COLS = 2304;
constexpr int ROWS_FULL = 201024; // 1xB70 vocab_padded -> 382.75 MB K_Q6_KP (20.28x 18 MiB L2)
constexpr int ROWS_197K = 197120; // exactness coverage: full-scale 197,120 rows
constexpr int ROWS_TP2 = 100512;  // 2xB70 TP=2 shard -> 191.37 MB
constexpr int ROWS_98K = 98560;   // exactness coverage: TP=2 scale 98,560 rows
constexpr int ROWS_TP4 = 50256;   // 4xB70 TP=4 shard -> 95.69 MB
constexpr int ROWS_TAIL = 49290;  // odd non-multiple-of-16 / non-multiple-of-32 tail test
constexpr int ROWS_49K = 49280;   // exactness coverage: TP=4 scale 49,280 rows
constexpr int AUX_MAX_ROWS = 31;  // multi-width & exceptional-IEEE exactness row count
constexpr int AUX_MAX_COLS = 4096;
constexpr size_t Y_TAIL_GUARD = 256u; // trailing canary floats past M_MAX * ldy
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u; // <= 32 MiB safe chunked upload
constexpr uint32_t CANARY_F32 = 0x7fc0deadU;

struct QueueDrainGuard {
    sycl::queue &q;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait();
        } catch (...) {
        }
    }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9')
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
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
    QueueDrainGuard drain{q};
    q.memcpy(dst, src, count * sizeof(T));
    q.wait_and_throw();
}

struct KernelMem {
    size_t priv = 0;
    size_t spill = 0;
};

template <class KN>
std::optional<KernelMem> query_kernel_mem(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        bool nargs_ok = false;
        try {
            nargs = k.get_info<sycl::info::kernel::num_args>();
            nargs_ok = true;
        } catch (...) {
        }
        size_t priv = 0;
        bool priv_ok = false;
        try {
            priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
            priv_ok = true;
        } catch (...) {
        }
        const bool spill_supported = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
        if (!priv_ok || !spill_supported) {
            std::printf("R. %-26s args=%s  private=%s  spill=%s\n",
                        label,
                        nargs_ok ? std::to_string(nargs).c_str() : "UNAVAIL",
                        priv_ok ? (std::to_string(priv) + " B").c_str() : "UNAVAIL",
                        spill_supported ? "QUERY_SKIPPED" : "UNSUPPORTED");
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-26s args=%s  private=%4zu B  spill=%zu B\n",
                    label, nargs_ok ? std::to_string(nargs).c_str() : "UNAVAIL", priv, spill);
        return KernelMem{priv, spill};
    } catch (const std::exception &e) {
        std::printf("R. %-26s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

template <int M>
bool check_spills_m(Device &d) {
    char lbl_s[64], lbl_l[64], lbl_r4[64];
    std::snprintf(lbl_s, sizeof(lbl_s), "OutQ6StreamK<M=%d>", M);
    std::snprintf(lbl_l, sizeof(lbl_l), "OutQ6SlmK<M=%d>", M);
    std::snprintf(lbl_r4, sizeof(lbl_r4), "OutQ6StreamR4K<M=%d>", M);
    const auto sp_s = query_kernel_mem<oq6::OutQ6StreamK<M>>(d, lbl_s);
    const auto sp_l = query_kernel_mem<oq6::OutQ6SlmK<M>>(d, lbl_l);
    const auto sp_r4 = query_kernel_mem<oq6::OutQ6StreamR4K<M>>(d, lbl_r4);
    return sp_s.has_value() && sp_s->spill == 0u &&
           sp_l.has_value() && sp_l->spill == 0u &&
           sp_r4.has_value() && sp_r4->spill == 0u && sp_r4->priv == 0u;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_out_q6_m28 [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);

        Device d(card);
        std::printf("[bench_out_q6_m28] card=%d (%s) mode=%s rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds);

        // 1. Fail-hard 0-spill verification across ALL M=2..8 specializations of ALL 3 arms (+ 0 B private on R4_STREAM_256)!
        bool spills_ok = true;
        spills_ok = check_spills_m<2>(d) && spills_ok;
        spills_ok = check_spills_m<3>(d) && spills_ok;
        spills_ok = check_spills_m<4>(d) && spills_ok;
        spills_ok = check_spills_m<5>(d) && spills_ok;
        spills_ok = check_spills_m<6>(d) && spills_ok;
        spills_ok = check_spills_m<7>(d) && spills_ok;
        spills_ok = check_spills_m<8>(d) && spills_ok;
        (void)query_kernel_mem<GemvMultiM<2, true, true>>(d, "GemvMultiM<2,XL,BIG>");
        (void)query_kernel_mem<GemvMultiM<8, true, true>>(d, "GemvMultiM<8,XL,BIG>");
        (void)query_kernel_mem<GemvMultiM<8, true, false>>(d, "GemvMultiM<8,XL,DEF>");
        if (!spills_ok) {
            std::fprintf(stderr, "FAIL: non-zero or unverified spill/private memory in OutQ6KM specializations\n");
            return 1;
        }

        // 2. Free-VRAM preflight check BEFORE allocating ~396 MiB device buffers (Finding #5)
        const size_t rb = oq6::q6kp_min_rb(COLS);         // 1,904 B
        const size_t lx = oq6::xlane_floats_exact(COLS);  // 2,560 floats
        const size_t w_tot_bytes = static_cast<size_t>(ROWS_FULL) * rb;
        const size_t x_tot_floats = static_cast<size_t>(oq6::M_MAX) * lx;
        const int ldy_max = ROWS_FULL + 128;
        const size_t y_tot_floats = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy_max) + Y_TAIL_GUARD;
        const size_t aux_w_bytes = static_cast<size_t>(AUX_MAX_ROWS) * oq6::q6kp_min_rb(AUX_MAX_COLS);
        const size_t aux_x_floats = static_cast<size_t>(oq6::M_MAX) * oq6::xlane_floats_exact(AUX_MAX_COLS);
        const size_t alloc_need_bytes = w_tot_bytes +
                                        (x_tot_floats + 2u * y_tot_floats + aux_x_floats) * sizeof(float) +
                                        aux_w_bytes;
        const size_t preflight_need_bytes = alloc_need_bytes + (256ull << 20); // +256 MiB safety headroom
        {
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes)) {
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            }
            std::printf("[bench_out_q6_m28] vram_preflight: free=%zu MiB need_with_headroom=%zu MiB\n",
                        free_bytes >> 20, preflight_need_bytes >> 20);
            if (free_bytes < preflight_need_bytes) {
                throw std::runtime_error("insufficient free VRAM: free=" + std::to_string(free_bytes >> 20) +
                                         " MiB < required=" + std::to_string(preflight_need_bytes >> 20) + " MiB");
            }
        }

        // Allocate one full 201,024-row (382.75 MB) K_Q6_KP weight buffer (20.28x 18 MiB L2) + tiny aux buffers (< 256 KiB)
        uint8_t *dW = d.alloc_aligned<uint8_t>(64, w_tot_bytes);
        uint8_t *dW_aux = d.alloc_aligned<uint8_t>(64, aux_w_bytes);
        {
            // Fill in <= 16K-row chunks (~30 MiB) so peak host RAM stays tiny
            constexpr int CHUNK_ROWS = 16384;
            std::vector<uint8_t> hchunk(static_cast<size_t>(CHUNK_ROWS) * rb);
            std::mt19937_64 rng(0x51B2026ull);
            const uint16_t scales[8] = {0x2c00u, 0x3000u, 0x3400u, 0xbc00u, 0x3555u, 0xb123u, 0x2800u, 0x3200u};
            const int nsb = COLS / 256;
            for (int r0 = 0; r0 < ROWS_FULL; r0 += CHUNK_ROWS) {
                const int nr = std::min(CHUNK_ROWS, ROWS_FULL - r0);
                for (int r = 0; r < nr; ++r) {
                    uint8_t *row = hchunk.data() + static_cast<size_t>(r) * rb;
                    uint64_t *w64 = reinterpret_cast<uint64_t *>(row);
                    const size_t n64 = rb / 8u;
                    for (size_t i = 0; i < n64; ++i) w64[i] = rng();
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint16_t sc = scales[(rng() + static_cast<uint64_t>(r0 + r + sb)) & 7u];
                        uint8_t *dp = row + COLS / 2 + COLS / 4 + COLS / 16 + 2 * sb;
                        dp[0] = static_cast<uint8_t>(sc & 0xFFu);
                        dp[1] = static_cast<uint8_t>(sc >> 8);
                    }
                }
                upload_chunked(d.q, dW + static_cast<size_t>(r0) * rb, hchunk.data(), static_cast<size_t>(nr) * rb);
            }
        }

        // xlane-ordered inputs [8][lx] and output buffers [8][ROWS_FULL + 64] + Y_TAIL_GUARD trailing canaries
        float *dX = d.alloc_aligned<float>(64, x_tot_floats);
        float *dX_aux = d.alloc_aligned<float>(64, aux_x_floats);
        float *dY_ref = d.alloc_aligned<float>(64, y_tot_floats);
        float *dY_got = d.alloc_aligned<float>(64, y_tot_floats);
        {
            // Poison unwritten finl padding lanes (j*16 + ln >= nc) with NaN (0x7fc0dead) to prove no kernel reads them!
            std::vector<float> hX(x_tot_floats, std::bit_cast<float>(CANARY_F32));
            std::mt19937_64 rng(0x51B999ull);
            std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
            for (int m = 0; m < oq6::M_MAX; ++m) {
                for (int i = 0; i < COLS; ++i) {
                    hX[static_cast<size_t>(m) * lx + xlane_at(i)] = dist(rng);
                }
            }
            upload_chunked(d.q, dX, hX.data(), hX.size());
        }

        // Exact production w:output incumbent path (src/engine.hpp:6827: gemv_multi_m(..., xl=true, sgw=1, big=true))
        auto make_incumbent_job = [&](const uint8_t *wptr, size_t w_rb, int cols, int rows,
                                      const float *xptr, int lx_w, float *yout, int ldy) {
            Tensor td{};
            td.type = G_Q6_K;
            td.n_dims = 2;
            td.ne = {cols, rows, 1, 1};
            td.bytes = static_cast<uint64_t>(rows) * td.row_bytes();
            WView vw{&td, wptr, w_rb, K_Q6_KP};
            MultiJobs mj{};
            multi_add(mj, vw, xptr, yout, 2 /* mm_out_r */, lx_w, ldy);
            return mj;
        };

        // 3. Full GPU 0-ULP bit-exactness across bounded finite (cols=2304 + non-2304 widths {1536, 3072, 4096},
        //    full-scale rows {31, 49280, 98560, 197120}) AND disjoint exceptional IEEE (+Inf/-Inf/subnormal/zero/qNaN)
        //    fixtures, with both per-fixture inactive-vector + 256-float guards AND allocation-end 256-float guards!
        if (run_exact) {
            int checks = 0, fails = 0;
            uint64_t digest = 14695981039346656037ull;

            // Initialize allocation-end guard slice [M_MAX * ldy_max .. y_tot_floats) on both dY_ref & dY_got.
            const size_t alloc_guard_off = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy_max);
            std::vector<float> hEndGuard(Y_TAIL_GUARD, std::bit_cast<float>(CANARY_F32));
            upload_chunked(d.q, dY_ref + alloc_guard_off, hEndGuard.data(), Y_TAIL_GUARD);
            upload_chunked(d.q, dY_got + alloc_guard_off, hEndGuard.data(), Y_TAIL_GUARD);

            auto run_exact_fixture = [&](const char *tag, const uint8_t *wptr, size_t w_rb, int cols, int rows,
                                         const float *xptr, int lx_w, size_t x_cap_f, bool check_finite,
                                         const std::vector<oq6::Arm> &arms, bool mix_digest) {
                constexpr uint32_t CANARY_REF_F32 = 0x7fc0beefU; // distinct sentinel on dY_ref so skipped qNaN writes never match
                const int ldy = rows + 37; // non-aligned padded stride with trailing canaries
                const size_t guard_nf = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy) + Y_TAIL_GUARD;
                if (guard_nf > alloc_guard_off) {
                    throw std::runtime_error("fixture guard_nf overlaps allocation-end guard");
                }
                std::vector<float> hCanaryRef(guard_nf, std::bit_cast<float>(CANARY_REF_F32));
                std::vector<float> hCanaryGot(guard_nf, std::bit_cast<float>(CANARY_F32));
                std::vector<float> hRef(guard_nf), hGot(guard_nf);
                const MultiJobs mj_ref = make_incumbent_job(wptr, w_rb, cols, rows, xptr, lx_w, dY_ref, ldy);

                for (int M = oq6::M_MIN; M <= oq6::M_MAX; ++M) {
                    const size_t active_nf = static_cast<size_t>(M) * static_cast<size_t>(ldy);
                    upload_chunked(d.q, dY_ref, hCanaryRef.data(), guard_nf);
                    gemv_multi_m(d.q, mj_ref, M, true /* xl */, 1 /* sgw */, true /* big */);
                    d.q.wait_and_throw();
                    download_sync(d.q, hRef.data(), dY_ref, guard_nf);

                    for (auto arm : arms) {
                        upload_chunked(d.q, dY_got, hCanaryGot.data(), guard_nf);
                        oq6::Spec sp{wptr, w_rb, static_cast<size_t>(rows) * w_rb,
                                     xptr, lx_w, x_cap_f,
                                     dY_got, ldy, active_nf, rows, cols, M, arm};
                        const oq6::OutQ6Plan plan = oq6::OutQ6Plan::make(sp);
                        if (arm == oq6::Arm::R2_STREAM) oq6::launch_arm<oq6::Arm::R2_STREAM>(d.q, plan);
                        else if (arm == oq6::Arm::R2_SLM) oq6::launch_arm<oq6::Arm::R2_SLM>(d.q, plan);
                        else oq6::launch_arm<oq6::Arm::R4_STREAM_256>(d.q, plan);
                        d.q.wait_and_throw();
                        download_sync(d.q, hGot.data(), dY_got, guard_nf);

                        int diffs = 0, canary_err = 0, poison_err = 0, nonfinite_err = 0, cat_err = 0;
                        int saw_pos_inf = 0, saw_neg_inf = 0, saw_subnorm = 0, saw_zero = 0, saw_nan = 0;
                        for (int m = 0; m < M; ++m) {
                            for (int r = 0; r < ldy; ++r) {
                                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                                const uint32_t br = std::bit_cast<uint32_t>(hRef[idx]);
                                const uint32_t bg = std::bit_cast<uint32_t>(hGot[idx]);
                                if (r < rows) {
                                    diffs += (br != bg);
                                    poison_err += (bg == CANARY_F32 || br == CANARY_REF_F32);
                                    if (check_finite) {
                                        nonfinite_err += (!std::isfinite(hGot[idx]) || !std::isfinite(hRef[idx]));
                                    } else if (m < 7) {
                                        const float g = hGot[idx];
                                        if (r <= 5) {
                                            if (std::isinf(g) && g > 0.0f) ++saw_pos_inf; else ++cat_err;
                                        } else if (r <= 11) {
                                            if (std::isinf(g) && g < 0.0f) ++saw_neg_inf; else ++cat_err;
                                        } else if (r <= 17) {
                                            if (m == 1) {
                                                if (std::fpclassify(g) == FP_SUBNORMAL && g > 0.0f) ++saw_subnorm; else ++cat_err;
                                            } else {
                                                if (!std::isfinite(g) || g <= 0.0f) ++cat_err;
                                            }
                                        } else if (r <= 23) {
                                            if (g == 0.0f && std::isfinite(g)) ++saw_zero; else ++cat_err;
                                        } else {
                                            if (std::isnan(g)) ++saw_nan; else ++cat_err;
                                        }
                                    }
                                } else {
                                    canary_err += (bg != CANARY_F32 || br != CANARY_REF_F32);
                                }
                            }
                        }
                        // Verify all inactive batch vectors [M..7] and trailing 256-float guard past 8*ldy stay untouched on BOTH buffers!
                        for (size_t idx = active_nf; idx < guard_nf; ++idx) {
                            canary_err += (std::bit_cast<uint32_t>(hGot[idx]) != CANARY_F32);
                            canary_err += (std::bit_cast<uint32_t>(hRef[idx]) != CANARY_REF_F32);
                        }
                        ++checks;
                        const bool exc_ok = check_finite ||
                                            (cat_err == 0 && saw_pos_inf > 0 && saw_neg_inf > 0 &&
                                             saw_subnorm > 0 && saw_zero > 0 && saw_nan > 0);
                        if (diffs != 0 || canary_err != 0 || poison_err != 0 || nonfinite_err != 0 || !exc_ok) {
                            ++fails;
                            std::fprintf(stderr,
                                         "FAIL EXACT [%s] cols=%d rows=%d M=%d arm=%d diffs=%d canary=%d poison=%d nonfin=%d cat=%d "
                                         "(+inf=%d -inf=%d sub=%d zero=%d nan=%d)\n",
                                         tag, cols, rows, M, static_cast<int>(arm),
                                         diffs, canary_err, poison_err, nonfinite_err, cat_err,
                                         saw_pos_inf, saw_neg_inf, saw_subnorm, saw_zero, saw_nan);
                        }
                        if (mix_digest && arm == oq6::Arm::R4_STREAM_256) {
                            digest = fnv1a_u64(hGot.data(), active_nf * sizeof(float), digest);
                        }
                    }
                }
            };

            const std::vector<oq6::Arm> all_arms = {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256};
            const std::vector<oq6::Arm> stream_arms = {oq6::Arm::R2_STREAM, oq6::Arm::R4_STREAM_256};

            // 3a. Bounded finite cols=2304 across small/R4-boundary/WG-boundary/odd/TP4/tail row counts (all 3 arms)
            for (int rows : {1, 3, 4, 5, 7, 8, 9, 15, 17, 31, 32, 33, 100, ROWS_49K, ROWS_TAIL, ROWS_TP4}) {
                run_exact_fixture("finite_2304", dW, rb, COLS, rows, dX, static_cast<int>(lx), x_tot_floats,
                                  true, all_arms, rows == ROWS_TAIL);
            }
            // 3b. Bounded finite cols=2304 at full-scale 98,560, 197,120 & 201,024 rows (reusing dW directly -> 0 B extra VRAM)
            for (int rows : {ROWS_98K, ROWS_197K, ROWS_FULL}) {
                run_exact_fixture("finite_full", dW, rb, COLS, rows, dX, static_cast<int>(lx), x_tot_floats,
                                  true, stream_arms, false);
            }
            // 3c. Bounded finite non-2304 widths {1536, 3072, 4096} at odd rows=31 (R2_STREAM & R4_STREAM_256 vs incumbent)
            for (int cols_w : {1536, 3072, 4096}) {
                const size_t rb_w = oq6::q6kp_min_rb(cols_w);
                const size_t lx_w = oq6::xlane_floats_exact(cols_w);
                const int rows_w = AUX_MAX_ROWS;
                std::vector<uint8_t> hW_w(static_cast<size_t>(rows_w) * rb_w);
                std::mt19937_64 rng_w(0x52A000ull + static_cast<uint64_t>(cols_w));
                const uint16_t scales[8] = {0x2c00u, 0x3000u, 0x3400u, 0xbc00u, 0x3555u, 0xb123u, 0x2800u, 0x3200u};
                const int nsb_w = cols_w / 256;
                for (int r = 0; r < rows_w; ++r) {
                    uint8_t *row = hW_w.data() + static_cast<size_t>(r) * rb_w;
                    for (size_t i = 0; i < rb_w; ++i) row[i] = static_cast<uint8_t>(rng_w() & 0xFFu);
                    for (int sb = 0; sb < nsb_w; ++sb) {
                        const uint16_t sc = scales[(rng_w() + static_cast<uint64_t>(r + sb)) & 7u];
                        uint8_t *dp = row + cols_w / 2 + cols_w / 4 + cols_w / 16 + 2 * sb;
                        dp[0] = static_cast<uint8_t>(sc & 0xFFu);
                        dp[1] = static_cast<uint8_t>(sc >> 8);
                    }
                }
                upload_chunked(d.q, dW_aux, hW_w.data(), hW_w.size());

                std::vector<float> hX_w(static_cast<size_t>(oq6::M_MAX) * lx_w, std::bit_cast<float>(CANARY_F32));
                std::uniform_real_distribution<float> dist_w(-1.25f, 1.25f);
                for (int m = 0; m < oq6::M_MAX; ++m) {
                    for (int i = 0; i < cols_w; ++i) {
                        hX_w[static_cast<size_t>(m) * lx_w + xlane_at(i)] = dist_w(rng_w);
                    }
                }
                upload_chunked(d.q, dX_aux, hX_w.data(), hX_w.size());
                run_exact_fixture("finite_multiw", dW_aux, rb_w, cols_w, rows_w,
                                  dX_aux, static_cast<int>(lx_w), hX_w.size(), true, stream_arms, false);
            }
            // 3d. Disjoint exceptional IEEE rows so qNaN NEVER masks +Inf / -Inf / FP32 subnormal / zero:
            //   rows 0..5: +Inf, 6..11: -Inf, 12..17: FP32 subnormal (m=1), 18..23: zero (-0.0f scale), 24..30: qNaN;
            //   m=7 (active at M=8) also injects +Inf, subnormal, -0.0f, and qNaN directly into x.
            {
                const int rows_e = AUX_MAX_ROWS;
                std::vector<uint8_t> hW_e(static_cast<size_t>(rows_e) * rb, 0u);
                const int nsb = COLS / 256;
                for (int r = 0; r < rows_e; ++r) {
                    uint8_t *row = hW_e.data() + static_cast<size_t>(r) * rb;
                    const bool zero_row = (r >= 18 && r <= 23);
                    std::memset(row, zero_row ? 0x00 : 0x11, static_cast<size_t>(COLS / 2));
                    std::memset(row + COLS / 2, 0xAA, static_cast<size_t>(COLS / 4));
                    std::memset(row + COLS / 2 + COLS / 4, 1, static_cast<size_t>(COLS / 16));
                    for (int sb = 0; sb < nsb; ++sb) {
                        uint16_t sc = 0x3400u;
                        if (r <= 5) sc = (sb == 0) ? 0x7C00u : 0x3400u;       // +Inf
                        else if (r <= 11) sc = (sb == 0) ? 0xFC00u : 0xB400u; // -Inf
                        else if (r <= 17) sc = (sb == 0) ? 0x0001u : 0x0000u; // FP16 subnormal (2^-24)
                        else if (r <= 23) sc = 0x8000u;                       // -0.0f
                        else sc = (sb == 0) ? 0x7E00u : 0x3400u;              // qNaN
                        uint8_t *dp = row + COLS / 2 + COLS / 4 + COLS / 16 + 2 * sb;
                        dp[0] = static_cast<uint8_t>(sc & 0xFFu);
                        dp[1] = static_cast<uint8_t>(sc >> 8);
                    }
                }
                upload_chunked(d.q, dW_aux, hW_e.data(), hW_e.size());

                std::vector<float> hX_e(x_tot_floats, std::bit_cast<float>(CANARY_F32));
                for (int m = 0; m < oq6::M_MAX; ++m) {
                    for (int i = 0; i < COLS; ++i) {
                        float v = 0.25f + 0.01f * static_cast<float>((m + i) % 13);
                        if (m == 1) v = (i < 256) ? 1.0e-35f : 0.0f;
                        else if (m == 2 && i >= 256) v = -0.0f;
                        else if (m == 7) {
                            if (i == 0) v = std::numeric_limits<float>::infinity();
                            else if (i == 32) v = 1.40129846e-45f;
                            else if (i == 64) v = -0.0f;
                            else if (i == 256) v = std::bit_cast<float>(0x7FC01234u);
                        }
                        hX_e[static_cast<size_t>(m) * lx + xlane_at(i)] = v;
                    }
                }
                upload_chunked(d.q, dX_aux, hX_e.data(), hX_e.size());
                run_exact_fixture("ieee_exc", dW_aux, rb, COLS, rows_e,
                                  dX_aux, static_cast<int>(lx), hX_e.size(), false, all_arms, false);
            }

            // Verify allocation-end 256-float guard slice [M_MAX * ldy_max .. y_tot_floats) on both dY_ref & dY_got!
            {
                std::vector<float> hEndRef(Y_TAIL_GUARD), hEndGot(Y_TAIL_GUARD);
                download_sync(d.q, hEndRef.data(), dY_ref + alloc_guard_off, Y_TAIL_GUARD);
                download_sync(d.q, hEndGot.data(), dY_got + alloc_guard_off, Y_TAIL_GUARD);
                int end_err = 0;
                for (size_t i = 0; i < Y_TAIL_GUARD; ++i) {
                    end_err += (std::bit_cast<uint32_t>(hEndRef[i]) != CANARY_F32);
                    end_err += (std::bit_cast<uint32_t>(hEndGot[i]) != CANARY_F32);
                }
                ++checks;
                if (end_err != 0) {
                    ++fails;
                    std::fprintf(stderr, "FAIL EXACT [alloc_end_guard] corrupted=%d/%zu\n", end_err, 2u * Y_TAIL_GUARD);
                }
            }

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - fails, checks, fails, (unsigned long long)digest);
            if (fails > 0) return 1;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\nWARNING: UNCHECKED_EXACTNESS\n");
        }

        // 4. Honest 16-round large-footprint streaming-weight paired ABBA microbenchmark across 1xB70, TP=2, TP=4.
        //    Full 201,024-row footprint is 382.75 MB (20.28x BMG G31's 18 MiB L2), so every sweep streams from GDDR6;
        //    TP=2 (2 x 191.37 MB) and TP=4 (4 x 95.69 MB) sweep 4*nshards launches across disjoint shards totaling
        //    382.75 MB (20.28x L2) with identical iters per arm and +1 inter-sample starting-bank rotation.
        if (run_speed) {
            struct Case { const char *name; int rows; int nshards; int M; };
            const std::vector<Case> cases = {
                {"1xB70_M2", ROWS_FULL, 1, 2},
                {"1xB70_M4", ROWS_FULL, 1, 4},
                {"1xB70_M5", ROWS_FULL, 1, 5},
                {"1xB70_M6", ROWS_FULL, 1, 6},
                {"1xB70_M7", ROWS_FULL, 1, 7},
                {"1xB70_M8", ROWS_FULL, 1, 8},
                {"TP2_M4",   ROWS_TP2,  2, 4},
                {"TP2_M6",   ROWS_TP2,  2, 6},
                {"TP2_M8",   ROWS_TP2,  2, 8},
                {"TP4_M4",   ROWS_TP4,  4, 4},
                {"TP4_M6",   ROWS_TP4,  4, 6},
                {"TP4_M8",   ROWS_TP4,  4, 8},
            };

            std::printf("\n=== Paired ABBA Timing (%d rounds, large-footprint streaming-weight 382.75 MB Q6_KP = 20.28x 18 MiB L2; ms/launch & GB/s) ===\n",
                        rounds);
            std::printf("%-10s | %7s %7s %7s %6s %7s | %7s %7s %7s %6s %7s | %7s %7s %7s %7s\n",
                        "Case",
                        "Inc2_ms", "R2S_ms", "d_ms", "GB/s", "Win",
                        "Inc4_ms", "R4S_ms", "d_ms", "GB/s", "Win",
                        "R2_ms", "R4_ms", "R2-R4", "R4Win");

            for (const auto &sc : cases) {
                const int iters = sc.nshards * 4; // 4 full sweeps of 382.75 MB (1.53 GB streamed per sample!)
                const double bytes_one = static_cast<double>(sc.rows) * static_cast<double>(rb);
                // Prebuild per-shard MultiJobs & OutQ6Plans BEFORE the timed loop (zero host allocs inside timer)
                std::vector<MultiJobs> p_inc;
                std::vector<oq6::OutQ6Plan> p_str, p_r4;
                p_inc.reserve(static_cast<size_t>(sc.nshards));
                p_str.reserve(static_cast<size_t>(sc.nshards));
                p_r4.reserve(static_cast<size_t>(sc.nshards));
                for (int sh = 0; sh < sc.nshards; ++sh) {
                    const uint8_t *wp = dW + static_cast<size_t>(sh) * static_cast<size_t>(sc.rows) * rb;
                    p_inc.push_back(make_incumbent_job(wp, rb, COLS, sc.rows, dX, static_cast<int>(lx), dY_ref, sc.rows));
                    oq6::Spec ss{wp, rb, static_cast<size_t>(sc.rows) * rb,
                                 dX, static_cast<int>(lx), x_tot_floats,
                                 dY_got, sc.rows, y_tot_floats, sc.rows, COLS, sc.M, oq6::Arm::R2_STREAM};
                    oq6::Spec sr4 = ss; sr4.arm = oq6::Arm::R4_STREAM_256;
                    p_str.push_back(oq6::OutQ6Plan::make(ss));
                    p_r4.push_back(oq6::OutQ6Plan::make(sr4));
                }

                // Rotate starting bank by +1 across consecutive ABBA samples (iters = nshards * 4 is a multiple of nshards).
                size_t sample_rot = 0;
                const size_t nsh = static_cast<size_t>(sc.nshards);
                auto run_inc = [&]() {
                    const size_t base = (sample_rot++) % nsh;
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        gemv_multi_m(d.q, p_inc[(base + static_cast<size_t>(k)) % nsh], sc.M, true /* xl */, 1 /* sgw */, true /* big */);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };
                auto run_str = [&]() {
                    const size_t base = (sample_rot++) % nsh;
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        oq6::launch_arm<oq6::Arm::R2_STREAM>(d.q, p_str[(base + static_cast<size_t>(k)) % nsh]);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };
                auto run_r4 = [&]() {
                    const size_t base = (sample_rot++) % nsh;
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        oq6::launch_arm<oq6::Arm::R4_STREAM_256>(d.q, p_r4[(base + static_cast<size_t>(k)) % nsh]);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };

                // Warmup
                (void)run_inc(); (void)run_str(); (void)run_r4();

                std::vector<double> vi_s, vs, vd_s, vi_4, v4, vd_4, vr2_h, vr4_h, vd_h;
                int ws = 0, w4 = 0, wh = 0;
                for (int r = 0; r < rounds; ++r) {
                    const double a1 = run_inc(), s1 = run_str(), s2 = run_str(), a2 = run_inc();
                    const double ma = 0.5 * (a1 + a2), ms = 0.5 * (s1 + s2);
                    vi_s.push_back(ma); vs.push_back(ms); vd_s.push_back(ma - ms);
                    if (ms < ma) ++ws;

                    const double b1 = run_inc(), r1 = run_r4(), r2 = run_r4(), b2 = run_inc();
                    const double mb = 0.5 * (b1 + b2), mr4 = 0.5 * (r1 + r2);
                    vi_4.push_back(mb); v4.push_back(mr4); vd_4.push_back(mb - mr4);
                    if (mr4 < mb) ++w4;

                    const double c1 = run_str(), q1 = run_r4(), q2 = run_r4(), c2 = run_str();
                    const double mc = 0.5 * (c1 + c2), mq = 0.5 * (q1 + q2);
                    vr2_h.push_back(mc); vr4_h.push_back(mq); vd_h.push_back(mc - mq);
                    if (mq < mc) ++wh;
                }
                const double mis = median_val(vi_s), ms = median_val(vs), mds = median_val(vd_s);
                const double mi4 = median_val(vi_4), m4 = median_val(v4), md4 = median_val(vd_4);
                const double mr2h = median_val(vr2_h), mr4h = median_val(vr4_h), mdh = median_val(vd_h);
                std::printf("%-10s | %7.3f %7.3f %+7.3f %6.1f %3d/%-3d | %7.3f %7.3f %+7.3f %6.1f %3d/%-3d | %7.3f %7.3f %+7.3f %3d/%-3d\n",
                            sc.name,
                            mis, ms, mds, bytes_one / (ms * 1e6), ws, rounds,
                            mi4, m4, md4, bytes_one / (m4 * 1e6), w4, rounds,
                            mr2h, mr4h, mdh, wh, rounds);
            }
        } else {
            std::printf("SPEED: SKIPPED (BENCH_SPEED=0)\n");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_out_q6_m28 error: %s\n", e.what());
        return 1;
    }
}
