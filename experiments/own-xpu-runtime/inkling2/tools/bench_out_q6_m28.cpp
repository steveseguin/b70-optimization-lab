// bench_out_q6_m28.cpp: Tier-1 GPU fail-hard 0-spill verification, 0-ULP exactness vs incumbent GemvMultiM,
// and 16-round L2-cold paired ABBA microbenchmark for Win #51B (src/out_q6_m28.hpp: OutQ6KM<M>).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_out_q6_m28.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_out_q6_m28.cpp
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
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int COLS = 2304;
constexpr int ROWS_FULL = 201024; // 1xB70 vocab_padded -> 382.75 MB K_Q6_KP
constexpr int ROWS_TP2 = 100512;  // 2xB70 TP=2 shard -> 191.37 MB
constexpr int ROWS_TP4 = 50256;   // 4xB70 TP=4 shard -> 95.69 MB
constexpr int ROWS_TAIL = 49290;  // odd non-multiple-of-16 tail test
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

template <class KN>
std::optional<size_t> query_kernel_spill(Device &d, const char *label) {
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
        return spill;
    } catch (const std::exception &e) {
        std::printf("R. %-26s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

template <int M>
bool check_spills_m(Device &d) {
    char lbl_s[64], lbl_l[64];
    std::snprintf(lbl_s, sizeof(lbl_s), "OutQ6StreamK<M=%d>", M);
    std::snprintf(lbl_l, sizeof(lbl_l), "OutQ6SlmK<M=%d>", M);
    const auto sp_s = query_kernel_spill<oq6::OutQ6StreamK<M>>(d, lbl_s);
    const auto sp_l = query_kernel_spill<oq6::OutQ6SlmK<M>>(d, lbl_l);
    return sp_s.has_value() && *sp_s == 0u && sp_l.has_value() && *sp_l == 0u;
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

        // 1. Fail-hard 0-spill verification across ALL M=2..8 specializations of BOTH arms!
        bool spills_ok = true;
        spills_ok = check_spills_m<2>(d) && spills_ok;
        spills_ok = check_spills_m<3>(d) && spills_ok;
        spills_ok = check_spills_m<4>(d) && spills_ok;
        spills_ok = check_spills_m<5>(d) && spills_ok;
        spills_ok = check_spills_m<6>(d) && spills_ok;
        spills_ok = check_spills_m<7>(d) && spills_ok;
        spills_ok = check_spills_m<8>(d) && spills_ok;
        (void)query_kernel_spill<GemvMultiM<8, true, true>>(d, "GemvMultiM<8,XL,BIG>");
        if (!spills_ok) {
            std::fprintf(stderr, "FAIL: non-zero or unverified spill in OutQ6KM specializations\n");
            return 1;
        }

        // 2. Allocate one full 201,024-row (382.75 MB) K_Q6_KP weight buffer (well above 18 MiB L2 -> 100% DRAM-cold!)
        const size_t rb = oq6::q6kp_min_rb(COLS); // 1,904 B
        const size_t lx = oq6::xlane_floats_exact(COLS); // 2,560 floats
        const size_t w_tot_bytes = static_cast<size_t>(ROWS_FULL) * rb;
        uint8_t *dW = d.alloc_aligned<uint8_t>(64, w_tot_bytes);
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

        // xlane-ordered inputs [8][lx] and output buffers [8][ROWS_FULL + 64]
        const int ldy_max = ROWS_FULL + 64;
        const size_t y_tot_floats = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy_max);
        float *dX = d.alloc_aligned<float>(64, static_cast<size_t>(oq6::M_MAX) * lx);
        float *dY_ref = d.alloc_aligned<float>(64, y_tot_floats);
        float *dY_got = d.alloc_aligned<float>(64, y_tot_floats);
        {
            // Poison unwritten finl padding lanes (j*16 + ln >= nc) with NaN (0x7fc0dead) to prove neither kernel reads them!
            std::vector<float> hX(static_cast<size_t>(oq6::M_MAX) * lx, std::bit_cast<float>(CANARY_F32));
            std::mt19937_64 rng(0x51B999ull);
            std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
            for (int m = 0; m < oq6::M_MAX; ++m) {
                for (int i = 0; i < COLS; ++i) {
                    hX[static_cast<size_t>(m) * lx + xlane_at(i)] = dist(rng);
                }
            }
            upload_chunked(d.q, dX, hX.data(), hX.size());
        }

        auto make_incumbent_job = [&](const uint8_t *wptr, int rows, float *yout, int ldy) {
            Tensor td{};
            td.type = G_Q6_K;
            td.n_dims = 2;
            td.ne = {COLS, rows, 1, 1};
            td.bytes = static_cast<uint64_t>(rows) * td.row_bytes();
            WView vw{&td, wptr, rb, K_Q6_KP};
            MultiJobs mj;
            multi_add(mj, vw, dX, yout, 2 /* mm_out_r */, static_cast<int>(lx), ldy);
            return mj;
        };

        // 3. Full GPU 0-ULP bit-exactness across ALL 98 cases (7 row counts x 7 M=2..8 x 2 arms) + poison/canary checks
        if (run_exact) {
            int checks = 0, fails = 0;
            uint64_t digest = 14695981039346656037ull;
            const std::vector<int> row_cases = {1, 7, 15, 17, 100, ROWS_TAIL, ROWS_TP4};
            for (int rows : row_cases) {
                const int ldy = rows + 37; // non-aligned padded stride with trailing canaries
                const size_t nf = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy);
                std::vector<float> hCanary(nf, std::bit_cast<float>(CANARY_F32));
                std::vector<float> hRef(nf), hGot(nf);
                const MultiJobs mj_ref = make_incumbent_job(dW, rows, dY_ref, ldy);

                for (int M = oq6::M_MIN; M <= oq6::M_MAX; ++M) {
                    const size_t nm = static_cast<size_t>(M) * static_cast<size_t>(ldy);
                    upload_chunked(d.q, dY_ref, hCanary.data(), nm);
                    gemv_multi_m(d.q, mj_ref, M, true /* xl */, 1 /* sgw */, true /* big */);
                    d.q.wait_and_throw();
                    download_sync(d.q, hRef.data(), dY_ref, nm);

                    for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
                        upload_chunked(d.q, dY_got, hCanary.data(), nm);
                        oq6::Spec sp{dW, rb, static_cast<size_t>(rows) * rb,
                                     dX, static_cast<int>(lx), static_cast<size_t>(oq6::M_MAX) * lx,
                                     dY_got, ldy, y_tot_floats, rows, COLS, M, arm};
                        if (arm == oq6::Arm::R2_STREAM) oq6::launch_arm<oq6::Arm::R2_STREAM>(d.q, oq6::OutQ6Plan::make(sp));
                        else oq6::launch_arm<oq6::Arm::R2_SLM>(d.q, oq6::OutQ6Plan::make(sp));
                        d.q.wait_and_throw();
                        download_sync(d.q, hGot.data(), dY_got, nm);

                        int diffs = 0, canary_err = 0, poison_err = 0;
                        for (int m = 0; m < M; ++m) {
                            for (int r = 0; r < ldy; ++r) {
                                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                                const uint32_t br = std::bit_cast<uint32_t>(hRef[idx]);
                                const uint32_t bg = std::bit_cast<uint32_t>(hGot[idx]);
                                diffs += (br != bg);
                                if (r < rows) {
                                    poison_err += (bg == CANARY_F32 || br == CANARY_F32);
                                } else {
                                    canary_err += (bg != CANARY_F32);
                                }
                            }
                        }
                        ++checks;
                        if (diffs != 0 || canary_err != 0 || poison_err != 0) {
                            ++fails;
                            std::fprintf(stderr, "FAIL EXACT rows=%d M=%d arm=%d diffs=%d canary=%d poison=%d\n",
                                         rows, M, static_cast<int>(arm), diffs, canary_err, poison_err);
                        }
                        if (arm == oq6::Arm::R2_STREAM && rows == ROWS_TAIL) {
                            digest = fnv1a_u64(hGot.data(), nm * sizeof(float), digest);
                        }
                    }
                }
            }
            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - fails, checks, fails, (unsigned long long)digest);
            if (fails > 0) return 1;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\n");
        }

        // 4. Honest 16-round L2-cold paired ABBA microbenchmark across 1xB70, TP=2, TP=4 at M = 2, 4, 5, 8
        if (run_speed) {
            struct Case { const char *name; int rows; int nshards; int M; };
            const std::vector<Case> cases = {
                {"1xB70_M2", ROWS_FULL, 1, 2},
                {"1xB70_M4", ROWS_FULL, 1, 4},
                {"1xB70_M5", ROWS_FULL, 1, 5},
                {"1xB70_M8", ROWS_FULL, 1, 8},
                {"TP2_M4",   ROWS_TP2,  2, 4},
                {"TP2_M8",   ROWS_TP2,  2, 8},
                {"TP4_M4",   ROWS_TP4,  4, 4},
                {"TP4_M8",   ROWS_TP4,  4, 8},
            };

            std::printf("\n=== Paired ABBA Timing (%d rounds, L2-cold 382.75 MB Q6_KP footprint; ms/launch & GB/s) ===\n", rounds);
            std::printf("%-10s | %7s %7s %7s %6s %7s | %7s %7s %7s %6s %7s\n",
                        "Case",
                        "IncS_ms", "Str_ms", "d_ms", "GB/s", "Win",
                        "IncL_ms", "Slm_ms", "d_ms", "GB/s", "Win");

            for (const auto &sc : cases) {
                const int iters = sc.nshards * 4; // 4 full sweeps of 382.75 MB (1.53 GB DRAM per sample!)
                const double bytes_one = static_cast<double>(sc.rows) * static_cast<double>(rb);
                // Prebuild per-shard MultiJobs & OutQ6Plans BEFORE the timed loop (zero host allocs inside timer)
                std::vector<MultiJobs> p_inc;
                std::vector<oq6::OutQ6Plan> p_str, p_slm;
                p_inc.reserve(static_cast<size_t>(sc.nshards));
                p_str.reserve(static_cast<size_t>(sc.nshards));
                p_slm.reserve(static_cast<size_t>(sc.nshards));
                for (int sh = 0; sh < sc.nshards; ++sh) {
                    const uint8_t *wp = dW + static_cast<size_t>(sh) * static_cast<size_t>(sc.rows) * rb;
                    p_inc.push_back(make_incumbent_job(wp, sc.rows, dY_ref, sc.rows));
                    oq6::Spec ss{wp, rb, static_cast<size_t>(sc.rows) * rb,
                                 dX, static_cast<int>(lx), static_cast<size_t>(oq6::M_MAX) * lx,
                                 dY_got, sc.rows, y_tot_floats, sc.rows, COLS, sc.M, oq6::Arm::R2_STREAM};
                    oq6::Spec sl = ss; sl.arm = oq6::Arm::R2_SLM;
                    p_str.push_back(oq6::OutQ6Plan::make(ss));
                    p_slm.push_back(oq6::OutQ6Plan::make(sl));
                }

                auto run_inc = [&]() {
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        gemv_multi_m(d.q, p_inc[static_cast<size_t>(k % sc.nshards)], sc.M, true /* xl */, 1 /* sgw */, true /* big */);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };
                auto run_str = [&]() {
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        oq6::launch_arm<oq6::Arm::R2_STREAM>(d.q, p_str[static_cast<size_t>(k % sc.nshards)]);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };
                auto run_slm = [&]() {
                    const double t0 = now_s();
                    for (int k = 0; k < iters; ++k) {
                        oq6::launch_arm<oq6::Arm::R2_SLM>(d.q, p_slm[static_cast<size_t>(k % sc.nshards)]);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3 / static_cast<double>(iters);
                };

                // Warmup
                (void)run_inc(); (void)run_str(); (void)run_slm();

                std::vector<double> vi_s, vs, vd_s, vi_l, vl, vd_l;
                int ws = 0, wl = 0;
                for (int r = 0; r < rounds; ++r) {
                    const double a1 = run_inc(), s1 = run_str(), s2 = run_str(), a2 = run_inc();
                    const double ma = 0.5 * (a1 + a2), ms = 0.5 * (s1 + s2);
                    vi_s.push_back(ma); vs.push_back(ms); vd_s.push_back(ma - ms);
                    if (ms < ma) ++ws;

                    const double b1 = run_inc(), l1 = run_slm(), l2 = run_slm(), b2 = run_inc();
                    const double mb = 0.5 * (b1 + b2), ml = 0.5 * (l1 + l2);
                    vi_l.push_back(mb); vl.push_back(ml); vd_l.push_back(mb - ml);
                    if (ml < mb) ++wl;
                }
                const double mis = median_val(vi_s), ms = median_val(vs), mds = median_val(vd_s);
                const double mil = median_val(vi_l), ml = median_val(vl), mdl = median_val(vd_l);
                std::printf("%-10s | %7.3f %7.3f %+7.3f %6.1f %3d/%-3d | %7.3f %7.3f %+7.3f %6.1f %3d/%-3d\n",
                            sc.name,
                            mis, ms, mds, bytes_one / (ms * 1e6), ws, rounds,
                            mil, ml, mdl, bytes_one / (ml * 1e6), wl, rounds);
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
