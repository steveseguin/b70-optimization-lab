// test_router_wide: standalone host ASan/UBSan test for Round 17 Rank #5 (src/router_wide_plan.hpp + host IEEE
// simulation of src/gemv2.hpp GemvMR<pl::F32H, 1, M, true/false> vs incumbent mr=4 + rem [Gemv1R for rem=1,
// GemvMR for rem=2/3] at M = 5..8).
//
// Verifies:
//   1. Exhaustive bounds, overflow guards (rows <= MAX_SAFE_ROWS), predicates, and Tune conversions of
//      src/router_wide_plan.hpp (0 macros, SYCL-free).
//   2. Bit-exact FP32 equivalence of host-simulated GemvMR<F32H, 1, M, true> and GemvMR<F32H, 1, M, false> against
//      incumbent mr=4 + Gemv1R (M=5), mr=4 + GemvMR<2/3> (M=6, 7), and mr=4, nb=2 (M=8) using [[gnu::noinline]] IEEE
//      arithmetic, across:
//        - full Inkling-2-Mini router shape (rows=128, cols=2304 -> 72 chunks = uneven 5/4 chunks per lane)
//        - non-multiple tail row shape (rows=17, cols=2304) x sgw in {1, 2, 4, 8}
//        - random normal & high-dynamic-range inputs and certified hi16 weights
//        - +-0.0f (all +0, all -0, mixed +-0), subnormals & subnormal cancellation
//        - massive cancellation + FMA-vs-NO_FMA divergence witness (verified distinct between builds!)
//        - +-Inf, quiet NaN, distinct NaN payloads & actual signaling NaN (0x7f810000 / 0x7fa10000 / 0xffa50000)
//          in BOTH certified hi16 weights AND x
//        - poisoned inactive rows [M, 8) (both input x and output y) and leading/trailing red-zone guards
//   3. 9 genuine negative simulation mutants (exact 9/9 caught required!).
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_router_wide.cpp -o /tmp/test_router_wide && /tmp/test_router_wide
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_router_wide.cpp -o /tmp/test_router_wide_nf && /tmp/test_router_wide_nf
#include "../src/cert_layout.hpp"
#include "../src/router_wide_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace ink::rwp;

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

long g_checks = 0;
long g_fails = 0;
uint64_t g_words_checked = 0;

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            if (++g_fails <= 40) {                                                              \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                \
                std::printf(__VA_ARGS__);                                                       \
                std::printf("\n");                                                              \
            }                                                                                   \
        }                                                                                       \
    } while (0)

template <class Fn>
bool throws_invalid(Fn &&fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

uint32_t f2u(float f) { return std::bit_cast<uint32_t>(f); }
float u2f(uint32_t u) { return std::bit_cast<float>(u); }

struct Fnv {
    uint64_t h = 14695981039346656037ull;
    void add_words(const uint32_t *w, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t v = w[i];
            for (int b = 0; b < 4; ++b) {
                h ^= (v >> (8 * b)) & 0xFFu;
                h *= 1099511628211ull;
            }
        }
    }
};

// ---- [[gnu::noinline]] IEEE single-precision primitives (prevent compiler reassociation / contraction) --------
[[gnu::noinline]] float ieee_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float ieee_add(float a, float b) { return a + b; }
[[gnu::noinline]] float ieee_fma(float a, float b, float c) { return std::fma(a, b, c); }

[[gnu::noinline]] float ieee_mac(float acc, float a, float b, bool force_opposite = false) {
#ifdef INK_NO_FMA
    const bool use_fma = force_opposite;
#else
    const bool use_fma = !force_opposite;
#endif
    if (use_fma) return ieee_fma(a, b, acc);
    return ieee_add(acc, ieee_mul(a, b));
}

// Verbatim pl::F32H::decode32 (src/gemv2.hpp:45-57 + src/cert_layout.hpp:48-49)
[[gnu::noinline]] void f32h_decode32(const uint8_t *row, int c, float o[32], bool swap_pairs = false) {
    const uint8_t *rp = row + static_cast<size_t>(16 * c) * 4;
    for (int q = 0; q < 4; ++q) {
        uint32_t v[4];
        std::memcpy(v, rp + static_cast<size_t>(4 * q) * 4, sizeof(v));
        for (int k = 0; k < 4; ++k) {
            const float ev = ink::cert::f32_even_from_pair(v[k]);
            const float od = ink::cert::f32_odd_from_pair(v[k]);
            o[8 * q + 2 * k] = swap_pairs ? od : ev;
            o[8 * q + 2 * k + 1] = swap_pairs ? ev : od;
        }
    }
}

// Verbatim gemv.hpp:20 sg_sum xor butterfly over SG = 16 lanes
[[gnu::noinline]] float sg_sum_host(const float lane_acc[SG_SIZE], bool wrong_order = false) {
    float v[SG_SIZE];
    for (int l = 0; l < SG_SIZE; ++l) v[l] = lane_acc[l];
    if (!wrong_order) {
        for (int o = SG_SIZE / 2; o > 0; o >>= 1) {
            float nxt[SG_SIZE];
            for (int l = 0; l < SG_SIZE; ++l) nxt[l] = ieee_add(v[l], v[l ^ o]);
            for (int l = 0; l < SG_SIZE; ++l) v[l] = nxt[l];
        }
    } else {
        for (int o = 1; o < SG_SIZE; o <<= 1) {
            float nxt[SG_SIZE];
            for (int l = 0; l < SG_SIZE; ++l) nxt[l] = ieee_add(v[l], v[l ^ o]);
            for (int l = 0; l < SG_SIZE; ++l) v[l] = nxt[l];
        }
    }
    return v[0];
}

struct SimMutant {
    bool swap_f32h_pairs = false;
    bool reverse_chunk_order = false;
    bool drop_chunk_sum = false;
    bool wrong_butterfly = false;
    bool wrong_mac_mode = false;
    bool overrun_inactive_row = false;
    bool corrupt_guard = false;
    bool drop_5th_lane_chunk = false;
    bool wrong_ldx_stride = false;
};

// Verbatim host simulation of src/gemv2.hpp Gemv1R<pl::F32H, 1, false> / gemv1_rows (dispatched for M == 1!)
void sim_gemv_1r_f32h(const uint8_t *W, size_t rb, int rows, int cols, const float *x, float *y, int sgw) {
    const int nc = cols / CHUNK_COLS;
    const int ngr = (rows + sgw - 1) / sgw;

    for (int g0 = 0; g0 < ngr; ++g0) {
        for (int sgi = 0; sgi < sgw; ++sgi) {
            const int r0 = g0 * sgw + sgi; // R = 1
            if (r0 >= rows) continue;
            const uint8_t *row_ptr = W + static_cast<size_t>(r0) * rb;
            float lane_acc[SG_SIZE];
            for (int l = 0; l < SG_SIZE; ++l) lane_acc[l] = 0.0f;

            for (int lane = 0; lane < SG_SIZE; ++lane) {
                for (int c = lane; c < nc; c += SG_SIZE) {
                    float o[32];
                    f32h_decode32(row_ptr, c, o, false);
                    const float *xs = x + 32 * c;
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) s = ieee_mac(s, o[i], xs[i], false);
                    lane_acc[lane] = ieee_add(lane_acc[lane], s);
                }
            }
            y[static_cast<size_t>(r0)] = sg_sum_host(lane_acc, false);
        }
    }
}

// Verbatim host simulation of src/gemv2.hpp GemvMR<pl::F32H, 1, MB, INTERLEAVE, false>
void sim_gemv_mr_f32h(const uint8_t *W, size_t rb, int rows, int cols, const float *x, int ldx, float *y, int ldy,
                      int nb, int MB, int sgw, bool interleave, const SimMutant &mut = {}) {
    const int nc = cols / CHUNK_COLS;
    const int nc_eff = mut.drop_5th_lane_chunk ? (nc - 1) : nc;
    const int ngr = (rows + sgw - 1) / sgw;

    for (int g0 = 0; g0 < nb; ++g0) {
        const size_t vb = static_cast<size_t>(g0) * static_cast<size_t>(MB);
        const float *xb = x + vb * static_cast<size_t>(ldx);
        for (int g1 = 0; g1 < ngr; ++g1) {
            for (int sgi = 0; sgi < sgw; ++sgi) {
                const int r0 = g1 * sgw + sgi; // R = 1
                if (r0 >= rows) continue;
                const uint8_t *row_ptr = W + static_cast<size_t>(r0) * rb;

                float lane_acc[MAX_WIDE_M][SG_SIZE];
                for (int m = 0; m < MB; ++m)
                    for (int l = 0; l < SG_SIZE; ++l) lane_acc[m][l] = 0.0f;

                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    for (int c = lane; c < nc_eff; c += SG_SIZE) {
                        float o[32];
                        f32h_decode32(row_ptr, c, o, mut.swap_f32h_pairs);
                        if (interleave) {
                            float s[MAX_WIDE_M];
                            for (int m = 0; m < MB; ++m) s[m] = 0.0f;
                            for (int i4 = 0; i4 < 8; ++i4) {
                                const int blk = mut.reverse_chunk_order ? (7 - i4) : i4;
                                for (int m = 0; m < MB; ++m) {
                                    const size_t m_off =
                                        static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                        ((mut.wrong_ldx_stride && m == MB - 1 && c == 0 && blk == 0) ? 1u : 0u);
                                    const float *xv = xb + m_off + 32 * c + 4 * blk;
                                    for (int j = 0; j < 4; ++j) {
                                        const int jj = mut.reverse_chunk_order ? (3 - j) : j;
                                        if (mut.drop_chunk_sum) {
                                            lane_acc[m][lane] = ieee_mac(lane_acc[m][lane], o[4 * blk + jj], xv[jj], mut.wrong_mac_mode);
                                        } else {
                                            s[m] = ieee_mac(s[m], o[4 * blk + jj], xv[jj], mut.wrong_mac_mode);
                                        }
                                    }
                                }
                            }
                            if (!mut.drop_chunk_sum) {
                                for (int m = 0; m < MB; ++m) lane_acc[m][lane] = ieee_add(lane_acc[m][lane], s[m]);
                            }
                        } else {
                            for (int m = 0; m < MB; ++m) {
                                const size_t m_off =
                                    static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                    ((mut.wrong_ldx_stride && m == MB - 1 && c == 0) ? 1u : 0u);
                                const float *xv = xb + m_off + 32 * c;
                                float s = 0.0f;
                                for (int i = 0; i < 32; ++i) {
                                    const int ii = mut.reverse_chunk_order ? (31 - i) : i;
                                    if (mut.drop_chunk_sum) {
                                        lane_acc[m][lane] = ieee_mac(lane_acc[m][lane], o[ii], xv[ii], mut.wrong_mac_mode);
                                    } else {
                                        s = ieee_mac(s, o[ii], xv[ii], mut.wrong_mac_mode);
                                    }
                                }
                                if (!mut.drop_chunk_sum) {
                                    lane_acc[m][lane] = ieee_add(lane_acc[m][lane], s);
                                }
                            }
                        }
                    }
                }

                for (int m = 0; m < MB; ++m) {
                    const float v = sg_sum_host(lane_acc[m], mut.wrong_butterfly);
                    y[(vb + static_cast<size_t>(m)) * static_cast<size_t>(ldy) + static_cast<size_t>(r0)] = v;
                }
            }
        }
    }
    if (mut.overrun_inactive_row && MB < MAX_WIDE_M) {
        y[static_cast<size_t>(MB) * static_cast<size_t>(ldy)] = 0.0f;
    }
    if (mut.corrupt_guard) {
        y[static_cast<size_t>(MAX_WIDE_M) * static_cast<size_t>(ldy) + 3] = 0.0f;
    }
}

// Verbatim src/engine.hpp:2041-2048 + src/gemv2.hpp:453-525 dispatch:
//   - M = 5: GemvMR<F32H, 1, 4, true> (4 rows) + Gemv1R<F32H, 1, false> (rem = 1!)
//   - M = 6, 7: GemvMR<F32H, 1, 4, true> + GemvMR<F32H, 1, 2|3, true>
//   - M = 8: GemvMR<F32H, 1, 4, true> with nb = 2
void sim_incumbent_router(const uint8_t *W, size_t rb, int rows, int cols, const float *x, int ldx, float *y, int ldy,
                          int M) {
    const int nfull = (M / INCUMBENT_MR) * INCUMBENT_MR;
    const int rem = M - nfull;
    if (nfull > 0) {
        sim_gemv_mr_f32h(W, rb, rows, cols, x, ldx, y, ldy, nfull / INCUMBENT_MR, INCUMBENT_MR, DEFAULT_SGW, true);
    }
    if (rem == 1) {
        sim_gemv_1r_f32h(W, rb, rows, cols, x + static_cast<size_t>(nfull) * static_cast<size_t>(ldx),
                         y + static_cast<size_t>(nfull) * static_cast<size_t>(ldy), DEFAULT_SGW);
    } else if (rem > 1) {
        sim_gemv_mr_f32h(W, rb, rows, cols, x + static_cast<size_t>(nfull) * static_cast<size_t>(ldx), ldx,
                         y + static_cast<size_t>(nfull) * static_cast<size_t>(ldy), ldy, 1, rem, DEFAULT_SGW, true);
    }
}

struct Lcg {
    uint32_t s;
    uint32_t next() {
        s = s * 1664525u + 1013904223u;
        return s >> 8;
    }
    float unit(int span, float scale) {
        return static_cast<float>(static_cast<int>(next() % static_cast<uint32_t>(2 * span + 1)) - span) * scale;
    }
};

constexpr size_t RZ = 32;
constexpr uint32_t P_REF = 0x7fa51234u;
constexpr uint32_t P_ARM = 0x7f955678u;

bool compare_guarded_outputs(int rows, int M, const std::vector<float> &ref, const std::vector<float> &arm,
                             Fnv *dg = nullptr) {
    const size_t active_n = static_cast<size_t>(M) * static_cast<size_t>(rows);
    const size_t total_n = static_cast<size_t>(MAX_WIDE_M) * static_cast<size_t>(rows);
    bool ok = (std::memcmp(ref.data() + RZ, arm.data() + RZ, active_n * sizeof(float)) == 0);

    for (size_t i = 0; i < ref.size(); ++i) {
        const uint32_t rw = f2u(ref[i]);
        const uint32_t aw = f2u(arm[i]);
        const bool is_guard = (i < RZ) || (i >= RZ + total_n);
        const bool is_active = (i >= RZ) && (i < RZ + active_n);
        if (is_guard) {
            if (rw != P_REF || aw != P_ARM) ok = false;
        } else if (is_active) {
            if (rw != aw) ok = false;
        } else {
            if (rw != P_REF || aw != P_ARM) ok = false;
        }
    }
    if (dg) {
        std::vector<uint32_t> tmp(active_n);
        std::memcpy(tmp.data(), ref.data() + RZ, active_n * sizeof(uint32_t));
        dg->add_words(tmp.data(), tmp.size());
    }
    g_words_checked += static_cast<uint64_t>(ref.size());
    return ok;
}

// ---- Section 1: Pure predicate & Tune validation for src/router_wide_plan.hpp ---------------------------------
struct MockGemvTune {
    int R = 4, sgw = 4;
    bool pre = false;
    int mr = 0;
    bool il = false;
};

void test_plan_predicates_and_tunes() {
    for (int an = -2; an <= 12; ++an) {
        const bool want = (an >= 5 && an <= 8);
        CHECK(router_wide_ok(KIND_F32H, 128, 2304, an) == want, "router_wide_ok default an=%d", an);
    }
    for (int max_m = 0; max_m <= 12; ++max_m) {
        for (int an = 1; an <= 10; ++an) {
            const bool want = (an >= 5 && an <= max_m && an <= 8);
            CHECK(router_wide_ok(KIND_F32H, 128, 2304, an, max_m) == want,
                  "router_wide_ok an=%d max_m=%d", an, max_m);
        }
    }
    for (int k = -1; k <= 20; ++k) {
        CHECK(router_wide_ok(k, 128, 2304, 6) == (k == KIND_F32H), "router_wide_ok kind=%d", k);
    }
    for (int r : {-1, 0, 1, 64, 127, 129, 256, 2304, INT_MAX}) {
        CHECK(!router_wide_ok(KIND_F32H, r, 2304, 6), "router_wide_ok wrong rows=%d", r);
    }
    for (int c : {-32, 0, 1, 32, 2272, 2300, 2303, 2305, 2336, 4608}) {
        CHECK(!router_wide_ok(KIND_F32H, 128, c, 6), "router_wide_ok wrong cols=%d", c);
    }

    // Generic can_single_pass + signed int overflow guard (rows <= MAX_SAFE_ROWS = INT_MAX - 16)
    CHECK(can_single_pass(KIND_F32H, 64, 4608, 5, 5, 8), "can_single_pass 64x4608 M=5");
    CHECK(can_single_pass(KIND_F32H, 1, 32, 2, 2, 8), "can_single_pass 1x32 M=2 min=2");
    CHECK(can_single_pass(KIND_F32H, MAX_SAFE_ROWS, 2304, 6, 5, 8), "can_single_pass MAX_SAFE_ROWS allowed");
    CHECK(!can_single_pass(KIND_F32H, MAX_SAFE_ROWS + 1, 2304, 6, 5, 8), "can_single_pass MAX_SAFE_ROWS+1 rejected");
    CHECK(!can_single_pass(KIND_F32H, INT_MAX - 7, 2304, 6, 5, 8), "can_single_pass INT_MAX-7 rejected");
    CHECK(!can_single_pass(KIND_F32H, INT_MAX, 2304, 6, 5, 8), "can_single_pass INT_MAX rejected");
    CHECK(can_single_pass(KIND_F32H, 17, 2304, 8, 5, 16), "can_single_pass max_m=16 allows M=8");
    CHECK(!can_single_pass(KIND_F32H, 17, 2304, 9, 5, 16), "can_single_pass max_m=16 rejects M=9");
    CHECK(!can_single_pass(KIND_F32H, 17, 2304, 4, 5, 8), "can_single_pass M=4 < min_m=5");
    CHECK(!can_single_pass(KIND_F32H, 17, 2304, 0, 0, 8), "can_single_pass min_m=0 rejects M=0");
    CHECK(!can_single_pass(KIND_F32H, 17, 2304, 6, 7, 5), "can_single_pass inverted min_m>max_m");
    CHECK(!can_single_pass(KIND_F32H, 0, 2304, 6, 5, 8), "can_single_pass rows=0");
    CHECK(!can_single_pass(KIND_F32H, 128, 0, 6, 5, 8), "can_single_pass cols=0");
    CHECK(!can_single_pass(KIND_F32H, 128, 2300, 6, 5, 8), "can_single_pass cols not multiple of 32");
    CHECK(!can_single_pass(0, 128, 2304, 6, 5, 8), "can_single_pass K_RAW rejected");

    for (int s = -2; s <= 16; ++s) {
        const bool want = (s == 1 || s == 2 || s == 4 || s == 8);
        CHECK(sgw_valid(s) == want, "sgw_valid(%d)", s);
    }
    for (int an = 1; an <= 8; ++an) {
        for (int sgw : {1, 2, 4, 8}) {
            for (bool il : {false, true}) {
                const Tune t = router_wide_tune(an, sgw, il);
                CHECK(t.R == 1 && t.sgw == sgw && !t.pre && t.mr == an && t.il == il,
                      "router_wide_tune(%d,%d,%d)", an, sgw, static_cast<int>(il));
                const MockGemvTune m1 = t;
                const MockGemvTune m2 = t.to<MockGemvTune>();
                CHECK(m1.R == 1 && m1.sgw == sgw && !m1.pre && m1.mr == an && m1.il == il, "implicit convert");
                CHECK(m2.R == 1 && m2.sgw == sgw && !m2.pre && m2.mr == an && m2.il == il, "explicit to<>");
            }
        }
    }
    for (int bad_an : {INT_MIN, -1, 0, 9, 16, INT_MAX}) {
        CHECK(throws_invalid([&] { (void)router_wide_tune(bad_an); }), "bad an=%d must throw", bad_an);
    }
    for (int bad_sgw : {-1, 0, 3, 5, 6, 7, 9, 16, 32}) {
        CHECK(throws_invalid([&] { (void)router_wide_tune(6, bad_sgw, true); }), "bad sgw=%d must throw", bad_sgw);
    }

    CHECK(launch_count_incumbent(0) == 0 && weight_passes_incumbent(0) == 0, "incumbent M=0");
    for (int m = 1; m <= 4; ++m) {
        CHECK(launch_count_incumbent(m) == 1 && weight_passes_incumbent(m) == 1, "incumbent M=%d", m);
    }
    for (int m = 5; m <= 7; ++m) {
        CHECK(launch_count_incumbent(m) == 2 && weight_passes_incumbent(m) == 2, "incumbent M=%d", m);
    }
    CHECK(launch_count_incumbent(8) == 1 && weight_passes_incumbent(8) == 2, "incumbent M=8");
    for (int m = 1; m <= 8; ++m) CHECK(launch_count_wide(m) == 1, "wide M=%d", m);
    CHECK(launch_count_wide(0) == 0 && launch_count_wide(9) == 0, "wide out-of-range");
    CHECK(router_f32h_bytes() == 589824u, "router_f32h_bytes == 589824");
}

// ---- Build certified K_F32H weight matrix (hi16) with edge payloads INCLUDING actual signaling NaNs -----------
std::vector<uint8_t> make_f32h_weights(int rows, int cols, uint32_t seed, bool with_edge_weights) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    std::vector<float> wf(n);
    Lcg rng{seed};
    for (size_t i = 0; i < n; ++i) {
        const float v = rng.unit(255, 1.0f / 512.0f);
        wf[i] = u2f(f2u(v) & 0xFFFF0000u);
    }
    if (with_edge_weights && rows >= 8 && cols >= 160) {
        // Row 0: exact 1.0f / -1.0f for deterministic FMA witness
        for (int c = 0; c < cols; ++c) wf[c] = (c % 4 == 0) ? 1.0f : ((c % 4 == 1) ? -1.0f : 0.5f);
        // Row 1: +-0.0f and hi16 subnormals
        for (int c = 0; c < cols; ++c) {
            const int k = c & 3;
            wf[static_cast<size_t>(1) * cols + c] =
                (k == 0) ? 0.0f : ((k == 1) ? -0.0f : ((k == 2) ? u2f(0x00010000u) : u2f(0x80010000u)));
        }
        // Row 2: +-Inf, quiet NaNs, AND actual signaling NaNs (bit 22 = 0, low 16 bits = 0 -> valid F32_HI16!)
        wf[static_cast<size_t>(2) * cols + 0] = u2f(0x7f800000u);   // +Inf
        wf[static_cast<size_t>(2) * cols + 1] = u2f(0xff800000u);   // -Inf
        wf[static_cast<size_t>(2) * cols + 33] = u2f(0x7fc10000u);  // +qNaN payload
        wf[static_cast<size_t>(2) * cols + 65] = u2f(0xffd50000u);  // -qNaN payload
        wf[static_cast<size_t>(2) * cols + 97] = u2f(0x7f810000u);  // +sNaN (valid F32_HI16!)
        wf[static_cast<size_t>(2) * cols + 129] = u2f(0x7fa10000u); // +sNaN (valid F32_HI16!)
        wf[static_cast<size_t>(2) * cols + 159] = u2f(0xffa50000u); // -sNaN (valid F32_HI16!)
        // Row 3: isolated +sNaN weight in chunk 0 (no other NaNs/Infs in row 3)
        for (int c = 0; c < cols; ++c) wf[static_cast<size_t>(3) * cols + c] = 0.0f;
        wf[static_cast<size_t>(3) * cols + 5] = u2f(0x7fa10000u);
    }
    std::vector<uint16_t> hi(n);
    const ink::cert::Certificate cert =
        ink::cert::certify_f32_hi16("test_router", wf.data(), n, hi.data(), hi.size(), true);
    CHECK(cert.layout == ink::cert::Layout::F32_HI16 && cert.check.ok && cert.check.n_bad == 0,
          "synthetic weights failed F32_HI16 certification");
    std::vector<uint8_t> bytes(n * 2);
    std::memcpy(bytes.data(), hi.data(), bytes.size());
    return bytes;
}

void fill_x_case(std::vector<float> &x, int cols, int M, int kind, uint32_t seed) {
    x.assign(static_cast<size_t>(MAX_WIDE_M) * static_cast<size_t>(cols), u2f(0x7fa1cafeu)); // poison [M, 8)
    Lcg rng{seed};
    for (int t = 0; t < M; ++t) {
        float *row = x.data() + static_cast<size_t>(t) * static_cast<size_t>(cols);
        switch (kind) {
        case 0:
            for (int c = 0; c < cols; ++c) {
                row[c] = rng.unit(511, (c % 64 == 0) ? 1.0f / 8.0f : 1.0f / 256.0f);
            }
            break;
        case 1:
            for (int c = 0; c < cols; ++c) row[c] = 0.0f;
            break;
        case 2:
            for (int c = 0; c < cols; ++c) row[c] = -0.0f;
            break;
        case 3:
            for (int c = 0; c < cols; ++c) {
                const int k = (c + t) & 3;
                row[c] = (k == 0) ? 0.0f : ((k == 1) ? -0.0f : ((k == 2) ? std::ldexp(1.0f, -140) : -std::ldexp(1.0f, -149)));
            }
            break;
        case 4:
            for (int c = 0; c < cols; ++c) {
                const int k = (c + t) & 3;
                if (k == 0) row[c] = std::ldexp(1.0f, 32);
                else if (k == 1) row[c] = -std::ldexp(1.0f, 32);
                else if (k == 2) row[c] = 1.0f + std::ldexp(1.0f, -23);
                else row[c] = -(1.0f - std::ldexp(1.0f, -23));
            }
            break;
        case 5:
            for (int c = 0; c < cols; ++c) row[c] = rng.unit(255, 1.0f / 128.0f);
            row[(t * 17 + 0) % cols] = std::numeric_limits<float>::infinity();
            row[(t * 17 + 33) % cols] = -std::numeric_limits<float>::infinity();
            row[(t * 17 + 65) % cols] = u2f(0x7fc00000u);
            row[(t * 17 + 97) % cols] = u2f(0x7fc12345u);
            row[(t * 17 + 129) % cols] = u2f(0xffc0cafeu);
            row[(t * 17 + 161) % cols] = u2f(0x7fa01234u);
            break;
        default:
            if (t == 0) {
                for (int c = 0; c < cols; ++c) {
                    row[c] = (c % 23 == 0) ? (FLT_MAX * std::ldexp(1.0f, -24))
                                           : ((c % 23 == 1) ? (-FLT_MAX * std::ldexp(1.0f, -24))
                                                            : static_cast<float>((c % 7) - 3) * 0.25f);
                }
            } else {
                std::memcpy(row, x.data(), static_cast<size_t>(cols) * sizeof(float));
            }
            break;
        }
    }
}

void test_simulation_equivalence(Fnv &dg) {
    // 1. Direct FMA vs NO_FMA arithmetic witness sanity check
    {
        const float a = 1.0f + std::ldexp(1.0f, -23);
        const float b = 1.0f - std::ldexp(1.0f, -23);
        const uint32_t got = f2u(ieee_mac(-1.0f, a, b));
#ifdef INK_NO_FMA
        const uint32_t want = 0x00000000u;
#else
        const uint32_t want = 0xa8800000u;
#endif
        CHECK(got == want, "FMA/NO_FMA witness got=0x%08x want=0x%08x", got, want);
    }

    // 2. Full router shape [128, 2304] + tail shape [17, 2304] across M = 5..8, sgw in {1, 2, 4, 8}, il in {true, false}
    struct Shape {
        int rows, cols;
        bool edge_w;
    };
    const Shape shapes[] = {
        {ROUTER_ROWS, ROUTER_COLS, true},
        {17, ROUTER_COLS, false},
    };

    for (size_t si = 0; si < 2; ++si) {
        const int rows = shapes[si].rows;
        const int cols = shapes[si].cols;
        const size_t rb = static_cast<size_t>(cols) * 2u;
        const std::vector<uint8_t> W =
            make_f32h_weights(rows, cols, 0x9e3779b9u + static_cast<uint32_t>(si) * 97u, shapes[si].edge_w);
        std::vector<float> x;
        const size_t out_n = RZ + static_cast<size_t>(MAX_WIDE_M) * static_cast<size_t>(rows) + RZ;
        std::vector<float> y_ref(out_n), y_arm(out_n);

        for (int M = MIN_WIDE_M; M <= MAX_WIDE_M; ++M) {
            for (int xk = 0; xk < 7; ++xk) {
                fill_x_case(x, cols, M, xk, 0x2468ace0u + static_cast<uint32_t>(M * 31 + xk * 7));
                std::fill(y_ref.begin(), y_ref.end(), u2f(P_REF));
                sim_incumbent_router(W.data(), rb, rows, cols, x.data(), cols, y_ref.data() + RZ, rows, M);

                // Verify signaling-NaN weight in row 3 actually propagated NaN into output on edge_w shape
                if (shapes[si].edge_w && xk == 0) {
                    for (int m = 0; m < M; ++m) {
                        CHECK(std::isnan(y_ref[RZ + static_cast<size_t>(m) * rows + 3]),
                              "sNaN weight row 3 did not produce NaN for M=%d m=%d", M, m);
                    }
                }

                for (int sgw : {1, 2, 4, 8}) {
                    for (bool il : {true, false}) {
                        const Tune t = router_wide_tune(M, sgw, il);
                        std::fill(y_arm.begin(), y_arm.end(), u2f(P_ARM));
                        sim_gemv_mr_f32h(W.data(), rb, rows, cols, x.data(), cols, y_arm.data() + RZ, rows, 1, t.mr,
                                         t.sgw, t.il);
                        const bool eq = compare_guarded_outputs(rows, M, y_ref, y_arm,
                                                                (sgw == 4 && il) ? &dg : nullptr);
                        CHECK(eq, "sim mismatch rows=%d M=%d xk=%d sgw=%d il=%d", rows, M, xk, sgw,
                              static_cast<int>(il));
                    }
                }
            }
        }
    }
}

// ---- Section 3: 9 Genuine Negative Simulation Mutants (EXACT 9/9 caught required!) ----------------------------
void test_negative_mutants() {
    const int rows = 32;
    const int cols = ROUTER_COLS;
    const size_t rb = static_cast<size_t>(cols) * 2u;
    const int M = 6;
    const std::vector<uint8_t> W = make_f32h_weights(rows, cols, 0x55aa1234u, true);
    std::vector<float> x;
    fill_x_case(x, cols, M, 0, 0x77112233u);

    // Deterministic witness rows so every arithmetic/indexing mutant is guaranteed to flip output bits:
    //   - Row 0 (FMA vs NO_FMA): w0 = 1.0, x0 = -1.0; w1 = 1 + 2^-7, x1 = 1 - 2^-7 + 2^-14 - 2^-21
    //   - Row 1 (chunk order): chunk 0 has (+2^30, -2^30, +1.0)
    //   - Row 2 (per-chunk sum s): chunk 0 = +2^25, chunk 16 = 32 x 1.0
    //   - Row 4 (5th lane chunk c=71): only chunk 71 (cols 2272..2303) is nonzero so M8_drop_5th_lane_chunk flips it
    std::vector<uint8_t> Wm = W;
    {
        auto set_w = [&](int r, int c, uint16_t hi16) {
            std::memcpy(Wm.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(c) * 2u, &hi16, 2);
        };
        const uint16_t w_zero = 0x0000u;
        const uint16_t w_one = 0x3f80u;  // 1.0f
        const uint16_t w_1p7 = 0x3f81u;  // 1.0f + 2^-7
        // Row 0: FMA vs NO_FMA
        for (int c = 0; c < cols; ++c) set_w(0, c, w_zero);
        set_w(0, 0, w_one);
        set_w(0, 1, w_1p7);
        x[0] = -1.0f;
        x[1] = 1.0f - std::ldexp(1.0f, -7) + std::ldexp(1.0f, -14) - std::ldexp(1.0f, -21);
        // Row 1: forward vs reverse chunk order
        for (int c = 0; c < cols; ++c) set_w(1, c, w_zero);
        set_w(1, 0, w_one);
        set_w(1, 1, w_one);
        set_w(1, 2, w_one);
        x[static_cast<size_t>(1) * cols + 0] = std::ldexp(1.0f, 30);
        x[static_cast<size_t>(1) * cols + 1] = -std::ldexp(1.0f, 30);
        x[static_cast<size_t>(1) * cols + 2] = 1.0f;
        // Row 2: per-chunk intermediate sum s
        for (int c = 0; c < cols; ++c) set_w(2, c, w_zero);
        set_w(2, 0, w_one);
        x[static_cast<size_t>(2) * cols + 0] = std::ldexp(1.0f, 25);
        for (int i = 0; i < 32; ++i) {
            set_w(2, 16 * 32 + i, w_one);
            x[static_cast<size_t>(2) * cols + 16 * 32 + i] = 1.0f;
        }
        // Row 4: final chunk c=71 (5th chunk of lane 7 in 2304-col layout)
        for (int c = 0; c < cols; ++c) set_w(4, c, w_zero);
        set_w(4, 71 * 32 + 0, w_one);
        x[static_cast<size_t>(4) * cols + 71 * 32 + 0] = 3.5f;
    }

    const size_t out_n = RZ + static_cast<size_t>(MAX_WIDE_M) * static_cast<size_t>(rows) + RZ;
    std::vector<float> y_ref(out_n, u2f(P_REF));
    sim_incumbent_router(Wm.data(), rb, rows, cols, x.data(), cols, y_ref.data() + RZ, rows, M);

    int mutants = 0, caught_mutants = 0;
    auto run_mutant = [&](const char *name, const SimMutant &mut) {
        std::vector<float> y_mut(out_n, u2f(P_ARM));
        sim_gemv_mr_f32h(Wm.data(), rb, rows, cols, x.data(), cols, y_mut.data() + RZ, rows, 1, M, 4, true, mut);
        const bool caught = !compare_guarded_outputs(rows, M, y_ref, y_mut);
        ++mutants;
        if (caught) ++caught_mutants;
        CHECK(caught, "MUTANT ESCAPED: %s", name);
    };

    { SimMutant m; m.swap_f32h_pairs = true;      run_mutant("M1_swap_f32h_pairs", m);      }
    { SimMutant m; m.reverse_chunk_order = true;  run_mutant("M2_reverse_chunk_order", m);  }
    { SimMutant m; m.drop_chunk_sum = true;       run_mutant("M3_drop_chunk_sum", m);       }
    { SimMutant m; m.wrong_butterfly = true;      run_mutant("M4_wrong_butterfly", m);      }
    { SimMutant m; m.wrong_mac_mode = true;       run_mutant("M5_wrong_mac_mode", m);       }
    { SimMutant m; m.overrun_inactive_row = true; run_mutant("M6_overrun_inactive_row", m); }
    { SimMutant m; m.corrupt_guard = true;        run_mutant("M7_corrupt_guard", m);        }
    { SimMutant m; m.drop_5th_lane_chunk = true;  run_mutant("M8_drop_5th_lane_chunk", m);  }
    { SimMutant m; m.wrong_ldx_stride = true;     run_mutant("M9_wrong_ldx_stride", m);     }

    CHECK(mutants == 9 && caught_mutants == 9, "expected exact 9/9 mutants caught, got %d/%d", caught_mutants, mutants);
    std::printf("MUTANTS [%s]: %d/%d negative simulation mutants caught\n", BUILD_MODE, caught_mutants, mutants);
}

} // namespace

int main() {
    Fnv dg;
    test_plan_predicates_and_tunes();
    test_simulation_equivalence(dg);
    test_negative_mutants();

    std::printf("DIGEST test_router_wide [%s]: fnv1a64=%016llx\n", BUILD_MODE,
                static_cast<unsigned long long>(dg.h));
    if (g_fails != 0) {
        std::printf("test_router_wide [%s]: FAIL (%ld/%ld checks failed, %llu words compared)\n", BUILD_MODE, g_fails,
                    g_checks, static_cast<unsigned long long>(g_words_checked));
        return 1;
    }
    std::printf("test_router_wide [%s]: PASS (%ld checks, %llu words compared, 0 failures)\n", BUILD_MODE, g_checks,
                static_cast<unsigned long long>(g_words_checked));
    return 0;
}
