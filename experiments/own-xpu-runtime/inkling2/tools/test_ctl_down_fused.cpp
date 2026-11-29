// test_ctl_down_fused: exhaustive host ASan/UBSan test of src/ctl_down_fused.hpp (host-only mode).
// Verifies:
//   1. Pure layout/indexing invariants: slm_x_index bijection on [0, 4608), 16-byte vec4 alignment, bank-conflict-free
//      Phase 1 stores & Phase 2 loads, task_local_row/task_chunk_turn complete disjoint coverage of RWG * 9 tasks.
//   2. Bit-exact equivalence (0 differing uint32_t words!) of RWG = {2, 4, 8} x NM = {1, 3} against verbatim
//      transcriptions of incumbent fz::rms_norm_multi (src/fused.hpp:1971) + gemv_split_t<true> (src/multi.hpp:234)
//      and GemvMulti<true>/gemv1_rows (src/gemv2.hpp:72), across:
//        - random normal & high-dynamic-range inputs (shared a across 3 mods like SWA, distinct a like full-attn, a==b)
//        - +-0.0f (all +0, all -0, mixed +-0)
//        - subnormals & subnormal cancellation
//        - massive cancellation & FMA-vs-NO_FMA divergence witnesses
//        - +-Inf, default quiet NaN, and distinct NaN payloads (both in inputs and in certified hi16 weights!)
//        - poisoned output red zones (leading & trailing guards untouched)
//   3. Strict host validation of immutable Plan<NM>::make(): null pointers, misaligned a/b/W/z, wrong kind/gtype/rows/
//      cols/rb/ntok/rwg/eps, insufficient capacities, address wrap, output-output overlap, output-input overlap (a/b/W),
//      while allowing legal read-only aliasing (SWA shared a, a==b, shared W).
//   4. >= 10 deliberate mutants (each proven to cause bit-level mismatch or rejection!).
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_ctl_down_fused.cpp -o /tmp/test_ctl_down_fused && /tmp/test_ctl_down_fused
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_ctl_down_fused.cpp -o /tmp/test_ctl_down_fused_nf && /tmp/test_ctl_down_fused_nf
#define INK_CDF_HOST_ONLY 1
#include "../src/ctl_down_fused.hpp"
#undef INK_CDF_HOST_ONLY

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ink::cdf;

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

int g_fails = 0;
long g_checks = 0;
uint64_t g_words_checked = 0;

#define CHECK(cond, ...)                                                                         \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) {                                                                           \
            if (++g_fails <= 40) {                                                               \
                std::printf("FAIL %s:%d: ", __FILE__, __LINE__);                                 \
                std::printf(__VA_ARGS__);                                                        \
                std::printf("\n");                                                               \
            }                                                                                    \
        }                                                                                        \
    } while (0)

uint32_t u32(float f) { return std::bit_cast<uint32_t>(f); }
float f32(uint32_t u) { return std::bit_cast<float>(u); }

uint64_t fnv_add(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t w = u32(p[i]);
        const uint8_t b[4] = {
            static_cast<uint8_t>(w & 0xffu),
            static_cast<uint8_t>((w >> 8) & 0xffu),
            static_cast<uint8_t>((w >> 16) & 0xffu),
            static_cast<uint8_t>((w >> 24) & 0xffu),
        };
        for (uint8_t c : b) {
            h ^= c;
            h *= 1099511628211ull;
        }
    }
    return h;
}

// ---- Verbatim incumbent transcriptions (independent of ink::cdf helpers!) --------------------------------------

float inc_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fma(a, b, acc);
#endif
}

// Verbatim src/fused.hpp:1971 rms_norm_multi (unr=true, n=2304, w=nullptr, nrows=1)
void inc_rms_norm_2304(const float *xr, float *yr, float eps) {
    float xv[256][9];
    float slm[16];
    for (int sid = 0; sid < 16; ++sid) {
        float sgv[16];
        for (int lane = 0; lane < 16; ++lane) {
            const int l = sid * 16 + lane;
            float s = 0.0f;
            for (int u = 0; u < 9; ++u) {
                const int i = l + 256 * u;
                xv[l][u] = xr[i];
                s = inc_mac(s, xv[l][u], xv[l][u]);
            }
            sgv[lane] = s;
        }
        // ops.hpp wg_sum -> gemv.hpp sg_sum
        for (int o = 8; o > 0; o >>= 1) {
            float tmp[16];
            for (int lane = 0; lane < 16; ++lane) tmp[lane] = sgv[lane] + sgv[lane ^ o];
            for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
        }
        slm[sid] = sgv[0];
    }
    float tot = 0.0f;
    for (int i = 0; i < 16; ++i) tot += slm[i];
    const float scale = 1.0f / std::sqrt(tot / 2304.0f + eps);
    for (int l = 0; l < 256; ++l) {
        for (int u = 0; u < 9; ++u) {
            const int i = l + 256 * u;
            yr[i] = xv[l][u] * scale;
        }
    }
}

void inc_f32h_decode32(const uint8_t *row, int c, float o[32]) {
    const uint8_t *rp = row + static_cast<size_t>(16 * c) * 4;
    for (int q = 0; q < 4; ++q) {
        uint32_t v[4];
        std::memcpy(v, rp + static_cast<size_t>(4 * q) * 4, sizeof(v));
        for (int k = 0; k < 4; ++k) {
            o[8 * q + 2 * k] = f32(v[k] << 16);
            o[8 * q + 2 * k + 1] = f32(v[k] & 0xffff0000u);
        }
    }
}

// Verbatim src/multi.hpp:234 gemv_split_t<true> (rows=64, cols=4608, J=9)
void inc_gemv_split_f32h(const uint8_t *W, const float *x, float *y) {
    for (int r = 0; r < 64; ++r) {
        float slm[9 * 16];
        for (int j = 0; j < 9; ++j) {
            for (int lane = 0; lane < 16; ++lane) {
                const int c = lane + 16 * j;
                float o[32];
                inc_f32h_decode32(W + static_cast<size_t>(r) * 9216, c, o);
                float sum = 0.0f;
                for (int i = 0; i < 32; ++i) sum = inc_mac(sum, o[i], x[32 * c + i]);
                slm[j * 16 + lane] = sum;
            }
        }
        float sgv[16];
        for (int lane = 0; lane < 16; ++lane) {
            float acc = 0.0f;
            for (int jj = 0; jj < 9; ++jj) acc += slm[jj * 16 + lane];
            sgv[lane] = acc;
        }
        for (int o = 8; o > 0; o >>= 1) {
            float tmp[16];
            for (int lane = 0; lane < 16; ++lane) tmp[lane] = sgv[lane] + sgv[lane ^ o];
            for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
        }
        y[r] = sgv[0];
    }
}

// Verbatim src/gemv2.hpp:72 gemv1_rows<pl::F32H, 1> (used by GemvMulti<true>)
void inc_gemv_multi_f32h(const uint8_t *W, const float *x, float *y) {
    for (int r = 0; r < 64; ++r) {
        float sgv[16];
        for (int lane = 0; lane < 16; ++lane) {
            float acc = 0.0f;
            for (int c = lane; c < 144; c += 16) {
                float o[32];
                inc_f32h_decode32(W + static_cast<size_t>(r) * 9216, c, o);
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s = inc_mac(s, o[i], x[32 * c + i]);
                acc += s;
            }
            sgv[lane] = acc;
        }
        for (int o = 8; o > 0; o >>= 1) {
            float tmp[16];
            for (int lane = 0; lane < 16; ++lane) tmp[lane] = sgv[lane] + sgv[lane ^ o];
            for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
        }
        y[r] = sgv[0];
    }
}

void inc_ctl_down_1(const float *a, const float *b, const uint8_t *W, float *z_split, float *z_multi, float eps) {
    std::array<float, COLS> h{};
    inc_rms_norm_2304(a, h.data(), eps);
    inc_rms_norm_2304(b, h.data() + E, eps);
    inc_gemv_split_f32h(W, h.data(), z_split);
    inc_gemv_multi_f32h(W, h.data(), z_multi);
}

// Aligned byte buffer for K_F32H weights (ensures 16-byte alignment under ASan/UBSan).
struct AlignedW {
    alignas(16) std::array<uint8_t, W_BYTES_F32H> data{};
    void fill_random(uint32_t seed) {
        uint32_t rng = seed;
        for (size_t i = 0; i < static_cast<size_t>(ROWS) * COLS; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const int s = static_cast<int>((rng >> 16) & 511u) - 256;
            const float v = static_cast<float>(s) * (1.0f / 256.0f);
            const uint16_t hi = static_cast<uint16_t>(u32(v) >> 16);
            std::memcpy(data.data() + 2 * i, &hi, 2);
        }
    }
    void set_hi16(int r, int col, uint16_t hi) {
        std::memcpy(data.data() + (static_cast<size_t>(r) * COLS + static_cast<size_t>(col)) * 2, &hi, 2);
    }
};

void fill_rand_f32(float *dst, size_t n, uint32_t seed, float scale = 1.0f / 256.0f) {
    uint32_t rng = seed;
    for (size_t i = 0; i < n; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const int s = static_cast<int>((rng >> 16) & 1023u) - 512;
        dst[i] = static_cast<float>(s) * scale;
    }
}

ModuleInput mk_in(const float *a, const float *b, const uint8_t *W, float *z) {
    ModuleInput m{};
    m.a = a; m.b = b; m.W = W; m.z = z;
    m.rb = ROW_BYTES_F32H;
    m.rows = ROWS;
    m.cols = COLS;
    m.kind = KIND_F32H;
    m.gtype = TYPE_F32;
    m.a_floats = E;
    m.b_floats = E;
    m.w_bytes = W_BYTES_F32H;
    m.z_floats = ROWS;
    return m;
}

// ---- 1. Layout, bijection, bank-conflict & task-coverage checks ------------------------------------------------

void test_layout_and_tasks() {
    // Bijection of slm_x_index on [0, 4608)
    std::array<int, SLM_X_FLOATS> seen{};
    for (int idx = 0; idx < COLS; ++idx) {
        const int pos = slm_x_index(idx);
        CHECK(pos >= 0 && pos < SLM_X_FLOATS, "slm_x_index(%d)=%d out of range", idx, pos);
        if (pos >= 0 && pos < SLM_X_FLOATS) ++seen[pos];
    }
    for (int pos = 0; pos < SLM_X_FLOATS; ++pos) {
        CHECK(seen[pos] == 1, "slm_x_index not a bijection at %d (count=%d)", pos, seen[pos]);
    }

    // 16-byte SLM base alignment + SlmF4 element alignment & offset alignment
    static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "SlmF4 must be 16B sized and aligned");
    static_assert(SLM_X_VECS == 1152 && SLM_X_VECS * 4 == SLM_X_FLOATS, "SLM_X_VECS mismatch");
    static_assert(!std::is_default_constructible_v<Plan<1>> && !std::is_default_constructible_v<Plan<3>>, "Plan must not be default-constructible");
    static_assert(!std::is_copy_assignable_v<Plan<1>> && !std::is_move_assignable_v<Plan<1>>, "Plan<1> must be immutable");
    static_assert(!std::is_copy_assignable_v<Plan<3>> && !std::is_move_assignable_v<Plan<3>>, "Plan<3> must be immutable");
    {
        alignas(16) std::array<SlmF4, SLM_X_VECS> probe_slm{};
        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(probe_slm.data());
        CHECK((base % 16u) == 0u, "SlmF4 SLM base not 16-byte aligned");
        for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                for (int q4 = 0; q4 < 8; ++q4) {
                    const int off = slm_x_vec4_offset(j, lane, q4);
                    const int vidx = slm_x_vec_index(j, lane, q4);
                    CHECK((off % 4) == 0 && vidx == (off >> 2) && vidx >= 0 && vidx < SLM_X_VECS,
                          "slm_x_vec_index/offset invalid: off=%d vidx=%d", off, vidx);
                    const std::uintptr_t elem_addr = reinterpret_cast<std::uintptr_t>(&probe_slm[vidx]);
                    CHECK((elem_addr % 16u) == 0u, "SlmF4 element address not 16-byte aligned at vidx=%d", vidx);
                    for (int r4 = 0; r4 < 4; ++r4) {
                        const int idx = ((j * 16 + lane) * 32) + q4 * 4 + r4;
                        CHECK(slm_x_index(idx) == off + r4, "vec4 offset mismatch at idx=%d", idx);
                    }
                }
            }
        }
    }

    // Phase 1 bank-conflict check: for any SG (sid = 0..15), u = 0..8, half in {0, 1}, all 16 lanes hit 16 distinct banks.
    for (int half = 0; half < 2; ++half) {
        for (int sid = 0; sid < NSG; ++sid) {
            for (int u = 0; u < NORM_MV; ++u) {
                uint32_t bank_mask = 0;
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int idx = half * E + sid * SG_SIZE + lane + WG_THREADS * u;
                    const int bank = slm_x_index(idx) & 31;
                    CHECK((bank_mask & (1u << bank)) == 0, "Phase 1 SLM bank conflict half=%d sid=%d u=%d bank=%d",
                          half, sid, u, bank);
                    bank_mask |= (1u << bank);
                }
            }
        }
    }

    // Phase 2 bank-conflict check: for fixed j, q4, r4, lanes 0..15 hit 8 distinct 4-float bank groups (2 full 32-bank cycles).
    for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
        for (int q4 = 0; q4 < 8; ++q4) {
            std::array<int, 32> bank_hits{};
            for (int lane = 0; lane < SG_SIZE; ++lane) {
                const int off = slm_x_vec4_offset(j, lane, q4);
                for (int r4 = 0; r4 < 4; ++r4) ++bank_hits[(off + r4) & 31];
            }
            for (int b = 0; b < 32; ++b) {
                CHECK(bank_hits[b] == 2, "Phase 2 SLM bank imbalance j=%d q4=%d bank=%d hits=%d", j, q4, b, bank_hits[b]);
            }
        }
    }

    // Task coverage & SLM budget for RWG = 2, 4, 8
    for (int rwg : {2, 4, 8}) {
        CHECK(rwg_ok(rwg), "rwg_ok(%d)", rwg);
        CHECK(wgs_per_mod(rwg) * rwg == ROWS, "wgs_per_mod(%d) * rwg != 64", rwg);
        CHECK(slm_scratch_floats(rwg) >= 2 * NSG, "slm_scratch too small for Phase 1 reduction");
        CHECK(slm_total_bytes(rwg) <= 32768, "SLM exceeds 32 KiB per WG");
        std::vector<int> cov(static_cast<size_t>(rwg) * CHUNKS_PER_LANE, 0);
        for (int sid = 0; sid < NSG; ++sid) {
            for (int t = sid; t < tasks_per_wg(rwg); t += NSG) {
                const int lr = task_local_row(t, rwg);
                const int j = task_chunk_turn(t, rwg);
                CHECK(lr >= 0 && lr < rwg && j >= 0 && j < CHUNKS_PER_LANE, "bad task (%d,%d)", lr, j);
                ++cov[static_cast<size_t>(lr) * CHUNKS_PER_LANE + static_cast<size_t>(j)];
            }
        }
        for (size_t i = 0; i < cov.size(); ++i) CHECK(cov[i] == 1, "task %zu covered %d times for rwg=%d", i, cov[i], rwg);
    }
}

// ---- 2. Bit-exact equivalence across all RWG x NM x value sets -------------------------------------------------

void check_case_1(const char *label, const float *a, const float *b, const AlignedW &W, float eps, uint64_t &digest) {
    std::array<float, ROWS> z_split{}, z_multi{};
    inc_ctl_down_1(a, b, W.data.data(), z_split.data(), z_multi.data(), eps);
    for (int r = 0; r < ROWS; ++r) {
        CHECK(u32(z_split[r]) == u32(z_multi[r]), "%s: incumbent split vs multi differ at row %d (%08x vs %08x)",
              label, r, u32(z_split[r]), u32(z_multi[r]));
    }
    digest = fnv_add(digest, z_split.data(), ROWS);

    constexpr size_t G = 16;
    constexpr uint32_t GUARD_WORD = 0x7fc0beefu;
    for (int rwg : {2, 4, 8}) {
        std::array<float, ROWS + 2 * G> zraw{};
        zraw.fill(f32(GUARD_WORD));
        float *z = zraw.data() + G;
        const std::array<ModuleInput, 1> in1 = {mk_in(a, b, W.data.data(), z)};
        const auto plan = Plan<1>::make(in1, rwg, eps);
        eval_fused_host(plan);
        for (size_t i = 0; i < G; ++i) {
            CHECK(u32(zraw[i]) == GUARD_WORD && u32(zraw[G + ROWS + i]) == GUARD_WORD, "%s rwg=%d guard corrupted", label, rwg);
        }
        for (int r = 0; r < ROWS; ++r) {
            ++g_words_checked;
            CHECK(u32(z[r]) == u32(z_split[r]), "%s nm=1 rwg=%d row=%d diff: want=%08x got=%08x",
                  label, rwg, r, u32(z_split[r]), u32(z[r]));
        }
    }
}

void check_case_3(const char *label, const float *const a[3], const float *const b[3],
                  const AlignedW *const W[3], float eps, uint64_t &digest) {
    std::array<std::array<float, ROWS>, 3> z_ref{};
    for (int m = 0; m < 3; ++m) {
        std::array<float, ROWS> z_sp{};
        inc_ctl_down_1(a[m], b[m], W[m]->data.data(), z_sp.data(), z_ref[m].data(), eps);
        for (int r = 0; r < ROWS; ++r) {
            CHECK(u32(z_sp[r]) == u32(z_ref[m][r]), "%s mod=%d inc split vs multi differ", label, m);
        }
        digest = fnv_add(digest, z_ref[m].data(), ROWS);
    }

    constexpr size_t G = 16;
    constexpr uint32_t GUARD_WORD = 0x7fc0faceu;
    for (int rwg : {2, 4, 8}) {
        std::array<std::array<float, ROWS + 2 * G>, 3> zraw{};
        std::array<ModuleInput, 3> in3{};
        for (int m = 0; m < 3; ++m) {
            zraw[m].fill(f32(GUARD_WORD));
            in3[m] = mk_in(a[m], b[m], W[m]->data.data(), zraw[m].data() + G);
        }
        const auto plan = Plan<3>::make(in3, rwg, eps);
        eval_fused_host(plan);
        for (int m = 0; m < 3; ++m) {
            for (size_t i = 0; i < G; ++i) {
                CHECK(u32(zraw[m][i]) == GUARD_WORD && u32(zraw[m][G + ROWS + i]) == GUARD_WORD,
                      "%s nm=3 rwg=%d mod=%d guard corrupted", label, rwg, m);
            }
            for (int r = 0; r < ROWS; ++r) {
                ++g_words_checked;
                const float got = zraw[m][G + r];
                CHECK(u32(got) == u32(z_ref[m][r]), "%s nm=3 rwg=%d mod=%d row=%d diff: want=%08x got=%08x",
                      label, rwg, m, r, u32(z_ref[m][r]), u32(got));
            }
        }
    }
}

void test_bit_exactness(uint64_t &digest) {
    AlignedW W0, W1, W2, Wnan;
    W0.fill_random(0x11111111u);
    W1.fill_random(0x22222222u);
    W2.fill_random(0x33333333u);
    Wnan.fill_random(0x44444444u);
    // Inject special certified hi16 weights: -0.0f, subnormals, +Inf, -Inf, distinct NaN payloads!
    Wnan.set_hi16(0, 0, 0x8000u);   // -0.0f
    Wnan.set_hi16(1, 5, 0x0001u);   // subnormal
    Wnan.set_hi16(2, 33, 0x7f80u);  // +Inf
    Wnan.set_hi16(3, 65, 0xff80u);  // -Inf
    Wnan.set_hi16(4, 97, 0x7fc1u);  // NaN payload A
    Wnan.set_hi16(5, 129, 0xffd2u); // NaN payload B
    Wnan.set_hi16(6, 2304, 0x7fa3u);// sNaN payload in b-half

    std::array<float, E> a0{}, a1{}, a2{}, b0{}, b1{}, b2{};

    // 1. Random normal inputs (nm=1, nm=3 distinct, nm=3 SWA shared a, a==b)
    fill_rand_f32(a0.data(), E, 101u);
    fill_rand_f32(a1.data(), E, 102u);
    fill_rand_f32(a2.data(), E, 103u);
    fill_rand_f32(b0.data(), E, 201u);
    fill_rand_f32(b1.data(), E, 202u);
    fill_rand_f32(b2.data(), E, 203u);
    check_case_1("rand_mlp", a0.data(), b0.data(), W0, DEFAULT_EPS, digest);
    check_case_1("rand_a_eq_b", a0.data(), a0.data(), W0, DEFAULT_EPS, digest);
    {
        const float *as_dist[3] = {a0.data(), a1.data(), a2.data()};
        const float *as_swa[3] = {a0.data(), a0.data(), a0.data()};
        const float *bs[3] = {b0.data(), b1.data(), b2.data()};
        const AlignedW *ws[3] = {&W0, &W1, &W2};
        const AlignedW *ws_same[3] = {&W0, &W0, &W0};
        check_case_3("rand_attn_full", as_dist, bs, ws, DEFAULT_EPS, digest);
        check_case_3("rand_attn_swa_shared_a", as_swa, bs, ws, DEFAULT_EPS, digest);
        check_case_3("rand_attn_shared_W", as_swa, bs, ws_same, DEFAULT_EPS, digest);
    }

    // 2. Signed zeros (+0.0f, -0.0f, mixed)
    a0.fill(0.0f); b0.fill(-0.0f);
    check_case_1("signed_zeros_pos_neg", a0.data(), b0.data(), Wnan, DEFAULT_EPS, digest);
    a0.fill(-0.0f); b0.fill(-0.0f);
    check_case_1("signed_zeros_all_neg", a0.data(), b0.data(), Wnan, DEFAULT_EPS, digest);

    // 3. Subnormals & subnormal cancellation
    for (int i = 0; i < E; ++i) {
        a0[i] = ((i & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, -140 - (i % 9));
        b0[i] = std::ldexp(1.0f, -126 - (i % 23));
    }
    check_case_1("subnormals", a0.data(), b0.data(), Wnan, DEFAULT_EPS, digest);

    // 4. Massive cancellation + FMA-vs-NO_FMA divergence witness
    for (int i = 0; i < E; ++i) {
        const int r = i % 4;
        a0[i] = (r == 0) ? std::ldexp(1.0f, 45) : (r == 1 ? -std::ldexp(1.0f, 45) : (r == 2 ? (1.0f + std::ldexp(1.0f, -23)) : -(1.0f - std::ldexp(1.0f, -23))));
        b0[i] = (r == 0) ? (1.0f + std::ldexp(1.0f, -23)) : (r == 1 ? (1.0f - std::ldexp(1.0f, -23)) : ((i & 4) ? 1e-4f : -1e-4f));
    }
    check_case_1("cancellation_fma_witness", a0.data(), b0.data(), W0, DEFAULT_EPS, digest);

    // 5. +-Inf, default NaN, and distinct NaN payloads (separately in a, b, and certified hi16 weights for exact payload check!)
    fill_rand_f32(a0.data(), E, 501u);
    fill_rand_f32(b0.data(), E, 502u);
    a0[0] = std::numeric_limits<float>::infinity();
    b0[17] = -std::numeric_limits<float>::infinity();
    check_case_1("infs", a0.data(), b0.data(), W0, DEFAULT_EPS, digest);

    fill_rand_f32(a0.data(), E, 601u);
    fill_rand_f32(b0.data(), E, 602u);
    a0[3] = f32(0x7fc00000u);
    a0[259] = f32(0x7fc12345u);
    check_case_1("nan_payload_a", a0.data(), b0.data(), W0, DEFAULT_EPS, digest);

    fill_rand_f32(a0.data(), E, 603u);
    fill_rand_f32(b0.data(), E, 604u);
    b0[515] = f32(0xffd54321u);
    b0[1027] = f32(0x7fa0beefu);
    check_case_1("nan_payload_b", a0.data(), b0.data(), W0, DEFAULT_EPS, digest);

    fill_rand_f32(a0.data(), E, 605u);
    fill_rand_f32(b0.data(), E, 606u);
    check_case_1("nan_payload_weights", a0.data(), b0.data(), Wnan, DEFAULT_EPS, digest);

    // 6. 3-mod mixed edge set (mod0=weight NaN payloads, mod1=subnormals, mod2=NaN/Inf)
    for (int i = 0; i < E; ++i) {
        a1[i] = ((i & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, -142);
        b1[i] = -0.0f;
        a2[i] = (i == 9) ? f32(0x7fc0cafeu) : std::ldexp(1.0f, 30) * ((i & 1) ? 1.0f : -1.0f);
        b2[i] = (i == 19) ? std::numeric_limits<float>::infinity() : 1.0f;
    }
    {
        const float *as[3] = {a0.data(), a1.data(), a2.data()};
        const float *bs[3] = {b0.data(), b1.data(), b2.data()};
        const AlignedW *ws[3] = {&Wnan, &W1, &W2};
        check_case_3("edge_mix_3mod", as, bs, ws, DEFAULT_EPS, digest);
    }
}

// ---- 3. Strict validation / overlap / capacity / alignment rejection tests -------------------------------------

template <class Fn>
void expect_throw(const char *what, Fn &&fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "expected std::invalid_argument for %s", what);
}

void test_validation() {
    AlignedW W0, W1, W2;
    std::array<float, E> a0{}, b0{};
    std::array<float, ROWS> z0{}, z1{}, z2{};
    const ModuleInput good = mk_in(a0.data(), b0.data(), W0.data.data(), z0.data());

    // Legal baseline plans
    {
        const auto p1 = Plan<1>::make({good}, 4, DEFAULT_EPS, 1);
        CHECK(p1.valid() && p1.nm() == 1 && p1.rwg() == 4 && p1.wgs_per_mod() == 16 && p1.total_wgs() == 16, "valid Plan<1>");
        const auto p3 = Plan<3>::make({good, mk_in(a0.data(), b0.data(), W1.data.data(), z1.data()),
                                       mk_in(a0.data(), b0.data(), W2.data.data(), z2.data())}, 8, DEFAULT_EPS, 1);
        CHECK(p3.valid() && p3.nm() == 3 && p3.rwg() == 8 && p3.wgs_per_mod() == 8 && p3.total_wgs() == 24, "valid Plan<3>");
    }

    // Bad ntok, rwg, eps
    expect_throw("ntok=2", [&] { (void)Plan<1>::make({good}, 4, DEFAULT_EPS, 2); });
    expect_throw("ntok=0", [&] { (void)Plan<1>::make({good}, 4, DEFAULT_EPS, 0); });
    expect_throw("rwg=1", [&] { (void)Plan<1>::make({good}, 1); });
    expect_throw("rwg=3", [&] { (void)Plan<1>::make({good}, 3); });
    expect_throw("rwg=16", [&] { (void)Plan<1>::make({good}, 16); });
    expect_throw("eps=-1e-6", [&] { (void)Plan<1>::make({good}, 4, -1e-6f); });
    expect_throw("eps=NaN", [&] { (void)Plan<1>::make({good}, 4, std::numeric_limits<float>::quiet_NaN()); });
    expect_throw("eps=Inf", [&] { (void)Plan<1>::make({good}, 4, std::numeric_limits<float>::infinity()); });

    // Null pointers
    expect_throw("null a", [&] { auto m = good; m.a = nullptr; (void)Plan<1>::make({m}, 4); });
    expect_throw("null b", [&] { auto m = good; m.b = nullptr; (void)Plan<1>::make({m}, 4); });
    expect_throw("null W", [&] { auto m = good; m.W = nullptr; (void)Plan<1>::make({m}, 4); });
    expect_throw("null z", [&] { auto m = good; m.z = nullptr; (void)Plan<1>::make({m}, 4); });

    // Wrong kind / gtype / shape / rb
    expect_throw("non-K_F32H", [&] { auto m = good; m.kind = 0; (void)Plan<1>::make({m}, 4); });
    expect_throw("non-G_F32", [&] { auto m = good; m.gtype = 30; (void)Plan<1>::make({m}, 4); });
    expect_throw("rows=32", [&] { auto m = good; m.rows = 32; (void)Plan<1>::make({m}, 4); });
    expect_throw("cols=2304", [&] { auto m = good; m.cols = 2304; (void)Plan<1>::make({m}, 4); });
    expect_throw("rb=18432", [&] { auto m = good; m.rb = 18432; (void)Plan<1>::make({m}, 4); });
    expect_throw("rb=9214", [&] { auto m = good; m.rb = 9214; (void)Plan<1>::make({m}, 4); });

    // Omitted (default-zero) capacities must NEVER silently pass!
    expect_throw("default-zero capacities", [&] {
        ModuleInput m{};
        m.a = a0.data(); m.b = b0.data(); m.W = W0.data.data(); m.z = z0.data();
        m.rb = ROW_BYTES_F32H; m.rows = ROWS; m.cols = COLS; m.kind = KIND_F32H; m.gtype = TYPE_F32;
        (void)Plan<1>::make({m}, 4);
    });

    // Insufficient capacities
    expect_throw("a_floats<E", [&] { auto m = good; m.a_floats = E - 1; (void)Plan<1>::make({m}, 4); });
    expect_throw("b_floats<E", [&] { auto m = good; m.b_floats = E - 1; (void)Plan<1>::make({m}, 4); });
    expect_throw("w_bytes<W_BYTES_F32H", [&] { auto m = good; m.w_bytes = W_BYTES_F32H - 2; (void)Plan<1>::make({m}, 4); });
    expect_throw("z_floats<ROWS", [&] { auto m = good; m.z_floats = ROWS - 1; (void)Plan<1>::make({m}, 4); });

    // Alignment rejections
    expect_throw("W misaligned (+2)", [&] {
        auto m = good;
        m.W = W0.data.data() + 2;
        (void)Plan<1>::make({m}, 4);
    });
    expect_throw("W misaligned (+8)", [&] {
        auto m = good;
        m.W = W0.data.data() + 8;
        (void)Plan<1>::make({m}, 4);
    });
    expect_throw("a misaligned (+1B)", [&] {
        auto m = good;
        m.a = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(a0.data()) + 1);
        (void)Plan<1>::make({m}, 4);
    });
    expect_throw("z misaligned (+2B)", [&] {
        auto m = good;
        m.z = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(z0.data()) + 2);
        (void)Plan<1>::make({m}, 4);
    });

    // Overlap rejections (same-module & cross-module!)
    expect_throw("z overlaps a", [&] { auto m = good; m.z = a0.data() + 100; (void)Plan<1>::make({m}, 4); });
    expect_throw("z overlaps b", [&] { auto m = good; m.z = b0.data() + E - 1; (void)Plan<1>::make({m}, 4); });
    expect_throw("z overlaps W", [&] { auto m = good; m.z = reinterpret_cast<float *>(W0.data.data() + 16); (void)Plan<1>::make({m}, 4); });
    expect_throw("z[0] == z[1]", [&] {
        (void)Plan<3>::make({good, mk_in(a0.data(), b0.data(), W1.data.data(), z0.data()),
                             mk_in(a0.data(), b0.data(), W2.data.data(), z2.data())}, 4);
    });
    expect_throw("z[0] partially overlaps z[2]", [&] {
        std::array<float, 128> zbig{};
        (void)Plan<3>::make({mk_in(a0.data(), b0.data(), W0.data.data(), zbig.data()),
                             mk_in(a0.data(), b0.data(), W1.data.data(), z1.data()),
                             mk_in(a0.data(), b0.data(), W2.data.data(), zbig.data() + 63)}, 4);
    });
    expect_throw("z[2] overlaps a[0]", [&] {
        (void)Plan<3>::make({good, mk_in(a0.data(), b0.data(), W1.data.data(), z1.data()),
                             mk_in(a0.data(), b0.data(), W2.data.data(), a0.data() + 4)}, 4);
    });
    expect_throw("z[1] overlaps W[2]", [&] {
        (void)Plan<3>::make({good, mk_in(a0.data(), b0.data(), W1.data.data(), reinterpret_cast<float *>(W2.data.data())),
                             mk_in(a0.data(), b0.data(), W2.data.data(), z2.data())}, 4);
    });

    // Address-range overflow rejection
    expect_throw("z range wrap", [&] {
        auto m = good;
        m.z = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 15u);
        (void)Plan<1>::make({m}, 4);
    });
}

// ---- 4. >= 10 deliberate mutants (each MUST diverge from incumbent!) -------------------------------------------

bool differs_u32(const std::array<float, ROWS> &a, const std::array<float, ROWS> &b) {
    for (int r = 0; r < ROWS; ++r) if (u32(a[r]) != u32(b[r])) return true;
    return false;
}

void test_mutants() {
    AlignedW W;
    W.fill_random(0x98765432u);
    std::array<float, E> a{}, b{};
    // Crafted sparse-in-a + small-RMS-in-b witness so EVERY mutant (including RMS u-order, striding, SG butterfly,
    // 16-SG fold, eps, factored eps, chunk order, FMA mode, hi16 parity, chunk fold, lane fold) changes output bits!
    a.fill(0.0f);
    // SG 0, lane 0: u=0 has 4096^2 = 2^24 (ulp = 2.0f); u=1..8 have 0.75^2 = 0.5625f (< 0.5 ulp individually, 4.5f total!)
    a[0] = 4096.0f;
    for (int u = 1; u < 9; ++u) a[256 * u] = 0.75f;
    // SG 0, lanes 1, 2, 8, 9, 10: 0.75^2 = 0.5625f so butterfly order (8,4,2,1) vs (1,2,4,8) differs cleanly!
    a[1] = 0.75f; a[2] = 0.75f; a[8] = 0.75f; a[9] = 0.75f; a[10] = 0.75f;
    // SG 1..15: 0.75^2 = 0.5625f in lane 0 so 16-SG fold ascending (from 2^24) vs descending (accumulating 15*0.5625 first) differs!
    for (int sid = 1; sid < 16; ++sid) a[sid * 16] = 0.75f;
    // Small-RMS non-dyadic b so eps, factored eps, and GEMV chunk/FMA/hi16/fold mutants all fire cleanly.
    for (int i = 0; i < E; ++i) {
        const float base_b = (static_cast<float>((i * 53) % 97) - 48.0f) / 29.0f;
        b[i] = base_b * 1e-3f;
    }
    b[0] = 1.0f / 1024.0f + std::ldexp(1.0f, -33);
    b[1] = std::ldexp(1.0f, -11) / 3.0f;
    b[257] = -std::ldexp(1.0f, -11) / 7.0f;

    std::array<float, ROWS> ref{}, ref_m{};
    inc_ctl_down_1(a.data(), b.data(), W.data.data(), ref.data(), ref_m.data(), DEFAULT_EPS);

    // Helper: run a mutated variant of the fused model
    auto run_mutant = [&](int kind) -> std::array<float, ROWS> {
        std::array<float, ROWS> out{};
        std::array<float, COLS> norm{};
        // Compute normalized a & b with possible RMS mutants (kinds 1..5)
        for (int half = 0; half < 2; ++half) {
            const float *src = half == 0 ? a.data() : b.data();
            float slm[16];
            for (int sid = 0; sid < 16; ++sid) {
                float sgv[16];
                for (int lane = 0; lane < 16; ++lane) {
                    const int l = sid * 16 + lane;
                    float s = 0.0f;
                    if (kind == 1) { // Mutant 1: descending u = 8..0 RMS sum order
                        for (int u = 8; u >= 0; --u) s = mac_f32(s, src[l + 256 * u], src[l + 256 * u]);
                    } else if (kind == 2) { // Mutant 2: contiguous 9 elements instead of 256-strided
                        for (int u = 0; u < 9; ++u) s = mac_f32(s, src[l * 9 + u], src[l * 9 + u]);
                    } else {
                        for (int u = 0; u < 9; ++u) s = mac_f32(s, src[l + 256 * u], src[l + 256 * u]);
                    }
                    sgv[lane] = s;
                }
                if (kind == 3) { // Mutant 3: ascending SG butterfly (1,2,4,8) instead of (8,4,2,1)
                    for (int o = 1; o <= 8; o <<= 1) {
                        float tmp[16];
                        for (int lane = 0; lane < 16; ++lane) tmp[lane] = sgv[lane] + sgv[lane ^ o];
                        for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
                    }
                } else {
                    sg_xor_butterfly_16(sgv);
                }
                slm[sid] = sgv[0];
            }
            float tot = 0.0f;
            if (kind == 4) { // Mutant 4: descending 16-SG fold
                for (int i = 15; i >= 0; --i) tot += slm[i];
            } else {
                tot = fold_16(slm);
            }
            const float eps_use = (kind == 5) ? 1e-5f : DEFAULT_EPS; // Mutant 5: wrong eps
            const float sc = (kind == 6) ? (1.0f / (std::sqrt(tot / 2304.0f) + eps_use)) // Mutant 6: eps outside sqrt
                                         : (1.0f / std::sqrt(tot / 2304.0f + eps_use));
            for (int i = 0; i < E; ++i) norm[half * E + i] = (kind == 13) ? src[i] : (src[i] * sc);
            if (kind == 13) {
                // Save scale in a small local array via capture below: handled by folding scale into W instead of x*scale!
            }
        }
        // For Mutant 13: compute exact scales separately so we can multiply (w * scale) * x instead of w * (x * scale)
        float sc_m13[2] = {1.0f, 1.0f};
        if (kind == 13) {
            for (int half = 0; half < 2; ++half) {
                const float *src = half == 0 ? a.data() : b.data();
                float slm[16];
                for (int sid = 0; sid < 16; ++sid) {
                    float sgv[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        const int l = sid * 16 + lane;
                        float s = 0.0f;
                        for (int u = 0; u < 9; ++u) s = mac_f32(s, src[l + 256 * u], src[l + 256 * u]);
                        sgv[lane] = s;
                    }
                    sg_xor_butterfly_16(sgv);
                    slm[sid] = sgv[0];
                }
                sc_m13[half] = 1.0f / std::sqrt(fold_16(slm) / 2304.0f + DEFAULT_EPS);
            }
        }

        // GEMV mutants (kinds 7..13)
        for (int r = 0; r < ROWS; ++r) {
            float sgv[16];
            for (int lane = 0; lane < 16; ++lane) {
                float cs[9];
                for (int j = 0; j < 9; ++j) {
                    const int c = lane + 16 * j;
                    float o[32];
                    inc_f32h_decode32(W.data.data() + static_cast<size_t>(r) * 9216, c, o);
                    float s = 0.0f;
                    if (kind == 7) { // Mutant 7: reverse 32-element chunk dot order
                        for (int i = 31; i >= 0; --i) s = mac_f32(s, o[i], norm[32 * c + i]);
                    } else if (kind == 8) { // Mutant 8: wrong FMA mode (opposite of build!)
                        for (int i = 0; i < 32; ++i) {
#ifdef INK_NO_FMA
                            s = std::fma(o[i], norm[32 * c + i], s);
#else
                            const float p = o[i] * norm[32 * c + i];
                            s = s + p;
#endif
                        }
                    } else if (kind == 9) { // Mutant 9: swap even/odd hi16 decode pair
                        for (int i = 0; i < 32; i += 2) {
                            s = mac_f32(s, o[i + 1], norm[32 * c + i]);
                            s = mac_f32(s, o[i], norm[32 * c + i + 1]);
                        }
                    } else if (kind == 13) { // Mutant 13: fold rms scale into W instead of individually rounding x*scale
                        const float sc = (32 * c < E) ? sc_m13[0] : sc_m13[1];
                        for (int i = 0; i < 32; ++i) s = mac_f32(s, o[i] * sc, norm[32 * c + i]);
                    } else {
                        for (int i = 0; i < 32; ++i) s = mac_f32(s, o[i], norm[32 * c + i]);
                    }
                    cs[j] = s;
                }
                if (kind == 10) { // Mutant 10: descending chunk-turn fold (8..0)
                    float acc = 0.0f;
                    for (int j = 8; j >= 0; --j) acc += cs[j];
                    sgv[lane] = acc;
                } else if (kind == 11) { // Mutant 11: tree-paired chunk-turn fold (non-associative split!)
                    const float p0 = (cs[0] + cs[1]) + (cs[2] + cs[3]);
                    const float p1 = (cs[4] + cs[5]) + (cs[6] + cs[7]);
                    sgv[lane] = (p0 + p1) + cs[8];
                } else {
                    sgv[lane] = fold_9(cs);
                }
            }
            if (kind == 12) { // Mutant 12: linear lane fold instead of SG16 xor butterfly
                float v = 0.0f;
                for (int lane = 0; lane < 16; ++lane) v += sgv[lane];
                out[r] = v;
            } else {
                sg_xor_butterfly_16(sgv);
                out[r] = sgv[0];
            }
        }
        return out;
    };

    const char *mutant_names[13] = {
        "descending_u_rms",
        "contiguous_9_rms",
        "ascending_sg_butterfly_rms",
        "descending_16sg_fold",
        "wrong_eps_1e-5",
        "eps_outside_sqrt",
        "reverse_chunk32_dot",
        "opposite_fma_mode",
        "swapped_even_odd_hi16",
        "descending_chunk_fold",
        "tree_paired_chunk_fold",
        "linear_lane_fold",
        "folded_scale_into_weight",
    };
    // Verify unmutated control (kind == 0) matches the independent oracle with 0 differing bits BEFORE crediting mutants!
    {
        const auto ctrl = run_mutant(0);
        CHECK(!differs_u32(ref, ctrl), "mutant #0 (unmutated control) diverged from independent oracle!");
    }
    for (int k = 1; k <= 13; ++k) {
        const auto m_out = run_mutant(k);
        CHECK(differs_u32(ref, m_out), "mutant #%d (%s) unexpectedly matched reference!", k, mutant_names[k - 1]);
    }
}

} // namespace

int main() {
    uint64_t digest = 14695981039346656037ull;
    test_layout_and_tasks();
    test_bit_exactness(digest);
    test_validation();
    test_mutants();

    std::printf("test_ctl_down_fused build=%s checks=%ld words=%llu digest=%016llx fails=%d\n",
                BUILD_MODE, g_checks, static_cast<unsigned long long>(g_words_checked),
                static_cast<unsigned long long>(digest), g_fails);
    return g_fails == 0 ? 0 : 1;
}

#undef CHECK
