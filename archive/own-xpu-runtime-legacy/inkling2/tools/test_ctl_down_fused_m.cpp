// test_ctl_down_fused_m: exhaustive host ASan/UBSan test of src/ctl_down_fused_m.hpp (host-only mode).
// Verifies:
//   1. Pure layout/indexing invariants: slm_x_index bijection on [0, 4608), 16-byte vec4 alignment for BOTH token 0
//      and token 1 (SLM_X_VECS shift), bank-conflict-free Phase 1 stores & Phase 2 loads, task coverage, SLM budgets
//      (<= 24 KiB for TOK1, <= 48 KiB for TOK2), and slm_cs_index disjointness across tk in {0, 1}.
//   2. Shared 8-MAC helper k_f32h_word4_accum direct equivalence against scalar reference (including NaN payloads).
//   3. Bit-exact equivalence (0 differing uint32_t words!) across ALL M = 2..8 (including odd tails 3, 5, 7),
//      NM = {1, 3}, Arm = {TOK1, TOK2}, RWG = {2, 4, 8}, both dense ld_z = 64 and padded ld_z = 96, against verbatim
//      independent transcriptions of fz::rms_norm_multi (src/fused.hpp:1971) + gemvM_rows<pl::F32H, 1, M, false>
//      (src/multi.hpp:74), covering random normal/HDR inputs, SWA shared a, a == b, shared W, +-0.0f, subnormals,
//      massive cancellation + FMA witness, +-Inf, NaN payloads & sNaN in inputs and weights, and poisoned inactive
//      token rows + red-zone guards + ld_z padding gaps.
//   4. Strict validation of immutable Plan<NM>::make(): all illegal ntok/rwg/arm/eps/null/kind/gtype/shape/rb/ld_z/
//      default-zero capacity/insufficient capacity/misalignment/overlap/address-wrap cases.
//   5. Unmutated control run_mutant(0) verified bit-exact before crediting 16 deliberate mutants (each proven to diverge!).
//
// Build & run in BOTH FMA and -DINK_NO_FMA:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_ctl_down_fused_m.cpp -o /tmp/test_ctl_down_fused_m && ASAN_OPTIONS=detect_leaks=0 /tmp/test_ctl_down_fused_m
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       -DINK_NO_FMA tools/test_ctl_down_fused_m.cpp -o /tmp/test_ctl_down_fused_m_nf && ASAN_OPTIONS=detect_leaks=0 /tmp/test_ctl_down_fused_m_nf
#define INK_CDFM_HOST_ONLY 1
#include "../src/ctl_down_fused_m.hpp"
#undef INK_CDFM_HOST_ONLY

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

using namespace ink::cdfm;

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

// ---- Independent verbatim incumbent transcriptions (zero dependency on ink::cdfm arithmetic helpers!) -----------

[[gnu::noinline]] float inc_add(float a, float b) { return a + b; }
[[gnu::noinline]] float inc_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float inc_mac(float acc, float a, float b) {
#ifdef INK_NO_FMA
    const float p = inc_mul(a, b);
    return inc_add(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}

// Verbatim src/fused.hpp:1971 rms_norm_multi (unr=true, n=2304, w=nullptr, nrows=M)
void inc_rms_norm_m(const float *x, float *y, int M, int ldx, int ldy, float eps) {
    for (int t = 0; t < M; ++t) {
        const float *xr = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
        float *yr = y + static_cast<size_t>(t) * static_cast<size_t>(ldy);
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
            for (int o = 8; o > 0; o >>= 1) {
                float tmp[16];
                for (int lane = 0; lane < 16; ++lane) tmp[lane] = inc_add(sgv[lane], sgv[lane ^ o]);
                for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
            }
            slm[sid] = sgv[0];
        }
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot = inc_add(tot, slm[i]);
        const float scale = 1.0f / std::sqrt(tot / 2304.0f + eps);
        for (int l = 0; l < 256; ++l) {
            for (int u = 0; u < 9; ++u) {
                const int i = l + 256 * u;
                yr[i] = inc_mul(xv[l][u], scale);
            }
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

// Verbatim src/multi.hpp:74 gemvM_rows<pl::F32H, 1, M, false> (rows=64, cols=4608, ldx=4608, ldy=ld_z)
void inc_gemv_multi_m_f32h(const uint8_t *W, const float *x, int M, int ldx, float *y, int ldy) {
    for (int r = 0; r < 64; ++r) {
        std::array<std::array<float, 16>, M_MAX> acc{};
        for (int m = 0; m < M; ++m) acc[m].fill(0.0f);
        for (int lane = 0; lane < 16; ++lane) {
            for (int c = lane; c < 144; c += 16) {
                float o[32];
                inc_f32h_decode32(W + static_cast<size_t>(r) * 9216, c, o);
                for (int m = 0; m < M; ++m) {
                    const float *xm = x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(32 * c);
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) s = inc_mac(s, o[i], xm[i]);
                    acc[m][lane] = inc_add(acc[m][lane], s);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            float sgv[16];
            for (int lane = 0; lane < 16; ++lane) sgv[lane] = acc[m][lane];
            for (int o = 8; o > 0; o >>= 1) {
                float tmp[16];
                for (int lane = 0; lane < 16; ++lane) tmp[lane] = inc_add(sgv[lane], sgv[lane ^ o]);
                for (int lane = 0; lane < 16; ++lane) sgv[lane] = tmp[lane];
            }
            y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] = sgv[0];
        }
    }
}

void inc_ctl_down_m(const float *a, const float *b, const uint8_t *W, int M, float *z_out, int ld_z, float eps) {
    std::vector<float> h(static_cast<size_t>(M) * static_cast<size_t>(COLS), 0.0f);
    inc_rms_norm_m(a, h.data(), M, E, COLS, eps);
    inc_rms_norm_m(b, h.data() + E, M, E, COLS, eps);
    inc_gemv_multi_m_f32h(W, h.data(), M, COLS, z_out, ld_z);
}

// Aligned K_F32H weight buffer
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

ModuleInput mk_in(const float *a, const float *b, const uint8_t *W, float *z,
                  int M, int ld_z = ROWS, size_t a_cap = 0, size_t b_cap = 0, size_t z_cap = 0) {
    ModuleInput m{};
    m.a = a; m.b = b; m.W = W; m.z = z;
    m.rb = ROW_BYTES_F32H;
    m.rows = ROWS;
    m.cols = COLS;
    m.kind = KIND_F32H;
    m.gtype = TYPE_F32;
    m.ld_z = ld_z;
    m.a_floats = a_cap ? a_cap : static_cast<size_t>(M) * E;
    m.b_floats = b_cap ? b_cap : static_cast<size_t>(M) * E;
    m.w_bytes = W_BYTES_F32H;
    m.z_floats = z_cap ? z_cap : (static_cast<size_t>(M - 1) * static_cast<size_t>(ld_z) + ROWS);
    return m;
}

// ---- 1. Layout, bijection, bank-conflict, SLM budget & shared 8-MAC helper checks ------------------------------

void test_layout_and_helpers() {
    static_assert(sizeof(SlmF4) == 16 && alignof(SlmF4) == 16, "SlmF4 must be 16B sized and aligned");
    static_assert(SLM_X_VECS == 1152 && SLM_X_VECS * 4 == SLM_X_FLOATS, "SLM_X_VECS mismatch");
    static_assert(!std::is_default_constructible_v<Plan<1>> && !std::is_default_constructible_v<Plan<3>>,
                  "Plan must not be default-constructible");
    static_assert(!std::is_copy_assignable_v<Plan<1>> && !std::is_move_assignable_v<Plan<1>>, "Plan<1> must be immutable");
    static_assert(!std::is_copy_assignable_v<Plan<3>> && !std::is_move_assignable_v<Plan<3>>, "Plan<3> must be immutable");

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

    // 16-byte SLM alignment for BOTH token 0 and token 1 in TOK2
    {
        alignas(16) std::array<SlmF4, 2 * SLM_X_VECS> probe_slm{};
        const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(probe_slm.data());
        CHECK((base % 16u) == 0u, "SlmF4 SLM base not 16B aligned");
        for (int tk = 0; tk < 2; ++tk) {
            for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    for (int q4 = 0; q4 < 8; ++q4) {
                        const int off = slm_x_vec4_offset(j, lane, q4);
                        const int vidx = tk * SLM_X_VECS + slm_x_vec_index(j, lane, q4);
                        CHECK((off % 4) == 0 && vidx >= tk * SLM_X_VECS && vidx < (tk + 1) * SLM_X_VECS,
                              "bad vidx tk=%d vidx=%d", tk, vidx);
                        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(&probe_slm[vidx]);
                        CHECK((addr % 16u) == 0u, "SlmF4 addr not 16B aligned at tk=%d vidx=%d", tk, vidx);
                    }
                }
            }
        }
    }

    // Phase 1 & Phase 2 bank-conflict checks for BOTH token 0 and token 1 (SLM_X_FLOATS shift)
    for (int tk = 0; tk < 2; ++tk) {
        const int base_f = tk * SLM_X_FLOATS;
        for (int half = 0; half < 2; ++half) {
            for (int sid = 0; sid < NSG; ++sid) {
                for (int u = 0; u < NORM_MV; ++u) {
                    uint32_t bank_mask = 0;
                    for (int lane = 0; lane < SG_SIZE; ++lane) {
                        const int idx = half * E + sid * SG_SIZE + lane + WG_THREADS * u;
                        const int bank = (base_f + slm_x_index(idx)) & 31;
                        CHECK((bank_mask & (1u << bank)) == 0, "Phase 1 bank conflict tk=%d half=%d sid=%d u=%d", tk, half, sid, u);
                        bank_mask |= (1u << bank);
                    }
                }
            }
        }
        for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
            for (int q4 = 0; q4 < 8; ++q4) {
                std::array<int, 32> hits{};
                for (int lane = 0; lane < SG_SIZE; ++lane) {
                    const int off = base_f + slm_x_vec4_offset(j, lane, q4);
                    for (int r4 = 0; r4 < 4; ++r4) ++hits[(off + r4) & 31];
                }
                for (int b = 0; b < 32; ++b) CHECK(hits[b] == 2, "Phase 2 bank imbalance tk=%d j=%d q4=%d b=%d", tk, j, q4, b);
            }
        }
    }

    // SLM budget, task coverage, and slm_cs_index disjointness across Arm x RWG
    for (Arm arm : {Arm::TOK1, Arm::TOK2}) {
        const int ntk = arm_toks(arm);
        for (int rwg : {2, 4, 8}) {
            CHECK(wgs_per_mod_tok(rwg) * rwg == ROWS, "wgs_per_mod_tok(%d)*rwg != 64", rwg);
            CHECK(slm_scratch_floats(rwg, arm) >= 2 * NSG, "slm_sc too small for Phase 1");
            const int bytes = slm_total_bytes(rwg, arm);
            CHECK(bytes <= (arm == Arm::TOK1 ? 23040 : 46080), "SLM budget exceeded: arm=%s rwg=%d bytes=%d", arm_name(arm), rwg, bytes);

            std::vector<int> cs_seen(static_cast<size_t>(slm_scratch_floats(rwg, arm)), 0);
            for (int tk = 0; tk < ntk; ++tk) {
                for (int lr = 0; lr < rwg; ++lr) {
                    for (int j = 0; j < CHUNKS_PER_LANE; ++j) {
                        for (int lane = 0; lane < SG_SIZE; ++lane) {
                            const int idx = slm_cs_index(tk, lr, j, lane, rwg);
                            CHECK(idx >= 0 && idx < slm_scratch_floats(rwg, arm), "slm_cs_index out of range");
                            ++cs_seen[static_cast<size_t>(idx)];
                        }
                    }
                }
            }
            for (size_t i = 0; i < cs_seen.size(); ++i) {
                CHECK(cs_seen[i] == 1, "slm_cs_index not bijection at %zu (arm=%s rwg=%d)", i, arm_name(arm), rwg);
            }
        }
    }

    // Direct test of shared 8-MAC helper k_f32h_word4_accum (including NaN payload preservation)
    {
        const uint32_t w[4] = {0x3f80bf00u, 0xc0004040u, 0x00018000u, 0x3e80be00u};
        const SlmF4 x0{{1.25f, -0.75f, 0.33333334f, -2.5f}};
        const SlmF4 x1{{std::ldexp(1.0f, -130), -0.0f, 3.125f, -1.125f}};
        float ref = 0.125f;
        const float xs[8] = {x0.v[0], x0.v[1], x0.v[2], x0.v[3], x1.v[0], x1.v[1], x1.v[2], x1.v[3]};
        for (int k = 0; k < 4; ++k) {
            ref = inc_mac(ref, f32(w[k] << 16), xs[2 * k]);
            ref = inc_mac(ref, f32(w[k] & 0xffff0000u), xs[2 * k + 1]);
        }
        const float got = k_f32h_word4_accum(0.125f, w[0], w[1], w[2], w[3], x0, x1);
        CHECK(u32(got) == u32(ref), "k_f32h_word4_accum mismatch: want=%08x got=%08x", u32(ref), u32(got));

        // NaN payload test
        const uint32_t wn[4] = {0x3f803f80u, 0x7fc53f80u, 0x3f803f80u, 0x3f803f80u};
        float ref_n = 0.0f;
        for (int k = 0; k < 4; ++k) {
            ref_n = inc_mac(ref_n, f32(wn[k] << 16), xs[2 * k]);
            ref_n = inc_mac(ref_n, f32(wn[k] & 0xffff0000u), xs[2 * k + 1]);
        }
        const float got_n = k_f32h_word4_accum(0.0f, wn[0], wn[1], wn[2], wn[3], x0, x1);
        CHECK(u32(got_n) == u32(ref_n), "k_f32h_word4_accum NaN payload mismatch: want=%08x got=%08x", u32(ref_n), u32(got_n));
    }
}

// ---- 2. Bit-exact equivalence across ALL M = 2..8 x NM {1,3} x Arm {TOK1,TOK2} x RWG {2,4,8} -------------------

void check_case_1(const char *label, const float *a, const float *b, const AlignedW &W,
                  int M, int ld_z, float eps, uint64_t &digest) {
    // Allocate exact M * E input buffers so ASan immediately traps any OOB read past odd tails (M = 3, 5, 7)!
    const size_t ab_exact = static_cast<size_t>(M) * E;
    std::vector<float> a_exact(a, a + ab_exact);
    std::vector<float> b_exact;
    const float *pa = a_exact.data();
    const float *pb = pa;
    if (b != a) {
        b_exact.assign(b, b + ab_exact);
        pb = b_exact.data();
    }

    constexpr size_t G = 16;
    constexpr uint32_t GUARD_WORD = 0x7fc0beefu;
    const size_t z_total = static_cast<size_t>(M_MAX) * static_cast<size_t>(ld_z);
    std::vector<float> z_ref(z_total, f32(GUARD_WORD));
    inc_ctl_down_m(pa, pb, W.data.data(), M, z_ref.data(), ld_z, eps);
    for (int t = 0; t < M; ++t) digest = fnv_add(digest, z_ref.data() + static_cast<size_t>(t) * ld_z, ROWS);

    for (Arm arm : {Arm::TOK1, Arm::TOK2}) {
        for (int rwg : {2, 4, 8}) {
            std::vector<float> zraw(z_total + 2 * G, f32(GUARD_WORD));
            float *z = zraw.data() + G;
            const std::array<ModuleInput, 1> in1 = {mk_in(pa, pb, W.data.data(), z, M, ld_z)};
            const auto plan = Plan<1>::make(in1, M, rwg, arm, eps);
            eval_fused_host(plan);

            for (size_t i = 0; i < G; ++i) {
                CHECK(u32(zraw[i]) == GUARD_WORD && u32(zraw[G + z_total + i]) == GUARD_WORD,
                      "%s M=%d %s rwg=%d red-zone guard corrupted", label, M, arm_name(arm), rwg);
            }
            for (int t = 0; t < M_MAX; ++t) {
                for (int r = 0; r < ld_z; ++r) {
                    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                    const bool live = (t < M) && (r < ROWS);
                    if (live) {
                        ++g_words_checked;
                        CHECK(u32(z[idx]) == u32(z_ref[idx]),
                              "%s nm=1 M=%d ld_z=%d %s rwg=%d t=%d r=%d diff: want=%08x got=%08x",
                              label, M, ld_z, arm_name(arm), rwg, t, r, u32(z_ref[idx]), u32(z[idx]));
                    } else {
                        CHECK(u32(z[idx]) == GUARD_WORD,
                              "%s nm=1 M=%d ld_z=%d %s rwg=%d inactive/pad (t=%d,r=%d) corrupted: got=%08x",
                              label, M, ld_z, arm_name(arm), rwg, t, r, u32(z[idx]));
                    }
                }
            }
        }
    }
}

void check_case_3(const char *label, const float *const a[3], const float *const b[3],
                  const AlignedW *const W[3], int M, int ld_z, float eps, uint64_t &digest) {
    // Allocate exact M * E input buffers (preserving SWA shared-a aliasing) so ASan traps any OOB read past odd tails!
    const size_t ab_exact = static_cast<size_t>(M) * E;
    std::array<std::vector<float>, 3> a_exact, b_exact;
    const float *pa[3] = {nullptr, nullptr, nullptr};
    const float *pb[3] = {nullptr, nullptr, nullptr};
    for (int m = 0; m < 3; ++m) {
        if (m > 0 && a[m] == a[0]) {
            pa[m] = pa[0];
        } else {
            a_exact[m].assign(a[m], a[m] + ab_exact);
            pa[m] = a_exact[m].data();
        }
        b_exact[m].assign(b[m], b[m] + ab_exact);
        pb[m] = b_exact[m].data();
    }

    constexpr size_t G = 16;
    constexpr uint32_t GUARD_WORD = 0x7fc0faceu;
    const size_t z_total = static_cast<size_t>(M_MAX) * static_cast<size_t>(ld_z);
    std::array<std::vector<float>, 3> z_ref;
    for (int m = 0; m < 3; ++m) {
        z_ref[m].assign(z_total, f32(GUARD_WORD));
        inc_ctl_down_m(pa[m], pb[m], W[m]->data.data(), M, z_ref[m].data(), ld_z, eps);
        for (int t = 0; t < M; ++t) digest = fnv_add(digest, z_ref[m].data() + static_cast<size_t>(t) * ld_z, ROWS);
    }

    for (Arm arm : {Arm::TOK1, Arm::TOK2}) {
        for (int rwg : {2, 4, 8}) {
            std::array<std::vector<float>, 3> zraw;
            std::array<ModuleInput, 3> in3{};
            for (int m = 0; m < 3; ++m) {
                zraw[m].assign(z_total + 2 * G, f32(GUARD_WORD));
                in3[m] = mk_in(pa[m], pb[m], W[m]->data.data(), zraw[m].data() + G, M, ld_z);
            }
            const auto plan = Plan<3>::make(in3, M, rwg, arm, eps);
            eval_fused_host(plan);

            for (int m = 0; m < 3; ++m) {
                for (size_t i = 0; i < G; ++i) {
                    CHECK(u32(zraw[m][i]) == GUARD_WORD && u32(zraw[m][G + z_total + i]) == GUARD_WORD,
                          "%s nm=3 M=%d %s rwg=%d mod=%d red-zone guard corrupted", label, M, arm_name(arm), rwg, m);
                }
                const float *z = zraw[m].data() + G;
                for (int t = 0; t < M_MAX; ++t) {
                    for (int r = 0; r < ld_z; ++r) {
                        const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                        const bool live = (t < M) && (r < ROWS);
                        if (live) {
                            ++g_words_checked;
                            CHECK(u32(z[idx]) == u32(z_ref[m][idx]),
                                  "%s nm=3 M=%d ld_z=%d %s rwg=%d mod=%d t=%d r=%d diff: want=%08x got=%08x",
                                  label, M, ld_z, arm_name(arm), rwg, m, t, r, u32(z_ref[m][idx]), u32(z[idx]));
                        } else {
                            CHECK(u32(z[idx]) == GUARD_WORD,
                                  "%s nm=3 M=%d ld_z=%d %s rwg=%d mod=%d inactive/pad (t=%d,r=%d) corrupted",
                                  label, M, ld_z, arm_name(arm), rwg, m, t, r);
                        }
                    }
                }
            }
        }
    }
}

void fill_edge_token(float *dst, int variant) {
    switch (variant % 8) {
    case 0:
        std::fill(dst, dst + E, 0.0f);
        break;
    case 1:
        std::fill(dst, dst + E, -0.0f);
        break;
    case 2:
        for (int i = 0; i < E; ++i) {
            dst[i] = ((i & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, -140 - (i % 9));
        }
        break;
    case 3:
        for (int i = 0; i < E; ++i) {
            const int r = i % 4;
            dst[i] = (r == 0) ? std::ldexp(1.0f, 45)
                   : (r == 1 ? -std::ldexp(1.0f, 45)
                             : (r == 2 ? (1.0f + std::ldexp(1.0f, -23)) : -(1.0f - std::ldexp(1.0f, -23))));
        }
        break;
    case 4:
        fill_rand_f32(dst, E, 0x55550000u + static_cast<uint32_t>(variant));
        dst[0] = std::numeric_limits<float>::infinity();
        dst[257] = -std::numeric_limits<float>::infinity();
        dst[E - 1] = -0.0f;
        break;
    case 5:
        fill_rand_f32(dst, E, 0x66660000u + static_cast<uint32_t>(variant));
        dst[3] = f32(0x7fc00000u);
        dst[259] = f32(0x7fc12345u + static_cast<uint32_t>(variant));
        break;
    case 6:
        for (int i = 0; i < E; ++i) dst[i] = ((i & 1) ? 1.0f : -1.0f) * std::ldexp(1.0f, -135);
        dst[13] = f32(0x7fa01234u + static_cast<uint32_t>(variant));
        break;
    default:
        for (int i = 0; i < E; ++i) {
            dst[i] = (i % 17 == 0) ? std::ldexp(1.0f, 55)
                                   : ((i % 17 == 1) ? -std::ldexp(1.0f, 55) : std::ldexp(1.0f, -126));
        }
        break;
    }
}

void test_bit_exactness(uint64_t &digest) {
    AlignedW W0, W1, W2, Wnan;
    W0.fill_random(0x11111111u);
    W1.fill_random(0x22222222u);
    W2.fill_random(0x33333333u);
    Wnan.fill_random(0x44444444u);
    Wnan.set_hi16(0, 0, 0x8000u);    // -0.0f
    Wnan.set_hi16(1, 5, 0x0001u);    // subnormal
    Wnan.set_hi16(2, 33, 0x7f80u);   // +Inf
    Wnan.set_hi16(3, 65, 0xff80u);   // -Inf
    Wnan.set_hi16(4, 97, 0x7fc1u);   // NaN payload A
    Wnan.set_hi16(5, 129, 0xffd2u);  // NaN payload B
    Wnan.set_hi16(6, 2304, 0x7fa3u); // sNaN payload in b-half

    std::vector<float> a0(M_MAX * E), a1(M_MAX * E), a2(M_MAX * E);
    std::vector<float> b0(M_MAX * E), b1(M_MAX * E), b2(M_MAX * E);
    fill_rand_f32(a0.data(), a0.size(), 101u);
    fill_rand_f32(a1.data(), a1.size(), 102u);
    fill_rand_f32(a2.data(), a2.size(), 103u);
    fill_rand_f32(b0.data(), b0.size(), 201u);
    fill_rand_f32(b1.data(), b1.size(), 202u);
    fill_rand_f32(b2.data(), b2.size(), 203u);

    const float *as_dist[3] = {a0.data(), a1.data(), a2.data()};
    const float *as_swa[3] = {a0.data(), a0.data(), a0.data()};
    const float *bs_all[3] = {b0.data(), b1.data(), b2.data()};
    const AlignedW *ws_all[3] = {&W0, &W1, &W2};
    const AlignedW *ws_same[3] = {&W0, &W0, &W0};

    // Sweep EVERY M = 2..8 (even pairs and odd tails 3, 5, 7!) on MLP, full-attn, SWA shared-a, a==b, shared-W
    for (int M = M_MIN; M <= M_MAX; ++M) {
        check_case_1("rand_mlp", a0.data(), b0.data(), W0, M, ROWS, DEFAULT_EPS, digest);
        check_case_3("rand_attn_full", as_dist, bs_all, ws_all, M, ROWS, DEFAULT_EPS, digest);
        check_case_3("rand_attn_swa", as_swa, bs_all, ws_all, M, ROWS, DEFAULT_EPS, digest);
    }
    // Padded ld_z = 96 + aliasing cases across ALL M = 2..8 (including M = 4, 6!)
    for (int M = M_MIN; M <= M_MAX; ++M) {
        check_case_1("padded_ldz_mlp", a0.data(), a0.data(), W0, M, 96, DEFAULT_EPS, digest);
        check_case_3("padded_ldz_shared_W", as_swa, bs_all, ws_same, M, 96, DEFAULT_EPS, digest);
    }

    // Diverse per-token edge suite: token 0..7 each get a DIFFERENT edge regime (catches any token mixing in TOK2!)
    std::vector<float> ea0(M_MAX * E), ea1(M_MAX * E), ea2(M_MAX * E);
    std::vector<float> eb0(M_MAX * E), eb1(M_MAX * E), eb2(M_MAX * E);
    for (int t = 0; t < M_MAX; ++t) {
        fill_edge_token(ea0.data() + static_cast<size_t>(t) * E, t);
        fill_edge_token(eb0.data() + static_cast<size_t>(t) * E, t + 1);
        fill_edge_token(ea1.data() + static_cast<size_t>(t) * E, t + 2);
        fill_edge_token(eb1.data() + static_cast<size_t>(t) * E, t + 3);
        fill_edge_token(ea2.data() + static_cast<size_t>(t) * E, t + 4);
        fill_edge_token(eb2.data() + static_cast<size_t>(t) * E, t + 5);
    }
    const float *eas[3] = {ea0.data(), ea1.data(), ea2.data()};
    const float *ebs[3] = {eb0.data(), eb1.data(), eb2.data()};
    const AlignedW *ews[3] = {&Wnan, &W1, &W2};
    for (int M = M_MIN; M <= M_MAX; ++M) {
        check_case_1("edge_tokens_Wnan", ea0.data(), eb0.data(), Wnan, M, ROWS, DEFAULT_EPS, digest);
        check_case_3("edge_3mod_Wnan", eas, ebs, ews, M, ROWS, DEFAULT_EPS, digest);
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
    std::vector<float> a0(M_MAX * E, 0.0f), b0(M_MAX * E, 0.0f);
    std::vector<float> z0(M_MAX * 128, 0.0f), z1(M_MAX * 128, 0.0f), z2(M_MAX * 128, 0.0f);
    const ModuleInput good5 = mk_in(a0.data(), b0.data(), W0.data.data(), z0.data(), 5, ROWS);

    // Legal plans for TOK1 & TOK2
    {
        const auto p1 = Plan<1>::make({good5}, 5, 4, Arm::TOK1, DEFAULT_EPS);
        CHECK(p1.valid() && p1.nm() == 1 && p1.ntok() == 5 && p1.rwg() == 4 && p1.arm() == Arm::TOK1 &&
              p1.tok_groups() == 5 && p1.wgs_per_mod_tok() == 16 && p1.total_wgs() == 80, "valid Plan<1> TOK1");
        const auto p2 = Plan<3>::make({good5,
                                       mk_in(a0.data(), b0.data(), W1.data.data(), z1.data(), 5, ROWS),
                                       mk_in(a0.data(), b0.data(), W2.data.data(), z2.data(), 5, ROWS)},
                                      5, 8, Arm::TOK2, DEFAULT_EPS);
        CHECK(p2.valid() && p2.nm() == 3 && p2.ntok() == 5 && p2.rwg() == 8 && p2.arm() == Arm::TOK2 &&
              p2.tok_groups() == 3 && p2.wgs_per_mod_tok() == 8 && p2.total_wgs() == 72, "valid Plan<3> TOK2");
    }

    // Bad ntok, rwg, arm, eps
    expect_throw("ntok=0", [&] { (void)Plan<1>::make({good5}, 0, 4, Arm::TOK1); });
    expect_throw("ntok=1", [&] { (void)Plan<1>::make({good5}, 1, 4, Arm::TOK1); });
    expect_throw("ntok=9", [&] { (void)Plan<1>::make({mk_in(a0.data(), b0.data(), W0.data.data(), z0.data(), 8)}, 9, 4, Arm::TOK1); });
    expect_throw("rwg=1", [&] { (void)Plan<1>::make({good5}, 5, 1, Arm::TOK1); });
    expect_throw("rwg=3", [&] { (void)Plan<1>::make({good5}, 5, 3, Arm::TOK2); });
    expect_throw("rwg=16", [&] { (void)Plan<1>::make({good5}, 5, 16, Arm::TOK2); });
    expect_throw("bad arm", [&] { (void)Plan<1>::make({good5}, 5, 4, static_cast<Arm>(3)); });
    expect_throw("eps=-1e-6", [&] { (void)Plan<1>::make({good5}, 5, 4, Arm::TOK1, -1e-6f); });
    expect_throw("eps=NaN", [&] { (void)Plan<1>::make({good5}, 5, 4, Arm::TOK1, std::numeric_limits<float>::quiet_NaN()); });
    expect_throw("eps=Inf", [&] { (void)Plan<1>::make({good5}, 5, 4, Arm::TOK1, std::numeric_limits<float>::infinity()); });

    // Null pointers
    expect_throw("null a", [&] { auto m = good5; m.a = nullptr; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("null b", [&] { auto m = good5; m.b = nullptr; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("null W", [&] { auto m = good5; m.W = nullptr; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("null z", [&] { auto m = good5; m.z = nullptr; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });

    // Wrong kind / gtype / shape / rb / ld_z
    expect_throw("non-K_F32H", [&] { auto m = good5; m.kind = 0; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("non-G_F32", [&] { auto m = good5; m.gtype = 30; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("rows=32", [&] { auto m = good5; m.rows = 32; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("cols=2304", [&] { auto m = good5; m.cols = 2304; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("rb=18432", [&] { auto m = good5; m.rb = 18432; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("ld_z=0", [&] { auto m = good5; m.ld_z = 0; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("ld_z=63", [&] { auto m = good5; m.ld_z = 63; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("ld_z>MAX", [&] { auto m = good5; m.ld_z = MAX_LD_Z + 1; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });

    // Omitted (default-zero) capacities/ld_z must NEVER silently pass!
    expect_throw("default-zero capacities", [&] {
        ModuleInput m{};
        m.a = a0.data(); m.b = b0.data(); m.W = W0.data.data(); m.z = z0.data();
        m.rb = ROW_BYTES_F32H; m.rows = ROWS; m.cols = COLS; m.kind = KIND_F32H; m.gtype = TYPE_F32;
        (void)Plan<1>::make({m}, 5, 4, Arm::TOK1);
    });

    // Insufficient capacities (exact boundary M*E - 1, (M-1)*ld_z + 64 - 1)
    expect_throw("a_floats<M*E", [&] { auto m = good5; m.a_floats = 5 * E - 1; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("b_floats<M*E", [&] { auto m = good5; m.b_floats = 5 * E - 1; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("w_bytes<W_BYTES_F32H", [&] { auto m = good5; m.w_bytes = W_BYTES_F32H - 2; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("z_floats<M*64", [&] { auto m = good5; m.z_floats = 5 * ROWS - 1; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("z_floats<(M-1)*ld_z+64", [&] {
        auto m = mk_in(a0.data(), b0.data(), W0.data.data(), z0.data(), 5, 96);
        m.z_floats = 4 * 96 + 63;
        (void)Plan<1>::make({m}, 5, 4, Arm::TOK2);
    });

    // Alignment rejections
    expect_throw("W misaligned (+2)", [&] { auto m = good5; m.W = W0.data.data() + 2; (void)Plan<1>::make({m}, 5, 4, Arm::TOK1); });
    expect_throw("W misaligned (+8)", [&] { auto m = good5; m.W = W0.data.data() + 8; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("a misaligned (+1B)", [&] {
        auto m = good5;
        m.a = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(a0.data()) + 1);
        (void)Plan<1>::make({m}, 5, 4, Arm::TOK1);
    });
    expect_throw("z misaligned (+2B)", [&] {
        auto m = good5;
        m.z = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(z0.data()) + 2);
        (void)Plan<1>::make({m}, 5, 4, Arm::TOK1);
    });

    // Multi-token overlap rejections (same-module & cross-module, including token 4 tail overlap!)
    expect_throw("z overlaps a[4]", [&] { auto m = good5; m.z = a0.data() + 4 * E + 100; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("z overlaps b[4]", [&] { auto m = good5; m.z = b0.data() + 5 * E - 1; (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("z overlaps W", [&] { auto m = good5; m.z = reinterpret_cast<float *>(W0.data.data() + 16); (void)Plan<1>::make({m}, 5, 4, Arm::TOK2); });
    expect_throw("z[0] overlaps z[1] at last token", [&] {
        std::vector<float> zbig(10 * ROWS, 0.0f);
        (void)Plan<3>::make({mk_in(a0.data(), b0.data(), W0.data.data(), zbig.data(), 5, ROWS),
                             mk_in(a0.data(), b0.data(), W1.data.data(), zbig.data() + 5 * ROWS - 1, 5, ROWS),
                             mk_in(a0.data(), b0.data(), W2.data.data(), z2.data(), 5, ROWS)},
                            5, 4, Arm::TOK2);
    });
    expect_throw("z[2] overlaps W[0]", [&] {
        (void)Plan<3>::make({good5,
                             mk_in(a0.data(), b0.data(), W1.data.data(), z1.data(), 5, ROWS),
                             mk_in(a0.data(), b0.data(), W2.data.data(), reinterpret_cast<float *>(W0.data.data()), 5, ROWS)},
                            5, 8, Arm::TOK1);
    });

    // Address-range overflow rejection
    expect_throw("z range wrap", [&] {
        auto m = good5;
        m.z = reinterpret_cast<float *>(std::numeric_limits<std::uintptr_t>::max() - 63u);
        (void)Plan<1>::make({m}, 5, 4, Arm::TOK2);
    });
}

// ---- 4. Unmutated control + 16 deliberate mutants (each MUST diverge from incumbent!) --------------------------

bool differs_vec(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return true;
    for (size_t i = 0; i < a.size(); ++i) if (u32(a[i]) != u32(b[i])) return true;
    return false;
}

void test_mutants() {
    constexpr int M_TEST = 3; // 1 full TOK2 pair (t0=0, t1=1) + 1 odd tail (t0=2)!
    AlignedW W;
    W.fill_random(0x98765432u);
    std::vector<float> a(M_TEST * E, 0.0f), b(M_TEST * E, 0.0f);

    // Token 0: crafted sparse-in-a + small-RMS-in-b witness so EVERY arithmetic mutant fires cleanly!
    a[0] = 4096.0f;
    for (int u = 1; u < 9; ++u) a[256 * u] = 0.75f;
    a[1] = 0.75f; a[2] = 0.75f; a[8] = 0.75f; a[9] = 0.75f; a[10] = 0.75f;
    for (int sid = 1; sid < 16; ++sid) a[sid * 16] = 0.75f;
    for (int i = 0; i < E; ++i) {
        const float base_b = (static_cast<float>((i * 53) % 97) - 48.0f) / 29.0f;
        b[i] = base_b * 1e-3f;
    }
    b[0] = 1.0f / 1024.0f + std::ldexp(1.0f, -33);
    b[1] = std::ldexp(1.0f, -11) / 3.0f;
    b[257] = -std::ldexp(1.0f, -11) / 7.0f;

    // Tokens 1 & 2: distinct magnitudes so token-pair/tail mutants (kinds 14..16) fire cleanly!
    fill_rand_f32(a.data() + 1 * E, E, 0xaaaa1111u, 1.0f / 64.0f);
    fill_rand_f32(b.data() + 1 * E, E, 0xbbbb2222u, 1.0f / 128.0f);
    fill_rand_f32(a.data() + 2 * E, E, 0xcccc3333u, 1.0f / 32.0f);
    fill_rand_f32(b.data() + 2 * E, E, 0xdddd4444u, 1.0f / 16.0f);

    std::vector<float> ref(M_TEST * ROWS, 0.0f);
    inc_ctl_down_m(a.data(), b.data(), W.data.data(), M_TEST, ref.data(), ROWS, DEFAULT_EPS);

    // Mutated multi-row TOK2 model (kind == 0 is the exact unmutated control!)
    auto run_mutant = [&](int kind) -> std::vector<float> {
        std::vector<float> out(M_TEST * ROWS, 0.0f);
        for (int tg = 0; tg < (M_TEST + 1) / 2; ++tg) {
            const int t0 = 2 * tg;
            const int t1 = t0 + 1;
            const bool has_t1 = (t1 < M_TEST);

            std::array<std::array<float, COLS>, 2> norm{};
            float sc_saved[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};

            const int n_here = has_t1 ? 2 : 1;
            for (int tk = 0; tk < n_here; ++tk) {
                const int tok = (tk == 0) ? t0 : t1;
                for (int half = 0; half < 2; ++half) {
                    const float *src = (half == 0 ? a.data() : b.data()) + static_cast<size_t>(tok) * E;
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
                        if (kind == 3) { // Mutant 3: ascending SG butterfly (1,2,4,8)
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
                    float sc = (kind == 6) ? (1.0f / (std::sqrt(tot / 2304.0f) + eps_use)) // Mutant 6: eps outside sqrt
                                           : (1.0f / std::sqrt(tot / 2304.0f + eps_use));
                    sc_saved[tk][half] = sc;
                    if (kind == 16 && tk == 1) sc = sc_saved[0][half]; // Mutant 16: TOK2 reuses stale t0 RMS scale for t1!
                    for (int i = 0; i < E; ++i) {
                        norm[tk][half * E + i] = (kind == 13) ? src[i] : (src[i] * sc);
                    }
                }
            }

            // Phase 2 & 3
            for (int tk = 0; tk < n_here; ++tk) {
                const int tok = (tk == 0) ? t0 : t1;
                if (kind == 15 && tg == 1) continue; // Mutant 15: drops odd tail token t0 = 2!
                const int src_tk = (kind == 14 && tk == 1) ? 0 : tk; // Mutant 14: TOK2 reads slm_x[0..] instead of slm_x[1152..] for t1!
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
                                for (int i = 31; i >= 0; --i) s = mac_f32(s, o[i], norm[src_tk][32 * c + i]);
                            } else if (kind == 8) { // Mutant 8: opposite FMA mode
                                for (int i = 0; i < 32; ++i) {
#ifdef INK_NO_FMA
                                    s = std::fma(o[i], norm[src_tk][32 * c + i], s);
#else
                                    const float p = o[i] * norm[src_tk][32 * c + i];
                                    s = s + p;
#endif
                                }
                            } else if (kind == 9) { // Mutant 9: swap even/odd hi16 decode pair
                                for (int i = 0; i < 32; i += 2) {
                                    s = mac_f32(s, o[i + 1], norm[src_tk][32 * c + i]);
                                    s = mac_f32(s, o[i], norm[src_tk][32 * c + i + 1]);
                                }
                            } else if (kind == 13) { // Mutant 13: fold RMS scale into W instead of rounding x*scale
                                const float sc = (32 * c < E) ? sc_saved[src_tk][0] : sc_saved[src_tk][1];
                                for (int i = 0; i < 32; ++i) s = mac_f32(s, o[i] * sc, norm[src_tk][32 * c + i]);
                            } else {
                                for (int i = 0; i < 32; ++i) s = mac_f32(s, o[i], norm[src_tk][32 * c + i]);
                            }
                            cs[j] = s;
                        }
                        if (kind == 10) { // Mutant 10: descending chunk-turn fold (8..0)
                            float acc = 0.0f;
                            for (int j = 8; j >= 0; --j) acc += cs[j];
                            sgv[lane] = acc;
                        } else if (kind == 11) { // Mutant 11: tree-paired chunk-turn fold
                            const float p0 = (cs[0] + cs[1]) + (cs[2] + cs[3]);
                            const float p1 = (cs[4] + cs[5]) + (cs[6] + cs[7]);
                            sgv[lane] = (p0 + p1) + cs[8];
                        } else {
                            sgv[lane] = fold_9(cs);
                        }
                    }
                    if (kind == 12) { // Mutant 12: linear lane fold instead of SG16 XOR butterfly
                        float v = 0.0f;
                        for (int lane = 0; lane < 16; ++lane) v += sgv[lane];
                        out[static_cast<size_t>(tok) * ROWS + r] = v;
                    } else {
                        sg_xor_butterfly_16(sgv);
                        out[static_cast<size_t>(tok) * ROWS + r] = sgv[0];
                    }
                }
            }
        }
        return out;
    };

    // Unmutated control (kind == 0) MUST match independent oracle with 0 differing bits BEFORE crediting mutants!
    {
        const auto ctrl = run_mutant(0);
        CHECK(!differs_vec(ref, ctrl), "mutant #0 (unmutated control) diverged from independent oracle!");
    }

    const char *mutant_names[16] = {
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
        "tok2_t1_wrong_slm_offset",
        "tok2_drop_odd_tail",
        "tok2_stale_t0_rms_scale",
    };
    int killed = 0;
    for (int k = 1; k <= 16; ++k) {
        const auto m_out = run_mutant(k);
        const bool caught = differs_vec(ref, m_out);
        CHECK(caught, "mutant #%d (%s) was NOT caught by bit-exact comparison!", k, mutant_names[k - 1]);
        if (caught) ++killed;
    }
    std::printf("MUTANTS build=%s control=EXACT killed=%d/16\n", BUILD_MODE, killed);
}

#undef CHECK

} // namespace

int main() {
    uint64_t digest = 14695981039346656037ull;
    test_layout_and_helpers();
    test_bit_exactness(digest);
    test_validation();
    test_mutants();

    std::printf("DIGEST build=%s test_ctl_down_fused_m fnv1a64=%016llx words=%llu checks=%ld fails=%d\n",
                BUILD_MODE,
                static_cast<unsigned long long>(digest),
                static_cast<unsigned long long>(g_words_checked),
                g_checks,
                g_fails);
    if (g_fails != 0) {
        std::printf("RESULT FAIL (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("RESULT PASS (build=%s, 0 failures)\n", BUILD_MODE);
    return 0;
}
