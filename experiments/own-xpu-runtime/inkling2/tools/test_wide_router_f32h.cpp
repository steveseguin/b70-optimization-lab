#define INK_WRF_HOST_ONLY 1
#include "../src/wide_router_f32h.hpp"
#undef INK_WRF_HOST_ONLY

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wrf = ink::wrf;

static uint64_t g_checks = 0, g_words = 0, g_fails = 0;
static uint64_t g_digest = 0xcbf29ce484222325ull;

static void mix_u64(uint64_t v) noexcept {
    g_digest ^= v;
    g_digest *= 0x100000001b3ull;
}
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
template <class F> static void must_throw(F &&f, const char *what) {
    bool caught = false;
    try { f(); } catch (const std::exception &) { caught = true; }
    check(caught, what);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) noexcept {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

// Reference verbatim gemv_v(K_F32H) / dense_t(K_F32H) reduction order
static void ref_f32h_gemv(const uint8_t *W, const float *x, int ldx, float *y, int ldy, int ntok) {
    for (int t = 0; t < ntok; ++t) {
        const float *xt = x + static_cast<size_t>(t) * ldx;
        for (int r = 0; r < wrf::ROWS; ++r) {
            const uint8_t *rp = W + static_cast<size_t>(r) * wrf::ROW_BYTES_F32H;
            float lane_acc[16]{};
            for (int lane = 0; lane < 16; ++lane) {
                float acc = 0.0f;
                for (int c = lane; c < wrf::CHUNKS; c += 16) {
                    const uint8_t *cp = rp + static_cast<size_t>(c) * 64u;
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        uint16_t hi16 = 0;
                        std::memcpy(&hi16, cp + static_cast<size_t>(i) * 2u, 2u);
                        const float w = std::bit_cast<float>(static_cast<uint32_t>(hi16) << 16);
                        s = wrf::mac_f32(s, w, xt[32 * c + i]);
                    }
                    acc = wrf::add_f32(acc, s);
                }
                lane_acc[lane] = acc;
            }
            wrf::sg_xor_butterfly_16(lane_acc);
            y[static_cast<size_t>(t) * ldy + r] = lane_acc[0];
        }
    }
}

int main() {
    // 1. Verify exact SLM swizzle bijection on [0, 2304), 16B SlmF4 alignment, and 32-dword-bank checks
    //    matching tools/test_ctl_down_fused_m.cpp:271 across both TOK2_R16 token slots (SLM_X_FLOATS = 2304).
    {
        std::vector<int> seen(wrf::COLS, 0);
        for (int idx = 0; idx < wrf::COLS; ++idx) {
            const int dst = wrf::slm_x_float_index(idx);
            check(dst >= 0 && dst < wrf::COLS, "slm_x_float_index in bounds");
            if (dst >= 0 && dst < wrf::COLS) ++seen[dst];
        }
        bool bij = true;
        for (int c : seen) if (c != 1) bij = false;
        check(bij, "slm_x_float_index exact bijection on [0, 2304)");

        // 16-byte alignment check for both TOK2_R16 token slots x all (j, lane, q4)
        alignas(16) std::array<wrf::SlmF4, 2 * wrf::SLM_X_VECS> probe_slm{};
        bool align_ok = (reinterpret_cast<uintptr_t>(probe_slm.data()) % 16u) == 0u;
        for (int tk = 0; tk < 2 && align_ok; ++tk) {
            for (int j = 0; j < 5 && align_ok; ++j) {
                const int nl = j < wrf::FULL_BANDS ? 16 : wrf::TAIL_LANES;
                for (int q4 = 0; q4 < 8 && align_ok; ++q4) {
                    for (int lane = 0; lane < nl && align_ok; ++lane) {
                        const int vidx = tk * wrf::SLM_X_VECS + wrf::slm_x_vec_index(j, lane, q4);
                        if (vidx < tk * wrf::SLM_X_VECS || vidx >= (tk + 1) * wrf::SLM_X_VECS) { align_ok = false; break; }
                        if ((reinterpret_cast<uintptr_t>(&probe_slm[static_cast<size_t>(vidx)]) % 16u) != 0u) align_ok = false;
                    }
                }
            }
        }
        check(align_ok, "SlmF4 16B alignment across both TOK2_R16 token slots");

        // Phase 1 scalar-store 32-bank check: 16 distinct dword banks per SG16 store group
        bool p1_ok = true;
        for (int tk = 0; tk < 2 && p1_ok; ++tk) {
            const int base_f = tk * wrf::SLM_X_VECS * 4;
            for (int sid = 0; sid < wrf::NSG && p1_ok; ++sid) {
                for (int u = 0; u < wrf::LOAD_ITERS && p1_ok; ++u) {
                    uint32_t bank_mask = 0u;
                    for (int lane = 0; lane < wrf::SG_SIZE; ++lane) {
                        const int idx = u * wrf::WG_THREADS + sid * wrf::SG_SIZE + lane;
                        const int bank = (base_f + wrf::slm_x_float_index(idx)) & 31;
                        if (bank_mask & (1u << bank)) { p1_ok = false; break; }
                        bank_mask |= (1u << bank);
                    }
                }
            }
        }
        check(p1_ok, "Phase 1 scalar stores hit 16 distinct dword banks per SG16 group");

        // Phase 2 vector-read 32-bank check: 2 hits/bank in full band (16 lanes x 4 dwords = 64), 1 hit/bank in 8-lane tail (32)
        bool p2_full_ok = true, p2_tail_ok = true;
        for (int tk = 0; tk < 2; ++tk) {
            const int base_f = tk * wrf::SLM_X_VECS * 4;
            for (int j = 0; j < 5; ++j) {
                const int nl = j < wrf::FULL_BANDS ? 16 : wrf::TAIL_LANES;
                const int expect = j < wrf::FULL_BANDS ? 2 : 1;
                for (int q4 = 0; q4 < 8; ++q4) {
                    std::array<int, 32> hits{};
                    for (int lane = 0; lane < nl; ++lane) {
                        const int off = base_f + (wrf::slm_x_vec_index(j, lane, q4) << 2);
                        for (int r4 = 0; r4 < 4; ++r4) ++hits[(off + r4) & 31];
                    }
                    for (int b = 0; b < 32; ++b) {
                        if (hits[b] != expect) {
                            if (j < wrf::FULL_BANDS) p2_full_ok = false;
                            else p2_tail_ok = false;
                        }
                    }
                }
            }
        }
        check(p2_full_ok, "Phase 2 full-band SlmF4 reads hit every bank exactly 2 times");
        check(p2_tail_ok, "Phase 2 tail-band SlmF4 reads hit every bank exactly 1 time");
    }

    // 2. Exactness sweep across ALL 24 widths M in [9, 32] on production Arm::TOK2_R16 (non-tight ldx/ldy + row padding + unused guard rows)
    Rng rng(0x23020001ull);
    std::vector<uint8_t> wbuf(wrf::W_BYTES_F32H + 64u, 0);
    uint8_t *W = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(wbuf.data()) + 63u) & ~uintptr_t{63});
    for (size_t i = 0; i < wrf::W_BYTES_F32H; i += 2) {
        const float v = rng.uniform(-2.0f, 2.0f);
        const uint16_t hi = static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
        std::memcpy(W + i, &hi, 2u);
    }

    const int ldx = wrf::COLS + 16;
    const int ldy = wrf::ROWS + 16;
    const int y_alloc_rows = wrf::M_MAX + 2; // retain 2 guard token rows even at M = 32
    std::vector<float> X(static_cast<size_t>(wrf::M_MAX) * ldx, 0.0f);
    for (int t = 0; t < wrf::M_MAX; ++t) {
        for (int c = 0; c < wrf::COLS; ++c) {
            float v = rng.uniform(-1.5f, 1.5f);
            if (t == 0 && c < 32) v = -0.0f;
            if (t == 1 && c == 2048) v = 0.0f;
            X[static_cast<size_t>(t) * ldx + c] = v;
        }
    }

    const uint32_t SENT_REF_U32 = 0x7FC0A5A5u;
    const uint32_t SENT_CAND_U32 = 0x7FC0B101u;

    for (int ntok = wrf::M_MIN; ntok <= wrf::M_MAX; ++ntok) {
        std::vector<float> Y_ref(static_cast<size_t>(y_alloc_rows) * ldy, std::bit_cast<float>(SENT_REF_U32));
        ref_f32h_gemv(W, X.data(), ldx, Y_ref.data(), ldy, ntok);

        const float sent = std::bit_cast<float>(SENT_CAND_U32);
        std::vector<float> Y_cand(static_cast<size_t>(y_alloc_rows) * ldy, sent);
        wrf::Spec sp{};
        sp.W = W; sp.rb = wrf::ROW_BYTES_F32H; sp.w_bytes = wrf::W_BYTES_F32H;
        sp.rows = wrf::ROWS; sp.cols = wrf::COLS; sp.kind = wrf::KIND_F32H; sp.gtype = wrf::TYPE_F32;
        sp.x = X.data(); sp.ldx = ldx; sp.x_floats = X.size();
        sp.y = Y_cand.data(); sp.ldy = ldy; sp.y_floats = Y_cand.size();
        sp.ntok = ntok;
        const wrf::Plan p = wrf::Plan::make(sp, wrf::Arm::TOK2_R16);
        wrf::host::eval_host<0>(p);

        size_t live_diffs = 0, pad_diffs = 0, tail_diffs = 0;
        for (int t = 0; t < ntok; ++t) {
            for (int r = 0; r < wrf::ROWS; ++r) {
                const size_t idx = static_cast<size_t>(t) * ldy + r;
                const uint32_t bc = std::bit_cast<uint32_t>(Y_cand[idx]);
                const uint32_t br = std::bit_cast<uint32_t>(Y_ref[idx]);
                if (bc != br) ++live_diffs;
                mix_u64(bc);
                ++g_words;
            }
            for (int r = wrf::ROWS; r < ldy; ++r) {
                const size_t idx = static_cast<size_t>(t) * ldy + r;
                if (std::bit_cast<uint32_t>(Y_cand[idx]) != SENT_CAND_U32) ++pad_diffs;
            }
        }
        for (int t = ntok; t < y_alloc_rows; ++t) {
            for (int r = 0; r < ldy; ++r) {
                const size_t idx = static_cast<size_t>(t) * ldy + r;
                if (std::bit_cast<uint32_t>(Y_cand[idx]) != SENT_CAND_U32) ++tail_diffs;
            }
        }
        check(live_diffs == 0, "wide_router live writes exact");
        check(pad_diffs == 0, "wide_router ldy row padding untouched");
        check(tail_diffs == 0, "wide_router unused token guard rows untouched");

        if (ntok == 17) {
            std::vector<float> Y_mut(static_cast<size_t>(y_alloc_rows) * ldy, sent);
            sp.y = Y_mut.data();
            const wrf::Plan pm = wrf::Plan::make(sp, wrf::Arm::TOK2_R16);
            wrf::host::eval_host<1>(pm);
            check(std::memcmp(Y_mut.data(), Y_cand.data(), static_cast<size_t>(ntok) * ldy * sizeof(float)) != 0,
                  "MUT=1 (skip tail band) caught");
            std::fill(Y_mut.begin(), Y_mut.end(), sent);
            wrf::host::eval_host<2>(pm);
            check(std::memcmp(Y_mut.data(), Y_cand.data(), static_cast<size_t>(ntok) * ldy * sizeof(float)) != 0,
                  "MUT=2 (word swap) caught");
        }
    }

    // 3. Negative Plan validation tests
    {
        std::vector<float> Y(static_cast<size_t>(16) * wrf::ROWS, 0.0f);
        wrf::Spec sp{};
        sp.W = W; sp.rb = wrf::ROW_BYTES_F32H; sp.w_bytes = wrf::W_BYTES_F32H;
        sp.rows = wrf::ROWS; sp.cols = wrf::COLS; sp.kind = wrf::KIND_F32H; sp.gtype = wrf::TYPE_F32;
        sp.x = X.data(); sp.ldx = wrf::COLS; sp.x_floats = X.size();
        sp.y = Y.data(); sp.ldy = wrf::ROWS; sp.y_floats = Y.size();
        sp.ntok = 16;

        check(wrf::Plan::make(sp, wrf::Arm::TOK2_R16).valid(), "valid baseline Plan");
        { auto b = sp; b.ntok = 8; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject ntok < 9"); }
        { auto b = sp; b.ntok = 33; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject ntok > 32"); }
        { auto b = sp; b.rows = 64; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject rows != 128"); }
        { auto b = sp; b.cols = 4608; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject cols != 2304"); }
        { auto b = sp; b.W = W + 4; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject W misaligned <16B"); }
        { auto b = sp; b.w_bytes = wrf::W_BYTES_F32H - 1; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject short w_bytes"); }
        { auto b = sp; b.x_floats = 16u * wrf::COLS - 1u; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject short x"); }
        { auto b = sp; b.y_floats = 16u * wrf::ROWS - 1u; must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject short y"); }
        { auto b = sp; b.y = X.data(); b.y_floats = X.size(); must_throw([&] { (void)wrf::Plan::make(b, wrf::Arm::TOK2_R16); }, "reject y overlapping x"); }
        { must_throw([&] { (void)wrf::Plan::make(sp, static_cast<wrf::Arm>(2)); }, "reject retired non-TOK2_R16 arm"); }
        { must_throw([&] { (void)wrf::Plan::make(sp, static_cast<wrf::Arm>(99)); }, "reject unknown arm"); }
        // Descriptor eligibility predicate used by engine.hpp before setting gate_inp.w_bytes (rank-3 falls back cleanly)
        check(wrf::tensor_2d_ok(2, wrf::COLS, wrf::ROWS, 1, 1), "accept 2D [2304, 128, 1, 1] router descriptor");
        check(!wrf::tensor_2d_ok(3, wrf::COLS, wrf::ROWS, 1, 1), "reject rank-3 [2304, 128, 1] router descriptor");
        check(!wrf::tensor_2d_ok(1, wrf::COLS, wrf::ROWS, 1, 1), "reject rank-1 router descriptor");
        check(!wrf::tensor_2d_ok(2, wrf::COLS, wrf::ROWS, 2, 1), "reject ne[2] != 1 router descriptor");
        check(!wrf::tensor_2d_ok(2, wrf::COLS, wrf::ROWS, 1, 2), "reject ne[3] != 1 router descriptor");
    }

#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    std::printf("test_wide_router_f32h (%s): checks=%llu words=%llu digest=%016llx fails=%llu\n",
                mode, (unsigned long long)g_checks, (unsigned long long)g_words,
                (unsigned long long)g_digest, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
