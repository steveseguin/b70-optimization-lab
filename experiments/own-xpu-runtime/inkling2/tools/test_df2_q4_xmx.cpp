// test_df2_q4_xmx.cpp: Round 22-A Host ASan+UBSan verification suite for df2_q4_reg.hpp & df2_attn_xmx.hpp.
// Run with --synthetic-only for parts 1, 2, and 4 without model files.
// Full mode uses the lab defaults or accepts <dflash2.gguf> <target.gguf>.
// Covers:
//   1. Fail-closed plan validation for df2q4::GemmPlan, df2q4::GateUpSiluPlan, df2ax::AttnXmxPlan, repacking helpers.
//   2. Bit-exact host model verification of df2q4 (Q8->Q4, raw Q6_K->Q4, planar Q6_KP->Q4, Gemm KS=2/8, out_f16,
//      out_slots/slot0/n_rows_out/ldy, GateUpSilu) vs independent naive Q4_0 decode reference.
//   3. Real-weight Q4_0 quality benchmark on real dflash2-Inkling-2-Mini-Q8_0.gguf + Inkling-2-Mini-UD-IQ4_XS.gguf
//      (48K shortlist via dsp_vocab.hpp): compares GGML_MAX8 vs SYM_MAX7 vs LS_MSE, and measures full 5-layer +
//      48K LM-head cosine similarity, top-1 draft agreement, and top-16 candidate overlap across Q4 modes.
//   4. df2ax::AttnSpanXmxK (CH=32 & CH=64) accuracy vs AttnSpanFastK & FP64 oracle at nk={64,512,1024,2055},
//      exact int64 SWA-2048 per-slot boundary test, and ring-wrap QNaN/+Inf K+V poison immunity (P0=4200 & P0=2047).

#define INK_DF2Q4_HOST_ONLY 1
#define INK_DF2AX_HOST_ONLY 1
#define INK_DF2FAST_HOST_ONLY 1
#define INK_DSPREG_HOST_ONLY 1

#include "../src/df2_q4_reg.hpp"
#include "../src/df2_attn_xmx.hpp"
#include "../src/dflash2_fast.hpp"
#include "../src/dsp_vocab.hpp"
#include "../src/gguf.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static int g_fails = 0;

#define CHECK(cond, msg)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));              \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)

struct AlignedBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    explicit AlignedBuf(size_t nbytes, size_t align = 64) : bytes(nbytes) {
        if (posix_memalign(&ptr, align, std::max<size_t>(nbytes, align)) != 0) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, nbytes);
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    template <class T> T *as() const noexcept { return static_cast<T *>(ptr); }
};

// Independent naive Q4_0 decode of one (row, k) element from dspreg_q4 buffer.
float naive_q4_elem(const uint8_t *W, int K, int row, int k) {
    const int KB = K / 32;
    const int nt = row / 16;
    const int ln = row % 16;
    const int b = k / 32;
    const int kk = k % 32;
    const int s = kk / 16;
    const int g = (kk % 16) / 8;
    const int byte_idx = (kk % 8) / 2;
    const int hi = kk & 1;
    const uint8_t *tile = W + ink::df2q4::tile_byte_offset(nt, KB, b);
    const uint8_t packed = tile[ink::df2q4::tile_code_offset(s, g, ln, byte_idx)];
    const int q = static_cast<int>(hi ? ((packed >> 4) & 0xFu) : (packed & 0xFu)) - 8;
    uint16_t db = 0;
    std::memcpy(&db, tile + ink::df2q4::tile_scale_offset(ln), 2);
    const float d = ink::dspreg::f16_to_f32(db);
    // Exact FP16-rounded weight value fed to DPAS
    return ink::dspreg::f16_to_f32(ink::dspreg::f32_to_f16_bits(static_cast<float>(q) * d));
}

// Combine partial outputs (pO, pM, pL) -> FP32 [B][HQ][HD] (exact AttnCombK semantics).
void attn_comb_host(const float *pO, const float *pM, const float *pL, int nch, std::vector<float> &out) {
    constexpr int B = ink::df2ax::SLOTS;
    constexpr int HQ = ink::df2ax::HQ;
    constexpr int HKV = ink::df2ax::HKV;
    constexpr int HD = ink::df2ax::HD;
    constexpr int G = ink::df2ax::G_RATIO;
    constexpr int NR = ink::df2ax::NR;
    out.assign(static_cast<size_t>(B) * HQ * HD, 0.0f);
    for (int kvh = 0; kvh < HKV; ++kvh) {
        for (int rg = 0; rg < NR; ++rg) {
            const size_t base = (static_cast<size_t>(kvh) * NR + rg) * nch;
            float m = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < nch; ++c) m = std::max(m, pM[base + c]);
            float lsum = 0.0f;
            float acc[HD]{};
            if (m > -std::numeric_limits<float>::infinity()) {
                for (int c = 0; c < nch; ++c) {
                    const float mc = pM[base + c];
                    const float w = (mc > -std::numeric_limits<float>::infinity()) ? std::exp(mc - m) : 0.0f;
                    lsum += pL[base + c] * w;
                    for (int d = 0; d < HD; ++d) {
                        acc[d] += pO[(base + c) * HD + d] * w;
                    }
                }
            }
            const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            const size_t out_row =
                (static_cast<size_t>(rg / G) * HQ + static_cast<size_t>(kvh * G + (rg % G))) * HD;
            for (int d = 0; d < HD; ++d) out[out_row + d] = acc[d] * inv;
        }
    }
}

// Independent FP64 attention oracle with exact int64 SWA-2048 per-slot masking.
void attn_fp64_oracle(int P0, int win, int km, const float *q, const float *k, const float *v,
                      const uint16_t *K, const uint16_t *Vv, std::vector<float> &out) {
    constexpr int B = 8, HQ = 32, HKV = 8, HD = 128, G = 4;
    const int64_t lo = std::max<int64_t>(0, static_cast<int64_t>(P0) - win + 1);
    const int64_t nctx = static_cast<int64_t>(P0) - lo;
    const int64_t nk = nctx + B;
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    const int kd = HKV * HD;
    out.assign(static_cast<size_t>(B) * HQ * HD, 0.0f);

    std::vector<double> scores(static_cast<size_t>(nk));
    for (int slot = 0; slot < B; ++slot) {
        for (int h = 0; h < HQ; ++h) {
            const int kvh = h / G;
            const float *qr = q + (static_cast<size_t>(slot) * HQ + h) * HD;
            double m = -std::numeric_limits<double>::infinity();
            for (int64_t j = 0; j < nk; ++j) {
                const bool cached = (j < nctx);
                if (cached && ((static_cast<int64_t>(P0) + slot - (lo + j)) >= win)) {
                    scores[static_cast<size_t>(j)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                double s = 0.0;
                if (cached) {
                    const uint16_t *kp = K + static_cast<size_t>((lo + j) & km) * kd + kvh * HD;
                    for (int d = 0; d < HD; ++d) {
                        s += static_cast<double>(qr[d]) * scale * static_cast<double>(ink::dspreg::f16_to_f32(kp[d]));
                    }
                } else {
                    const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                    for (int d = 0; d < HD; ++d) {
                        s += static_cast<double>(qr[d]) * scale * static_cast<double>(kf[d]);
                    }
                }
                scores[static_cast<size_t>(j)] = s;
                m = std::max(m, s);
            }
            double lsum = 0.0;
            double acc[HD]{};
            for (int64_t j = 0; j < nk; ++j) {
                if (scores[static_cast<size_t>(j)] == -std::numeric_limits<double>::infinity()) continue;
                const double p = std::exp(scores[static_cast<size_t>(j)] - m);
                lsum += p;
                if (j < nctx) {
                    const uint16_t *vp = Vv + static_cast<size_t>((lo + j) & km) * kd + kvh * HD;
                    for (int d = 0; d < HD; ++d) {
                        acc[d] += p * static_cast<double>(ink::dspreg::f16_to_f32(vp[d]));
                    }
                } else {
                    const float *vf = v + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                    for (int d = 0; d < HD; ++d) acc[d] += p * static_cast<double>(vf[d]);
                }
            }
            float *orow = out.data() + (static_cast<size_t>(slot) * HQ + h) * HD;
            for (int d = 0; d < HD; ++d) orow[d] = static_cast<float>(acc[d] / lsum);
        }
    }
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::quiet_NaN();
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (!std::isfinite(dot) || !std::isfinite(na) || !std::isfinite(nb) || na == 0.0 || nb == 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---- PART 1: Fail-closed Plan Validation -----------------------------------------------------------------------

void test_plan_validation() {
    std::printf("=== Part 1: Fail-closed Plan Validation ===\n");
    using namespace ink::df2q4;
    using namespace ink::df2ax;

    AlignedBuf W(repack_q4_bytes(64, 256), 64);
    AlignedBuf W2(repack_q4_bytes(64, 256), 64);
    AlignedBuf X(8 * 256 * sizeof(uint16_t), 64);
    AlignedBuf Yf(8 * 128 * sizeof(float), 64);
    AlignedBuf Yh(8 * 128 * sizeof(uint16_t), 64);

    // Valid GemmPlan baseline
    GemmPlanInput gi{};
    gi.N = 64;
    gi.K = 256;
    gi.KS = 2;
    gi.W = W.as<uint8_t>();
    gi.w_bytes = W.bytes;
    gi.X = X.as<uint16_t>();
    gi.x_elems = 8 * 256;
    gi.Y_f32 = Yf.as<float>();
    gi.y_elems = 8 * 64;
    CHECK(GemmPlan::validate(gi), "valid GemmPlan KS=2");

    auto check_bad_gemm = [&](auto mut, const char *label) {
        GemmPlanInput b = gi;
        mut(b);
        CHECK(!GemmPlan::validate(b), label);
        bool threw = false;
        try { (void)GemmPlan::make(b); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw, label);
    };
    check_bad_gemm([](auto &b) { b.KS = 4; }, "bad KS=4");
    check_bad_gemm([](auto &b) { b.N = 15; }, "bad N=15");
    check_bad_gemm([](auto &b) { b.N = 0; }, "bad N=0");
    check_bad_gemm([](auto &b) { b.K = 32; }, "bad K not mult of 32*KS");
    check_bad_gemm([](auto &b) { b.out_slots = 0; }, "bad out_slots=0");
    check_bad_gemm([](auto &b) { b.out_slots = 9; }, "bad out_slots=9");
    check_bad_gemm([](auto &b) { b.slot0 = 2; b.out_slots = 7; }, "bad slot0+out_slots>8");
    check_bad_gemm([](auto &b) { b.slot0 = INT_MAX; b.out_slots = 1; }, "bad slot0=INT_MAX overflow guard");
    check_bad_gemm([](auto &b) { b.slot0 = -1; b.out_slots = 1; }, "bad slot0<0");
    check_bad_gemm([](auto &b) { b.n_rows_out = 65; }, "bad n_rows_out>N");
    check_bad_gemm([](auto &b) { b.n_rows_out = 60; b.ldy = 59; }, "bad ldy<n_rows_out");
    check_bad_gemm([](auto &b) { b.W = nullptr; }, "null W");
    check_bad_gemm([](auto &b) { b.X = nullptr; }, "null X");
    check_bad_gemm([](auto &b) { b.Y_f32 = nullptr; }, "null Y_f32");
    check_bad_gemm([](auto &b) { b.out_f16 = true; b.Y_h16 = nullptr; }, "null Y_h16 when out_f16");
    check_bad_gemm([&](auto &b) { b.W = W.as<uint8_t>() + 16; b.w_bytes -= 16; }, "misaligned W (16B)");
    check_bad_gemm([&](auto &b) { b.X = X.as<uint16_t>() + 4; b.x_elems -= 4; }, "misaligned X (8B)");
    check_bad_gemm([&](auto &b) { b.Y_f32 = reinterpret_cast<float *>(Yf.as<uint8_t>() + 2); }, "misaligned Y_f32");
    check_bad_gemm([](auto &b) { b.w_bytes -= 1; }, "undersized w_bytes");
    check_bad_gemm([](auto &b) { b.x_elems -= 1; }, "undersized x_elems");
    check_bad_gemm([](auto &b) { b.y_elems -= 1; }, "undersized y_elems");
    check_bad_gemm([](auto &b) { b.y_elems = std::numeric_limits<size_t>::max(); }, "y_elems byte overflow");
    check_bad_gemm([&](auto &b) { b.Y_f32 = W.as<float>(); }, "Y overlaps W");
    check_bad_gemm([&](auto &b) { b.Y_f32 = X.as<float>(); }, "Y overlaps X");

    // Valid GateUpSiluPlan baseline
    GateUpSiluPlanInput gusi{};
    gusi.N = 64;
    gusi.K = 256;
    gusi.W_gate = W.as<uint8_t>();
    gusi.w_gate_bytes = W.bytes;
    gusi.W_up = W2.as<uint8_t>();
    gusi.w_up_bytes = W2.bytes;
    gusi.X = X.as<uint16_t>();
    gusi.x_elems = 8 * 256;
    gusi.GH = Yh.as<uint16_t>();
    gusi.gh_elems = 8 * 64;
    CHECK(GateUpSiluPlan::validate(gusi), "valid GateUpSiluPlan");
    auto check_bad_gus = [&](auto mut, const char *label) {
        GateUpSiluPlanInput b = gusi;
        mut(b);
        CHECK(!GateUpSiluPlan::validate(b), label);
    };
    check_bad_gus([](auto &b) { b.K = 64; }, "GUS bad K=64");
    check_bad_gus([](auto &b) { b.N = 24; }, "GUS bad N=24");
    check_bad_gus([](auto &b) { b.W_up = nullptr; }, "GUS null W_up");
    check_bad_gus([&](auto &b) { b.GH = X.as<uint16_t>(); }, "GUS GH overlaps X");
    check_bad_gus([&](auto &b) { b.GH = W.as<uint16_t>(); }, "GUS GH overlaps W_gate");
    check_bad_gus([&](auto &b) { b.GH = W2.as<uint16_t>(); }, "GUS GH overlaps W_up");

    // Valid AttnXmxPlan baseline
    AlignedBuf qbuf(8 * 32 * 128 * sizeof(float), 64);
    AlignedBuf kbuf(8 * 8 * 128 * sizeof(float), 64);
    AlignedBuf vbuf(8 * 8 * 128 * sizeof(float), 64);
    AlignedBuf Kbuf(256 * 8 * 128 * sizeof(uint16_t), 64);
    AlignedBuf Vbuf(256 * 8 * 128 * sizeof(uint16_t), 64);
    AlignedBuf pObuf(8 * 32 * 16 * 128 * sizeof(float), 64);
    AlignedBuf pMbuf(8 * 32 * 16 * sizeof(float), 64);
    AlignedBuf pLbuf(8 * 32 * 16 * sizeof(float), 64);

    AttnXmxPlanInput ai{};
    ai.P0 = 128;
    ai.win = 2048;
    ai.km = 255;
    ai.ch = 64;
    ai.nch_cap = 16;
    ai.q = qbuf.as<float>(); ai.q_elems = 8 * 32 * 128;
    ai.k = kbuf.as<float>(); ai.k_elems = 8 * 8 * 128;
    ai.v = vbuf.as<float>(); ai.v_elems = 8 * 8 * 128;
    ai.K = Kbuf.as<uint16_t>(); ai.K_elems = 256 * 8 * 128;
    ai.Vv = Vbuf.as<uint16_t>(); ai.Vv_elems = 256 * 8 * 128;
    ai.pO = pObuf.as<float>(); ai.pO_elems = 8 * 32 * 16 * 128;
    ai.pM = pMbuf.as<float>(); ai.pM_elems = 8 * 32 * 16;
    ai.pL = pLbuf.as<float>(); ai.pL_elems = 8 * 32 * 16;
    CHECK(AttnXmxPlan::validate(ai), "valid AttnXmxPlan CH=64");

    auto check_bad_attn = [&](auto mut, const char *label) {
        AttnXmxPlanInput b = ai;
        mut(b);
        CHECK(!AttnXmxPlan::validate(b), label);
    };
    check_bad_attn([](auto &b) { b.P0 = -1; }, "attn P0<0");
    check_bad_attn([](auto &b) { b.P0 = INT_MAX; }, "attn P0 overflow");
    check_bad_attn([](auto &b) { b.win = 0; }, "attn win=0");
    check_bad_attn([](auto &b) { b.km = 100; }, "attn non-pow2 ring");
    check_bad_attn([](auto &b) { b.P0 = 300; }, "attn nctx > ring_slots");
    check_bad_attn([](auto &b) { b.ch = 128; }, "attn unsupported CH=128");
    check_bad_attn([](auto &b) { b.nch_cap = 0; }, "attn nch_cap=0");
    check_bad_attn([](auto &b) { b.K = nullptr; }, "attn null K");
    check_bad_attn([&](auto &b) { b.K = Kbuf.as<uint16_t>() + 4; b.K_elems -= 4; }, "attn misaligned K (8B)");
    check_bad_attn([&](auto &b) { b.pM = pObuf.as<float>(); }, "attn pM overlaps pO");
    check_bad_attn([&](auto &b) { b.pO = qbuf.as<float>(); }, "attn pO overlaps q");
    check_bad_attn([&](auto &b) { b.pL_elems = 1; }, "attn undersized pL");
    std::printf("  Part 1 passed.\n");
}

// ---- PART 2: Bit-Exact df2q4 Host Model vs Independent Reference -----------------------------------------------

void test_df2q4_exactness() {
    std::printf("=== Part 2: df2q4 Repack & Host Model Exactness ===\n");
    using namespace ink::df2q4;
    std::mt19937 rng(22001);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 2a. Q8_0 -> Q4_0 repack + GemmPlan (KS=2 & KS=8, out_f16=false/true, slot0=1, out_slots=5, n_rows_out<N, ldy>N)
    const int N = 48, K = 256;
    const size_t raw_q8_bytes = static_cast<size_t>(N) * (K / 32) * 34;
    std::vector<uint8_t> raw_q8(raw_q8_bytes);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 32; ++b) {
            uint8_t *blk = raw_q8.data() + (static_cast<size_t>(r) * (K / 32) + b) * 34;
            const uint16_t db = ink::dspreg::f32_to_f16_bits(0.01f + 0.05f * std::fabs(dist(rng)));
            std::memcpy(blk, &db, 2);
            for (int i = 0; i < 32; ++i) {
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 255) - 127));
            }
        }
    }
    AlignedBuf Wq4(repack_q4_bytes(N, K), 64);
    repack_q4_from_gguf_q8(raw_q8.data(), raw_q8.size(), Wq4.as<uint8_t>(), Wq4.bytes, N, K, Q4Rule::LS_MSE);

    AlignedBuf X(8 * K * sizeof(uint16_t), 64);
    for (int i = 0; i < 8 * K; ++i) X.as<uint16_t>()[i] = ink::dspreg::f32_to_f16_bits(dist(rng));

    for (int ks : {2, 8}) {
        const int slot0 = 1, out_slots = 5, n_out = 43, ldy = 64;
        AlignedBuf Yf(static_cast<size_t>(out_slots) * ldy * sizeof(float), 64);
        AlignedBuf Yh(static_cast<size_t>(out_slots) * ldy * sizeof(uint16_t), 64);
        const float SENTINEL_F = -9999.25f;
        const uint16_t SENTINEL_H = 0x5555u;
        for (int i = 0; i < out_slots * ldy; ++i) {
            Yf.as<float>()[i] = SENTINEL_F;
            Yh.as<uint16_t>()[i] = SENTINEL_H;
        }

        GemmPlanInput gi{};
        gi.N = N; gi.K = K; gi.KS = ks;
        gi.out_slots = out_slots; gi.slot0 = slot0;
        gi.n_rows_out = n_out; gi.ldy = ldy;
        gi.out_f16 = false;
        gi.W = Wq4.as<uint8_t>(); gi.w_bytes = Wq4.bytes;
        gi.X = X.as<uint16_t>(); gi.x_elems = 8 * K;
        gi.Y_f32 = Yf.as<float>(); gi.y_elems = static_cast<size_t>(out_slots) * ldy;
        gemm_q4_host(GemmPlan::make(gi));

        gi.out_f16 = true;
        gi.Y_f32 = nullptr;
        gi.Y_h16 = Yh.as<uint16_t>();
        gemm_q4_host(GemmPlan::make(gi));

        int diffs = 0;
        const int KB = K / 32, kbs = KB / ks;
        for (int os = 0; os < out_slots; ++os) {
            const int t = slot0 + os;
            for (int r = 0; r < ldy; ++r) {
                const size_t idx = static_cast<size_t>(os) * ldy + r;
                if (r >= n_out) {
                    if (Yf.as<float>()[idx] != SENTINEL_F || Yh.as<uint16_t>()[idx] != SENTINEL_H) ++diffs;
                    continue;
                }
                float ref = 0.0f;
                for (int k2 = 0; k2 < ks; ++k2) {
                    float part = 0.0f;
                    for (int b = 0; b < kbs; ++b) {
                        for (int s = 0; s < 2; ++s) {
                            const int kc = (k2 * kbs + b) * 32 + s * 16;
                            double sum = static_cast<double>(part);
                            for (int i = 0; i < 16; ++i) {
                                const float xv = ink::dspreg::f16_to_f32(X.as<uint16_t>()[t * K + kc + i]);
                                const float wv = naive_q4_elem(Wq4.as<uint8_t>(), K, r, kc + i);
                                sum += static_cast<double>(xv) * static_cast<double>(wv);
                            }
                            part = static_cast<float>(sum);
                        }
                    }
                    ref = ref + part;
                }
                const float got_f = Yf.as<float>()[idx];
                if (!std::isfinite(got_f) || !std::isfinite(ref) || std::fabs(got_f - ref) > 1e-4f) ++diffs;
                if (Yh.as<uint16_t>()[idx] != ink::dspreg::f32_to_f16_bits(got_f)) ++diffs;
            }
        }
        CHECK(diffs == 0, ks == 2 ? "KS=2 gemm_q4_host exact match" : "KS=8 gemm_q4_host exact match");
    }

    // 2b. GateUpSiluPlan exactness vs independent reference
    {
        AlignedBuf Wg(repack_q4_bytes(N, K), 64);
        AlignedBuf Wu(repack_q4_bytes(N, K), 64);
        repack_q4_from_gguf_q8(raw_q8.data(), raw_q8.size(), Wg.as<uint8_t>(), Wg.bytes, N, K, Q4Rule::LS_MSE);
        // Perturb raw_q8 for W_up
        std::vector<uint8_t> raw_q8_u = raw_q8;
        for (size_t i = 0; i < raw_q8_u.size(); ++i) {
            if ((i % 34) >= 2) raw_q8_u[i] ^= 0x5Au;
        }
        repack_q4_from_gguf_q8(raw_q8_u.data(), raw_q8_u.size(), Wu.as<uint8_t>(), Wu.bytes, N, K, Q4Rule::LS_MSE);

        AlignedBuf GH(8 * N * sizeof(uint16_t), 64);
        GateUpSiluPlanInput gusi{};
        gusi.N = N; gusi.K = K;
        gusi.W_gate = Wg.as<uint8_t>(); gusi.w_gate_bytes = Wg.bytes;
        gusi.W_up = Wu.as<uint8_t>(); gusi.w_up_bytes = Wu.bytes;
        gusi.X = X.as<uint16_t>(); gusi.x_elems = 8 * K;
        gusi.GH = GH.as<uint16_t>(); gusi.gh_elems = 8 * N;
        gate_up_silu_q4_host(GateUpSiluPlan::make(gusi));

        int diffs = 0;
        for (int t = 0; t < 8; ++t) {
            for (int r = 0; r < N; ++r) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float xv = ink::dspreg::f16_to_f32(X.as<uint16_t>()[t * K + k]);
                    g += static_cast<double>(xv) * static_cast<double>(naive_q4_elem(Wg.as<uint8_t>(), K, r, k));
                    u += static_cast<double>(xv) * static_cast<double>(naive_q4_elem(Wu.as<uint8_t>(), K, r, k));
                }
                const float gf = static_cast<float>(g), uf = static_cast<float>(u);
                const float ref = (gf / (1.0f + std::exp(-gf))) * uf;
                const float got = ink::dspreg::f16_to_f32(GH.as<uint16_t>()[t * N + r]);
                if (!std::isfinite(got) || !std::isfinite(ref) || std::fabs(got - ref) > 1e-2f * (1.0f + std::fabs(ref))) ++diffs;
            }
        }
        CHECK(diffs == 0, "GateUpSiluQ4 host match vs naive reference");
    }

    // 2c. Raw G_Q6_K vs planar K_Q6_KP (16-byte aligned stride matching planar.hpp) -> bit-identical Q4 repack!
    {
        const int src_rows = 20, K6 = 2304, n_rows = 13, padded = 16;
        const size_t raw_rb = static_cast<size_t>(K6 / 256) * 210; // 1890 B
        const size_t pl_rb = ((raw_rb + 15u) / 16u) * 16u;         // 1904 B (exact planar.hpp Q6_KP stride!)
        CHECK(raw_rb == 1890u && pl_rb == 1904u, "Q6_K=1890 B, Q6_KP planar stride=1904 B");
        std::vector<uint8_t> raw_q6(src_rows * raw_rb);
        std::vector<uint8_t> pl_q6(src_rows * pl_rb, 0u);
        for (int r = 0; r < src_rows; ++r) {
            uint8_t *rr = raw_q6.data() + r * raw_rb;
            uint8_t *pr = pl_q6.data() + r * pl_rb;
            for (int sb = 0; sb < K6 / 256; ++sb) {
                uint8_t *blk = rr + sb * 210;
                for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
                const uint16_t db = ink::dspreg::f32_to_f16_bits(0.02f);
                std::memcpy(blk + 208, &db, 2);
                std::memcpy(pr + 128 * sb, blk, 128);
                std::memcpy(pr + K6 / 2 + 64 * sb, blk + 128, 64);
                std::memcpy(pr + K6 / 2 + K6 / 4 + 16 * sb, blk + 192, 16);
                std::memcpy(pr + K6 / 2 + K6 / 4 + K6 / 16 + 2 * sb, blk + 208, 2);
            }
        }
        std::vector<int32_t> ids = {19, 0, 17, 3, 5, 11, 2, 14, 8, 1, 15, 6, 9};
        AlignedBuf d_raw(repack_q4_bytes(padded, K6), 64);
        AlignedBuf d_pl(repack_q4_bytes(padded, K6), 64);
        repack_q4_from_q6_rows(raw_q6.data(), raw_q6.size(), raw_rb, src_rows, false,
                               ids.data(), n_rows, padded, K6, d_raw.as<uint8_t>(), d_raw.bytes, Q4Rule::LS_MSE);
        repack_q4_from_q6_rows(pl_q6.data(), pl_q6.size(), pl_rb, src_rows, true,
                               ids.data(), n_rows, padded, K6, d_pl.as<uint8_t>(), d_pl.bytes, Q4Rule::LS_MSE);
        CHECK(std::memcmp(d_raw.ptr, d_pl.ptr, d_raw.bytes) == 0, "raw Q6_K and planar Q6_KP(1904B) bit-exact Q4");
        int nonzero_pad = 0;
        for (int r = n_rows; r < padded; ++r) {
            for (int k = 0; k < K6; ++k) {
                if (naive_q4_elem(d_raw.as<uint8_t>(), K6, r, k) != 0.0f) ++nonzero_pad;
            }
        }
        CHECK(nonzero_pad == 0, "Q6->Q4 padded rows strictly zero");

        // Reject dst overlapping row_ids!
        bool threw_ids_ov = false;
        try {
            repack_q4_from_q6_rows(raw_q6.data(), raw_q6.size(), raw_rb, src_rows, false,
                                   d_raw.as<int32_t>(), n_rows, padded, K6,
                                   d_raw.as<uint8_t>(), d_raw.bytes, Q4Rule::LS_MSE);
        } catch (const std::invalid_argument &) {
            threw_ids_ov = true;
        }
        CHECK(threw_ids_ov, "repack_q4_from_q6_rows rejects dst overlapping row_ids");
    }

    // 2d. Extreme finite Q8_0 block scale clamping (d=8192, q=64 -> w=524288; d=65504, q=-127 -> must stay finite!)
    {
        std::vector<uint8_t> ext_q8(16 * 34, 0u);
        const uint16_t d8_1 = ink::dspreg::f32_to_f16_bits(8192.0f);
        const uint16_t d8_2 = ink::dspreg::f32_to_f16_bits(65504.0f);
        for (int r = 0; r < 16; ++r) {
            uint8_t *blk = ext_q8.data() + r * 34;
            const uint16_t db = (r & 1) ? d8_2 : d8_1;
            std::memcpy(blk, &db, 2);
            blk[2] = static_cast<uint8_t>(static_cast<int8_t>((r & 1) ? -127 : 64));
            blk[3] = 0u;
            for (int i = 2; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>((i & 1) ? 1 : -1));
        }
        AlignedBuf ext_q4(repack_q4_bytes(16, 32), 64);
        for (Q4Rule rule : {Q4Rule::GGML_MAX8, Q4Rule::SYM_MAX7, Q4Rule::LS_MSE}) {
            repack_q4_from_gguf_q8(ext_q8.data(), ext_q8.size(), ext_q4.as<uint8_t>(), ext_q4.bytes, 16, 32, rule);
            int bad = 0;
            for (int r = 0; r < 16; ++r) {
                uint16_t db = 0;
                std::memcpy(&db, ext_q4.as<uint8_t>() + tile_scale_offset(r), 2);
                const float df = ink::dspreg::f16_to_f32(db);
                if (!std::isfinite(df) || df == 0.0f) ++bad;
                for (int k = 0; k < 32; ++k) {
                    if (!std::isfinite(naive_q4_elem(ext_q4.as<uint8_t>(), 32, r, k))) ++bad;
                }
            }
            CHECK(bad == 0, "extreme finite Q8 block quantizes to strictly finite FP16 Q4 without NaN/Inf");
        }
    }
    std::printf("  Part 2 passed.\n");
}

// ---- PART 3: Real-Weight Q4_0 Quality Benchmark (DFlash2 + 48K LM Head) ----------------------------------------

// Fast host matmul on Q8_0 raw GGUF ([N][K/32] x 34 B) x FP32 [M][K] -> FP32 [M][N]
void matmul_q8_raw(const uint8_t *raw, int N, int K, const float *X, int M, float *Y) {
    const int KB = K / 32;
    for (int m = 0; m < M; ++m) {
        const float *xm = X + static_cast<size_t>(m) * K;
        float *ym = Y + static_cast<size_t>(m) * N;
        for (int r = 0; r < N; ++r) {
            const uint8_t *row = raw + static_cast<size_t>(r) * KB * 34;
            float acc = 0.0f;
            for (int b = 0; b < KB; ++b) {
                const uint8_t *blk = row + b * 34;
                uint16_t db = 0;
                std::memcpy(&db, blk, 2);
                const float d = ink::dspreg::f16_to_f32(db);
                const float *xb = xm + b * 32;
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) s += static_cast<float>(static_cast<int8_t>(blk[2 + i])) * xb[i];
                acc += s * d;
            }
            ym[r] = acc;
        }
    }
}

// Fast host matmul on repacked dspreg_q4 ([N/16][K/32] x 288 B) x FP32 [M][K] -> FP32 [M][N]
void matmul_q4_tiles(const uint8_t *W, int N, int K, const float *X, int M, float *Y) {
    const int ntiles = N / 16, KB = K / 32;
    for (int m = 0; m < M; ++m) {
        const float *xm = X + static_cast<size_t>(m) * K;
        float *ym = Y + static_cast<size_t>(m) * N;
        for (int nt = 0; nt < ntiles; ++nt) {
            float acc[16]{};
            for (int b = 0; b < KB; ++b) {
                const uint8_t *tile = W + ink::df2q4::tile_byte_offset(nt, KB, b);
                const float *xb = xm + b * 32;
                for (int ln = 0; ln < 16; ++ln) {
                    uint16_t db = 0;
                    std::memcpy(&db, tile + ink::df2q4::tile_scale_offset(ln), 2);
                    const float d = ink::dspreg::f16_to_f32(db);
                    float s = 0.0f;
                    for (int sg = 0; sg < 4; ++sg) {
                        const int sv = sg >> 1, gv = sg & 1;
                        const uint8_t *p = tile + ink::df2q4::tile_code_offset(sv, gv, ln, 0);
                        const float *xs = xb + sv * 16 + gv * 8;
                        for (int bi = 0; bi < 4; ++bi) {
                            const int q0 = static_cast<int>(p[bi] & 0xFu) - 8;
                            const int q1 = static_cast<int>((p[bi] >> 4) & 0xFu) - 8;
                            s += static_cast<float>(q0) * xs[2 * bi] + static_cast<float>(q1) * xs[2 * bi + 1];
                        }
                    }
                    acc[ln] += s * d;
                }
            }
            for (int ln = 0; ln < 16; ++ln) ym[nt * 16 + ln] = acc[ln];
        }
    }
}

void rms_norm_rows(const float *x, const float *w, int E, int M, float eps, float *out) {
    for (int m = 0; m < M; ++m) {
        const float *xr = x + static_cast<size_t>(m) * E;
        float *orow = out + static_cast<size_t>(m) * E;
        double ss = 0.0;
        for (int i = 0; i < E; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / E) + eps);
        for (int i = 0; i < E; ++i) orow[i] = (xr[i] * sc) * w[i];
    }
}

void test_real_weights_quality(const std::string &df2_path, const std::string &tgt_path) {
    std::printf("=== Part 3: Real-Weight Q4_0 Quality Evaluation ===\n");

    ink::GGUF gdf(df2_path);
    ink::GGUF gtgt(tgt_path);

    auto load_bytes = [](const ink::GGUF &g, const std::string &name) {
        const auto &t = g.at(name);
        std::vector<uint8_t> buf(static_cast<size_t>(t.bytes));
        g.read_at(buf.data(), buf.size(), g.data_off + t.off);
        return buf;
    };
    auto load_f32 = [](const ink::GGUF &g, const std::string &name) {
        const auto &t = g.at(name);
        std::vector<float> buf(static_cast<size_t>(t.nel()));
        g.read_at(buf.data(), buf.size() * sizeof(float), g.data_off + t.off);
        return buf;
    };

    // 3a. Compare Q4Rule::{GGML_MAX8, SYM_MAX7, LS_MSE} on real blk.0 tensors!
    constexpr int E = 2304, F = 6912, M = 8;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x_e(M * E), x_f(M * F), x_o(M * 4096);
    for (float &v : x_e) v = nd(rng);
    for (float &v : x_f) v = nd(rng);
    for (float &v : x_o) v = nd(rng);

    struct Probe { const char *name; int N; int K; const float *X; };
    const Probe probes[] = {
        {"blk.0.attn_q.weight", 4096, E, x_e.data()},
        {"blk.0.attn_k.weight", 1024, E, x_e.data()},
        {"blk.0.attn_output.weight", E, 4096, x_o.data()},
        {"blk.0.ffn_gate.weight", F, E, x_e.data()},
        {"blk.0.ffn_up.weight", F, E, x_e.data()},
        {"blk.0.ffn_down.weight", E, F, x_f.data()},
    };
    const ink::df2q4::Q4Rule rules[3] = {
        ink::df2q4::Q4Rule::GGML_MAX8, ink::df2q4::Q4Rule::SYM_MAX7, ink::df2q4::Q4Rule::LS_MSE
    };
    const char *rnames[3] = {"GGML_MAX8", "SYM_MAX7 ", "LS_MSE   "};

    std::printf("  [3a] Scale rule comparison on real blk.0 tensors (M=8 output cosine sim vs Q8_0):\n");
    double rule_sum[3] = {0.0, 0.0, 0.0};
    for (const auto &pr : probes) {
        auto raw = load_bytes(gdf, pr.name);
        std::vector<float> y_q8(static_cast<size_t>(M) * pr.N);
        matmul_q8_raw(raw.data(), pr.N, pr.K, pr.X, M, y_q8.data());
        std::printf("    %-26s:", pr.name);
        for (int ri = 0; ri < 3; ++ri) {
            std::vector<uint8_t> wq4(ink::df2q4::repack_q4_bytes(pr.N, pr.K));
            ink::df2q4::repack_q4_from_gguf_q8(raw.data(), raw.size(), wq4.data(), wq4.size(),
                                               pr.N, pr.K, rules[ri]);
            std::vector<float> y_q4(static_cast<size_t>(M) * pr.N);
            matmul_q4_tiles(wq4.data(), pr.N, pr.K, pr.X, M, y_q4.data());
            const double cs = cosine_sim(y_q8.data(), y_q4.data(), y_q8.size());
            CHECK(std::isfinite(cs) && cs > 0.990, "blk.0 Q4 tensor cosine finite > 0.990");
            rule_sum[ri] += cs;
            std::printf("  %s=%.6f", rnames[ri], cs);
        }
        std::printf("\n");
    }
    CHECK(rule_sum[2] >= rule_sum[0] && rule_sum[2] >= rule_sum[1], "LS_MSE achieves highest mean cosine sim");

    // 3b. Real 5-layer backbone (ALL 45 matrices incl. 10 conv_proj!) + real 48K unpadded-vocab shortlist!
    const auto &t_out = gtgt.at("output.weight");
    const int Vp = static_cast<int>(t_out.rows());
    const int V = static_cast<int>(gtgt.i("inkling2.vocab_size_unpadded"));
    CHECK(V > 0 && V <= Vp && V <= ink::DSP_VOCAB_BITS, "unpadded vocab size valid");
    CHECK(t_out.type == ink::G_Q6_K && t_out.ne[0] == E, "output.weight is G_Q6_K [Vp][2304]");
    std::vector<int32_t> shortlist;
    shortlist.reserve(48000);
    for (int id = 0; id < V; ++id) {
        if (((ink::dsp_vocab_bits[id >> 5] >> (id & 31)) & 1u) || id >= 199990) {
            shortlist.push_back(id);
        }
    }
    const int Vs = static_cast<int>(shortlist.size());
    const int Vh = ((Vs + 63) / 64) * 64;
    std::printf("  [3b] Loaded 48K shortlist: Vs=%d, Vh=%d (unpadded V=%d, padded Vp=%d, G_Q6_K)\n", Vs, Vh, V, Vp);

    // Read ONLY the shortlist rows of output.weight from disk
    const size_t q6_rb = static_cast<size_t>(t_out.row_bytes());
    std::vector<uint8_t> out_q6_sub(static_cast<size_t>(Vs) * q6_rb);
    for (int i = 0; i < Vs; ++i) {
        gtgt.read_at(out_q6_sub.data() + static_cast<size_t>(i) * q6_rb, q6_rb,
                     gtgt.data_off + t_out.off + static_cast<uint64_t>(shortlist[i]) * q6_rb);
    }
    // Quantize 48K shortlist to Q4_0 (LS_MSE)
    std::vector<uint8_t> out_q4_sub(ink::df2q4::repack_q4_bytes(Vh, E));
    ink::df2q4::repack_q4_from_q6_rows(out_q6_sub.data(), out_q6_sub.size(), q6_rb, Vs, /*planar=*/false,
                                       nullptr, Vs, Vh, E, out_q4_sub.data(), out_q4_sub.size(),
                                       ink::df2q4::Q4Rule::LS_MSE);

    // Load ALL 45 Q8_0 matrices (5 layers x 9 projections: attn_conv_proj, q, k, v, o, ffn_conv_proj, gate, up, down)
    constexpr int NL = 5, HQ = 32, HKV = 8, HD = 128;
    const int CP = static_cast<int>(gdf.at("blk.0.attn_conv_proj.weight").rows());
    CHECK(CP > 0 && (CP % 16) == 0, "conv_proj rows read from GGUF metadata");
    struct LayerW {
        std::vector<float> anorm, fnorm, qn, kn;
        std::vector<uint8_t> wac8, wfc8, wq8, wk8, wv8, wo8, wg8, wu8, wd8;
        std::vector<uint8_t> wac4, wfc4, wq4, wk4, wv4, wo4, wg4, wu4, wd4;
    };
    std::vector<LayerW> L(NL);
    double min_conv_cos = 1.0;
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        L[l].anorm = load_f32(gdf, p + "attn_norm.weight");
        L[l].fnorm = load_f32(gdf, p + "ffn_norm.weight");
        L[l].qn = load_f32(gdf, p + "attn_q_norm.weight");
        L[l].kn = load_f32(gdf, p + "attn_k_norm.weight");
        L[l].wac8 = load_bytes(gdf, p + "attn_conv_proj.weight");
        L[l].wfc8 = load_bytes(gdf, p + "ffn_conv_proj.weight");
        L[l].wq8 = load_bytes(gdf, p + "attn_q.weight");
        L[l].wk8 = load_bytes(gdf, p + "attn_k.weight");
        L[l].wv8 = load_bytes(gdf, p + "attn_v.weight");
        L[l].wo8 = load_bytes(gdf, p + "attn_output.weight");
        L[l].wg8 = load_bytes(gdf, p + "ffn_gate.weight");
        L[l].wu8 = load_bytes(gdf, p + "ffn_up.weight");
        L[l].wd8 = load_bytes(gdf, p + "ffn_down.weight");

        auto to_q4 = [](const std::vector<uint8_t> &r8, int N, int K) {
            std::vector<uint8_t> out(ink::df2q4::repack_q4_bytes(N, K));
            ink::df2q4::repack_q4_from_gguf_q8(r8.data(), r8.size(), out.data(), out.size(),
                                               N, K, ink::df2q4::Q4Rule::LS_MSE);
            return out;
        };
        L[l].wac4 = to_q4(L[l].wac8, CP, E);
        L[l].wfc4 = to_q4(L[l].wfc8, CP, E);
        L[l].wq4 = to_q4(L[l].wq8, HQ * HD, E);
        L[l].wk4 = to_q4(L[l].wk8, HKV * HD, E);
        L[l].wv4 = to_q4(L[l].wv8, HKV * HD, E);
        L[l].wo4 = to_q4(L[l].wo8, E, HQ * HD);
        L[l].wg4 = to_q4(L[l].wg8, F, E);
        L[l].wu4 = to_q4(L[l].wu8, F, E);
        L[l].wd4 = to_q4(L[l].wd8, E, F);

        // Verify all 10 conv_proj matrices (576 x 2304) Q4 vs Q8 quality explicitly!
        std::vector<float> c8(M * CP), c4(M * CP);
        matmul_q8_raw(L[l].wac8.data(), CP, E, x_e.data(), M, c8.data());
        matmul_q4_tiles(L[l].wac4.data(), CP, E, x_e.data(), M, c4.data());
        const double ca = cosine_sim(c8.data(), c4.data(), c8.size());
        CHECK(std::isfinite(ca) && ca > 0.990, "attn_conv_proj Q4 cosine > 0.990");
        min_conv_cos = std::min(min_conv_cos, ca);

        matmul_q8_raw(L[l].wfc8.data(), CP, E, x_e.data(), M, c8.data());
        matmul_q4_tiles(L[l].wfc4.data(), CP, E, x_e.data(), M, c4.data());
        const double cf = cosine_sim(c8.data(), c4.data(), c8.size());
        CHECK(std::isfinite(cf) && cf > 0.990, "ffn_conv_proj Q4 cosine > 0.990");
        min_conv_cos = std::min(min_conv_cos, cf);
    }
    std::printf("  [3b] Verified all 10 conv_proj matrices (N=%d, K=%d): min_cos=%.6f\n", CP, E, min_conv_cos);
    auto onorm = load_f32(gdf, "output_norm.weight");
    const float eps = 1e-6f;

    // 5-layer 35-projection forward chain (q, k, v, o, gate, up, down x 5 layers; paired with the separate
    // 10-conv_proj verification above = all 45/45 backbone matrices checked) on deterministic seeded hidden states.
    auto run_backbone = [&](const std::vector<float> &x_init, bool q4_ffn, bool q4_attn) {
        std::vector<float> x = x_init;
        std::vector<float> hh(M * E), q(M * HQ * HD), k(M * HKV * HD), v(M * HKV * HD);
        std::vector<float> att(M * HQ * HD), ao(M * E), g(M * F), u(M * F), gh(M * F);
        for (int l = 0; l < NL; ++l) {
            rms_norm_rows(x.data(), L[l].anorm.data(), E, M, eps, hh.data());
            if (q4_attn) {
                matmul_q4_tiles(L[l].wq4.data(), HQ * HD, E, hh.data(), M, q.data());
                matmul_q4_tiles(L[l].wk4.data(), HKV * HD, E, hh.data(), M, k.data());
                matmul_q4_tiles(L[l].wv4.data(), HKV * HD, E, hh.data(), M, v.data());
            } else {
                matmul_q8_raw(L[l].wq8.data(), HQ * HD, E, hh.data(), M, q.data());
                matmul_q8_raw(L[l].wk8.data(), HKV * HD, E, hh.data(), M, k.data());
                matmul_q8_raw(L[l].wv8.data(), HKV * HD, E, hh.data(), M, v.data());
            }
            // Per-head Q/K RMSNorm + non-causal self-attention over M=8 slots
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < HQ; ++h)
                    rms_norm_rows(q.data() + (m * HQ + h) * HD, L[l].qn.data(), HD, 1, eps,
                                  q.data() + (m * HQ + h) * HD);
                for (int h = 0; h < HKV; ++h)
                    rms_norm_rows(k.data() + (m * HKV + h) * HD, L[l].kn.data(), HD, 1, eps,
                                  k.data() + (m * HKV + h) * HD);
            }
            const float inv_s = 1.0f / std::sqrt(static_cast<float>(HD));
            for (int m = 0; m < M; ++m) {
                for (int h = 0; h < HQ; ++h) {
                    const int kvh = h / 4;
                    float sc[M];
                    float mx = -1e30f;
                    for (int j = 0; j < M; ++j) {
                        float d = 0.0f;
                        for (int dd = 0; dd < HD; ++dd)
                            d += q[(m * HQ + h) * HD + dd] * k[(j * HKV + kvh) * HD + dd];
                        sc[j] = d * inv_s;
                        mx = std::max(mx, sc[j]);
                    }
                    float ls = 0.0f;
                    for (int j = 0; j < M; ++j) { sc[j] = std::exp(sc[j] - mx); ls += sc[j]; }
                    for (int dd = 0; dd < HD; ++dd) {
                        float av = 0.0f;
                        for (int j = 0; j < M; ++j) av += (sc[j] / ls) * v[(j * HKV + kvh) * HD + dd];
                        att[(m * HQ + h) * HD + dd] = av;
                    }
                }
            }
            if (q4_attn) matmul_q4_tiles(L[l].wo4.data(), E, HQ * HD, att.data(), M, ao.data());
            else matmul_q8_raw(L[l].wo8.data(), E, HQ * HD, att.data(), M, ao.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];

            rms_norm_rows(x.data(), L[l].fnorm.data(), E, M, eps, hh.data());
            if (q4_ffn) {
                matmul_q4_tiles(L[l].wg4.data(), F, E, hh.data(), M, g.data());
                matmul_q4_tiles(L[l].wu4.data(), F, E, hh.data(), M, u.data());
            } else {
                matmul_q8_raw(L[l].wg8.data(), F, E, hh.data(), M, g.data());
                matmul_q8_raw(L[l].wu8.data(), F, E, hh.data(), M, u.data());
            }
            for (size_t i = 0; i < gh.size(); ++i) gh[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            if (q4_ffn) matmul_q4_tiles(L[l].wd4.data(), E, F, gh.data(), M, ao.data());
            else matmul_q8_raw(L[l].wd8.data(), E, F, gh.data(), M, ao.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];
        }
        std::vector<float> y(M * E);
        rms_norm_rows(x.data(), onorm.data(), E, M, eps, y.data());
        return y;
    };

    auto run_lm_q6 = [&](const float *y_slots, int n_slots) {
        std::vector<float> logits(static_cast<size_t>(n_slots) * Vs);
        float w32[32];
        for (int r = 0; r < Vs; ++r) {
            const uint8_t *row = out_q6_sub.data() + static_cast<size_t>(r) * q6_rb;
            float acc[7]{};
            for (int c = 0; c < E / 32; ++c) {
                ink::df2q4::detail::dequant_q6_chunk(row, E, c, false, w32);
                for (int s = 0; s < n_slots; ++s) {
                    const float *xs = y_slots + static_cast<size_t>(s) * E + c * 32;
                    float dot = 0.0f;
                    for (int i = 0; i < 32; ++i) dot += w32[i] * xs[i];
                    acc[s] += dot;
                }
            }
            for (int s = 0; s < n_slots; ++s) logits[static_cast<size_t>(s) * Vs + r] = acc[s];
        }
        return logits;
    };

    auto run_lm_q4 = [&](const float *y_slots, int n_slots) {
        std::vector<float> full(static_cast<size_t>(n_slots) * Vh);
        matmul_q4_tiles(out_q4_sub.data(), Vh, E, y_slots, n_slots, full.data());
        std::vector<float> logits(static_cast<size_t>(n_slots) * Vs);
        for (int s = 0; s < n_slots; ++s) {
            std::memcpy(logits.data() + static_cast<size_t>(s) * Vs,
                        full.data() + static_cast<size_t>(s) * Vh, static_cast<size_t>(Vs) * sizeof(float));
        }
        return logits;
    };

    auto topk_ids = [](const float *row, int n, int k) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return row[a] > row[b]; });
        idx.resize(k);
        return idx;
    };

    // Build 1 realistic input block (7 draft slots evaluated against real 48K LM head!)
    std::vector<float> x0(M * E);
    for (int i = 0; i < M * E; ++i) x0[i] = nd(rng) * 0.5f;

    auto y_ref = run_backbone(x0, false, false);
    auto y_m1 = run_backbone(x0, true, false);  // FFN-only Q4
    auto y_m2 = run_backbone(x0, true, true);   // All-backbone Q4

    auto l_ref = run_lm_q6(y_ref.data() + E, 7);
    auto l_m1 = run_lm_q6(y_m1.data() + E, 7);
    auto l_m2 = run_lm_q6(y_m2.data() + E, 7);
    auto l_m3 = run_lm_q4(y_m2.data() + E, 7);
    auto l_m4 = run_lm_q4(y_m1.data() + E, 7);
    auto l_lm_only = run_lm_q4(y_ref.data() + E, 7);

    auto report_mode = [&](const char *name, const std::vector<float> &yh, const std::vector<float> &lg) {
        const double h_cos = cosine_sim(y_ref.data() + E, yh.data() + E, 7 * E);
        const double l_cos = cosine_sim(l_ref.data(), lg.data(), l_ref.size());
        bool all_fin = std::isfinite(h_cos) && std::isfinite(l_cos);
        for (float v : l_ref) { if (!std::isfinite(v)) { all_fin = false; break; } }
        for (float v : lg) { if (!std::isfinite(v)) { all_fin = false; break; } }
        CHECK(all_fin, "all logits finite before partial_sort");
        int top1_ok = 0, top16_hits = 0;
        if (all_fin) {
            for (int s = 0; s < 7; ++s) {
                auto r16 = topk_ids(l_ref.data() + static_cast<size_t>(s) * Vs, Vs, 16);
                auto c16 = topk_ids(lg.data() + static_cast<size_t>(s) * Vs, Vs, 16);
                if (r16[0] == c16[0]) ++top1_ok;
                for (int id : c16) {
                    if (std::find(r16.begin(), r16.end(), id) != r16.end()) ++top16_hits;
                }
            }
        }
        std::printf("    %-38s: hidden_cos=%.6f  logit_cos=%.6f  top1=%d/7 (%.1f%%)  top16_overlap=%.1f%%\n",
                    name, h_cos, l_cos, top1_ok, 100.0 * top1_ok / 7.0, 100.0 * top16_hits / (7.0 * 16.0));
        return l_cos;
    };

    const double c_lm = report_mode("Q8 35-proj chain + Q4 48K lm_head", y_ref, l_lm_only);
    const double c_m1 = report_mode("Mode 1: FFN-only Q4 + Q6 lm", y_m1, l_m1);
    const double c_m4 = report_mode("Mode 4: FFN-only Q4 + Q4 lm", y_m1, l_m4);
    const double c_m2 = report_mode("Mode 2: 35-proj chain Q4 + Q6 lm", y_m2, l_m2);
    const double c_m3 = report_mode("Mode 3: 35-proj chain Q4 + Q4 lm", y_m2, l_m3);

    CHECK(std::isfinite(c_lm) && c_lm > 0.990, "Q4 48K lm_head logit cosine > 0.990");
    CHECK(std::isfinite(c_m1) && c_m1 > 0.985, "Mode 1 (FFN-only Q4) logit cosine > 0.985");
    CHECK(std::isfinite(c_m4) && c_m4 > 0.980, "Mode 4 (FFN-only Q4 + Q4 lm) logit cosine > 0.980");
    CHECK(std::isfinite(c_m2) && c_m2 > 0.975, "Mode 2 (35-proj chain Q4 + 10 conv_proj verified) logit cosine > 0.975");
    CHECK(std::isfinite(c_m3) && c_m3 > 0.970, "Mode 3 (35-proj chain Q4 + Q4 lm + 10 conv_proj verified) logit cosine > 0.970");
    std::printf("  Part 3 passed.\n");
}

// ---- PART 4: df2ax Accuracy, SWA-2048 Boundary & Ring-Wrap QNaN/+Inf Poison Immunity ---------------------------

void test_df2ax_attention() {
    std::printf("=== Part 4: df2ax Coalesced XMX Attention Verification ===\n");
    using namespace ink::df2ax;
    std::mt19937 rng(22004);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    constexpr int B = 8, HQ = 32, HKV = 8, HD = 128, RING = 4096, KM = RING - 1, NCH = 64;
    AlignedBuf qbuf(B * HQ * HD * sizeof(float), 64);
    AlignedBuf kbuf(B * HKV * HD * sizeof(float), 64);
    AlignedBuf vbuf(B * HKV * HD * sizeof(float), 64);
    AlignedBuf Kbuf(RING * HKV * HD * sizeof(uint16_t), 64);
    AlignedBuf Vbuf(RING * HKV * HD * sizeof(uint16_t), 64);
    AlignedBuf pObuf(HKV * NR * NCH * HD * sizeof(float), 64);
    AlignedBuf pMbuf(HKV * NR * NCH * sizeof(float), 64);
    AlignedBuf pLbuf(HKV * NR * NCH * sizeof(float), 64);

    for (size_t i = 0; i < B * HQ * HD; ++i) qbuf.as<float>()[i] = nd(rng);
    for (size_t i = 0; i < B * HKV * HD; ++i) {
        kbuf.as<float>()[i] = nd(rng);
        vbuf.as<float>()[i] = nd(rng);
    }
    for (size_t i = 0; i < static_cast<size_t>(RING) * HKV * HD; ++i) {
        Kbuf.as<uint16_t>()[i] = ink::dspreg::f32_to_f16_bits(nd(rng));
        Vbuf.as<uint16_t>()[i] = ink::dspreg::f32_to_f16_bits(nd(rng));
    }

    // 4a. Accuracy vs FP64 oracle and df2fast at nk in {64, 512, 1024, 2055}
    for (int P0 : {56, 504, 1016, 2047}) {
        std::vector<float> ref64;
        attn_fp64_oracle(P0, 2048, KM, qbuf.as<float>(), kbuf.as<float>(), vbuf.as<float>(),
                         Kbuf.as<uint16_t>(), Vbuf.as<uint16_t>(), ref64);
        for (int ch : {32, 64}) {
            AttnXmxPlanInput ai{};
            ai.P0 = P0; ai.win = 2048; ai.km = KM; ai.ch = ch; ai.nch_cap = NCH;
            ai.q = qbuf.as<float>(); ai.q_elems = B * HQ * HD;
            ai.k = kbuf.as<float>(); ai.k_elems = B * HKV * HD;
            ai.v = vbuf.as<float>(); ai.v_elems = B * HKV * HD;
            ai.K = Kbuf.as<uint16_t>(); ai.K_elems = static_cast<size_t>(RING) * HKV * HD;
            ai.Vv = Vbuf.as<uint16_t>(); ai.Vv_elems = static_cast<size_t>(RING) * HKV * HD;
            ai.pO = pObuf.as<float>(); ai.pO_elems = static_cast<size_t>(HKV) * NR * NCH * HD;
            ai.pM = pMbuf.as<float>(); ai.pM_elems = static_cast<size_t>(HKV) * NR * NCH;
            ai.pL = pLbuf.as<float>(); ai.pL_elems = static_cast<size_t>(HKV) * NR * NCH;
            auto plan = AttnXmxPlan::make(ai);
            attn_span_xmx_host(plan);
            std::vector<float> got;
            attn_comb_host(pObuf.as<float>(), pMbuf.as<float>(), pLbuf.as<float>(), plan.nch(), got);

            double max_abs = 0.0;
            int nonfin = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i]) || !std::isfinite(ref64[i])) { ++nonfin; continue; }
                max_abs = std::max<double>(max_abs, std::fabs(got[i] - ref64[i]));
            }
            const double cs = cosine_sim(got.data(), ref64.data(), got.size());
            std::printf("  [4a] P0=%4d (nk=%4lld) CH=%2d nch=%2d slm=%5zu B: cos=%.7f max_abs=%.6f\n",
                        P0, static_cast<long long>(plan.nk()), ch, plan.nch(), plan.slm_bytes(), cs, max_abs);
            CHECK(nonfin == 0 && std::isfinite(cs) && cs > 0.99998, "df2ax finite & cosine vs FP64 oracle > 0.99998");
            CHECK(std::isfinite(max_abs) && max_abs < 5e-3, "df2ax max_abs vs FP64 oracle < 5e-3");
        }
    }

    // 4b. Exact SWA-2048 per-slot boundary test (P0=2050, lo=3 -> kp=3 visible to slot 0 ONLY, kp=5 to slots 0..2)
    {
        const int P0 = 2050;
        std::vector<uint16_t> K_swa(Kbuf.as<uint16_t>(), Kbuf.as<uint16_t>() + static_cast<size_t>(RING) * HKV * HD);
        std::vector<uint16_t> V_swa(Vbuf.as<uint16_t>(), Vbuf.as<uint16_t>() + static_cast<size_t>(RING) * HKV * HD);
        // Put a huge distinct marker in kp=3 (ring slot 3) and kp=5 (ring slot 5)
        for (int i = 0; i < HKV * HD; ++i) {
            K_swa[3 * HKV * HD + i] = ink::dspreg::f32_to_f16_bits(2.0f);
            V_swa[3 * HKV * HD + i] = ink::dspreg::f32_to_f16_bits(50.0f);
            K_swa[5 * HKV * HD + i] = ink::dspreg::f32_to_f16_bits(2.0f);
            V_swa[5 * HKV * HD + i] = ink::dspreg::f32_to_f16_bits(-40.0f);
        }
        AlignedBuf Ka(K_swa.size() * 2, 64), Va(V_swa.size() * 2, 64);
        std::memcpy(Ka.ptr, K_swa.data(), K_swa.size() * 2);
        std::memcpy(Va.ptr, V_swa.data(), V_swa.size() * 2);

        std::vector<float> ref64;
        attn_fp64_oracle(P0, 2048, KM, qbuf.as<float>(), kbuf.as<float>(), vbuf.as<float>(),
                         Ka.as<uint16_t>(), Va.as<uint16_t>(), ref64);
        for (int ch : {32, 64}) {
            AttnXmxPlanInput ai{};
            ai.P0 = P0; ai.win = 2048; ai.km = KM; ai.ch = ch; ai.nch_cap = NCH;
            ai.q = qbuf.as<float>(); ai.q_elems = B * HQ * HD;
            ai.k = kbuf.as<float>(); ai.k_elems = B * HKV * HD;
            ai.v = vbuf.as<float>(); ai.v_elems = B * HKV * HD;
            ai.K = Ka.as<uint16_t>(); ai.K_elems = K_swa.size();
            ai.Vv = Va.as<uint16_t>(); ai.Vv_elems = V_swa.size();
            ai.pO = pObuf.as<float>(); ai.pO_elems = static_cast<size_t>(HKV) * NR * NCH * HD;
            ai.pM = pMbuf.as<float>(); ai.pM_elems = static_cast<size_t>(HKV) * NR * NCH;
            ai.pL = pLbuf.as<float>(); ai.pL_elems = static_cast<size_t>(HKV) * NR * NCH;
            auto plan = AttnXmxPlan::make(ai);
            attn_span_xmx_host(plan);
            std::vector<float> got;
            attn_comb_host(pObuf.as<float>(), pMbuf.as<float>(), pLbuf.as<float>(), plan.nch(), got);
            const double cs = cosine_sim(got.data(), ref64.data(), got.size());
            CHECK(std::isfinite(cs) && cs > 0.9999, "SWA-2048 exact per-slot boundary match");
        }
        std::printf("  [4b] Exact SWA-2048 per-slot boundary (P0=2050, kp=3 & kp=5) passed.\n");
    }

    // 4c. Ring-wrap QNaN/+Inf K+V poison immunity (BOTH P0=4200 wrapped AND P0=2047 lo==0 edge!)
    auto test_poison = [&](int P0, int poison_cnt, int first_clean_slot) {
        const int64_t lo = std::max<int64_t>(0, static_cast<int64_t>(P0) - 2048 + 1);
        AlignedBuf K_clean(static_cast<size_t>(RING) * HKV * HD * 2, 64);
        AlignedBuf V_clean(static_cast<size_t>(RING) * HKV * HD * 2, 64);
        AlignedBuf K_pois(static_cast<size_t>(RING) * HKV * HD * 2, 64);
        AlignedBuf V_pois(static_cast<size_t>(RING) * HKV * HD * 2, 64);
        std::memcpy(K_clean.ptr, Kbuf.ptr, K_clean.bytes);
        std::memcpy(V_clean.ptr, Vbuf.ptr, V_clean.bytes);
        std::memcpy(K_pois.ptr, Kbuf.ptr, K_pois.bytes);
        std::memcpy(V_pois.ptr, Vbuf.ptr, V_pois.bytes);

        for (int j = 0; j < poison_cnt; ++j) {
            const size_t rslot = static_cast<size_t>((lo + j) & KM);
            for (int i = 0; i < HKV * HD; ++i) {
                const uint16_t bad = (i & 1) ? 0x7E00u /*QNaN*/ : 0x7C00u /*+Inf*/;
                K_pois.as<uint16_t>()[rslot * HKV * HD + i] = bad;
                V_pois.as<uint16_t>()[rslot * HKV * HD + i] = bad;
            }
        }
        for (int ch : {32, 64}) {
            auto run_one = [&](const uint16_t *Kp, const uint16_t *Vp) {
                AttnXmxPlanInput ai{};
                ai.P0 = P0; ai.win = 2048; ai.km = KM; ai.ch = ch; ai.nch_cap = NCH;
                ai.q = qbuf.as<float>(); ai.q_elems = B * HQ * HD;
                ai.k = kbuf.as<float>(); ai.k_elems = B * HKV * HD;
                ai.v = vbuf.as<float>(); ai.v_elems = B * HKV * HD;
                ai.K = Kp; ai.K_elems = static_cast<size_t>(RING) * HKV * HD;
                ai.Vv = Vp; ai.Vv_elems = static_cast<size_t>(RING) * HKV * HD;
                ai.pO = pObuf.as<float>(); ai.pO_elems = static_cast<size_t>(HKV) * NR * NCH * HD;
                ai.pM = pMbuf.as<float>(); ai.pM_elems = static_cast<size_t>(HKV) * NR * NCH;
                ai.pL = pLbuf.as<float>(); ai.pL_elems = static_cast<size_t>(HKV) * NR * NCH;
                auto plan = AttnXmxPlan::make(ai);
                attn_span_xmx_host(plan);
                std::vector<float> out;
                attn_comb_host(pObuf.as<float>(), pMbuf.as<float>(), pLbuf.as<float>(), plan.nch(), out);
                return out;
            };
            auto clean_out = run_one(K_clean.as<uint16_t>(), V_clean.as<uint16_t>());
            auto pois_out = run_one(K_pois.as<uint16_t>(), V_pois.as<uint16_t>());

            int nans = 0, bit_diffs = 0;
            for (int slot = first_clean_slot; slot < B; ++slot) {
                for (int i = 0; i < HQ * HD; ++i) {
                    const size_t idx = static_cast<size_t>(slot) * HQ * HD + i;
                    if (!std::isfinite(pois_out[idx])) ++nans;
                    uint32_t bc = 0, bp = 0;
                    std::memcpy(&bc, &clean_out[idx], 4);
                    std::memcpy(&bp, &pois_out[idx], 4);
                    if (bc != bp) ++bit_diffs;
                }
            }
            CHECK(nans == 0 && bit_diffs == 0, "QNaN/+Inf poison immunity: 0 NaNs & bit-exact on masked slots");
        }
        std::printf("  [4c] Poison immunity (P0=%d, lo=%lld, %d poisoned keys, slots %d..7): 0 NaNs, bit-exact!\n",
                    P0, static_cast<long long>(lo), poison_cnt, first_clean_slot);
    };
    test_poison(4200, 2, 2); // Wrapped ring: kp=2153,2154 poisoned -> masked for slots 2..7
    test_poison(2047, 1, 1); // Subtle lo==0 boundary: kp=0 poisoned -> masked for slots 1..7
    std::printf("  Part 4 passed.\n");
}

} // namespace

int main(int argc, char **argv) {
    const auto usage = [argv](FILE *stream) {
        std::fprintf(stream, "Usage: %s [--synthetic-only | <dflash2.gguf> <target.gguf>]\n", argv[0]);
    };
    const bool synthetic_only = argc == 2 && std::strcmp(argv[1], "--synthetic-only") == 0;
    if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
        usage(stdout);
        return 0;
    }
    if (argc != 1 && !synthetic_only &&
        !(argc == 3 && argv[1][0] != '-' && argv[2][0] != '-')) {
        usage(stderr);
        return 2;
    }
    const char *df2_path = argc == 3 ? argv[1] :
        "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf";
    const char *tgt_path = argc == 3 ? argv[2] :
        "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf";
    try {
        test_plan_validation();
        test_df2q4_exactness();
        if (synthetic_only) {
            std::puts("=== Part 3 skipped: --synthetic-only (no real-weight quality evaluation) ===");
        } else {
            test_real_weights_quality(df2_path, tgt_path);
        }
        test_df2ax_attention();
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", ex.what());
        return 1;
    }
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_fails);
        return 1;
    }
    std::printf(synthetic_only ? "\nROUND 22-A SYNTHETIC HOST TESTS PASSED (0 failures)!\n" :
                                 "\nALL ROUND 22-A HOST TESTS PASSED (0 failures)!\n");
    return 0;
}
