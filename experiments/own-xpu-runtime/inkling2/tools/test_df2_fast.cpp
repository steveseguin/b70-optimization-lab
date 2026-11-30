// test_df2_fast.cpp: Host ASan/UBSan verification suite for Round 20 Win #38 (src/dflash2_fast.hpp).
//
// Compile & run in BOTH FMA and strict no-FMA modes:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined tools/test_df2_fast.cpp -o /tmp/test_df2_fast_fma
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DINK_NO_FMA -fsanitize=address,undefined tools/test_df2_fast.cpp -o /tmp/test_df2_fast_nofma

// Run WITH a GGUF path (or no arguments for the existing lab default) for the full suite.
// Run with --synthetic-only on a clean host to skip only the checks that read real drafter weights.

#define INK_DF2FAST_HOST_ONLY 1
#define INK_DFLASH2_HOST_ONLY 1
#include "../src/dflash2_fast.hpp"
#include "../src/dflash2_kernels.hpp"
#include "../src/gguf.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace df = ink::df2fast;
namespace dr = ink::dspreg;
namespace d2 = ink::dflash2;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool ok, const char *expr, int line, const char *msg = nullptr) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n", line, expr, msg ? " — " : "", msg ? msg : "");
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

template <class Fn>
void expect_throw(Fn &&fn, const char *label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    } catch (const std::exception &) {
        threw = true;
    }
    check_impl(threw, label, __LINE__, threw ? nullptr : "expected throw");
}

inline uint32_t fbits(float x) noexcept { return std::bit_cast<uint32_t>(x); }

// Signed IEEE-754 binary16 ULP distance handling opposite-sign pairs cleanly (returns INT_MAX on NaN/Inf).
inline int f16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    const int ma = static_cast<int>(a & 0x7FFFu);
    const int mb = static_cast<int>(b & 0x7FFFu);
    if (ma >= 0x7C00 || mb >= 0x7C00) return INT_MAX;
    if ((a & 0x8000u) == (b & 0x8000u)) return std::abs(ma - mb);
    return ma + mb;
}

struct AlignedBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    size_t align = 64;

    explicit AlignedBuf(size_t nbytes, size_t al = 64) : bytes(nbytes), align(al) {
        const size_t alloc_sz = (nbytes == 0) ? al : nbytes;
        ptr = ::operator new(alloc_sz, std::align_val_t{al});
        std::memset(ptr, 0, alloc_sz);
    }
    ~AlignedBuf() {
        if (ptr) ::operator delete(ptr, std::align_val_t{align});
    }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;

    uint8_t *u8() const noexcept { return static_cast<uint8_t *>(ptr); }
    uint16_t *u16() const noexcept { return static_cast<uint16_t *>(ptr); }
    float *f32() const noexcept { return static_cast<float *>(ptr); }
};

// ---- Independent verbatim host transcription of incumbent df2_detail::AttnSpanK<3> (RH=16, CH=128, FMA) -------
template <bool USE_FMA = true>
void ref_incumbent_attn_span(const float *q, const float *k, const float *v, const uint16_t *K, const uint16_t *Vv,
                             int P0, int win, int km, int nch_cap,
                             std::vector<float> &pO, std::vector<float> &pM, std::vector<float> &pL,
                             int &out_nch, std::vector<float> &out_f32, std::vector<uint16_t> &out_ah) {
    constexpr int B = df::SLOTS;
    constexpr int HQ = df::HQ;
    constexpr int HKV = df::HKV;
    constexpr int HD = df::HD;
    constexpr int G = df::G_RATIO;
    constexpr int NR = df::NR;
    constexpr int RH = 16;
    constexpr int NRH = NR / RH;
    constexpr int CH = 128;
    constexpr int SG = 16;
    const int kd = HKV * HD;
    const int lo = std::max(0, P0 - win + 1);
    const int nctx = P0 - lo;
    const int nk = nctx + B;
    const int span = CH * std::max(1, (nk + CH * nch_cap - 1) / (CH * nch_cap));
    const int nch = (nk + span - 1) / span;
    out_nch = nch;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    pO.assign(static_cast<size_t>(HKV) * NR * nch * HD, 0.0f);
    pM.assign(static_cast<size_t>(HKV) * NR * nch, -std::numeric_limits<float>::infinity());
    pL.assign(static_cast<size_t>(HKV) * NR * nch, 0.0f);

    float qs[RH * HD];
    float ps[RH * CH];
    float rs[3 * RH];
    float acc[HD][RH];

    const size_t ng = static_cast<size_t>(HKV) * static_cast<size_t>(nch) * static_cast<size_t>(NRH);
    for (size_t gi = 0; gi < ng; ++gi) {
        const int rh = static_cast<int>(gi % NRH);
        const int tmp = static_cast<int>(gi / NRH);
        const int kvh = tmp / nch;
        const int c = tmp % nch;
        const int r_base = rh * RH;

        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            const size_t qr = (static_cast<size_t>(rg / G) * HQ + static_cast<size_t>(kvh * G + (rg % G))) * HD;
            for (int dd = 0; dd < HD; ++dd) qs[r * HD + dd] = q[qr + dd] * scale;
            rs[r] = -std::numeric_limits<float>::infinity();
            rs[RH + r] = 0.0f;
            rs[2 * RH + r] = 0.0f;
            for (int dd = 0; dd < HD; ++dd) acc[dd][r] = 0.0f;
        }

        const int j0 = c * span;
        const int j1 = std::min(nk, j0 + span);
        for (int sb = j0; sb < j1; sb += CH) {
            const int nkc = std::min(CH, j1 - sb);
            for (int kk = 0; kk < CH; ++kk) {
                const int j = sb + std::min(kk, nkc - 1);
                const bool cache = (j < nctx);
                const uint16_t *kp = K + static_cast<size_t>((lo + j) & km) * static_cast<size_t>(kd) + kvh * HD;
                const float *kf = k + (static_cast<size_t>(cache ? 0 : j - nctx) * HKV + kvh) * HD;
                float sv[RH];
                for (int r = 0; r < RH; ++r) sv[r] = 0.0f;
                for (int d0 = 0; d0 < HD; d0 += SG) {
                    float kv[SG];
                    for (int w = 0; w < SG; ++w) kv[w] = cache ? dr::f16_to_f32(kp[d0 + w]) : kf[d0 + w];
                    for (int rb = 0; rb < RH; rb += 8) {
                        for (int u = 0; u < SG; ++u) {
                            for (int r = 0; r < 8; ++r) {
                                sv[rb + r] = df::detail::host_mac<USE_FMA>(qs[(rb + r) * HD + d0 + u], kv[u], sv[rb + r]);
                            }
                        }
                    }
                }
                const bool valid_key = (kk < nkc);
                const int64_t j_raw64 = static_cast<int64_t>(sb) + static_cast<int64_t>(kk);
                const bool is_cached = valid_key && (j_raw64 < static_cast<int64_t>(nctx));
                const int64_t kp_pos = is_cached ? (static_cast<int64_t>(lo) + j_raw64) : 0;
                for (int r = 0; r < RH; ++r) {
                    const int slot = (r_base + r) / G;
                    const bool swa_masked =
                        is_cached && ((static_cast<int64_t>(P0) + static_cast<int64_t>(slot) - kp_pos) >=
                                      static_cast<int64_t>(win));
                    ps[r * CH + kk] = (valid_key && !swa_masked) ? sv[r] : -std::numeric_limits<float>::infinity();
                }
            }

            for (int r = 0; r < RH; ++r) {
                float m = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < CH; ++i) m = std::max(m, ps[r * CH + i]);
                const float mo = rs[r];
                const float mn = std::max(mo, m);
                float lane_su[SG];
                for (int ln = 0; ln < SG; ++ln) {
                    float lsu = 0.0f;
                    for (int i = ln; i < CH; i += SG) {
                        const float pv = (mn > -std::numeric_limits<float>::infinity()) ? std::exp(ps[r * CH + i] - mn) : 0.0f;
                        ps[r * CH + i] = pv;
                        lsu = lsu + pv;
                    }
                    lane_su[ln] = lsu;
                }
                for (int off = 1; off < SG; off <<= 1) {
                    float next[SG];
                    for (int ln = 0; ln < SG; ++ln) next[ln] = lane_su[ln] + lane_su[ln ^ off];
                    for (int ln = 0; ln < SG; ++ln) lane_su[ln] = next[ln];
                }
                const float su = lane_su[0];
                const float f = (mo > -std::numeric_limits<float>::infinity() &&
                                 mn > -std::numeric_limits<float>::infinity())
                                    ? std::exp(mo - mn)
                                    : 0.0f;
                rs[r] = mn;
                rs[RH + r] = rs[RH + r] * f + su;
                rs[2 * RH + r] = f;
            }

            for (int dd = 0; dd < HD; ++dd) {
                for (int r = 0; r < RH; ++r) acc[dd][r] = acc[dd][r] * rs[2 * RH + r];
                for (int k0 = 0; k0 < nkc; k0 += SG) {
                    const int blk_len = std::min(SG, nkc - k0);
                    for (int u = 0; u < blk_len; ++u) {
                        const int j = sb + k0 + u;
                        const float vv = (j < nctx)
                                             ? dr::f16_to_f32(
                                                   Vv[static_cast<size_t>((lo + j) & km) * static_cast<size_t>(kd) +
                                                      kvh * HD + dd])
                                             : v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + dd];
                        for (int r = 0; r < RH; ++r) {
                            acc[dd][r] = df::detail::host_mac<USE_FMA>(ps[r * CH + k0 + u], vv, acc[dd][r]);
                        }
                    }
                }
            }
        }

        for (int r = 0; r < RH; ++r) {
            const int rg = r_base + r;
            const size_t base = (static_cast<size_t>(kvh) * NR + rg) * nch + c;
            for (int dd = 0; dd < HD; ++dd) pO[base * HD + dd] = acc[dd][r];
            pM[base] = rs[r];
            pL[base] = rs[RH + r];
        }
    }

    out_f32.assign(static_cast<size_t>(B) * HQ * HD, 0.0f);
    out_ah.assign(static_cast<size_t>(B) * HQ * HD, 0u);
    for (int gi = 0; gi < HKV * NR; ++gi) {
        const int kvh = gi / NR;
        const int rg = gi % NR;
        const float *m = pM.data() + static_cast<size_t>(gi) * nch;
        const float *ls = pL.data() + static_cast<size_t>(gi) * nch;
        const float *o = pO.data() + static_cast<size_t>(gi) * nch * HD;
        float mx = -std::numeric_limits<float>::infinity();
        for (int cc = 0; cc < nch; ++cc) mx = std::max(mx, m[cc]);
        const size_t dst = static_cast<size_t>(rg / G) * (HQ * HD) + static_cast<size_t>(kvh * G + (rg % G)) * HD;
        for (int dd = 0; dd < HD; ++dd) {
            float su = 0.0f, ov = 0.0f;
            for (int cc = 0; cc < nch; ++cc) {
                const float f = (m[cc] > -std::numeric_limits<float>::infinity() &&
                                 mx > -std::numeric_limits<float>::infinity())
                                    ? std::exp(m[cc] - mx)
                                    : 0.0f;
                su = su + ls[cc] * f;
                ov = ov + o[static_cast<size_t>(cc) * HD + dd] * f;
            }
            const float vout = (su > 0.0f) ? (ov / su) : 0.0f;
            out_f32[dst + dd] = vout;
            out_ah[dst + dd] = dr::f32_to_f16_bits(vout);
        }
    }
}

// ---- Independent naive FP64 oracle for non-causal SWA-2048 attention -------------------------------------------
std::vector<double> oracle_swa_attn_f64(const float *q, const float *k, const float *v, const uint16_t *K,
                                        const uint16_t *Vv, int P0, int win, int km) {
    constexpr int B = df::SLOTS, HQ = df::HQ, HKV = df::HKV, HD = df::HD, G = df::G_RATIO;
    const int kd = HKV * HD;
    const int lo = std::max(0, P0 - win + 1);
    const int nctx = P0 - lo;
    const int nk = nctx + B;
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));

    std::vector<double> out(static_cast<size_t>(B) * HQ * HD, 0.0);
    std::vector<double> scores(static_cast<size_t>(nk), -std::numeric_limits<double>::infinity());

    for (int slot = 0; slot < B; ++slot) {
        const int64_t qpos = static_cast<int64_t>(P0) + slot;
        for (int hq = 0; hq < HQ; ++hq) {
            const int kvh = hq / G;
            const float *qr = q + (static_cast<size_t>(slot) * HQ + hq) * HD;
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < nk; ++j) {
                if (j < nctx) {
                    const int64_t kp_pos = static_cast<int64_t>(lo) + j;
                    if (qpos - kp_pos >= static_cast<int64_t>(win)) {
                        scores[j] = -std::numeric_limits<double>::infinity();
                        continue;
                    }
                    const uint16_t *kp = K + static_cast<size_t>(kp_pos & km) * kd + kvh * HD;
                    double s = 0.0;
                    for (int dd = 0; dd < HD; ++dd) s += static_cast<double>(qr[dd]) * scale * dr::f16_to_f32(kp[dd]);
                    scores[j] = s;
                    mx = std::max(mx, s);
                } else {
                    const float *kf = k + (static_cast<size_t>(j - nctx) * HKV + kvh) * HD;
                    double s = 0.0;
                    for (int dd = 0; dd < HD; ++dd) s += static_cast<double>(qr[dd]) * scale * static_cast<double>(kf[dd]);
                    scores[j] = s;
                    mx = std::max(mx, s);
                }
            }
            double su = 0.0;
            for (int j = 0; j < nk; ++j) {
                const double pv = (mx > -std::numeric_limits<double>::infinity()) ? std::exp(scores[j] - mx) : 0.0;
                scores[j] = pv;
                su += pv;
            }
            double *dst = out.data() + (static_cast<size_t>(slot) * HQ + hq) * HD;
            for (int dd = 0; dd < HD; ++dd) {
                double acc = 0.0;
                for (int j = 0; j < nk; ++j) {
                    if (scores[j] == 0.0) continue;
                    const double vv = (j < nctx)
                                          ? static_cast<double>(dr::f16_to_f32(
                                                Vv[static_cast<size_t>((lo + j) & km) * kd + kvh * HD + dd]))
                                          : static_cast<double>(v[(static_cast<size_t>(j - nctx) * HKV + kvh) * HD + dd]);
                    acc += scores[j] * vv;
                }
                dst[dd] = (su > 0.0) ? (acc / su) : 0.0;
            }
        }
    }
    return out;
}

// ---- Test 1: Target 1 (SelGateFastPlan validation, exactness vs dspreg, precision on real GGUF) ---------------
void test_sel_gate_fast(const std::optional<std::string> &gguf_path) {
    std::printf("[Test 1] Target 1: SelGateFastPlan & dspreg<8> selector gate...\n");

    // 1A. Fail-closed plan validation tests
    {
        constexpr int N = 256, K = 2304;
        AlignedBuf W(dr::repack_q8_bytes(N, K), 64);
        AlignedBuf y(static_cast<size_t>(7) * K * sizeof(float), 64);
        AlignedBuf yh(static_cast<size_t>(8) * K * sizeof(uint16_t), 64);
        AlignedBuf g(static_cast<size_t>(8) * N * sizeof(float), 64);

        auto good = [&]() {
            df::SelGateFastPlanInput in{};
            in.n_draft = 7;
            in.E = K;
            in.R = N;
            in.KS = 8;
            in.preconverted_h16 = false;
            in.W_repacked = W.u8();
            in.w_bytes = W.bytes;
            in.y_f32 = y.f32();
            in.y_f32_elems = 7u * K;
            in.yh16 = yh.u16();
            in.yh16_elems = 8u * K;
            in.gate_out = g.f32();
            in.gate_out_elems = 8u * N;
            return in;
        };

        CHECK(df::SelGateFastPlan::validate(good()));
        expect_throw([] { (void)df::SelGateFastPlan::make(df::SelGateFastPlanInput{}); }, "zero-init SelGateFastPlan");

        auto bad = good(); bad.n_draft = 0; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "n_draft=0");
        bad = good(); bad.n_draft = 9; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "n_draft=9");
        bad = good(); bad.E = 30; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "E=30");
        bad = good(); bad.R = 15; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "R=15");
        bad = good(); bad.KS = 4; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "KS=4");
        bad = good(); bad.W_repacked = nullptr; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "null W");
        bad = good(); bad.y_f32 = nullptr; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "null y_f32");
        bad = good(); bad.yh16 = nullptr; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "null yh16");
        bad = good(); bad.gate_out = nullptr; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "null gate_out");
        bad = good(); bad.W_repacked = W.u8() + 16; bad.w_bytes -= 16;
        expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "misaligned W (+16)");
        bad = good(); bad.yh16 = yh.u16() + 1; bad.yh16_elems -= 1;
        expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "misaligned yh16 (+2B)");
        bad = good(); bad.w_bytes -= 1; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "undersized W");
        bad = good(); bad.y_f32_elems -= 1; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "undersized y_f32");
        bad = good(); bad.yh16_elems -= 1; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "undersized yh16");
        bad = good(); bad.gate_out_elems -= 1; expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "undersized gate");
        bad = good(); bad.y_f32_elems = SIZE_MAX / 2;
        expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "y_f32_elems overflow");
        // Overlap checks
        bad = good(); bad.gate_out = reinterpret_cast<float *>(yh.u16());
        expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "gate_out overlaps yh16");
        bad = good(); bad.yh16 = reinterpret_cast<uint16_t *>(y.f32());
        expect_throw([&] { (void)df::SelGateFastPlan::make(bad); }, "yh16 overlaps y_f32");
        // preconverted_h16 allows null y_f32
        auto pre = good(); pre.preconverted_h16 = true; pre.y_f32 = nullptr; pre.y_f32_elems = 0;
        CHECK(df::SelGateFastPlan::validate(pre));
    }

    // 1B. Real GGUF selector_hidden.weight + selector codebooks precision & lattice agreement test
    if (!gguf_path) {
        std::printf("  SKIP real GGUF selector/codebook checks (--synthetic-only)\n");
        return;
    }
    ink::GGUF g(*gguf_path);
    const ink::Tensor &t_sh = g.at("selector_hidden.weight");
    const ink::Tensor &t_sp = g.at("selector_predecessor.weight");
    const ink::Tensor &t_sn = g.at("selector_successor.weight");
    CHECK(t_sh.type == ink::G_Q8_0 && t_sh.ne[0] == df::SEL_E && t_sh.rows() == df::SEL_R);

    std::vector<uint8_t> raw_sh(t_sh.bytes);
    g.read_at(raw_sh.data(), t_sh.bytes, g.data_off + t_sh.off);

    AlignedBuf repacked(dr::repack_q8_bytes(df::SEL_R, df::SEL_E), 64);
    dr::repack_from_gguf_q8(raw_sh.data(), raw_sh.size(), repacked.u8(), repacked.bytes, df::SEL_R, df::SEL_E);

    std::mt19937 rng(20261130u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int n_draft : {1, 3, 7, 8}) {
        AlignedBuf y_buf(static_cast<size_t>(n_draft) * df::SEL_E * sizeof(float), 64);
        for (int s = 0; s < n_draft; ++s) {
            float ss = 0.0f;
            for (int e = 0; e < df::SEL_E; ++e) {
                float v = nd(rng);
                y_buf.f32()[static_cast<size_t>(s) * df::SEL_E + e] = v;
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / df::SEL_E + 1e-6f);
            for (int e = 0; e < df::SEL_E; ++e) y_buf.f32()[static_cast<size_t>(s) * df::SEL_E + e] *= inv;
        }

        // Incumbent FP32 selector_gate_host
        std::vector<float> gate_ref(static_cast<size_t>(n_draft) * df::SEL_R, 0.0f);
        d2::GatePlanInput gi{};
        gi.n_draft = n_draft;
        gi.hidden_size = df::SEL_E;
        gi.rank = df::SEL_R;
        gi.weight_is_q8 = true;
        gi.W = raw_sh.data();
        gi.w_bytes = raw_sh.size();
        gi.y = y_buf.f32();
        gi.y_elems = static_cast<size_t>(n_draft) * df::SEL_E;
        gi.gate = gate_ref.data();
        gi.gate_elems = gate_ref.size();
        d2::selector_gate_host(d2::GatePlan::make(gi));

        // Candidate SelGateFastPlan (KS=8 and KS=2)
        for (int ks : {8, 2}) {
            AlignedBuf yh(static_cast<size_t>(df::SLOTS) * df::SEL_E * sizeof(uint16_t), 64);
            AlignedBuf gate_fast(static_cast<size_t>(df::SLOTS) * df::SEL_R * sizeof(float), 64);
            df::SelGateFastPlanInput si{};
            si.n_draft = n_draft;
            si.E = df::SEL_E;
            si.R = df::SEL_R;
            si.KS = ks;
            si.preconverted_h16 = false;
            si.W_repacked = repacked.u8();
            si.w_bytes = repacked.bytes;
            si.y_f32 = y_buf.f32();
            si.y_f32_elems = static_cast<size_t>(n_draft) * df::SEL_E;
            si.yh16 = yh.u16();
            si.yh16_elems = static_cast<size_t>(df::SLOTS) * df::SEL_E;
            si.gate_out = gate_fast.f32();
            si.gate_out_elems = static_cast<size_t>(df::SLOTS) * df::SEL_R;
            const auto plan = df::SelGateFastPlan::make(si);
            df::sel_gate_fast_host(plan);

            // Check padded slots are exact 0.0f
            for (int s = n_draft; s < df::SLOTS; ++s) {
                for (int r = 0; r < df::SEL_R; ++r) {
                    CHECK(gate_fast.f32()[static_cast<size_t>(s) * df::SEL_R + r] == 0.0f);
                }
            }

            // Check preconverted_h16=true produces bit-identical output
            AlignedBuf gate_pre(static_cast<size_t>(df::SLOTS) * df::SEL_R * sizeof(float), 64);
            df::SelGateFastPlanInput sip = si;
            sip.preconverted_h16 = true;
            sip.y_f32 = nullptr;
            sip.y_f32_elems = 0;
            sip.gate_out = gate_pre.f32();
            df::sel_gate_fast_host(df::SelGateFastPlan::make(sip));
            for (size_t i = 0; i < static_cast<size_t>(df::SLOTS) * df::SEL_R; ++i) {
                CHECK(fbits(gate_fast.f32()[i]) == fbits(gate_pre.f32()[i]));
            }

            // Measure accuracy vs FP32 incumbent SelectorGateK
            double max_abs = 0.0, sum_sq = 0.0, dot = 0.0, nr = 0.0, nf = 0.0;
            for (size_t i = 0; i < gate_ref.size(); ++i) {
                const double a = gate_ref[i], b = gate_fast.f32()[i];
                CHECK(std::isfinite(b));
                const double d = std::fabs(a - b);
                max_abs = std::max(max_abs, d);
                sum_sq += d * d;
                dot += a * b;
                nr += a * a;
                nf += b * b;
            }
            const double rmse = std::sqrt(sum_sq / static_cast<double>(gate_ref.size()));
            const double cos = dot / (std::sqrt(nr) * std::sqrt(nf));
            if (n_draft == 7 && ks == 8) {
                std::printf("  real selector_hidden.weight (n_draft=7, KS=8): max_abs=%.6e rmse=%.6e cos=%.9f\n",
                            max_abs, rmse, cos);
            }
            CHECK(max_abs < 5e-2);
            CHECK(cos > 0.99999);
        }
    }

    // 1C. Full selector pipeline (selector_score + walk_lattice) token agreement over 100 rounds with real codebooks
    {
        const bool cb_q8 = (t_sp.type == ink::G_Q8_0);
        const int Vcb = static_cast<int>(t_sp.rows());
        // Read first 4096 vocab rows of codebooks for fast ASan host test
        const int V_sub = std::min(Vcb, 4096);
        const size_t row_b = t_sp.row_bytes();
        std::vector<uint8_t> prev_cb(static_cast<size_t>(V_sub) * row_b);
        std::vector<uint8_t> next_cb(static_cast<size_t>(V_sub) * row_b);
        g.read_at(prev_cb.data(), prev_cb.size(), g.data_off + t_sp.off);
        g.read_at(next_cb.data(), next_cb.size(), g.data_off + t_sn.off);

        int total_toks = 0, match_toks = 0;
        double max_score_diff = 0.0;
        constexpr int n_draft = 7;
        AlignedBuf y_buf(static_cast<size_t>(n_draft) * df::SEL_E * sizeof(float), 64);
        AlignedBuf yh(static_cast<size_t>(df::SLOTS) * df::SEL_E * sizeof(uint16_t), 64);
        AlignedBuf gate_fast(static_cast<size_t>(df::SLOTS) * df::SEL_R * sizeof(float), 64);
        std::vector<float> gate_ref(static_cast<size_t>(n_draft) * df::SEL_R);
        std::vector<int32_t> cand_ids(static_cast<size_t>(n_draft) * d2::TOP_K);
        std::vector<float> unary(static_cast<size_t>(n_draft) * d2::TOP_K);
        std::vector<float> scores_ref(static_cast<size_t>(n_draft) * d2::TOP_K * d2::TOP_K);
        std::vector<float> scores_fast(static_cast<size_t>(n_draft) * d2::TOP_K * d2::TOP_K);

        std::uniform_int_distribution<int32_t> vid(0, V_sub - 1);
        for (int trial = 0; trial < 50; ++trial) {
            for (int s = 0; s < n_draft; ++s) {
                float ss = 0.0f;
                for (int e = 0; e < df::SEL_E; ++e) {
                    float v = nd(rng);
                    y_buf.f32()[static_cast<size_t>(s) * df::SEL_E + e] = v;
                    ss += v * v;
                }
                const float inv = 1.0f / std::sqrt(ss / df::SEL_E + 1e-6f);
                for (int e = 0; e < df::SEL_E; ++e) y_buf.f32()[static_cast<size_t>(s) * df::SEL_E + e] *= inv;
                for (int k = 0; k < d2::TOP_K; ++k) {
                    cand_ids[static_cast<size_t>(s) * d2::TOP_K + k] = vid(rng);
                    unary[static_cast<size_t>(s) * d2::TOP_K + k] = 10.0f - 0.8f * static_cast<float>(k) + 0.3f * nd(rng);
                }
            }
            d2::GatePlanInput gi{n_draft, df::SEL_E, df::SEL_R, true, raw_sh.data(), raw_sh.size(),
                                 y_buf.f32(), static_cast<size_t>(n_draft) * df::SEL_E, gate_ref.data(), gate_ref.size()};
            d2::selector_gate_host(d2::GatePlan::make(gi));

            df::SelGateFastPlanInput si{};
            si.n_draft = n_draft; si.E = df::SEL_E; si.R = df::SEL_R; si.KS = 8;
            si.W_repacked = repacked.u8(); si.w_bytes = repacked.bytes;
            si.y_f32 = y_buf.f32(); si.y_f32_elems = static_cast<size_t>(n_draft) * df::SEL_E;
            si.yh16 = yh.u16(); si.yh16_elems = static_cast<size_t>(df::SLOTS) * df::SEL_E;
            si.gate_out = gate_fast.f32(); si.gate_out_elems = static_cast<size_t>(df::SLOTS) * df::SEL_R;
            df::sel_gate_fast_host(df::SelGateFastPlan::make(si));

            const int32_t anchor = vid(rng);
            d2::ScorePlanInput sc{};
            sc.n_draft = n_draft; sc.rank = df::SEL_R; sc.vocab_cb = V_sub; sc.anchor_id = anchor;
            sc.codebook_is_q8 = cb_q8; sc.softcap = 30.0f; sc.softcap_mode = d2::SoftcapMode::AfterCorrection;
            sc.cand_ids = cand_ids.data(); sc.cand_ids_elems = cand_ids.size();
            sc.unary = unary.data(); sc.unary_elems = unary.size();
            sc.prev_cb = prev_cb.data(); sc.prev_cb_bytes = prev_cb.size();
            sc.next_cb = next_cb.data(); sc.next_cb_bytes = next_cb.size();

            sc.gate = gate_ref.data(); sc.gate_elems = gate_ref.size();
            sc.scores = scores_ref.data(); sc.scores_elems = scores_ref.size();
            d2::selector_score_host(d2::ScorePlan::make(sc));

            sc.gate = gate_fast.f32(); sc.gate_elems = static_cast<size_t>(n_draft) * df::SEL_R;
            sc.scores = scores_fast.data(); sc.scores_elems = scores_fast.size();
            d2::selector_score_host(d2::ScorePlan::make(sc));

            for (size_t i = 0; i < scores_ref.size(); ++i) {
                max_score_diff = std::max(max_score_diff, std::fabs(double(scores_ref[i]) - double(scores_fast[i])));
            }
            const d2::WalkParams wp{n_draft, 0, 0.0f, 1.0f, V_sub};
            const auto wr_ref = d2::walk_lattice(cand_ids.data(), cand_ids.size(), scores_ref.data(), scores_ref.size(), wp);
            const auto wr_fast = d2::walk_lattice(cand_ids.data(), cand_ids.size(), scores_fast.data(), scores_fast.size(), wp);
            CHECK(wr_ref.n_out == n_draft && wr_fast.n_out == n_draft);
            for (int s = 0; s < n_draft; ++s) {
                ++total_toks;
                if (wr_ref.draft[s] == wr_fast.draft[s]) ++match_toks;
            }
        }
        const double pct = 100.0 * static_cast<double>(match_toks) / static_cast<double>(total_toks);
        std::printf("  real selector_score + walk_lattice: %d/%d tokens identical (%.2f%%), max_score_diff=%.6e\n",
                    match_toks, total_toks, pct, max_score_diff);
        CHECK(pct >= 99.0);
        CHECK(max_score_diff < 2e-2);
    }
}

// ---- Test 2: Target 2 (AttnFastPlan validation, exactness, SWA-2048 boundary, ring wrap, NaN/Inf safety) -------
void test_attn_fast() {
    std::printf("[Test 2] Target 2: AttnFastPlan & AttnSpanFastK (CH=32/64/128, RH=8, SWA-2048)...\n");

    constexpr int RING = df::RING_DEFAULT; // 4096
    constexpr int KM = RING - 1;
    constexpr int NCH_CAP = 64;
    constexpr int KD = df::HKV * df::HD;

    AlignedBuf q(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD * sizeof(float), 64);
    AlignedBuf k(static_cast<size_t>(df::SLOTS) * KD * sizeof(float), 64);
    AlignedBuf v(static_cast<size_t>(df::SLOTS) * KD * sizeof(float), 64);
    AlignedBuf K(static_cast<size_t>(RING) * KD * sizeof(uint16_t), 64);
    AlignedBuf Vv(static_cast<size_t>(RING) * KD * sizeof(uint16_t), 64);
    AlignedBuf pO(static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD * sizeof(float), 64);
    AlignedBuf pM(static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * sizeof(float), 64);
    AlignedBuf pL(static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * sizeof(float), 64);
    AlignedBuf ah(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD * sizeof(uint16_t), 64);

    // 2A. Fail-closed plan validation tests
    {
        auto good = [&]() {
            df::AttnFastPlanInput in{};
            in.P0 = 250;
            in.win = 2048;
            in.km = KM;
            in.ch = 0;
            in.rh = 8;
            in.nch_cap = NCH_CAP;
            in.use_fma = true;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            return in;
        };

        CHECK(df::AttnFastPlan::validate(good(), nullptr, true));
        expect_throw([] { (void)df::AttnFastPlan::make(df::AttnFastPlanInput{}); }, "zero-init AttnFastPlan");

        auto bad = good(); bad.P0 = -1; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "P0=-1");
        bad = good(); bad.P0 = INT_MAX; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "P0=INT_MAX");
        bad = good(); bad.win = 0; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "win=0");
        bad = good(); bad.km = -1; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "km=-1");
        bad = good(); bad.km = 100; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "km non-pow2");
        bad = good(); bad.km = 127; bad.P0 = 250; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "ring<nctx");
        bad = good(); bad.ch = 48; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "ch=48");
        bad = good(); bad.rh = 4; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "rh=4");
        bad = good(); bad.rh = 16; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "rh=16 (>8,288 B SLM)");
        bad = good(); bad.nch_cap = 0; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "nch_cap=0");
        bad = good(); bad.nch_cap = df::NCH_MAX + 1; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "nch_cap>MAX");
        bad = good(); bad.q = nullptr; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "null q");
        bad = good(); bad.K = K.u16() + 1; bad.K_elems -= 1;
        expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "misaligned K");
        bad = good(); bad.Vv = Vv.u16() + 1; bad.Vv_elems -= 1;
        expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "misaligned Vv");
        bad = good(); bad.ah = ah.u16() + 1; bad.ah_elems -= 1;
        expect_throw([&] { (void)df::AttnFastPlan::make(bad, true); }, "misaligned ah");
        bad = good(); bad.ah = nullptr; bad.ah_elems = 0;
        expect_throw([&] { (void)df::AttnFastPlan::make(bad, true); }, "null ah when required");
        bad = good(); bad.pO_elems = 10; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "undersized pO");
        bad = good(); bad.pM_elems = 10; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "undersized pM");
        bad = good(); bad.pL_elems = 10; expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "undersized pL");
        bad = good(); bad.pM = pO.f32(); expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "pM overlaps pO");
        bad = good(); bad.ah = reinterpret_cast<uint16_t *>(pO.f32());
        expect_throw([&] { (void)df::AttnFastPlan::make(bad, true); }, "ah overlaps pO");
        bad = good(); bad.pO = const_cast<float *>(q.f32());
        expect_throw([&] { (void)df::AttnFastPlan::make(bad); }, "pO overlaps q");
    }

    // Populate deterministic pseudo-random Q, k, v, K, Vv
    std::mt19937 rng(0xDF2FA57u);
    std::uniform_real_distribution<float> ud(-1.2f, 1.2f);
    for (size_t i = 0; i < static_cast<size_t>(df::SLOTS) * df::HQ * df::HD; ++i) q.f32()[i] = ud(rng);
    for (size_t i = 0; i < static_cast<size_t>(df::SLOTS) * KD; ++i) {
        k.f32()[i] = ud(rng);
        v.f32()[i] = ud(rng);
    }
    for (size_t i = 0; i < static_cast<size_t>(RING) * KD; ++i) {
        K.u16()[i] = dr::f32_to_f16_bits(ud(rng));
        Vv.u16()[i] = dr::f32_to_f16_bits(ud(rng));
    }

    // 2B. Exactness matrix across context lengths including SWA-2048 boundaries & ring wraparound (4094, 4096, 4200)
    const int p0_cases[] = {0, 1, 15, 56, 248, 504, 1016, 2040, 2047, 2048, 2049, 4094, 4096, 4200};
    double worst_diff_64 = 0.0, worst_diff_32 = 0.0, worst_diff_f64 = 0.0;
    size_t ch128_bit_diffs = 0;

    for (int P0 : p0_cases) {
        std::vector<float> ref_pO, ref_pM, ref_pL, ref_out;
        std::vector<uint16_t> ref_ah;
        int ref_nch = 0;
        ref_incumbent_attn_span<true>(q.f32(), k.f32(), v.f32(), K.u16(), Vv.u16(), P0, 2048, KM, NCH_CAP,
                                      ref_pO, ref_pM, ref_pL, ref_nch, ref_out, ref_ah);

        // Also check against independent FP64 oracle for a subset of boundary cases
        std::vector<double> f64_ref;
        const bool check_f64 = (P0 == 0 || P0 == 15 || P0 == 56 || P0 == 248 || P0 == 2047 || P0 == 2048 || P0 == 4094);
        if (check_f64) {
            f64_ref = oracle_swa_attn_f64(q.f32(), k.f32(), v.f32(), K.u16(), Vv.u16(), P0, 2048, KM);
        }

        for (int ch : {0, 32, 64, 128}) {
            df::AttnFastPlanInput in{};
            in.P0 = P0;
            in.win = 2048;
            in.km = KM;
            in.ch = ch;
            in.rh = 8;
            in.nch_cap = NCH_CAP;
            in.use_fma = true;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;

            const auto plan = df::AttnFastPlan::make(in, true);
            std::vector<float> fast_out(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD, 0.0f);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, fast_out.data());

            if (ch == 128) {
                // CH=128, RH=8 must be 0-ULP BIT-IDENTICAL to incumbent AttnSpanK<3> (RH=16, CH=128)!
                CHECK(plan.nch() == ref_nch);
                for (size_t i = 0; i < ref_pO.size(); ++i) {
                    if (fbits(pO.f32()[i]) != fbits(ref_pO[i])) ++ch128_bit_diffs;
                }
                for (size_t i = 0; i < ref_pM.size(); ++i) {
                    if (fbits(pM.f32()[i]) != fbits(ref_pM[i])) ++ch128_bit_diffs;
                    if (fbits(pL.f32()[i]) != fbits(ref_pL[i])) ++ch128_bit_diffs;
                }
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    if (fbits(fast_out[i]) != fbits(ref_out[i])) ++ch128_bit_diffs;
                    if (ah.u16()[i] != ref_ah[i]) ++ch128_bit_diffs;
                }
            }

            double max_d = 0.0;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                CHECK(std::isfinite(fast_out[i]));
                const double d = std::fabs(double(fast_out[i]) - double(ref_out[i]));
                max_d = std::max(max_d, d);
            }
            if (plan.ch() == 64) worst_diff_64 = std::max(worst_diff_64, max_d);
            if (plan.ch() == 32) worst_diff_32 = std::max(worst_diff_32, max_d);
            CHECK(max_d < 1e-5);

            if (check_f64) {
                double max_f64 = 0.0;
                for (size_t i = 0; i < f64_ref.size(); ++i) {
                    max_f64 = std::max(max_f64, std::fabs(double(fast_out[i]) - f64_ref[i]));
                }
                worst_diff_f64 = std::max(worst_diff_f64, max_f64);
                CHECK(max_f64 < 1e-5);
            }
        }
    }
    CHECK(ch128_bit_diffs == 0);
    std::printf("  CH=128 bit_diffs vs incumbent=%zu; worst_diff(CH=64)=%.3e; worst_diff(CH=32)=%.3e; worst_vs_f64=%.3e\n",
                ch128_bit_diffs, worst_diff_64, worst_diff_32, worst_diff_f64);

    // 2C. Exact per-slot SWA-2048 boundary poison test (P0 = 2050, lo = 3, slot s masks kp <= 2 + s!)
    // Put NaN in Vv[kp] at kp = 0, 1, 2 (outside window for ALL slots -> never read) and huge +/- sentinel at kp = 3..9:
    //   - kp = 3 is admitted ONLY by slot 0, MUST be masked for slots 1..7!
    //   - kp = 9 is admitted by slots 0..6, MUST be masked for slot 7!
    // Put NaN in Vv at kp = 3..9 ONLY in K? No: if kp=3 is admitted by slot 0, Vv[3] must be finite for slot 0!
    // Instead, test each boundary slot s in 1..7 by poisoning Vv[lo + s - 1] with NaN and verifying slots >= s
    // STILL produce 100% finite outputs matching the clean run bit-for-bit!
    {
        constexpr int P0 = 2050;
        constexpr int LO = P0 - 2048 + 1; // 3
        const uint16_t QNAN_H16 = 0x7E00u;

        // First compute clean outputs for all CH
        std::vector<float> clean_out[3];
        const int chs[3] = {32, 64, 128};
        for (int ci = 0; ci < 3; ++ci) {
            df::AttnFastPlanInput in{};
            in.P0 = P0; in.win = 2048; in.km = KM; in.ch = chs[ci]; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            const auto plan = df::AttnFastPlan::make(in, true);
            clean_out[ci].resize(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, clean_out[ci].data());
        }

        // Poison K at kp = LO + 0 = 3 with NaN (masked for slots 1..7, admitted by slot 0)
        // Wait: K[3] = NaN -> sv = NaN for slot 1..7 BEFORE mask -> SWA mask MUST replace NaN with -INF/0.0f!
        AlignedBuf K_pois(K.bytes, 64);
        std::memcpy(K_pois.u8(), K.u8(), K.bytes);
        for (int i = 0; i < KD; ++i) K_pois.u16()[static_cast<size_t>(LO & KM) * KD + i] = QNAN_H16;

        for (int ci = 0; ci < 3; ++ci) {
            df::AttnFastPlanInput in{};
            in.P0 = P0; in.win = 2048; in.km = KM; in.ch = chs[ci]; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K_pois.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            const auto plan = df::AttnFastPlan::make(in, true);
            std::vector<float> pois_out(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, pois_out.data());

            // Slot 0 MUST be affected (kp=3 is inside slot 0's window -> NaN collapses su<=0 -> 0.0f != clean);
            // slots 1..7 MUST match clean_out bit-for-bit (proving NaN in masked K[3] never leaks)!
            CHECK(fbits(pois_out[0]) != fbits(clean_out[ci][0]));
            for (int slot = 1; slot < df::SLOTS; ++slot) {
                for (int i = 0; i < df::HQ * df::HD; ++i) {
                    const size_t idx = static_cast<size_t>(slot) * df::HQ * df::HD + i;
                    CHECK(fbits(pois_out[idx]) == fbits(clean_out[ci][idx]));
                }
            }
        }

        // Also test finite huge sentinel at kp=3: slot 0 must strongly shift (> 10.0), slots 1..7 stay bit-exact!
        AlignedBuf K_sent(K.bytes, 64), V_sent(Vv.bytes, 64);
        std::memcpy(K_sent.u8(), K.u8(), K.bytes);
        std::memcpy(V_sent.u8(), Vv.u8(), Vv.bytes);
        for (int dd = 0; dd < df::HD; ++dd) {
            // Make K[3] aligned with slot 0 head 0 query so score is huge, and Vv[3] = +100.0f
            const float qv = q.f32()[dd];
            K_sent.u16()[static_cast<size_t>(LO & KM) * KD + dd] = dr::f32_to_f16_bits(qv >= 0.0f ? 8.0f : -8.0f);
            V_sent.u16()[static_cast<size_t>(LO & KM) * KD + dd] = dr::f32_to_f16_bits(100.0f);
        }
        for (int ci = 0; ci < 3; ++ci) {
            df::AttnFastPlanInput in{};
            in.P0 = P0; in.win = 2048; in.km = KM; in.ch = chs[ci]; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K_sent.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = V_sent.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            const auto plan = df::AttnFastPlan::make(in, true);
            std::vector<float> sent_out(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, sent_out.data());
            CHECK(sent_out[0] > 50.0f);
            for (int slot = 1; slot < df::SLOTS; ++slot) {
                for (int i = 0; i < df::HQ * df::HD; ++i) {
                    const size_t idx = static_cast<size_t>(slot) * df::HQ * df::HD + i;
                    CHECK(fbits(sent_out[idx]) == fbits(clean_out[ci][idx]));
                }
            }
        }
        std::printf("  SWA-2048 per-slot boundary poison + sentinel test (P0=2050, kp=3): slot 0 attends, slots 1..7 bit-exact!\n");
    }

    // 2C-wrap. Ring-wrap crossing (P0 = 4200, RING = 4096, lo = 2153..4199 straddling 4095 -> 0) +
    //          poison BOTH K AND Vv with QNaN (kp=2153) AND +Inf (kp=2154) at masked positions!
    {
        constexpr int P0_W = 4200;
        constexpr int LO_W = P0_W - 2048 + 1; // 2153 (wraps 2153..4095 then 0..103)
        const uint16_t QNAN_H16 = 0x7E00u;
        const uint16_t PINF_H16 = 0x7C00u;
        const int chs[3] = {32, 64, 128};

        std::vector<float> clean_w[3];
        for (int ci = 0; ci < 3; ++ci) {
            df::AttnFastPlanInput in{};
            in.P0 = P0_W; in.win = 2048; in.km = KM; in.ch = chs[ci]; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            const auto plan = df::AttnFastPlan::make(in, true);
            clean_w[ci].resize(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, clean_w[ci].data());
        }

        // Case 1: Poison BOTH K and Vv at kp=2153 (QNaN) and kp=2154 (+Inf); slots 2..7 mask both!
        AlignedBuf Kw(K.bytes, 64), Vw(Vv.bytes, 64);
        std::memcpy(Kw.u8(), K.u8(), K.bytes);
        std::memcpy(Vw.u8(), Vv.u8(), Vv.bytes);
        for (int i = 0; i < KD; ++i) {
            Kw.u16()[static_cast<size_t>((LO_W + 0) & KM) * KD + i] = QNAN_H16;
            Vw.u16()[static_cast<size_t>((LO_W + 0) & KM) * KD + i] = QNAN_H16;
            Kw.u16()[static_cast<size_t>((LO_W + 1) & KM) * KD + i] = PINF_H16;
            Vw.u16()[static_cast<size_t>((LO_W + 1) & KM) * KD + i] = PINF_H16;
        }
        // Case 2: Poison ONLY Vv (finite K!) at kp=2153 (QNaN) and kp=2154 (+Inf); proves 0.0f*NaN/Inf blocked!
        for (int ci = 0; ci < 3; ++ci) {
            for (int mode = 0; mode < 2; ++mode) {
                df::AttnFastPlanInput in{};
                in.P0 = P0_W; in.win = 2048; in.km = KM; in.ch = chs[ci]; in.rh = 8; in.nch_cap = NCH_CAP;
                in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
                in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
                in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
                in.K = (mode == 0) ? Kw.u16() : K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
                in.Vv = Vw.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
                in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
                in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
                in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
                in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
                const auto plan = df::AttnFastPlan::make(in, true);
                std::vector<float> out_w(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
                df::attn_span_fast_host(plan);
                df::attn_comb_fast_host(plan, out_w.data());

                CHECK(fbits(out_w[0]) != fbits(clean_w[ci][0]));
                for (int slot = 2; slot < df::SLOTS; ++slot) {
                    for (int i = 0; i < df::HQ * df::HD; ++i) {
                        const size_t idx = static_cast<size_t>(slot) * df::HQ * df::HD + i;
                        CHECK(std::isfinite(out_w[idx]));
                        CHECK(fbits(out_w[idx]) == fbits(clean_w[ci][idx]));
                    }
                }
            }
        }
        std::printf("  Ring-wrap SWA-2048 K+V QNaN/+Inf poison (P0=4200, lo=2153..4199): slots 2..7 bit-exact!\n");
    }

    // 2C-dyadic. Verify exact-dyadic power-of-2 K/V gives 0-ULP bit-identical output between FMA and NO_FMA!
    {
        const float p2[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
        AlignedBuf k_d(k.bytes, 64), v_d(v.bytes, 64), K_d(K.bytes, 64), V_d(Vv.bytes, 64);
        for (size_t i = 0; i < static_cast<size_t>(df::SLOTS) * KD; ++i) {
            k_d.f32()[i] = p2[i & 3u];
            v_d.f32()[i] = p2[(i * 3u + 1u) & 3u];
        }
        for (size_t i = 0; i < static_cast<size_t>(RING) * KD; ++i) {
            K_d.u16()[i] = dr::f32_to_f16_bits(p2[(i * 5u + 2u) & 3u]);
            V_d.u16()[i] = dr::f32_to_f16_bits(p2[(i * 7u + 3u) & 3u]);
        }
        for (int ch : {32, 64, 128}) {
            df::AttnFastPlanInput in{};
            in.P0 = 248; in.win = 2048; in.km = KM; in.ch = ch; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k_d.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v_d.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K_d.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = V_d.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;

            in.use_fma = true;
            std::vector<float> out_fma(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            const auto p_fma = df::AttnFastPlan::make(in, true);
            df::attn_span_fast_host(p_fma);
            df::attn_comb_fast_host(p_fma, out_fma.data());

            in.use_fma = false;
            std::vector<float> out_nofma(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            const auto p_nofma = df::AttnFastPlan::make(in, true);
            df::attn_span_fast_host(p_nofma);
            df::attn_comb_fast_host(p_nofma, out_nofma.data());

            for (size_t i = 0; i < out_fma.size(); ++i) {
                CHECK(fbits(out_fma[i]) == fbits(out_nofma[i]));
            }
        }
        std::printf("  Exact-dyadic power-of-2 K/V FMA vs NO_FMA parity (CH=32/64/128): 0 bit diffs!\n");
    }

    // 2D. All-masked chunk safety (win = 1, P0 = 100 -> all cached keys in early chunks are masked -> zero NaN)
    {
        for (int ch : {32, 64, 128}) {
            df::AttnFastPlanInput in{};
            in.P0 = 100; in.win = 1; in.km = KM; in.ch = ch; in.rh = 8; in.nch_cap = NCH_CAP;
            in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
            in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
            in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
            in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
            in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
            in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
            const auto plan = df::AttnFastPlan::make(in, true);
            std::vector<float> out(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
            df::attn_span_fast_host(plan);
            df::attn_comb_fast_host(plan, out.data());
            for (float x : out) CHECK(std::isfinite(x));
        }
    }

    // 2E. Non-FMA path check (use_fma = false)
    {
        std::vector<float> ref_pO, ref_pM, ref_pL, ref_out;
        std::vector<uint16_t> ref_ah;
        int ref_nch = 0;
        ref_incumbent_attn_span<false>(q.f32(), k.f32(), v.f32(), K.u16(), Vv.u16(), 248, 2048, KM, NCH_CAP,
                                       ref_pO, ref_pM, ref_pL, ref_nch, ref_out, ref_ah);
        df::AttnFastPlanInput in{};
        in.P0 = 248; in.win = 2048; in.km = KM; in.ch = 128; in.rh = 8; in.nch_cap = NCH_CAP; in.use_fma = false;
        in.q = q.f32(); in.q_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
        in.k = k.f32(); in.k_elems = static_cast<size_t>(df::SLOTS) * KD;
        in.v = v.f32(); in.v_elems = static_cast<size_t>(df::SLOTS) * KD;
        in.K = K.u16(); in.K_elems = static_cast<size_t>(RING) * KD;
        in.Vv = Vv.u16(); in.Vv_elems = static_cast<size_t>(RING) * KD;
        in.pO = pO.f32(); in.pO_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP * df::HD;
        in.pM = pM.f32(); in.pM_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
        in.pL = pL.f32(); in.pL_elems = static_cast<size_t>(df::HKV) * df::NR * NCH_CAP;
        in.ah = ah.u16(); in.ah_elems = static_cast<size_t>(df::SLOTS) * df::HQ * df::HD;
        const auto plan = df::AttnFastPlan::make(in, true);
        std::vector<float> out(static_cast<size_t>(df::SLOTS) * df::HQ * df::HD);
        df::attn_span_fast_host(plan);
        df::attn_comb_fast_host(plan, out.data());
        for (size_t i = 0; i < out.size(); ++i) CHECK(fbits(out[i]) == fbits(ref_out[i]));
    }
}

// ---- Test 3: Target 3 (Bonus) Fused GateUpSiluPlan validation & real-weight accuracy ---------------------------
void test_gate_up_silu(const std::optional<std::string> &gguf_path) {
    std::printf("[Test 3] Target 3 (Bonus): GateUpSiluPlan & DspFfnGateUpSiluK (KS=4+4)...\n");

    // 3A. Fail-closed plan validation
    {
        constexpr int N = 64, K = 256;
        AlignedBuf Wg(dr::repack_q8_bytes(N, K), 64);
        AlignedBuf Wu(dr::repack_q8_bytes(N, K), 64);
        AlignedBuf X(static_cast<size_t>(8) * K * sizeof(uint16_t), 64);
        AlignedBuf GH(static_cast<size_t>(8) * N * sizeof(uint16_t), 64);

        auto good = [&]() {
            df::GateUpSiluPlanInput in{};
            in.N = N; in.K = K;
            in.W_gate = Wg.u8(); in.w_gate_bytes = Wg.bytes;
            in.W_up = Wu.u8(); in.w_up_bytes = Wu.bytes;
            in.X = X.u16(); in.x_elems = 8u * K;
            in.GH = GH.u16(); in.gh_elems = 8u * N;
            return in;
        };
        CHECK(df::GateUpSiluPlan::validate(good()));
        expect_throw([] { (void)df::GateUpSiluPlan::make(df::GateUpSiluPlanInput{}); }, "zero-init GateUpSiluPlan");
        auto bad = good(); bad.N = 15; expect_throw([&] { (void)df::GateUpSiluPlan::make(bad); }, "N=15");
        bad = good(); bad.K = 64; expect_throw([&] { (void)df::GateUpSiluPlan::make(bad); }, "K=64 (not % 128)");
        bad = good(); bad.W_gate = nullptr; expect_throw([&] { (void)df::GateUpSiluPlan::make(bad); }, "null W_gate");
        bad = good(); bad.W_up = Wu.u8() + 16; bad.w_up_bytes -= 16;
        expect_throw([&] { (void)df::GateUpSiluPlan::make(bad); }, "misaligned W_up");
        bad = good(); bad.GH = X.u16(); expect_throw([&] { (void)df::GateUpSiluPlan::make(bad); }, "GH overlaps X");
    }

    // 3B. Verify on slice of real blk.0.ffn_gate.weight & blk.0.ffn_up.weight (N=256 rows, K=2304)
    if (!gguf_path) {
        std::printf("  SKIP real GGUF FFN gate/up checks (--synthetic-only)\n");
        return;
    }
    ink::GGUF g(*gguf_path);
    const ink::Tensor &tg = g.at("blk.0.ffn_gate.weight");
    const ink::Tensor &tu = g.at("blk.0.ffn_up.weight");
    CHECK(tg.type == ink::G_Q8_0 && tg.ne[0] == df::SEL_E && tg.rows() == df::FFN_F);
    CHECK(tu.type == ink::G_Q8_0 && tu.ne[0] == df::SEL_E && tu.rows() == df::FFN_F);

    constexpr int N_SUB = 256;
    constexpr int K = df::SEL_E;
    const size_t raw_sub_bytes = static_cast<size_t>(N_SUB) * tg.row_bytes();
    std::vector<uint8_t> raw_g(raw_sub_bytes), raw_u(raw_sub_bytes);
    g.read_at(raw_g.data(), raw_sub_bytes, g.data_off + tg.off);
    g.read_at(raw_u.data(), raw_sub_bytes, g.data_off + tu.off);

    AlignedBuf Wg(dr::repack_q8_bytes(N_SUB, K), 64);
    AlignedBuf Wu(dr::repack_q8_bytes(N_SUB, K), 64);
    dr::repack_from_gguf_q8(raw_g.data(), raw_g.size(), Wg.u8(), Wg.bytes, N_SUB, K);
    dr::repack_from_gguf_q8(raw_u.data(), raw_u.size(), Wu.u8(), Wu.bytes, N_SUB, K);

    AlignedBuf X(static_cast<size_t>(8) * K * sizeof(uint16_t), 64);
    std::mt19937 rng(0x5110u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (size_t i = 0; i < 8u * K; ++i) X.u16()[i] = dr::f32_to_f16_bits(nd(rng));

    // Incumbent: separate dspreg KS=8 gate + dspreg KS=8 up + SiLU -> f16
    AlignedBuf gt(static_cast<size_t>(8) * N_SUB * sizeof(float), 64);
    AlignedBuf up(static_cast<size_t>(8) * N_SUB * sizeof(float), 64);
    dr::run_host(dr::Plan::make(dr::PlanInput{N_SUB, K, 8, Wg.u8(), Wg.bytes, X.u16(), 8u * K, gt.f32(), 8u * N_SUB}));
    dr::run_host(dr::Plan::make(dr::PlanInput{N_SUB, K, 8, Wu.u8(), Wu.bytes, X.u16(), 8u * K, up.f32(), 8u * N_SUB}));
    std::vector<uint16_t> gh_ref(8u * N_SUB);
    for (size_t i = 0; i < 8u * N_SUB; ++i) {
        const float gv = gt.f32()[i];
        gh_ref[i] = dr::f32_to_f16_bits((gv / (1.0f + std::exp(-gv))) * up.f32()[i]);
    }

    // Fused KS=4+4
    AlignedBuf gh_fused(static_cast<size_t>(8) * N_SUB * sizeof(uint16_t), 64);
    df::GateUpSiluPlanInput gi{N_SUB, K, Wg.u8(), Wg.bytes, Wu.u8(), Wu.bytes, X.u16(), 8u * K, gh_fused.u16(), 8u * N_SUB};
    df::gate_up_silu_host(df::GateUpSiluPlan::make(gi));

    int max_ulp_h16 = 0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < 8u * N_SUB; ++i) {
        const float a = dr::f16_to_f32(gh_ref[i]);
        const float b = dr::f16_to_f32(gh_fused.u16()[i]);
        CHECK(std::isfinite(b));
        const double d = std::fabs(double(a) - double(b));
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1.0, std::fabs(double(a))));
        const int udiff = f16_ulp_dist(gh_ref[i], gh_fused.u16()[i]);
        max_ulp_h16 = std::max(max_ulp_h16, udiff);
    }
    std::printf("  real blk.0 gate+up+silu (N=256 slice, K=2304): max_abs=%.6e max_rel=%.6e max_f16_ulp=%d\n",
                max_abs, max_rel, max_ulp_h16);
    CHECK(max_ulp_h16 <= 1);
    CHECK(max_rel < 1e-3);
}

} // namespace

int main(int argc, char **argv) {
    const bool synthetic_only = argc == 2 && std::strcmp(argv[1], "--synthetic-only") == 0;
    if (argc > 2 || (argc == 2 && argv[1][0] == '-' && !synthetic_only)) {
        std::fprintf(stderr, "Usage: %s [DFlash2.gguf | --synthetic-only]\n", argv[0]);
        return 2;
    }
    std::optional<std::string> gguf_path;
    if (!synthetic_only) {
        gguf_path = argc == 2 ? argv[1]
            : "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/dflash2-Inkling-2-Mini-Q8_0.gguf";
    }
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("=== test_df2_fast [%s, %s] ===\n", mode,
                synthetic_only ? "synthetic-only" : "full GGUF suite");
    try {
        test_sel_gate_fast(gguf_path);
        test_attn_fast();
        test_gate_up_silu(gguf_path);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_df2_fast could not complete: %s\n", e.what());
        return 1;
    }

    std::printf("=== SUMMARY [%s]: %d passed, %d failed ===\n", mode, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
