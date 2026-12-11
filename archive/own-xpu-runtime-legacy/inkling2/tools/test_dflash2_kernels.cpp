// test_dflash2_kernels.cpp: Host ASan/UBSan unit test suite for ink::dflash2 kernels.
// Compiled & executed in BOTH FMA (-mfma -ffp-contract=fast) and strict no-FMA (-DINK_NO_FMA -ffp-contract=off) modes.

#define INK_DFLASH2_HOST_ONLY
#include "../src/dflash2_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink::dflash2;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char *expr, int line, const char *msg = nullptr) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n", line, expr, msg ? " — " : "", msg ? msg : "");
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, __LINE__, (msg))

inline uint32_t fbits(float x) noexcept { return std::bit_cast<uint32_t>(x); }

// Encode a float matrix [rows][cols] into GGUF Q8_0 blocks (34 bytes per 32 floats) + return exact dequantized F32.
void make_q8_matrix(const std::vector<float> &src, int rows, int cols,
                    std::vector<uint8_t> &q8_out, std::vector<float> &deq_out) {
    const int nb = cols / GGUF_Q8_BLK;
    q8_out.assign(static_cast<size_t>(rows) * static_cast<size_t>(nb) * GGUF_Q8_BYTES, 0u);
    deq_out.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float *p = src.data() + static_cast<size_t>(r) * cols + b * GGUF_Q8_BLK;
            float amax = 0.0f;
            for (int j = 0; j < GGUF_Q8_BLK; ++j) amax = std::max(amax, std::fabs(p[j]));
            const float d_f32 = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const uint16_t d_h = detail::f32_to_f16_bits(d_f32);
            const float d = detail::f16_to_f32(d_h);
            uint8_t *blk = q8_out.data() +
                           (static_cast<size_t>(r) * nb + static_cast<size_t>(b)) * GGUF_Q8_BYTES;
            blk[0] = static_cast<uint8_t>(d_h & 0xFFu);
            blk[1] = static_cast<uint8_t>(d_h >> 8);
            for (int j = 0; j < GGUF_Q8_BLK; ++j) {
                int q = (d > 0.0f) ? static_cast<int>(std::lround(p[j] / d)) : 0;
                q = std::clamp(q, -127, 127);
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
                deq_out[static_cast<size_t>(r) * cols + b * GGUF_Q8_BLK + j] = static_cast<float>(q) * d;
            }
        }
    }
}

// Verbatim GGML dflash2.cpp:53-116 reference for conv_host verification.
std::vector<float> ref_dflash2_conv(const std::vector<float> &hidden,
                                    const std::vector<float> &dynamic,
                                    const std::vector<float> &base,
                                    int B, int E, int K, int G, int side) {
    const int n_groups = E / G;
    const int n_taps = std::min(K, B);
    std::vector<float> result(static_cast<size_t>(B) * E, 0.0f);
    for (int tap = 0; tap < n_taps; ++tap) {
        for (int t = 0; t < B; ++t) {
            for (int c = 0; c < E; ++c) {
                const int g = c / G;
                const float c_dyn = dynamic[(static_cast<size_t>(t) * 2 * K + side * K + tap) * n_groups + g];
                const float c_base = base[(static_cast<size_t>(side) * K + tap) * E + c];
                const float w = c_dyn + c_base;
                const float v = (t >= tap) ? hidden[static_cast<size_t>(t - tap) * E + c] : 0.0f;
                const float term = w * v;
                const size_t idx = static_cast<size_t>(t) * E + c;
                result[idx] = (tap == 0) ? term : (result[idx] + term);
            }
        }
    }
    return result;
}

// Verbatim common/speculative.cpp:1783-1838 reference walk for lattice verification.
void ref_speculative_cpp_walk(const int32_t *cand_ids, const float *scores,
                              int n_draft, float p_min, float temp, int n_min,
                              std::vector<int32_t> &out_draft, std::vector<float> &out_probs) {
    out_draft.clear();
    out_probs.clear();
    int32_t predecessor = 0;
    for (int i = 0; i < n_draft; ++i) {
        const float *sc = scores + (static_cast<size_t>(i) * TOP_K + predecessor) * TOP_K;
        predecessor = static_cast<int32_t>(std::distance(sc, std::max_element(sc, sc + TOP_K)));
        float sum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) {
            sum += std::exp((sc[k] - sc[predecessor]) / temp);
        }
        const float p = 1.0f / sum;
        if (p_min > 0.0f && p < p_min) {
            break;
        }
        out_draft.push_back(cand_ids[static_cast<size_t>(i) * TOP_K + predecessor]);
        out_probs.push_back(p);
    }
    if (static_cast<int>(out_draft.size()) < n_min) {
        out_draft.clear();
        out_probs.clear();
    }
}

// ---- Test 1: dflash2_conv exactness & edge cases --------------------------------------------------------------

void test_conv() {
    std::mt19937 rng(0xD2C01234u);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    // 1a. Real Inkling-2-Mini-DFlash2 shape (B=8, E=2304, K=2, G=16, side=0 & side=1, with & without out_h16).
    {
        const int B = DEFAULT_B, E = DEFAULT_E, K = DEFAULT_CONV_K, G = DEFAULT_CONV_G;
        const int n_groups = E / G;
        std::vector<float> hidden(static_cast<size_t>(B) * E);
        std::vector<float> dynamic(static_cast<size_t>(B) * 2 * K * n_groups);
        std::vector<float> base(static_cast<size_t>(2) * K * E);
        for (auto &x : hidden) x = dist(rng);
        for (auto &x : dynamic) x = dist(rng) * 0.25f;
        for (auto &x : base) x = dist(rng) * 0.5f;

        for (int side = 0; side < 2; ++side) {
            std::vector<float> out(static_cast<size_t>(B) * E, 0.0f);
            std::vector<uint16_t> out_h16(static_cast<size_t>(B) * E, 0u);
            ConvPlanInput in{};
            in.block_size = B;
            in.hidden_size = E;
            in.kernel_size = K;
            in.group_size = G;
            in.side = side;
            in.hidden = hidden.data();
            in.hidden_elems = hidden.size();
            in.dynamic = dynamic.data();
            in.dynamic_elems = dynamic.size();
            in.base = base.data();
            in.base_elems = base.size();
            in.out = out.data();
            in.out_elems = out.size();
            if (side == 0) {
                in.out_h16 = out_h16.data();
                in.out_h16_elems = out_h16.size();
            }
            const ConvPlan plan = ConvPlan::make(in);
            conv_host(plan);

            const auto ref = ref_dflash2_conv(hidden, dynamic, base, B, E, K, G, side);
            bool exact = true;
            for (size_t i = 0; i < out.size(); ++i) {
                if (fbits(out[i]) != fbits(ref[i])) {
                    exact = false;
                    break;
                }
            }
            CHECK_MSG(exact, side == 0 ? "conv side=0 bit-exact" : "conv side=1 bit-exact");

            if (side == 0) {
                bool h16_exact = true;
                for (size_t i = 0; i < out.size(); ++i) {
                    if (out_h16[i] != detail::f32_to_f16_bits(out[i])) {
                        h16_exact = false;
                        break;
                    }
                }
                CHECK_MSG(h16_exact, "conv side=0 fused FP16 output bit-exact");
            }
        }
    }

    // 1b. Hand-crafted left-padding, group broadcast, and side isolation check.
    {
        const int B = 3, E = 4, K = 2, G = 2; // 2 groups of 2 channels
        std::vector<float> hidden = {
            1.0f, 2.0f, 3.0f, 4.0f,   // t=0
            5.0f, 6.0f, 7.0f, 8.0f,   // t=1
            9.0f, 10.0f, 11.0f, 12.0f // t=2
        };
        // base[side][tap][c]: side=0 tap=0 -> all 1.0, tap=1 -> all 0.5; side=1 -> all 100.0 (must not leak to side=0)
        std::vector<float> base(2 * K * E, 100.0f);
        for (int c = 0; c < E; ++c) {
            base[0 * E + c] = 1.0f;
            base[1 * E + c] = 0.5f;
        }
        // dynamic[t][side][tap][g]: side=0 tap=0 g0=+0.25, g1=-0.25; tap=1 g0=+0.5, g1=+1.5; side=1 -> 999.0
        std::vector<float> dynamic(B * 2 * K * 2, 999.0f);
        for (int t = 0; t < B; ++t) {
            const size_t row = static_cast<size_t>(t) * 2 * K * 2;
            dynamic[row + 0] = 0.25f;
            dynamic[row + 1] = -0.25f;
            dynamic[row + 2] = 0.5f;
            dynamic[row + 3] = 1.5f;
        }
        std::vector<float> out(B * E, 0.0f);
        ConvPlanInput in{};
        in.block_size = B; in.hidden_size = E; in.kernel_size = K; in.group_size = G; in.side = 0;
        in.hidden = hidden.data(); in.hidden_elems = hidden.size();
        in.dynamic = dynamic.data(); in.dynamic_elems = dynamic.size();
        in.base = base.data(); in.base_elems = base.size();
        in.out = out.data(); in.out_elems = out.size();
        conv_host(ConvPlan::make(in));

        // t=0: tap 1 reads 0.0f (left padding!).
        // g0 (c=0,1): w0 = 1.25 -> 1.25*1 = 1.25, 1.25*2 = 2.50
        // g1 (c=2,3): w0 = 0.75 -> 0.75*3 = 2.25, 0.75*4 = 3.00
        CHECK(out[0] == 1.25f && out[1] == 2.50f && out[2] == 2.25f && out[3] == 3.00f);
        // t=1: g0 w0=1.25, w1=1.0 -> 1.25*5 + 1.0*1 = 7.25; 1.25*6 + 1.0*2 = 9.50
        //      g1 w0=0.75, w1=2.0 -> 0.75*7 + 2.0*3 = 11.25; 0.75*8 + 2.0*4 = 14.00
        CHECK(out[4] == 7.25f && out[5] == 9.50f && out[6] == 11.25f && out[7] == 14.00f);
        // t=2: g0 -> 1.25*9 + 1.0*5 = 16.25; g1 c=3 -> 0.75*12 + 2.0*8 = 25.00
        CHECK(out[8] == 16.25f && out[11] == 25.00f);
    }

    // 1c. Edge case: B=1 with K=2 (n_taps = min(2, 1) = 1) and B=4 with K=4.
    {
        for (int B : {1, 4}) {
            const int E = 32, K = (B == 1 ? 2 : 4), G = 16;
            std::vector<float> h(B * E), d(B * 2 * K * (E / G)), b(2 * K * E), o(B * E);
            for (auto &x : h) x = dist(rng);
            for (auto &x : d) x = dist(rng);
            for (auto &x : b) x = dist(rng);
            ConvPlanInput in{};
            in.block_size = B; in.hidden_size = E; in.kernel_size = K; in.group_size = G; in.side = 1;
            in.hidden = h.data(); in.hidden_elems = h.size();
            in.dynamic = d.data(); in.dynamic_elems = d.size();
            in.base = b.data(); in.base_elems = b.size();
            in.out = o.data(); in.out_elems = o.size();
            conv_host(ConvPlan::make(in));
            const auto ref = ref_dflash2_conv(h, d, b, B, E, K, G, 1);
            bool ok = true;
            for (size_t i = 0; i < o.size(); ++i) if (fbits(o[i]) != fbits(ref[i])) ok = false;
            CHECK(ok);
        }
    }
}

// ---- Test 2: dflash2_topk16 exactness, ties, NaN/Inf rejection, shortlist hmap, bitonic parity ----------------

void test_topk16() {
    std::mt19937 rng(0x70916AAFu);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

    // 2a. Exact equivalence of topk16_host vs topk16_bitonic_host across edge sizes (1, 15, 16, 17, 1023, 48000).
    for (int Vs : {1, 7, 15, 16, 17, 255, 256, 257, 1023, 48000}) {
        const int n_rows = (Vs >= 48000) ? 7 : 3;
        const int ld = Vs + 13; // padded stride > Vs; garbage past Vs must NEVER be read!
        std::vector<float> logits(static_cast<size_t>(n_rows) * ld, 1e30f); // huge poison in padding cols!
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < Vs; ++c) logits[static_cast<size_t>(r) * ld + c] = dist(rng);
        }
        std::vector<int32_t> id_ref(n_rows * TOP_K), id_bit(n_rows * TOP_K);
        std::vector<float> un_ref(n_rows * TOP_K), un_bit(n_rows * TOP_K);

        TopKPlanInput in{};
        in.n_rows = n_rows; in.Vs = Vs; in.ld = ld;
        in.logits = logits.data(); in.logits_elems = logits.size();
        in.cand_ids = id_ref.data(); in.cand_ids_elems = id_ref.size();
        in.unary = un_ref.data(); in.unary_elems = un_ref.size();
        topk16_host(TopKPlan::make(in));

        in.cand_ids = id_bit.data(); in.unary = un_bit.data();
        topk16_bitonic_host(TopKPlan::make(in));

        bool match = true;
        for (size_t i = 0; i < id_ref.size(); ++i) {
            if (id_ref[i] != id_bit[i] || fbits(un_ref[i]) != fbits(un_bit[i])) {
                match = false;
                break;
            }
            // Verify no padding column leaked into top-k
            if (id_ref[i] != std::numeric_limits<int32_t>::max() && (id_ref[i] < 0 || id_ref[i] >= Vs)) {
                match = false;
                break;
            }
        }
        CHECK_MSG(match, "topk16 host vs bitonic bit-exact & padding excluded");

        // Verify sentinel fill when Vs < 16
        if (Vs < TOP_K) {
            bool sent_ok = true;
            for (int r = 0; r < n_rows; ++r) {
                for (int k = Vs; k < TOP_K; ++k) {
                    if (id_ref[r * TOP_K + k] != std::numeric_limits<int32_t>::max() ||
                        un_ref[r * TOP_K + k] != -std::numeric_limits<float>::infinity()) {
                        sent_ok = false;
                    }
                }
            }
            CHECK_MSG(sent_ok, "topk16 sentinel fill when Vs < 16");
        }
    }

    // 2b. Full Inkling-2 real vocab size (Vs = 200058, ld = 201024) with poison in padded slots 200058..201023!
    {
        const int Vs = 200058, ld = 201024, n_rows = 2;
        std::vector<float> logits(static_cast<size_t>(n_rows) * ld, 9999.0f);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < Vs; ++c) logits[static_cast<size_t>(r) * ld + c] = dist(rng);
            // Plant known top-3 including token 200057 (last valid token)
            logits[static_cast<size_t>(r) * ld + 200057] = 55.0f;
            logits[static_cast<size_t>(r) * ld + 42] = 60.0f;
            logits[static_cast<size_t>(r) * ld + 0] = 50.0f;
        }
        std::vector<int32_t> id_ref(n_rows * TOP_K), id_bit(n_rows * TOP_K);
        std::vector<float> un_ref(n_rows * TOP_K), un_bit(n_rows * TOP_K);
        TopKPlanInput in{};
        in.n_rows = n_rows; in.Vs = Vs; in.ld = ld;
        in.logits = logits.data(); in.logits_elems = logits.size();
        in.cand_ids = id_ref.data(); in.cand_ids_elems = id_ref.size();
        in.unary = un_ref.data(); in.unary_elems = un_ref.size();
        topk16_host(TopKPlan::make(in));
        in.cand_ids = id_bit.data(); in.unary = un_bit.data();
        topk16_bitonic_host(TopKPlan::make(in));

        CHECK(id_ref[0] == 42 && id_ref[1] == 200057 && id_ref[2] == 0);
        CHECK(id_ref == id_bit);
        bool u_eq = true;
        for (size_t i = 0; i < un_ref.size(); ++i) if (fbits(un_ref[i]) != fbits(un_bit[i])) u_eq = false;
        CHECK_MSG(u_eq, "topk16 full 200058 vocab ignores padded 200058..201023");
    }

    // 2c. Exact ties, NaN, +Inf, -Inf, -FLT_MAX, and shortlist hmap!
    {
        const int Vs = 128;
        std::vector<float> logits(Vs, -10.0f);
        std::vector<int32_t> hmap(Vs);
        for (int c = 0; c < Vs; ++c) hmap[c] = 1000 + c * 7; // non-contiguous real token IDs

        // Plant 20 ties at value 5.0f -> top-16 MUST pick the 16 lowest token IDs in strictly ascending ID order!
        for (int c = 10; c < 30; ++c) logits[c] = 5.0f;
        // Plant poisoned non-finite values: NaN, -NaN, +Inf, -Inf (ALL MUST BE REJECTED!)
        logits[0] = std::numeric_limits<float>::quiet_NaN();
        logits[1] = -std::numeric_limits<float>::quiet_NaN();
        logits[2] = std::numeric_limits<float>::infinity();
        logits[3] = -std::numeric_limits<float>::infinity();
        // Plant one strict winner above ties
        logits[99] = 5.0001f;

        std::vector<int32_t> id_ref(TOP_K), id_bit(TOP_K);
        std::vector<float> un_ref(TOP_K), un_bit(TOP_K);
        TopKPlanInput in{};
        in.n_rows = 1; in.Vs = Vs; in.ld = Vs;
        in.logits = logits.data(); in.logits_elems = logits.size();
        in.hmap = hmap.data(); in.hmap_elems = hmap.size();
        in.cand_ids = id_ref.data(); in.cand_ids_elems = id_ref.size();
        in.unary = un_ref.data(); in.unary_elems = un_ref.size();
        topk16_host(TopKPlan::make(in));
        in.cand_ids = id_bit.data(); in.unary = un_bit.data();
        topk16_bitonic_host(TopKPlan::make(in));

        CHECK(id_ref[0] == hmap[99]);
        bool ties_ok = true;
        for (int k = 1; k < TOP_K; ++k) {
            if (id_ref[k] != hmap[10 + (k - 1)] || un_ref[k] != 5.0f) ties_ok = false;
        }
        CHECK_MSG(ties_ok, "topk16 ties broken by lower hmap token ID, NaN/+Inf/-Inf rejected");
        CHECK(id_ref == id_bit);

        // Edge case: only 3 finite values (including -FLT_MAX), all others NaN/+Inf/-Inf!
        std::vector<float> nasty(64, std::numeric_limits<float>::quiet_NaN());
        for (int c = 0; c < 20; ++c) nasty[c] = std::numeric_limits<float>::infinity();
        for (int c = 20; c < 40; ++c) nasty[c] = -std::numeric_limits<float>::infinity();
        nasty[50] = -std::numeric_limits<float>::max();
        nasty[55] = -0.0f;
        nasty[60] = 0.0f; // ties with -0.0f; lower ID 55 must win!

        in.Vs = 64; in.ld = 64; in.hmap = nullptr; in.hmap_elems = 0;
        in.logits = nasty.data(); in.logits_elems = nasty.size();
        in.cand_ids = id_ref.data(); in.unary = un_ref.data();
        topk16_host(TopKPlan::make(in));
        in.cand_ids = id_bit.data(); in.unary = un_bit.data();
        topk16_bitonic_host(TopKPlan::make(in));

        CHECK(id_ref[0] == 55 && id_ref[1] == 60 && id_ref[2] == 50);
        CHECK(un_ref[2] == -std::numeric_limits<float>::max());
        bool tail_nonfin = true;
        for (int k = 3; k < TOP_K; ++k) {
            if (un_ref[k] != -std::numeric_limits<float>::infinity()) tail_nonfin = false;
        }
        CHECK_MSG(tail_nonfin, "topk16 -FLT_MAX beats NaN/+Inf/-Inf; rejected entries canonicalized to -Inf");
        CHECK(id_ref == id_bit);
    }
}

// ---- Test 3: dflash2_selector_gate (F32 & Q8_0) ---------------------------------------------------------------

void test_selector_gate() {
    std::mt19937 rng(0x6A7E5511u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int n_draft = 7, E = DEFAULT_E, R = DEFAULT_RANK;
    std::vector<float> W_f32(static_cast<size_t>(R) * E);
    std::vector<float> y(static_cast<size_t>(n_draft) * E);
    for (auto &x : W_f32) x = dist(rng);
    for (auto &x : y) x = dist(rng);

    std::vector<uint8_t> W_q8;
    std::vector<float> W_deq;
    make_q8_matrix(W_f32, R, E, W_q8, W_deq);

    std::vector<float> g_f32(n_draft * R, 0.0f), g_q8(n_draft * R, 0.0f);

    GatePlanInput in{};
    in.n_draft = n_draft; in.hidden_size = E; in.rank = R;
    in.weight_is_q8 = false;
    in.W = W_deq.data(); in.w_bytes = W_deq.size() * sizeof(float);
    in.y = y.data(); in.y_elems = y.size();
    in.gate = g_f32.data(); in.gate_elems = g_f32.size();
    selector_gate_host(GatePlan::make(in));

    in.weight_is_q8 = true;
    in.W = W_q8.data(); in.w_bytes = W_q8.size();
    in.gate = g_q8.data();
    selector_gate_host(GatePlan::make(in));

    bool bit_exact = true;
    for (size_t i = 0; i < g_f32.size(); ++i) {
        if (fbits(g_f32[i]) != fbits(g_q8[i])) {
            bit_exact = false;
            break;
        }
    }
    CHECK_MSG(bit_exact, "selector_gate Q8_0 bit-identical to dequantized F32 (7 x 256 x 2304)");
}

// ---- Test 4: dflash2_selector_score (all SoftcapModes, Q8_0 vs F32, anchor, chaining, OOB guard) --------------

void test_selector_score() {
    std::mt19937 rng(0x5C04E222u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int n_draft = 7, R = DEFAULT_RANK, Vcb = 512;
    const int32_t anchor_id = 17;
    std::vector<float> prev_f(Vcb * R), next_f(Vcb * R), gate(n_draft * R);
    for (auto &x : prev_f) x = dist(rng);
    for (auto &x : next_f) x = dist(rng);
    for (auto &x : gate) x = dist(rng);

    std::vector<uint8_t> prev_q8, next_q8;
    std::vector<float> prev_deq, next_deq;
    make_q8_matrix(prev_f, Vcb, R, prev_q8, prev_deq);
    make_q8_matrix(next_f, Vcb, R, next_q8, next_deq);

    std::vector<int32_t> cand_ids(n_draft * TOP_K);
    std::vector<float> unary(n_draft * TOP_K);
    for (int s = 0; s < n_draft; ++s) {
        for (int k = 0; k < TOP_K; ++k) {
            cand_ids[s * TOP_K + k] = (s * 31 + k * 13 + 5) % Vcb;
            unary[s * TOP_K + k] = 25.0f - static_cast<float>(k) * 1.5f; // near softcap=30.0 boundary!
        }
    }

    // 4a. Q8_0 vs F32 bit-exactness across all 3 SoftcapModes + explicit AfterCorrection != BeforeCorrection check.
    std::vector<float> sc_none(n_draft * TOP_K * TOP_K);
    std::vector<float> sc_before(n_draft * TOP_K * TOP_K);
    std::vector<float> sc_after_f(n_draft * TOP_K * TOP_K);
    std::vector<float> sc_after_q(n_draft * TOP_K * TOP_K);

    auto run_mode = [&](SoftcapMode mode, bool q8, float cap, std::vector<float> &out) {
        ScorePlanInput in{};
        in.n_draft = n_draft; in.rank = R; in.vocab_cb = Vcb; in.anchor_id = anchor_id;
        in.codebook_is_q8 = q8; in.softcap = cap; in.softcap_mode = mode;
        in.gate = gate.data(); in.gate_elems = gate.size();
        in.cand_ids = cand_ids.data(); in.cand_ids_elems = cand_ids.size();
        in.unary = unary.data(); in.unary_elems = unary.size();
        in.prev_cb = q8 ? static_cast<const void *>(prev_q8.data()) : static_cast<const void *>(prev_deq.data());
        in.prev_cb_bytes = q8 ? prev_q8.size() : prev_deq.size() * sizeof(float);
        in.next_cb = q8 ? static_cast<const void *>(next_q8.data()) : static_cast<const void *>(next_deq.data());
        in.next_cb_bytes = q8 ? next_q8.size() : next_deq.size() * sizeof(float);
        in.scores = out.data(); in.scores_elems = out.size();
        selector_score_host(ScorePlan::make(in));
    };

    run_mode(SoftcapMode::None, false, 0.0f, sc_none);
    run_mode(SoftcapMode::BeforeCorrection, false, 30.0f, sc_before);
    run_mode(SoftcapMode::AfterCorrection, false, 30.0f, sc_after_f);
    run_mode(SoftcapMode::AfterCorrection, true, 30.0f, sc_after_q);

    // Q8_0 == dequantized F32 bit-for-bit
    bool q8_exact = true;
    for (size_t i = 0; i < sc_after_f.size(); ++i) {
        if (fbits(sc_after_f[i]) != fbits(sc_after_q[i])) {
            q8_exact = false;
            break;
        }
    }
    CHECK_MSG(q8_exact, "selector_score Q8_0 bit-identical to F32");

    // Step 0 rows p=0..15 must all equal row p=0 (anchor replication matching dflash2.cpp:176)
    bool step0_rep = true;
    for (int p = 1; p < TOP_K; ++p) {
        for (int k = 0; k < TOP_K; ++k) {
            if (fbits(sc_after_f[p * TOP_K + k]) != fbits(sc_after_f[k])) step0_rep = false;
        }
    }
    CHECK_MSG(step0_rep, "selector_score step 0 replicates anchor row across p=0..15");

    // Verify AfterCorrection formula: 30 * tanh(sc_none / 30), and strictly bounded in [-30, +30],
    // while BeforeCorrection can exceed 30 when corr > 0!
    bool after_ok = true;
    int diffs_before_vs_after = 0;
    for (size_t i = 0; i < sc_none.size(); ++i) {
        const float expected_after = 30.0f * std::tanh(sc_none[i] / 30.0f);
        if (fbits(sc_after_f[i]) != fbits(expected_after)) after_ok = false;
        if (std::fabs(sc_after_f[i]) > 30.0f) after_ok = false;
        if (std::fabs(sc_before[i] - sc_after_f[i]) > 1e-4f) ++diffs_before_vs_after;
    }
    CHECK_MSG(after_ok, "AfterCorrection == 30 * tanh((unary + corr) / 30)");
    CHECK_MSG(diffs_before_vs_after > 100, "AfterCorrection and BeforeCorrection distinctly differ near softcap");

    // 4b. Verify invalid cand_ids, non-finite unary, AND finite-sum-overflow-to-Inf are ALL masked to -INFINITY
    //     and can NEVER be emitted by walk_lattice!
    {
        std::vector<int32_t> bad_cands = cand_ids;
        std::vector<float> bad_unary = unary;
        bad_cands[0] = -5;         // negative OOB
        bad_cands[1] = Vcb + 999;  // high OOB
        bad_unary[0] = 100.0f;     // huge finite unary on invalid ID must STILL be masked!
        bad_unary[1] = 100.0f;
        bad_unary[2] = -std::numeric_limits<float>::infinity();
        bad_unary[3] = std::numeric_limits<float>::quiet_NaN();

        std::vector<float> out(n_draft * TOP_K * TOP_K, 0.0f);
        ScorePlanInput in{};
        in.n_draft = n_draft; in.rank = R; in.vocab_cb = Vcb; in.anchor_id = anchor_id;
        in.codebook_is_q8 = false; in.softcap = 30.0f; in.softcap_mode = SoftcapMode::AfterCorrection;
        in.gate = gate.data(); in.gate_elems = gate.size();
        in.cand_ids = bad_cands.data(); in.cand_ids_elems = bad_cands.size();
        in.unary = bad_unary.data(); in.unary_elems = bad_unary.size();
        in.prev_cb = prev_deq.data(); in.prev_cb_bytes = prev_deq.size() * sizeof(float);
        in.next_cb = next_deq.data(); in.next_cb_bytes = next_deq.size() * sizeof(float);
        in.scores = out.data(); in.scores_elems = out.size();
        selector_score_host(ScorePlan::make(in));

        // Invalid cand_ids[0], [1] are strictly masked to -INFINITY (NOT finite softcapped unary!)
        CHECK(out[0] == -std::numeric_limits<float>::infinity());
        CHECK(out[1] == -std::numeric_limits<float>::infinity());
        // Non-finite unary[2], [3] remain -INFINITY (NOT -30.0f!)
        CHECK(out[2] == -std::numeric_limits<float>::infinity());
        CHECK(out[3] == -std::numeric_limits<float>::infinity());
        // Step 1 edges whose predecessor was bad_cands[0] or bad_cands[1] are also masked to -INFINITY!
        CHECK(out[(1 * TOP_K + 0) * TOP_K + 4] == -std::numeric_limits<float>::infinity());
        CHECK(out[(1 * TOP_K + 1) * TOP_K + 4] == -std::numeric_limits<float>::infinity());

        // walk_lattice must NEVER emit -5 or Vcb + 999
        WalkParams wp{};
        wp.n_draft = n_draft; wp.vocab_limit = Vcb;
        const WalkResult wr = walk_lattice(bad_cands.data(), bad_cands.size(), out.data(), out.size(), wp);
        CHECK(wr.n_out > 0);
        for (int i = 0; i < wr.n_out; ++i) {
            CHECK(wr.draft[i] >= 0 && wr.draft[i] < Vcb);
            CHECK(wr.draft[i] != -5 && wr.draft[i] != Vcb + 999);
        }

        // Defense in depth: even with hand-crafted finite scores on invalid cand_ids, walk_lattice refuses them!
        std::vector<float> forged_scores(n_draft * TOP_K * TOP_K, -5.0f);
        forged_scores[0] = 50.0f; // cand_id = -5
        forged_scores[1] = 40.0f; // cand_id = Vcb + 999
        forged_scores[4] = 1.0f;  // valid cand_id
        const WalkResult wr2 = walk_lattice(bad_cands.data(), bad_cands.size(), forged_scores.data(), forged_scores.size(), wp);
        CHECK(wr2.n_out > 0 && wr2.chosen_k[0] == 4 && wr2.draft[0] == bad_cands[4]);

        // Finite unary + finite correction overflowing to -Inf / +Inf MUST become -INFINITY (NEVER -30 or +30!)
        std::vector<float> big_gate = gate;
        std::vector<float> big_unary = unary;
        std::vector<float> big_prev = prev_deq;
        std::vector<float> big_next = next_deq;
        const float half_max = std::numeric_limits<float>::max() * 0.75f;
        // Make step 0, k=0 get acc = -half_max and u = -half_max -> u + acc = -Inf (overflow!)
        // Make step 0, k=1 get acc = +half_max and u = +half_max -> u + acc = +Inf (overflow!)
        std::fill(big_gate.begin(), big_gate.begin() + R, 0.0f);
        big_gate[0] = 1.0f;
        big_prev[static_cast<size_t>(anchor_id) * R + 0] = 1.0f;
        big_next[static_cast<size_t>(cand_ids[0]) * R + 0] = -half_max;
        big_next[static_cast<size_t>(cand_ids[1]) * R + 0] = +half_max;
        big_unary[0] = -half_max;
        big_unary[1] = +half_max;

        std::vector<float> ovf_out(n_draft * TOP_K * TOP_K, 0.0f);
        ScorePlanInput in2 = in;
        in2.gate = big_gate.data();
        in2.cand_ids = cand_ids.data();
        in2.unary = big_unary.data();
        in2.prev_cb = big_prev.data();
        in2.next_cb = big_next.data();
        in2.scores = ovf_out.data();
        selector_score_host(ScorePlan::make(in2));
        CHECK_MSG(ovf_out[0] == -std::numeric_limits<float>::infinity(),
                  "finite unary + corr -> -Inf stays -INFINITY (NOT -30.0f)");
        CHECK_MSG(ovf_out[1] == -std::numeric_limits<float>::infinity(),
                  "finite unary + corr -> +Inf stays -INFINITY (NOT +30.0f)");
    }
}

// ---- Test 5: dflash2_walk_lattice exactness vs common/speculative.cpp:1783-1838 -------------------------------

void test_walk_lattice() {
    std::mt19937 rng(0x1A771CE5u);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    const int n_draft = 7;
    std::vector<int32_t> cand_ids(n_draft * TOP_K);
    std::vector<float> scores(n_draft * TOP_K * TOP_K);

    // 5a. 50 random trials comparing walk_lattice bit-for-bit against verbatim speculative.cpp reference.
    for (int trial = 0; trial < 50; ++trial) {
        for (int s = 0; s < n_draft; ++s) {
            for (int k = 0; k < TOP_K; ++k) cand_ids[s * TOP_K + k] = 100 * s + k;
        }
        for (auto &x : scores) x = dist(rng);
        // Inject intentional ties on even trials
        if (trial % 2 == 0) {
            scores[0 * TOP_K + 3] = 9.0f;
            scores[0 * TOP_K + 7] = 9.0f; // tie: k=3 must win (std::max_element)
        }
        const float p_min = (trial % 3 == 0) ? 0.0f : (trial % 3 == 1 ? 0.15f : 0.45f);
        const float temp = (trial % 4 == 0) ? 1.0f : 0.7f;
        const int n_min = (trial % 5 == 0) ? 3 : 0;

        std::vector<int32_t> ref_d;
        std::vector<float> ref_p;
        ref_speculative_cpp_walk(cand_ids.data(), scores.data(), n_draft, p_min, temp, n_min, ref_d, ref_p);

        WalkParams wp{};
        wp.n_draft = n_draft; wp.n_min = n_min; wp.p_min = p_min; wp.temp = temp;
        const WalkResult wr = walk_lattice(cand_ids.data(), cand_ids.size(), scores.data(), scores.size(), wp);

        bool ok = (wr.n_out == static_cast<int>(ref_d.size()));
        for (int i = 0; ok && i < wr.n_out; ++i) {
            if (wr.draft[i] != ref_d[i] || fbits(wr.probs[i]) != fbits(ref_p[i])) ok = false;
        }
        CHECK_MSG(ok, "walk_lattice matches speculative.cpp bit-for-bit");
    }

    // 5b. Non-trivial bilinear path test: step 1 predecessor chaining picks different token than unary argmax!
    {
        std::fill(scores.begin(), scores.end(), -10.0f);
        // Step 0 (p=0): k=5 wins (tok 5)
        scores[(0 * TOP_K + 0) * TOP_K + 5] = 8.0f;
        // Step 1: if p==0, k=1 would win; if p==5 (actual chosen predecessor!), k=11 wins (tok 111)!
        scores[(1 * TOP_K + 0) * TOP_K + 1] = 20.0f;
        scores[(1 * TOP_K + 5) * TOP_K + 11] = 12.0f;
        // Step 2: from p==11, k=2 wins (tok 202)
        scores[(2 * TOP_K + 11) * TOP_K + 2] = 6.0f;

        WalkParams wp{};
        wp.n_draft = 3; wp.p_min = 0.0f; wp.temp = 1.0f; wp.n_min = 0;
        const WalkResult wr = walk_lattice(cand_ids.data(), cand_ids.size(), scores.data(), scores.size(), wp);
        CHECK(wr.n_out == 3);
        CHECK(wr.chosen_k[0] == 5 && wr.chosen_k[1] == 11 && wr.chosen_k[2] == 2);
        CHECK(wr.draft[0] == cand_ids[5] && wr.draft[1] == cand_ids[TOP_K + 11] && wr.draft[2] == cand_ids[2 * TOP_K + 2]);
        CHECK(wr.probs[0] > 0.99f && wr.probs[1] > 0.99f && wr.probs[2] > 0.99f);
    }

    // 5c. NaN / +Inf / -Inf resilience in walk_lattice (never produces NaN prob or picks NaN/+Inf!).
    {
        std::fill(scores.begin(), scores.end(), -10.0f);
        scores[0] = std::numeric_limits<float>::quiet_NaN();
        scores[1] = std::numeric_limits<float>::infinity();
        scores[2] = -std::numeric_limits<float>::infinity();
        scores[4] = 3.0f; // finite winner!
        // Step 1 from p=4: ALL entries non-finite -> must stop cleanly at n_out = 1!
        for (int k = 0; k < TOP_K; ++k) {
            scores[(1 * TOP_K + 4) * TOP_K + k] =
                (k % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : -std::numeric_limits<float>::infinity();
        }
        WalkParams wp{};
        wp.n_draft = 3; wp.p_min = 0.0f; wp.temp = 1.0f; wp.n_min = 0;
        const WalkResult wr = walk_lattice(cand_ids.data(), cand_ids.size(), scores.data(), scores.size(), wp);
        CHECK(wr.n_out == 1 && wr.chosen_k[0] == 4);
        CHECK(detail::is_finite_f32(wr.probs[0]) && wr.probs[0] > 0.99f && wr.probs[0] <= 1.0f);
    }
}

// ---- Test 6: End-to-end mini-pipeline (conv -> topk16 -> gate -> selector_score -> walk_lattice) --------------

void test_end_to_end_pipeline() {
    std::mt19937 rng(0xE2E2026Au);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    const int B = 8, n_draft = B - 1, E = 64, K = 2, G = 16, R = 64, Vs = 128;
    const int n_groups = E / G;
    const int32_t anchor_id = 7;

    std::vector<float> hidden(B * E), dyn(B * 2 * K * n_groups), base(2 * K * E), conv_out(B * E);
    for (auto &x : hidden) x = dist(rng);
    for (auto &x : dyn) x = dist(rng) * 0.2f;
    for (auto &x : base) x = dist(rng) * 0.5f;

    ConvPlanInput cin{};
    cin.block_size = B; cin.hidden_size = E; cin.kernel_size = K; cin.group_size = G; cin.side = 1;
    cin.hidden = hidden.data(); cin.hidden_elems = hidden.size();
    cin.dynamic = dyn.data(); cin.dynamic_elems = dyn.size();
    cin.base = base.data(); cin.base_elems = base.size();
    cin.out = conv_out.data(); cin.out_elems = conv_out.size();
    conv_host(ConvPlan::make(cin));

    // Slots 1..7 produce logits [7][Vs]
    std::vector<float> logits(n_draft * Vs);
    for (auto &x : logits) x = dist(rng) * 10.0f;
    std::vector<int32_t> cand_ids(n_draft * TOP_K), cand_bit(n_draft * TOP_K);
    std::vector<float> unary(n_draft * TOP_K), unary_bit(n_draft * TOP_K);

    TopKPlanInput tin{};
    tin.n_rows = n_draft; tin.Vs = Vs; tin.ld = Vs;
    tin.logits = logits.data(); tin.logits_elems = logits.size();
    tin.cand_ids = cand_ids.data(); tin.cand_ids_elems = cand_ids.size();
    tin.unary = unary.data(); tin.unary_elems = unary.size();
    topk16_host(TopKPlan::make(tin));
    tin.cand_ids = cand_bit.data(); tin.unary = unary_bit.data();
    topk16_bitonic_host(TopKPlan::make(tin));
    CHECK(cand_ids == cand_bit);

    // Gate from slots 1..7 (conv_out + E)
    std::vector<float> W_hid(R * E);
    for (auto &x : W_hid) x = dist(rng);
    std::vector<uint8_t> W_hid_q8;
    std::vector<float> W_hid_deq;
    make_q8_matrix(W_hid, R, E, W_hid_q8, W_hid_deq);

    std::vector<float> gate(n_draft * R);
    GatePlanInput gin{};
    gin.n_draft = n_draft; gin.hidden_size = E; gin.rank = R; gin.weight_is_q8 = true;
    gin.W = W_hid_q8.data(); gin.w_bytes = W_hid_q8.size();
    gin.y = conv_out.data() + E; gin.y_elems = n_draft * E;
    gin.gate = gate.data(); gin.gate_elems = gate.size();
    selector_gate_host(GatePlan::make(gin));

    // Codebooks in Q8_0
    std::vector<float> prev_f(Vs * R), next_f(Vs * R);
    for (auto &x : prev_f) x = dist(rng);
    for (auto &x : next_f) x = dist(rng);
    std::vector<uint8_t> prev_q8, next_q8;
    std::vector<float> prev_deq, next_deq;
    make_q8_matrix(prev_f, Vs, R, prev_q8, prev_deq);
    make_q8_matrix(next_f, Vs, R, next_q8, next_deq);

    std::vector<float> scores(n_draft * TOP_K * TOP_K);
    ScorePlanInput sin{};
    sin.n_draft = n_draft; sin.rank = R; sin.vocab_cb = Vs; sin.anchor_id = anchor_id;
    sin.codebook_is_q8 = true; sin.softcap = 30.0f; sin.softcap_mode = SoftcapMode::AfterCorrection;
    sin.gate = gate.data(); sin.gate_elems = gate.size();
    sin.cand_ids = cand_ids.data(); sin.cand_ids_elems = cand_ids.size();
    sin.unary = unary.data(); sin.unary_elems = unary.size();
    sin.prev_cb = prev_q8.data(); sin.prev_cb_bytes = prev_q8.size();
    sin.next_cb = next_q8.data(); sin.next_cb_bytes = next_q8.size();
    sin.scores = scores.data(); sin.scores_elems = scores.size();
    selector_score_host(ScorePlan::make(sin));

    WalkParams wp{};
    wp.n_draft = n_draft; wp.p_min = 0.0f; wp.temp = 1.0f; wp.n_min = 0;
    const WalkResult wr = walk_lattice(cand_ids.data(), cand_ids.size(), scores.data(), scores.size(), wp);
    CHECK(wr.n_out == n_draft);
    bool valid_path = true;
    for (int i = 0; i < n_draft; ++i) {
        if (wr.draft[i] < 0 || wr.draft[i] >= Vs || !detail::is_finite_f32(wr.probs[i]) ||
            wr.probs[i] <= 0.0f || wr.probs[i] > 1.0f) {
            valid_path = false;
        }
    }
    CHECK_MSG(valid_path, "end-to-end pipeline produces valid 7-token draft & calibrated probs");

    // 6b. Degenerate Vs = 8 < TOP_K=16 flowing through topk16 -> selector_score -> walk_lattice
    //     verifies sentinels (id=INT32_MAX, unary=-Inf) stay -Inf through AfterCorrection softcap and are skipped in walk!
    {
        const int Vs_small = 8;
        std::vector<float> logits_s(n_draft * Vs_small);
        for (auto &x : logits_s) x = dist(rng) * 10.0f;
        std::vector<int32_t> cid_s(n_draft * TOP_K), cid_s_bit(n_draft * TOP_K);
        std::vector<float> un_s(n_draft * TOP_K), un_s_bit(n_draft * TOP_K);

        TopKPlanInput ts{};
        ts.n_rows = n_draft; ts.Vs = Vs_small; ts.ld = Vs_small;
        ts.logits = logits_s.data(); ts.logits_elems = logits_s.size();
        ts.cand_ids = cid_s.data(); ts.cand_ids_elems = cid_s.size();
        ts.unary = un_s.data(); ts.unary_elems = un_s.size();
        topk16_host(TopKPlan::make(ts));
        ts.cand_ids = cid_s_bit.data(); ts.unary = un_s_bit.data();
        topk16_bitonic_host(TopKPlan::make(ts));
        CHECK(cid_s == cid_s_bit);

        std::vector<float> sc_s(n_draft * TOP_K * TOP_K, 0.0f);
        ScorePlanInput ss{};
        ss.n_draft = n_draft; ss.rank = R; ss.vocab_cb = Vs_small; ss.anchor_id = 3;
        ss.codebook_is_q8 = false; ss.softcap = 30.0f; ss.softcap_mode = SoftcapMode::AfterCorrection;
        ss.gate = gate.data(); ss.gate_elems = gate.size();
        ss.cand_ids = cid_s.data(); ss.cand_ids_elems = cid_s.size();
        ss.unary = un_s.data(); ss.unary_elems = un_s.size();
        ss.prev_cb = prev_deq.data(); ss.prev_cb_bytes = Vs_small * R * sizeof(float);
        ss.next_cb = next_deq.data(); ss.next_cb_bytes = Vs_small * R * sizeof(float);
        ss.scores = sc_s.data(); ss.scores_elems = sc_s.size();
        selector_score_host(ScorePlan::make(ss));

        // Slots k >= 8 must remain -INFINITY in scores!
        bool sent_kept = true;
        for (int s = 0; s < n_draft; ++s) {
            for (int p = 0; p < TOP_K; ++p) {
                for (int k = Vs_small; k < TOP_K; ++k) {
                    if (sc_s[(s * TOP_K + p) * TOP_K + k] != -std::numeric_limits<float>::infinity()) {
                        sent_kept = false;
                    }
                }
            }
        }
        CHECK_MSG(sent_kept, "Vs < 16 sentinels stay -INFINITY through AfterCorrection selector_score");

        const WalkResult wr_s = walk_lattice(cid_s.data(), cid_s.size(), sc_s.data(), sc_s.size(), wp);
        CHECK(wr_s.n_out == n_draft);
        bool all_in_range = true;
        for (int i = 0; i < n_draft; ++i) {
            if (wr_s.draft[i] < 0 || wr_s.draft[i] >= Vs_small || wr_s.chosen_k[i] >= Vs_small ||
                !detail::is_finite_f32(wr_s.probs[i]) || wr_s.probs[i] <= 0.0f || wr_s.probs[i] > 1.0f) {
                all_in_range = false;
            }
        }
        CHECK_MSG(all_in_range, "Vs < 16 walk_lattice picks only real tokens with finite calibrated probs");
    }
}

// ---- Test 7: Strict bounds, alignment, overlap, overflow, and invalid-param guards ----------------------------

void test_bounds_guards() {
    std::vector<float> buf_a(4096, 0.0f), buf_b(4096, 0.0f), buf_c(4096, 0.0f), buf_d(4096, 0.0f);
    std::vector<int32_t> ibuf_a(4096, 0), ibuf_b(4096, 0);
    std::vector<uint16_t> hbuf(4096, 0);
    const char *why = nullptr;

    // ConvPlan guards
    {
        CHECK(!ConvPlan::validate(ConvPlanInput{}, &why)); // zero-init rejected
        ConvPlanInput ok{};
        ok.block_size = 8; ok.hidden_size = 32; ok.kernel_size = 2; ok.group_size = 16; ok.side = 0;
        ok.hidden = buf_a.data(); ok.hidden_elems = 256;
        ok.dynamic = buf_b.data(); ok.dynamic_elems = 64;
        ok.base = buf_c.data(); ok.base_elems = 128;
        ok.out = buf_d.data(); ok.out_elems = 256;
        CHECK(ConvPlan::validate(ok, &why));

        auto bad = ok; bad.side = 2; CHECK(!ConvPlan::validate(bad));
        bad = ok; bad.block_size = MAX_B + 1; CHECK(!ConvPlan::validate(bad));
        bad = ok; bad.group_size = 15; CHECK(!ConvPlan::validate(bad)); // does not divide 32
        bad = ok; bad.out = buf_a.data(); CHECK(!ConvPlan::validate(bad)); // overlap out==hidden
        bad = ok; bad.out_elems = 255; CHECK(!ConvPlan::validate(bad)); // undersized
        bad = ok; bad.out_h16 = hbuf.data(); bad.out_h16_elems = 100; CHECK(!ConvPlan::validate(bad)); // undersized h16
        bool threw = false;
        try { (void)ConvPlan::make(bad); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }

    // TopKPlan guards
    {
        CHECK(!TopKPlan::validate(TopKPlanInput{}));
        TopKPlanInput ok{};
        ok.n_rows = 7; ok.Vs = 64; ok.ld = 64;
        ok.logits = buf_a.data(); ok.logits_elems = 7 * 64;
        ok.cand_ids = ibuf_a.data(); ok.cand_ids_elems = 7 * TOP_K;
        ok.unary = buf_b.data(); ok.unary_elems = 7 * TOP_K;
        CHECK(TopKPlan::validate(ok, /*require_scratch=*/false));
        CHECK(!TopKPlan::validate(ok, /*require_scratch=*/true)); // missing scratch for GPU launch

        auto bad = ok; bad.ld = 63; CHECK(!TopKPlan::validate(bad)); // ld < Vs
        bad = ok; bad.Vs = INT_MAX; bad.ld = INT_MAX; CHECK(!TopKPlan::validate(bad)); // overflow guard
        bad = ok; bad.hmap = ibuf_b.data(); bad.hmap_elems = 32; CHECK(!TopKPlan::validate(bad)); // undersized hmap
        bad = ok; bad.unary = buf_a.data(); CHECK(!TopKPlan::validate(bad)); // overlap unary==logits
        // Partial scratch (one null, one non-null) rejected
        bad = ok; bad.scratch_val = buf_c.data(); bad.scratch_val_elems = TopKPlan::scratch_elems_for(7);
        CHECK(!TopKPlan::validate(bad));
        // Valid full scratch accepted
        bad.scratch_id = ibuf_b.data(); bad.scratch_id_elems = TopKPlan::scratch_elems_for(7);
        CHECK(TopKPlan::validate(bad, /*require_scratch=*/true));
    }

    // GatePlan guards
    {
        CHECK(!GatePlan::validate(GatePlanInput{}));
        GatePlanInput ok{};
        ok.n_draft = 7; ok.hidden_size = 64; ok.rank = 32; ok.weight_is_q8 = false;
        ok.W = buf_a.data(); ok.w_bytes = 32 * 64 * sizeof(float);
        ok.y = buf_b.data(); ok.y_elems = 7 * 64;
        ok.gate = buf_c.data(); ok.gate_elems = 7 * 32;
        CHECK(GatePlan::validate(ok));

        auto bad = ok; bad.weight_is_q8 = true; bad.hidden_size = 48; CHECK(!GatePlan::validate(bad)); // not % 32
        bad = ok; bad.gate = buf_b.data(); CHECK(!GatePlan::validate(bad)); // overlap gate==y
        bad = ok; bad.w_bytes = 100; CHECK(!GatePlan::validate(bad)); // undersized W
    }

    // ScorePlan guards
    {
        CHECK(!ScorePlan::validate(ScorePlanInput{}));
        ScorePlanInput ok{};
        ok.n_draft = 7; ok.rank = 32; ok.vocab_cb = 64; ok.anchor_id = 5;
        ok.codebook_is_q8 = false; ok.softcap = 30.0f; ok.softcap_mode = SoftcapMode::AfterCorrection;
        ok.gate = buf_a.data(); ok.gate_elems = 7 * 32;
        ok.cand_ids = ibuf_a.data(); ok.cand_ids_elems = 7 * TOP_K;
        ok.unary = buf_b.data(); ok.unary_elems = 7 * TOP_K;
        ok.prev_cb = buf_c.data(); ok.prev_cb_bytes = 64 * 32 * sizeof(float);
        ok.next_cb = buf_c.data(); ok.next_cb_bytes = 64 * 32 * sizeof(float); // read-only prev==next allowed!
        ok.scores = buf_d.data(); ok.scores_elems = 7 * TOP_K * TOP_K;
        CHECK(ScorePlan::validate(ok));

        auto bad = ok; bad.anchor_id = -1; CHECK(!ScorePlan::validate(bad));
        bad = ok; bad.anchor_id = 64; CHECK(!ScorePlan::validate(bad));
        bad = ok; bad.softcap = std::numeric_limits<float>::quiet_NaN(); CHECK(!ScorePlan::validate(bad));
        bad = ok; bad.softcap = std::numeric_limits<float>::infinity(); CHECK(!ScorePlan::validate(bad));
        bad = ok; bad.softcap = 0.0f; CHECK(!ScorePlan::validate(bad)); // AfterCorrection needs cap > 0
        bad.softcap_mode = SoftcapMode::None; CHECK(ScorePlan::validate(bad)); // None allows cap == 0
        bad = ok; bad.rank = INT_MAX - 64; CHECK(!ScorePlan::validate(bad)); // rank loop overflow guard
        bad = ok; bad.scores = buf_a.data(); CHECK(!ScorePlan::validate(bad)); // overlap scores==gate
    }

    // WalkParams guards
    {
        WalkParams wp{};
        wp.n_draft = 7; wp.n_min = 0; wp.p_min = 0.0f; wp.temp = 1.0f;
        CHECK(validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, wp));
        auto bad = wp; bad.temp = 0.0f;
        CHECK(!validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad));
        bad = wp; bad.temp = std::numeric_limits<float>::quiet_NaN();
        CHECK(!validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad));
        bad = wp; bad.p_min = 1.5f;
        CHECK(!validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad));
        bad = wp; bad.n_min = 8;
        CHECK(!validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad));
        bad = wp; bad.vocab_limit = -1;
        CHECK(!validate_walk_inputs(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad));
        bool threw = false;
        try { (void)walk_lattice(ibuf_a.data(), 7 * TOP_K, buf_d.data(), 7 * TOP_K * TOP_K, bad); }
        catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw);
    }
}

// ---- Test 7: Per-query standard SWA-2048 cutoff (llama-hparams.h:598) -----------------------------------------

void test_swa_cutoff() {
    constexpr int WIN = 2048;
    constexpr int B = 8;

    // P0 = 2048: lo = max(0, 2048 - 2048 + 1) = 1.
    //   slot 0 (qp=2048): excludes kp <= 0, admits kp = 1..2047.
    //   slot 7 (qp=2055): excludes kp <= 7 (keys 0..7), admits kp = 8..2047.
    {
        const int P0 = 2048;
        const int lo = std::max(0, P0 - WIN + 1);
        CHECK(lo == 1);
        for (int slot = 0; slot < B; ++slot) {
            const int qp = P0 + slot;
            // Cached key at exact boundary qp - WIN is masked; qp - WIN + 1 is admitted.
            CHECK(detail::swa_cached_key_masked(qp, qp - WIN, WIN));
            CHECK(!detail::swa_cached_key_masked(qp, qp - WIN + 1, WIN));
            // Key 0 is always masked at P0 = 2048.
            CHECK(detail::swa_cached_key_masked(qp, 0, WIN));
            // For slot 7: keys 0..7 masked, key 8 admitted.
            if (slot == 7) {
                for (int kp = 0; kp <= 7; ++kp) CHECK(detail::swa_cached_key_masked(qp, kp, WIN));
                CHECK(!detail::swa_cached_key_masked(qp, 8, WIN));
            }
        }
    }

    // P0 = 3127 (long.tokens): lo = 1080.
    //   slot 0 (qp=3127): admits 1080..3126 (2047 cached keys), excludes <= 1079.
    //   slot 7 (qp=3134): excludes 1080..1086 (7 keys inside [lo, P0)), admits 1087..3126 (2040 cached keys).
    {
        const int P0 = 3127;
        const int lo = std::max(0, P0 - WIN + 1);
        CHECK(lo == 1080);
        for (int slot = 0; slot < B; ++slot) {
            const int qp = P0 + slot;
            int admitted = 0;
            for (int kp = lo; kp < P0; ++kp) {
                const bool masked = detail::swa_cached_key_masked(qp, kp, WIN);
                const bool want_masked = (qp - kp) >= WIN;
                CHECK(masked == want_masked);
                if (!masked) ++admitted;
            }
            CHECK(admitted == WIN - 1 - slot);
        }
    }

    // Overflow-safety near INT_MAX: qp = INT_MAX, kp = 0 must not overflow int32 subtraction.
    CHECK(detail::swa_cached_key_masked(INT_MAX, 0, WIN));
    CHECK(!detail::swa_cached_key_masked(INT_MAX, INT_MAX - WIN + 1, WIN));
}

} // namespace

int main() {
    test_conv();
    test_topk16();
    test_selector_gate();
    test_selector_score();
    test_walk_lattice();
    test_end_to_end_pipeline();
    test_bounds_guards();
    test_swa_cutoff();

#ifdef INK_NO_FMA
    const char *mode = "NO_FMA (-DINK_NO_FMA -ffp-contract=off)";
#else
    const char *mode = "FMA (-mfma -ffp-contract=fast)";
#endif
    std::printf("[test_dflash2_kernels | %s] PASS=%d FAIL=%d\n", mode, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
