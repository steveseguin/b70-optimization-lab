// bench_mix_live: R16 Rank #1 Tier-1 card gate for src/mix_live_opt.hpp: the arms MIX_NS_EXACT and MIX_NS_RMS
// (mlo::mix_live) against the incumbent depth mix fz::mix_fused (INK_MIX_FAST 1, production; engine labels mix_norm,
// mix_out, mix_save) in one binary.
//   bench_mix_live <Inkling-2-Mini-UD-IQ4_XS.gguf> 0
// Admission (exit 2 before the GGUF is opened or a Device constructed): exactly the model path and the card "0" (any
// other card, an option such as --synthetic, an extra or missing argument: refused); BENCH_PROF or INK_PROF set to
// anything but "0" (the gate times an unprofiled in-order queue by wall clock, never event timestamps); an engine
// variable the chain's replica would not follow (INK_XMX_DENSE, INK_XMX_Q6, INK_MULTI, INK_SB, INK_CTL_BATCH, INK_MIX_TAB,
// INK_MIX_FAST, INK_WARM, INK_WARM_WG, INK_WARM_MB set at all; INK_CERT_HALF other than unset / "1"): the chain is the
// engine's default configuration; a bad value of the variables below.
// Environment (each value checked; a bad one exits 2):
//   BENCH_ROUNDS   reciprocal rounds per schedule (default 8; fewer than 8 is non-qualifying, exit 4)
//   BENCH_REPS     passes per timed block (default 4)
//   BENCH_FLUSH_MB the cold read before every mix (default 64, as bench_mix; 0: none)
//   BENCH_DSP_EMIT tokens a DSpark collection emits (default 256: the code256 collection HIST_SHORT was traced on)
//   BENCH_SPEED=0  the bits only (non-qualifying, exit 4 after a clean exactness gate)
//
// 0. Descriptors (exit 2, before anything is uploaded). The hyperparameters (n_embd 2304, 24 / 8 heads of 128, n_rel 16,
//    n_conv 4, gate_rank 64, core 6..18 x 3 passes, res_block 6, 24 physical layers / 48 applications, full attention
//    exactly at p % 6 == 5) and, for the chain's four layers p 1 (window, 1 query), p 5 (full, 3 queries), p 6 (window,
//    loop core) and p 11 (full, loop core), every tensor the chain reads as inkling2-forward.md 0.4 lists it: attn_q /
//    attn_gate [2304, 3072], attn_k / attn_v [2304, 1024], attn_rel [2304, 384], attn_sink_proj [2304, 24] BF16,
//    attn_{k,v}_conv_proj [2304, 32] BF16 (full layers; absent on the window ones), with the file's type per layer
//    (Q6_K attn_q in p 1, Q6_K attn_rel in p 5, Q8_0 otherwise) and the engine's card layout for each (Q8E / Q6E / BFE:
//    the layer's 6 (window) or 8 (full) matrices are exactly the engine's one-launch consumer job set, required);
//    attn_res_query F32 [2304] / [2304, 3]; attn_norm F32 [2304] (window layers; absent on the full ones) or
//    attn_{q,k,v}_inp_norm F32 [2304] (full; absent on the window ones); on the core layers loop_{attn,k,v}_down F32
//    [4608, 64] and loop_{attn,k,v}_{gain,forget} F32 [64, 2304] (cert_layout pair_check; every loop_ tensor absent on
//    p 1 / 5); the engine's whole mix query table (mix_tab, engine.hpp 1033-1044): attn_res_query of every physical
//    layer (absent on p 0; F32 [2304] on a window layer, [2304, 3] on a full one), ffn_res_query F32 [2304] of every
//    layer, output_res_query F32 [2304], 56 rows in all, the chain layers' at the engine's indices 1 / 9 / 13 / 23.
//    Each tensor with the listed dimension count, byte size rows x row bytes, aligned, inside the file.
// 1. Exactness (exit 1 on any differing word). Every output word of each arm against the same binary's incumbent:
//    out, y, the lane-order copy yl, the three bf16 parts yp (16-bit words), the saved-state table after the launch,
//    the warm sink, and the red zones / untouched rows around each (each run under two poisons, 0xff.. and 0x5a..: a
//    word an arm writes that the incumbent leaves differs in at least one), on
//    a. bench_mix's case list unchanged (773 configurations, its loops and order: the engine's shapes: n 2304, 1-12
//       states, 1 / 3 queries, every output mode, warm on / off, saved state on / off; the sweep of other row lengths,
//       strides n / n + 4, a state or the output 4 bytes off alignment, 1-4 tokens, t0 0 / 2; n 2304 with 2 / 4
//       tokens; Codex's named cases). The reference is the same binary's incumbent (and its fast 0 against fast 1,
//       bench_mix's control); bench_mix's two-launch reference and its role-B-alone reference are not run here;
//    b. explicit widths 1-8 x NS 2-5 x 1 / 3 queries x 7 modes (out; norm y; y + yl; yl + yp; all + out; no weight;
//       no output) x t0 0 / 3 / 8, warm on one-token calls, on 6 data sets: bench_mix's crafted values; zeros /
//       subnormals / overflowing squares; +-Inf in a block; one-payload NaN; NaN of several payloads (incl. signalling
//       and negative, two payloads in one sub-group); zero odd states (the current one at even NS) with +-Inf / NaN
//       table scores and -0 / subnormal table scales;
//    c. the consumer chain (2b) at widths 1-8: the mix outputs, the control's buffers (its norms, the down products,
//       the controlled inputs), the attention-input norms (y and the lane-order copies), the split parts, every
//       consumer output, the chain's table after the mix and the warm sink.
//    Coverage gate (exit 1 if a hole): each arm runs every (NS 2-5) x (width 1-8) x (its kernel kinds) on its own path,
//    and every chain mix but the saved-state ones on its own kernel; the fallbacks (save role, misaligned state /
//    output, other n, NS outside 2-5, no output) are counted by reason and their bits checked the same way. The host
//    guard (exit 1 if wrong): out exactly on the current state's row of a one-work-group call (1 query, 1 token) routes
//    to fz::mix_fused (the incumbent's in place; decided on the host, not launched); out over the current state's rows
//    of a 3-query 2-token call (other work-groups read them: cross-group), y on the query rows, yl on a norm weight, out
//    on a table entry are malformed: mlo::mix_live throws before submission (launched: every output word keeps its
//    poison, every input word, the states' included, its value); the call unaliased takes the arm's kernel.
//    FNV-1a/64 digests of every compared word per arm and build (FMA or
//    -DINK_NO_FMA): equal across the arms of one build; the two builds' digests differ (the flag took effect).
// 2. Speed (unprofiled, wall clock of whole passes, in-order queue, wait_and_throw). Per schedule and round, the
//    incumbent A against B in ABBA (even rounds) / BAAB (odd rounds) blocks of BENCH_REPS passes, B = the incumbent
//    again (the A/A control of the schedule: drift and order bias), MIX_NS_EXACT, MIX_NS_RMS, rotated per round.
//    a. follower, widths 1..8: the one-token plain step's 96 mixes (bench_mix's shapes and weights; 89 take the arms,
//       the 7 saved-state ones fall back in every arm), each one after the cold read and followed by the 21 MiB read
//       of the next matrix, whose first 3 MiB the warm work-groups of the attention mixes read; at widths 2..8 the
//       same 96 (no warm, norm outputs y + yl, as the engine at 2-8 tokens);
//    b. consumer chain, widths 1..8: the 47 attention mixes of a step that carry warm work-groups at one token, each
//       after the cold read and followed by the attention input as Engine::step prepares it on four real layers:
//       p 1 / p 5 (no loop message): mix_norm into the norm (y, attn_norm / attn_{q,k,v}_inp_norm, hp.eps; widths 2-8
//       also yl); p 6 / p 11 (loop core, a message): mix_out, then control_multi's three launches (rms_norm_multi of
//       the inputs and the messages, eps 1e-6; gemv_multi / gemv_multi_m of loop_down; ctl_rows / ctl_multi of
//       loop_gain / loop_forget, in the engine's certified halfword or FP32 layout), then rms_norm_multi of the three
//       controlled inputs with the layer's norm weights (hp.eps). The block scores come from a table that role B saved
//       against the engine's 56 real query rows in its mix_tab order (qall -> those rows; each chain layer's queries at
//       its engine index qi_attn: 1 / 9 / 13 / 23), so a saved-state mix's role B runs ceil(56 / 8) = 7 work-groups
//       per token, as in production.
//       Then the consumer as Engine::run_ej: one token xd::dgroupej<1, 128, true, true> reading the fp32 inputs; 2-8
//       tokens xd::splite3<MP> (three inputs) or xd::splite<MP> (one) into the parts, then xd::dgroupej<MP> (MP 1, 2,
//       4, 8). One token: the mix carries the engine's 12 warm work-groups over the layer's first 3 MiB of attention
//       inputs (attn_in_set's order, the engine's card layouts). Real attn_res_query rows and norm weights; states and
//       loop messages random.
//    Reported: us per pass of each schedule, each arm's gain (incumbent - arm) and its A/A, and DSpark's width-
//    weighted us per collection / per step / per emitted token (HIST_SHORT {8, 30, 18, 12, 5, 5, 5, 5} steps of width
//    1..8 per code256 collection, BENCH_DSP_EMIT tokens; HIST_3K reported too).
//    Preregistered Tier-1 gate, per arm, net_s = gain_s - |A/A_s| (schedule s's mean gain net of its own control):
//    (p1) follower width 1 >= 25 us per plain step; (p2) chain width 1 > 0; (p3) chain sum_w HIST_SHORT[w] net_w > 0
//    (the DSpark-weighted consumer chain); (p4) follower sum_w HIST_SHORT[w] net_w > 0. Exit 0: at least one arm
//    passes all four; 3: TIER1 KILL.
// Exit codes: 0 PASS, 1 exactness DIFF / coverage hole / host guard wrong, 2 admission / environment / descriptor /
// setup error, 3 TIER1 KILL, 4 non-qualifying (BENCH_ROUNDS < 8, BENCH_SPEED=0).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "../../src/mix_live_opt.hpp"
#include "../../src/xmx_esimd.hpp"
#include "../../src/model.hpp"
#include "../../src/multi.hpp"
using namespace ink;

namespace {
[[noreturn]] void die(const std::string &s) { throw std::runtime_error(s); }
long env_long(const char *name, long def, long lo, long hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    char *e = nullptr;
    const long x = std::strtol(v, &e, 10);
    if (!v[0] || *e || x < lo || x > hi) die(std::string("bad ") + name + " '" + v + "' (" + std::to_string(lo) + ".." + std::to_string(hi) + ")");
    return x;
}
uint64_t fnv(uint64_t h, const std::vector<uint32_t> &v) {
    for (uint32_t w : v)
        for (int b = 0; b < 4; ++b) { h ^= (w >> (8 * b)) & 0xffu; h *= 0x100000001b3ull; }
    return h;
}
double mean_of(const std::vector<double> &v) { return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size(); }
double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}
double sd_of(const std::vector<double> &v) {
    if (v.size() < 2) return 0.0;
    const double m = mean_of(v);
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / (double)(v.size() - 1));
}
// DSpark traces (1c_dspark_code256 / 3k128.prof): steps per collection by width 1..8 (guesses checked + 1)
constexpr int HIST_SHORT[8] = {8, 30, 18, 12, 5, 5, 5, 5}, HIST_3K[8] = {3, 15, 17, 9, 2, 3, 2, 0};
// Engine::with_mp: a step of n <= 8 tokens in rows padded to 1, 2, 4 or 8
template <class F> void with_mp(int n, F &&f) {
    if (n == 1) f.template operator()<1>();
    else if (n == 2) f.template operator()<2>();
    else if (n <= 4) f.template operator()<4>();
    else f.template operator()<8>();
}
// the chain's layers: physical layer, attention-mix queries, window, loop core, the pass of the application it stands
// for (the core layers' loop message exists from pass 1 on: Engine::step's mix_out path)
struct LSpec { int phys, nq; bool swa, core; int pass; };
constexpr LSpec LS[4] = {{1, 1, true, false, 0}, {5, 3, false, false, 0}, {6, 1, true, true, 1}, {11, 3, false, true, 1}};
// the chain table's query rows: the engine's mix_tab index (Engine constructor, engine.hpp 1033-1044), every mix query
// row of the model in its order: per physical layer p = 0 .. 23 attn_res_query (absent on p 0; 1 row on a window
// layer, 3 on a full one) then ffn_res_query (1 row), then output_res_query (1 row): 19 + 12 + 24 + 1 = 56 rows, so role
// B of a saved state runs ceil(56 / 8) = 7 work-groups per token, as in production. The chain layers' attn_res_query
// rows are at the engine's qi_attn[p]: 1 (p 1), 9 (p 5), 13 (p 6), 23 (p 11), derived from the descriptors and checked
constexpr int NQA_C = 56, QG_C = 8, QI0_WANT[4] = {1, 9, 13, 23};
static_assert((NQA_C + QG_C - 1) / QG_C == 7, "bench_mix_live: role B's 7 work-groups per token");
// the attention inputs in Engine::attn_in_set's (and the consumer's job) order; the consumer's input in[] per matrix
constexpr const char *ROLE[8] = {"attn_q", "attn_k", "attn_v", "attn_k_conv_proj", "attn_v_conv_proj", "attn_rel", "attn_sink_proj", "attn_gate"};
constexpr int64_t ROWS[8] = {3072, 1024, 1024, 32, 32, 384, 24, 3072};
constexpr int XIN[8] = {0, 1, 2, 1, 2, 0, 0, 0};
// the file's type of attention input `role` in physical layer p (inkling2-forward.md 0.4)
uint32_t want_type(int role, int p) {
    auto in = [p](std::initializer_list<int> s) { return std::find(s.begin(), s.end(), p) != s.end(); };
    switch (role) {
    case 0: return p == 22 ? (uint32_t)G_Q5_K : in({1, 18, 19, 20, 21, 23}) ? (uint32_t)G_Q6_K : (uint32_t)G_Q8_0;
    case 1: return p >= 20 && p <= 23 ? (uint32_t)G_Q6_K : (uint32_t)G_Q8_0;
    case 2: return G_Q8_0;
    case 5: return in({2, 5, 7, 13, 23}) ? (uint32_t)G_Q6_K : (uint32_t)G_Q8_0;
    case 7: return in({20, 22, 23}) ? (uint32_t)G_Q6_K : (uint32_t)G_Q8_0;
    default: return G_BF16; // the sink and the convolution projections
    }
}
// the admission: 0, or the exit code (2) after the reason
int admit(int argc, char **argv) {
    for (const char *nm : {"BENCH_PROF", "INK_PROF"}) {
        const char *v = std::getenv(nm);
        if (v && std::strcmp(v, "0") != 0) {
            std::fprintf(stderr, "bench_mix_live: %s=%s refused: the gate times an unprofiled in-order queue by wall clock (unset it or set "
                                 "it to 0)\n", nm, v);
            return 2;
        }
    }
    for (const char *nm : {"INK_XMX_DENSE", "INK_XMX_Q6", "INK_MULTI", "INK_SB", "INK_CTL_BATCH", "INK_MIX_TAB", "INK_MIX_FAST", "INK_WARM",
                           "INK_WARM_WG", "INK_WARM_MB"})
        if (const char *v = std::getenv(nm)) {
            std::fprintf(stderr, "bench_mix_live: %s=%s refused: the chain replicates the engine's default configuration (unset it)\n", nm, v);
            return 2;
        }
    if (const char *v = std::getenv("INK_CERT_HALF"); v && std::strcmp(v, "1") != 0) {
        std::fprintf(stderr, "bench_mix_live: INK_CERT_HALF=%s refused: the chain replicates the engine's default configuration (unset it)\n", v);
        return 2;
    }
    if (argc != 3) {
        std::fprintf(stderr, "usage: bench_mix_live <Inkling-2-Mini-UD-IQ4_XS.gguf> 0   (exactly these two arguments; exit 2)\n");
        return 2;
    }
    for (int i = 1; i < 3; ++i)
        if (!argv[i][0] || argv[i][0] == '-') {
            std::fprintf(stderr, "bench_mix_live: argument '%s' refused (no options, --synthetic included: the gate takes the model and card "
                                 "0)\n", argv[i]);
            return 2;
        }
    if (std::strcmp(argv[2], "0") != 0) {
        std::fprintf(stderr, "bench_mix_live: card '%s' refused: the gate runs on card 0 only\n", argv[2]);
        return 2;
    }
    return 0;
}
} // namespace

static int run(int argc, char **argv) {
    using mlo::E;
    if (const int r = admit(argc, argv)) return r;
    constexpr int card = 0;
    const int rounds = (int)env_long("BENCH_ROUNDS", 8, 1, 1000), reps = (int)env_long("BENCH_REPS", 4, 1, 1000);
    const size_t flush_mb = (size_t)env_long("BENCH_FLUSH_MB", 64, 0, 1024);
    const int emit = (int)env_long("BENCH_DSP_EMIT", 256, 1, 1000000);
    const bool speed = env_long("BENCH_SPEED", 1, 0, 1) != 0;
#ifdef INK_NO_FMA
    const char *build = "INK_NO_FMA";
#else
    const char *build = "FMA";
#endif

    // ---- 0. the model's tensors: descriptors checked before anything is uploaded -----------------------------------
    GGUF gf(argv[1]);
    HParams hp;
    hp.load(gf);
    auto need = [](bool ok, const std::string &what) { if (!ok) die("model: " + what); };
    need(hp.n_embd == E, "n_embd " + std::to_string(hp.n_embd) + ", the arms take 2304");
    need(hp.n_head == 24 && hp.n_head_kv == 8 && hp.head_dim == 128, "heads not 24 / 8 of 128");
    need(hp.n_rel == 16 && hp.n_conv == 4 && hp.gate_rank == 64 && hp.res_block == 6, "n_rel / n_conv / gate_rank / res_block not 16 / 4 / 64 / 6");
    need(hp.core_start == 6 && hp.core_end == 18 && hp.passes == 3, "loop core not 6..18 x 3 passes");
    need(hp.n_app == 48 && hp.n_phys == 24, "not 48 applications of 24 physical layers");
    for (int il = 0; il < hp.n_app; ++il)
        need((bool)hp.swa[il] == (hp.phys(il) % 6 != 5), "application " + std::to_string(il) + ": window pattern not full attention at p % 6 == 5");
    auto geom = [&](const Tensor &t) {
        if (t.ne.size() != 4) die("descriptor: " + t.name + ": not 4 ggml dimensions");
        if (t.bytes != (uint64_t)t.rows() * t.row_bytes()) die("descriptor: " + t.name + ": byte size != rows x row bytes");
        if (!gf.alignment || t.off % gf.alignment) die("descriptor: " + t.name + ": data offset not aligned");
        if (gf.data_off + t.off + t.bytes > gf.file_size || gf.data_off + t.off < gf.data_off) die("descriptor: " + t.name + ": past the end of the file");
    };
    auto shape = [&](const Tensor &t, int nd, int64_t n0, int64_t n1) {
        if (t.ne.size() != 4 || t.n_dims != nd || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != 1 || t.ne[3] != 1)
            die("descriptor: " + t.name + ": not " + (nd == 1 ? "[" + std::to_string(n0) + "]" : "[" + std::to_string(n0) + ", " + std::to_string(n1) + "]"));
    };
    auto f32t = [&](const std::string &name, int nd, int64_t n0, int64_t n1) -> const Tensor & {
        const Tensor *t = gf.find(name);
        if (!t) die("model: missing " + name);
        if (t->type != G_F32) die("descriptor: " + name + ": " + type_name(t->type) + ", not F32");
        shape(*t, nd, n0, n1);
        geom(*t);
        if (t->bytes != (uint64_t)n0 * n1 * 4) die("descriptor: " + name + ": byte size");
        return *t;
    };
    auto absent = [&](const std::string &name) {
        if (gf.find(name)) die("descriptor: " + name + " present (inkling2-forward.md 0.4: not on this layer)");
    };
    enum WKind { WK_Q8E, WK_Q6E, WK_BFE };
    static const char *wk_name[3] = {"Q8E", "Q6E", "BFE"};
    struct Mat { int role = -1, rows = 0, wk = WK_Q8E; const Tensor *t = nullptr; uint8_t *card = nullptr; size_t warm_rb = 0; float *y = nullptr; };
    auto mat_desc = [&](const Tensor &t, int role, int p) {
        shape(t, 2, E, ROWS[role]);
        geom(t);
        const uint32_t want = want_type(role, p);
        if (t.type != want) die("descriptor: " + t.name + ": " + type_name(t.type) + ", the file's is " + type_name(want) + " (inkling2-forward.md 0.4)");
        // the engine's card layouts (Engine constructor, INK_XMX_DENSE / INK_XMX_Q6 defaults): Q8_0 -> Q8E and Q6_K -> Q6E
        // when ne0 % 256 == 0, ne0 <= 3072 and rows % 128 == 0; bf16 -> BFE when rows % 8 == 0. Any other would leave the
        // engine's one-launch consumer: refused (the job set is required)
        Mat m;
        m.role = role; m.rows = (int)ROWS[role]; m.t = &t;
        if (t.type == G_Q8_0 && m.rows % 128 == 0) m.wk = WK_Q8E;
        else if (t.type == G_Q6_K && m.rows % 128 == 0) m.wk = WK_Q6E;
        else if (t.type == G_BF16 && m.rows % 8 == 0) m.wk = WK_BFE;
        else die("descriptor: " + t.name + ": no Q8E / Q6E / BFE card layout (not in the engine's one-launch consumer)");
        return m;
    };
    static const char *MOD[4] = {"attn", "k", "v", "mlp"};
    struct Layer { LSpec s{}; int il = -1; std::vector<Mat> mats; const Tensor *qry = nullptr, *nw[3] = {}, *loop[3][3] = {}; };
    Layer lay[4];
    for (int k = 0; k < 4; ++k) {
        Layer &L = lay[k];
        L.s = LS[k];
        const int p = L.s.phys;
        for (int a = 0; a < hp.n_app && L.il < 0; ++a)
            if (hp.phys(a) == p && hp.pass(a) == L.s.pass) L.il = a;
        need(L.il >= 0, "no application of layer " + std::to_string(p) + " in pass " + std::to_string(L.s.pass));
        need((bool)hp.swa[L.il] == L.s.swa && hp.in_core(L.il) == L.s.core, "layer " + std::to_string(p) + ": window / loop core not as expected");
        const std::string b = "blk." + std::to_string(p) + ".";
        for (int r = 0; r < 8; ++r) {
            if (L.s.swa && (r == 3 || r == 4)) { absent(b + ROLE[r] + ".weight"); continue; } // (full layers only)
            const Tensor *t = gf.find(b + ROLE[r] + ".weight");
            if (!t) die("model: missing " + b + ROLE[r] + ".weight");
            L.mats.push_back(mat_desc(*t, r, p));
        }
        L.qry = &f32t(b + "attn_res_query.weight", L.s.swa ? 1 : 2, E, L.s.nq);
        if (L.s.swa) {
            L.nw[0] = L.nw[1] = L.nw[2] = &f32t(b + "attn_norm.weight", 1, E, 1);
            for (const char *x : {"q", "k", "v"}) absent(b + "attn_" + x + "_inp_norm.weight");
        } else {
            L.nw[0] = &f32t(b + "attn_q_inp_norm.weight", 1, E, 1);
            L.nw[1] = &f32t(b + "attn_k_inp_norm.weight", 1, E, 1);
            L.nw[2] = &f32t(b + "attn_v_inp_norm.weight", 1, E, 1);
            absent(b + "attn_norm.weight");
        }
        for (int m = 0; m < 4; ++m) {
            const std::string nd = b + "loop_" + MOD[m] + "_down.weight", ng = b + "loop_" + MOD[m] + "_gain.weight",
                              nf = b + "loop_" + MOD[m] + "_forget.weight";
            if (!L.s.core) { absent(nd); absent(ng); absent(nf); continue; }
            if (m == 3) continue; // (the mlp module: not the attention input's)
            const Tensor &td = f32t(nd, 2, 2 * E, hp.gate_rank), &tg = f32t(ng, 2, hp.gate_rank, E), &tf = f32t(nf, 2, hp.gate_rank, E);
            const std::string why = cert::inkling2::pair_check(true, tg.ne.data(), tg.ne.size(), tg.bytes, true, tf.ne.data(), tf.ne.size(), tf.bytes,
                                                               hp.gate_rank, hp.n_embd);
            if (!why.empty()) die("descriptor: " + ng + " / " + nf + ": " + why);
            L.loop[m][0] = &td; L.loop[m][1] = &tg; L.loop[m][2] = &tf;
        }
        need((int)L.mats.size() == (L.s.swa ? 6 : 8), "layer " + std::to_string(p) + ": consumer job set");
    }
    // the engine's query table (mix_tab), in its order: each tensor F32 with the listed shape (inkling2-forward.md 0.4:
    // attn_res_query [2304] on a window layer, [2304, 3] on a full one, absent on p 0; ffn_res_query, output_res_query
    // [2304]); its first row's index the engine's qi_attn / qi_ffn / qi_out
    struct QTab { const Tensor *t; int i0, rows; };
    std::vector<QTab> qtab_t;
    int nqa_c = 0, qi_attn[24];
    auto qadd = [&](const Tensor &t) { const int i0 = nqa_c; qtab_t.push_back({&t, i0, (int)t.rows()}); nqa_c += (int)t.rows(); return i0; };
    for (int p = 0; p < hp.n_phys; ++p) {
        const std::string b = "blk." + std::to_string(p) + ".";
        const bool full = p % 6 == 5;
        qi_attn[p] = -1;
        if (p == 0) absent(b + "attn_res_query.weight");
        else qi_attn[p] = qadd(f32t(b + "attn_res_query.weight", full ? 2 : 1, E, full ? 3 : 1));
        qadd(f32t(b + "ffn_res_query.weight", 1, E, 1));
    }
    const int qi_out = qadd(f32t("output_res_query.weight", 1, E, 1));
    need(nqa_c == NQA_C && qi_out == NQA_C - 1, "the mix query table has " + std::to_string(nqa_c) + " rows, not the engine's 56");
    int qi0c[4]; // the chain mixes' qi0: each chain layer's attn_res_query in the table (the tensor checked above)
    for (int k = 0; k < 4; ++k) {
        qi0c[k] = qi_attn[lay[k].s.phys];
        need(qi0c[k] == QI0_WANT[k], "layer " + std::to_string(lay[k].s.phys) + ": attn_res_query at table index " + std::to_string(qi0c[k]) +
                                         ", not the engine's " + std::to_string(QI0_WANT[k]));
        bool in_tab = false;
        for (const QTab &q : qtab_t) in_tab |= q.t == lay[k].qry && q.i0 == qi0c[k] && q.rows == lay[k].s.nq;
        need(in_tab, "layer " + std::to_string(lay[k].s.phys) + ": its attn_res_query is not the table's entry at " + std::to_string(qi0c[k]));
    }
    std::printf("bench_mix_live (%s build): %s, card %d; rounds %d x reps %d, cold read %zu MB, DSpark %d tokens per collection\n", build,
                argv[1], card, rounds, reps, flush_mb, emit);
    for (const Layer &L : lay) {
        std::printf("  chain layer %d (application %d, %s%s, %d attention-mix quer%s, %s):", L.s.phys, L.il, L.s.swa ? "window" : "full",
                    L.s.core ? ", loop core" : "", L.s.nq, L.s.nq == 1 ? "y" : "ies", L.s.core ? "mix_out + control + norm" : "mix_norm");
        for (const Mat &m : L.mats) std::printf(" %s %s %d rows %s;", ROLE[m.role], type_name(m.t->type), m.rows, wk_name[m.wk]);
        std::printf("\n");
    }
    std::printf("  chain query table: %d rows in the engine's mix_tab order (attn_res_query / ffn_res_query of p 0..23, output_res_query; "
                "%zu tensors), the chain layers' queries at %d / %d / %d / %d; role B: %d work-groups per token\n", nqa_c, qtab_t.size(),
                qi0c[0], qi0c[1], qi0c[2], qi0c[3], (NQA_C + QG_C - 1) / QG_C);

    Device d(card);
    // the unprofiled in-order queue of every timed launch (and of the bits: the same kernels, the same queue)
    sycl::queue pq(d.ctx, d.dev, sycl::property_list{sycl::property::queue::in_order{}});
    using fz::MIX_MAX;
    constexpr int NMAX = 3072, T = 16, NQA = 56, NSLOT = MIX_MAX + 2, MK = MIX_MAX + 1, RZ = 16;
    constexpr size_t LDMAX = NMAX + 4, STN = (size_t)T * LDMAX + 8;
    constexpr int SB = 8, XE_COLS = 3072, TC = SB; // Engine::SB_MAX, XE_COLS; the chain table's rows
    const int R = hp.gate_rank;
    const float eps = 1e-6f; // (bench_mix's; the chain: hp.eps, as the engine)
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- real weights (descriptors checked above): the engine's card layouts --------------------------------------
    Weights wl; // (fetch only)
    for (Layer &L : lay) {
        for (Mat &m : L.mats) {
            const Tensor &t = *m.t;
            uint8_t *file = d.alloc<uint8_t>(t.bytes);
            wl.fetch(d, gf, t, file);
            const int rows = m.rows, cols = E;
            if (m.wk == WK_Q8E) { // planarize's K_Q8_0P, then the Q8E rewrite (Engine constructor)
                uint8_t *pl0 = d.alloc<uint8_t>(t.bytes);
                planar_repack(pq, t, file, pl0).wait();
                xd::repack_q8e(pq, pl0, t.row_bytes(), rows, cols, file);
                d.release(pl0);
                m.card = file;
                m.warm_rb = t.row_bytes();
            } else if (m.wk == WK_Q6E) { // planarize's K_Q6_KP, its Q6_KU rows, then Q6E
                const size_t prb = planar_stride(t), urb = pl::Q6_KU::stride(cols);
                uint8_t *pl0 = d.alloc<uint8_t>(prb * (size_t)rows), *u = d.alloc<uint8_t>(urb * (size_t)rows);
                planar_repack(pq, t, file, pl0).wait();
                pl::q6ku_from_p(pq, pl0, prb, u, urb, cols, (size_t)rows).wait();
                m.card = d.alloc<uint8_t>((size_t)(rows / 16) * (cols / 256) * xd::TG6);
                xd::repack_q6e(pq, u, urb, rows, cols, m.card);
                d.release(u);
                d.release(pl0);
                d.release(file);
                m.warm_rb = prb; // (the engine's W.rb after planarize: attn_in_set warms rb x rows of the Q6E copy)
            } else { // the BFE copy, rows padded to 32
                const int rp = (rows + 31) / 32 * 32;
                m.card = d.alloc<uint8_t>((size_t)rp * cols * 2);
                xd::repack_bfe(pq, reinterpret_cast<const uint16_t *>(file), rows, cols, rp, reinterpret_cast<uint16_t *>(m.card));
                d.release(file);
                m.warm_rb = t.row_bytes();
            }
            m.y = d.alloc<float>((size_t)SB * m.rows);
        }
    }
    // the 56 query rows of the engine's table (descriptors checked above), each tensor at its first row's index; a chain
    // layer's query rows are its attn_res_query's entry (the mix's query = its qall rows, as the engine's f32(w))
    float *qtab = d.alloc<float>((size_t)NQA_C * E);
    for (const QTab &q : qtab_t) wl.fetch(d, gf, *q.t, reinterpret_cast<uint8_t *>(qtab + (size_t)q.i0 * E));
    float *qry[4], *nwt[4][3];
    for (int k = 0; k < 4; ++k) {
        qry[k] = qtab + (size_t)qi0c[k] * E;
        for (int j = 0; j < 3; ++j) {
            if (j && lay[k].nw[j] == lay[k].nw[0]) { nwt[k][j] = nwt[k][0]; continue; } // (a window layer: attn_norm for all three)
            nwt[k][j] = d.alloc<float>(E);
            wl.fetch(d, gf, *lay[k].nw[j], reinterpret_cast<uint8_t *>(nwt[k][j]));
        }
    }
    // the core layers' loop weights: the file layout, then the engine's certification (gemv2.hpp certify_half:
    // cert_layout plan_groups' groups, each packed to its upper halfwords (K_F32H, rows of 2 x cols bytes) only if every
    // member certifies, else FP32 as the file)
    struct LoopW { WView v[3][3]; }; // [module][down, gain, forget]
    LoopW loopw[4];
    std::map<std::string, std::pair<WView *, uint8_t *>> lviews;
    for (int k = 0; k < 4; ++k) {
        if (!lay[k].s.core) continue;
        for (int m = 0; m < 3; ++m)
            for (int x = 0; x < 3; ++x) {
                const Tensor &t = *lay[k].loop[m][x];
                uint8_t *p = d.alloc<uint8_t>(t.bytes);
                if ((uintptr_t)p % 64) die("setup: the card copy of " + t.name + " is not 64-byte aligned (certify_half's condition)");
                wl.fetch(d, gf, t, p);
                loopw[k].v[m][x] = WView{&t, p, t.row_bytes(), K_RAW};
                lviews[t.name] = {&loopw[k].v[m][x], p};
            }
    }
    d.q.wait_and_throw();
    pq.wait_and_throw();
    long ncert = 0;
    if (cert::half_enabled() && half_arch(gf)) {
        std::vector<cert::inkling2::TDesc> descs;
        descs.reserve(gf.tensors.size());
        for (const Tensor &t : gf.tensors) descs.push_back(half_desc(t));
        for (const std::vector<size_t> &ix : cert::inkling2::plan_groups(descs, hp.gate_rank, hp.n_embd)) {
            size_t ours = 0;
            for (size_t i : ix) ours += lviews.count(gf.tensors[i].name);
            if (!ours) continue;
            if (ours != ix.size()) die("setup: the certification group of " + gf.tensors[ix[0]].name + " is only partly on the card");
            const size_t m = ix.size();
            std::vector<std::vector<uint32_t>> src(m);
            std::vector<std::vector<uint16_t>> dst(m);
            std::vector<std::string> names;
            std::vector<const void *> sp;
            std::vector<size_t> ns, dns;
            std::vector<void *> dp;
            for (size_t u = 0; u < m; ++u) {
                const Tensor &t = gf.tensors[ix[u]];
                const cert::Extent x = cert::f32_extent(t.ne.data(), t.ne.size(), t.bytes);
                if (!x.ok) die("setup: certify " + t.name + ": " + x.why);
                src[u].resize(x.elems);
                dst[u].resize(x.elems);
                pq.memcpy(src[u].data(), lviews.at(t.name).second, 4 * x.elems).wait_and_throw();
                names.push_back(t.name); sp.push_back(src[u].data()); ns.push_back(x.elems);
                dp.push_back(dst[u].data()); dns.push_back(dst[u].size());
            }
            const std::vector<cert::Certificate> cr = cert::certify_group_f32_hi16(names, sp, ns, dp, dns);
            if (!cr.empty() && cr[0].layout == cert::Layout::F32_HI16) {
                for (size_t u = 0; u < m; ++u) pq.memcpy(lviews.at(names[u]).second, dst[u].data(), 2 * ns[u]).wait_and_throw();
                for (size_t u = 0; u < m; ++u) {
                    WView &v = *lviews.at(names[u]).first;
                    v.kind = K_F32H;
                    v.rb = 2 * (size_t)v.t->ne[0];
                }
                ncert += (long)m;
            }
        }
    }
    // Engine::control_multi's conditions (else the engine runs control() per module: not this chain)
    for (int k = 0; k < 4; ++k) {
        if (!lay[k].s.core) continue;
        CtlJobs cj;
        for (int m = 0; m < 3; ++m) {
            const WView *v = loopw[k].v[m];
            if (!multi_ok(v[0]) || !ctl_join_ok(cj, v[1], v[2]))
                die("setup: layer " + std::to_string(lay[k].s.phys) + ": the loop weights are not control_multi's (multi_ok / ctl_join_ok)");
            ctl_add(cj, v[1], v[2], nullptr, CtlOp{nullptr, nullptr, nullptr, E});
            cj.j[m].ldx = R;
        }
        if (!ctl_rows_ok(cj)) die("setup: layer " + std::to_string(lay[k].s.phys) + ": ctl_rows_ok");
    }
    std::printf("  loop weights of p %d / %d: %ld of %zu tensors certified halfwords (K_F32H), the rest FP32 (cert::half_enabled %d)\n",
                lay[2].s.phys, lay[3].s.phys, ncert, lviews.size(), (int)cert::half_enabled());
    pq.wait_and_throw();

    // ---- buffers (bench_mix's, T = 16 rows) ------------------------------------------------------------------------
    std::vector<float *> stb(MIX_MAX);
    for (auto &p : stb) p = d.alloc<float>(STN);
    float *qrows = d.alloc<float>((size_t)NQA * NMAX), *wts = d.alloc<float>((size_t)3 * NMAX);
    uint64_t *qall = d.alloc<uint64_t>(NQA);
    float *tinv = d.alloc<float>((size_t)NSLOT * T), *tsc = d.alloc<float>((size_t)NSLOT * T * NQA);
    float *tinv0 = d.alloc<float>((size_t)NSLOT * T), *tsc0 = d.alloc<float>((size_t)NSLOT * T * NQA);
    const size_t XLF = xlane_floats(NMAX);
    const size_t OUTN = (size_t)3 * T * NMAX + 2 * RZ + 4, YN = (size_t)T * NMAX + 2 * RZ + 4, YLN = (size_t)T * XLF + 2 * RZ,
                 YPN = (size_t)3 * NMAX + 2 * RZ * 2;
    float *outr = d.alloc<float>(OUTN), *yr[3], *ylr[3];
    uint16_t *ypr[3];
    for (int k = 0; k < 3; ++k) { yr[k] = d.alloc<float>(YN); ylr[k] = d.alloc<float>(YLN); ypr[k] = d.alloc<uint16_t>(YPN); }
    uint32_t *sink = d.alloc<uint32_t>(4);
    // the chain's engine buffers (Engine: inp, ainl, mixb, msg, the loop messages mg, ctl_h3 / ctl_z3, xdPe)
    const size_t SBS = (size_t)SB * xlane_floats(E), XE_SLOT = (size_t)3 * SB * XE_COLS;
    float *inp[3], *msg[3], *mgb[3];
    for (int j = 0; j < 3; ++j) { inp[j] = d.alloc<float>((size_t)SB * E); msg[j] = d.alloc<float>((size_t)SB * E); mgb[j] = d.alloc<float>((size_t)SB * E); }
    float *ainl = d.alloc<float>(3 * SBS), *mixb = d.alloc<float>((size_t)3 * SB * E), *ctl_h3 = d.alloc<float>((size_t)3 * SB * 2 * E),
          *ctl_z3 = d.alloc<float>((size_t)3 * SB * R);
    uint16_t *xdPe = d.alloc<uint16_t>(4 * XE_SLOT);
    float *tinv_c = d.alloc<float>((size_t)NSLOT * TC), *tsc_c = d.alloc<float>((size_t)NSLOT * TC * NQA_C);
    float *tinv_c0 = d.alloc<float>((size_t)NSLOT * TC), *tsc_c0 = d.alloc<float>((size_t)NSLOT * TC * NQA_C);
    uint64_t *qall_c = d.alloc<uint64_t>(NQA_C);
    {
        std::vector<float> h((size_t)SB * E);
        for (int j = 0; j < 3; ++j) {
            for (auto &v : h) v = nd(rng);
            pq.memcpy(mgb[j], h.data(), h.size() * 4).wait_and_throw();
        }
        // the chain table's query addresses: the engine's qall, row i of the 56 (each tensor's rows at its index)
        std::vector<uint64_t> qa(NQA_C, 0);
        for (const QTab &q : qtab_t)
            for (int r = 0; r < q.rows; ++r) {
                if (qa[q.i0 + r]) die("setup: chain table query index used twice");
                qa[q.i0 + r] = (uint64_t)(uintptr_t)(qtab + (size_t)(q.i0 + r) * E);
            }
        for (uint64_t v : qa) if (!v) die("setup: chain table query index unused");
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < lay[k].s.nq; ++j)
                if (qa[qi0c[k] + j] != (uint64_t)(uintptr_t)(qry[k] + (size_t)j * E)) die("setup: a chain layer's query rows are not its table rows");
        pq.memcpy(qall_c, qa.data(), NQA_C * 8).wait_and_throw();
    }
    const size_t FOLN = (size_t)21 << 18, FLN = std::max<size_t>(flush_mb << 18, 4096); // uint32 words
    uint32_t *fol = d.alloc<uint32_t>(FOLN), *fl = d.alloc<uint32_t>(FLN), *rdo = d.alloc<uint32_t>(std::max(FLN, FOLN) / 256);
    pq.memset(fol, 1, FOLN * 4);
    pq.memset(fl, 1, FLN * 4);
    pq.memset(sink, 0, 16);
    pq.wait_and_throw();
    auto rd = [&](const uint32_t *buf, size_t n) { // n / 256 sub-groups of 16 lanes x 16 words (bench_mix's)
        return pq.parallel_for(sycl::nd_range<1>(sycl::range<1>(n / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t s = it.get_group(0) * 16 + sg.get_group_linear_id(), base = s * 256;
            uint32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_linear_id()];
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
            if (sg.leader()) rdo[s] = acc;
        });
    };
    auto flush = [&]() { if (flush_mb) rd(fl, FLN); };
    fz::WarmSet wset; // the follower schedule's next matrix: the 21 MiB read's first 3 MiB
    wset.add((const uint8_t *)fol, (size_t)3 << 20);
    // the chain's warm sets: Engine::attn_in_set of the layer (card pointers, rb x rows each), then take_warm(3 MiB)
    fz::WarmSet cset[4];
    for (int k = 0; k < 4; ++k) {
        fz::WarmSet s;
        for (const Mat &m : lay[k].mats) s.add(m.card, m.warm_rb * (size_t)m.rows);
        cset[k] = fz::warm_range(s, 0, (size_t)3 << 20);
    }
    // the consumer's jobs per layer (Engine::step's INK_XMX_DENSE block): in[j] = inp[j] (inp[0] for all three after a
    // window layer's mix_norm); one token: P = the fp32 input (split inside the kernel), 2-8: the parts of its slot
    struct Chain { xd::EJobs jb1, jbw; const float *src[3] = {}; int nsrc = 0; };
    Chain ch[4];
    for (int k = 0; k < 4; ++k) {
        Chain &c = ch[k];
        const float *in[3];
        for (int j = 0; j < 3; ++j) in[j] = lay[k].s.swa && !lay[k].s.core ? inp[0] : inp[j];
        for (const Mat &m : lay[k].mats) {
            const float *x = in[XIN[m.role]];
            int sl = 0;
            while (sl < c.nsrc && c.src[sl] != x) ++sl;
            if (sl == c.nsrc) c.src[c.nsrc++] = x;
            const int ek = m.wk == WK_BFE ? xd::EK_BF : m.wk == WK_Q6E ? xd::EK_Q6 : xd::EK_Q8;
            xd::ejob_add(c.jb1, m.card, m.rows, reinterpret_cast<const uint16_t *>(x), m.y, m.rows, ek);
            xd::ejob_add(c.jbw, m.card, m.rows, xdPe + sl * XE_SLOT, m.y, m.rows, ek);
        }
        if (c.jb1.nj != (lay[k].s.swa ? 6 : 8) || c.nsrc != (lay[k].s.swa && !lay[k].s.core ? 1 : 3))
            die("setup: layer " + std::to_string(lay[k].s.phys) + ": consumer job set");
    }
    // Engine::run_ej (with split_e / split_e3 for 2-8 tokens)
    auto consume = [&](int k, int w) {
        const Chain &c = ch[k];
        if (w == 1) return xd::dgroupej<1, 128, true, true>(pq, c.jb1, E, 1);
        sycl::event ev;
        with_mp(w, [&]<int MP>() {
            if (c.nsrc == 3) xd::splite3<MP>(pq, c.src[0], c.src[1], c.src[2], E, w, E, xdPe, XE_SLOT);
            else
                for (int sl = 0; sl < c.nsrc; ++sl) xd::splite<MP>(pq, c.src[sl], E, w, E, xdPe + sl * XE_SLOT);
            ev = xd::dgroupej<MP>(pq, c.jbw, E, w);
        });
        return ev;
    };
    // Engine::control_multi(3, {0, 1, 2}, in, mg, msg, layer) for n tokens
    auto control = [&](int k, const float *const *in, int n) {
        const LoopW &L = loopw[k];
        CtlJobs cj;
        for (int j = 0; j < 3; ++j) {
            ctl_add(cj, L.v[j][1], L.v[j][2], ctl_z3 + (size_t)j * SB * R, CtlOp{in[j], mgb[j], msg[j], E});
            cj.j[j].ldx = R;
        }
        cj.nt = n;
        fz::NormJob jobs[6];
        for (int j = 0; j < 3; ++j) {
            jobs[2 * j] = {in[j], ctl_h3 + (size_t)j * SB * 2 * E, nullptr, E, 2 * E};
            jobs[2 * j + 1] = {mgb[j], ctl_h3 + (size_t)j * SB * 2 * E + E, nullptr, E, 2 * E};
        }
        fz::rms_norm_multi(pq, jobs, 6, E, n, 1e-6f);
        MultiJobs mj;
        for (int j = 0; j < 3; ++j) multi_add(mj, L.v[j][0], ctl_h3 + (size_t)j * SB * 2 * E, ctl_z3 + (size_t)j * SB * R, 1, 2 * E, R);
        if (n == 1) gemv_multi(pq, mj, 2);
        else gemv_multi_m(pq, mj, n, false, 2);
        return n > 1 || ctl_rows_ok(cj) ? ctl_rows(pq, cj) : ctl_multi(pq, cj, 2);
    };

    // ---- inputs for (n, ld, data) ------------------------------------------------------------------------------------
    int cur_n = -1, cur_ld = -1, cur_data = -1;
    std::vector<std::vector<float>> hs(MIX_MAX);
    std::vector<float> hq, hw;
    constexpr int ND = 6;
    static const char *dname[ND] = {"bench_mix crafted", "zeros / subnormal / overflow", "+-Inf in a block", "NaN (one payload)",
                                    "NaN (payloads)", "zero odd states, Inf / NaN scores"};
    auto load = [&](int n, int ld, int data) {
        if (n == cur_n && ld == cur_ld && data == cur_data) return;
        cur_n = n; cur_ld = ld; cur_data = data;
        const float sub = std::ldexp(1.0f, -140), dn = std::ldexp(1.0f, -149), tn = 1.5f * std::ldexp(1.0f, -126);
        const float qn = sycl::bit_cast<float>(0x7fc00000u), n1 = sycl::bit_cast<float>(0x7fc00001u), n2 = sycl::bit_cast<float>(0xffc00002u),
                    sn = sycl::bit_cast<float>(0x7f800001u), inf = INFINITY;
        for (int s = 0; s < MIX_MAX; ++s) {
            hs[s].assign(STN, 0.0f);
            const float sc = 0.25f + 0.5f * (float)(s % 5);
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < n; ++c) {
                    float v = nd(rng) * sc;
                    switch (c % 97) { // bench_mix's crafted channels
                    case 5: v = -0.0f; break;
                    case 17: v = (s + r) % 2 ? -0.0f : 0.0f; break;
                    case 29: v = (s % 3 == 0 ? sub : -sub) * (float)(1 + r); break;
                    case 41: v = (s % 2 ? tn : -tn); break;
                    case 53: v = s % 4 == 0 ? dn : (s % 4 == 1 ? -dn : 0.0f); break;
                    default: break;
                    }
                    if (data == 1) {
                        if (c % 7 == 0) v = 0.0f;
                        else if (c % 7 == 1) v = (c & 8 ? -dn : dn) * (float)(1 + c % 5);
                        else if (c == 300 + s) v = 3e19f; // squares overflow
                    }
                    if (data == 2 && s == 0 && (c == 77 || c == 1500 || c == n - 1)) v = (c + r) % 2 ? inf : -inf; // block 0 only
                    if (data == 3 && s == 0 && c == 1000) v = qn;
                    if (data == 4 && c % 401 == 3 + s) v = (s % 3 == 0) ? n1 : (s % 3 == 1 ? n2 : sn);
                    if (data == 4 && c < 2) v = c == 0 ? n1 : n2; // two payloads in sub-group 0
                    hs[s][(size_t)r * ld + c] = v;
                }
            if (data == 5 && s % 2 == 1)
                for (int r = 0; r < T; ++r) std::fill_n(hs[s].begin() + (size_t)r * ld, n, 0.0f);
        }
        for (int s = 0; s < MIX_MAX; ++s) pq.memcpy(stb[s], hs[s].data(), STN * 4);
        hq.resize((size_t)NQA * n);
        for (auto &v : hq) v = nd(rng);
        if (data == 3) hq[(size_t)n + 12] = qn;
        if (data == 4) { hq[5] = n2; hq[(size_t)n + 7] = n1; }
        hw.resize((size_t)3 * n);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = i % 89 == 7 ? -0.0f : (i % 89 == 13 ? std::ldexp(1.0f, -130) : 1.0f + 0.1f * nd(rng));
        if (data == 4) hw[33] = sn;
        pq.memcpy(qrows, hq.data(), hq.size() * 4);
        pq.memcpy(wts, hw.data(), hw.size() * 4);
        std::vector<uint64_t> ha(NQA);
        for (int k = 0; k < NQA; ++k) ha[k] = (uint64_t)(uintptr_t)(qrows + (size_t)k * n);
        pq.memcpy(qall, ha.data(), NQA * 8);
        pq.wait_and_throw();
    };

    // ---- one mix -------------------------------------------------------------------------------------------------
    enum Mode { M_OUT, M_OUT_NULL, M_NY, M_NFFN, M_NALL, M_NNOW, M_NYL, M_COUNT };
    static const char *mname[M_COUNT] = {"out", "no output", "norm y", "norm yl+yp", "norm all+out", "norm no weight", "norm y+yl"};
    struct Cfg { int n, ld, ns, nq, ntok, t0, mk, qi0, mode; bool warm, st_mis, out_mis; int data = 0; };
    auto stp = [&](const Cfg &c, int s) -> const float * { return stb[s] + ((c.st_mis && s == 0) ? 1 : 0); };
    auto has_out = [](const Cfg &c) { return c.mode == M_OUT || c.mode == M_NALL; };
    auto outp = [&](const Cfg &c) -> float * { return has_out(c) ? outr + RZ + (c.out_mis ? 1 : 0) : nullptr; };
    auto normed = [](const Cfg &c) { return c.mode >= M_NY; };
    auto normout = [&](const Cfg &c) {
        fz::NormOut no{};
        for (int j = 0; j < c.nq; ++j) {
            no.w[j] = c.mode == M_NNOW ? nullptr : wts + (size_t)j * c.n;
            if (c.mode != M_NFFN) no.y[j] = yr[j] + RZ;
            if (c.mode == M_NFFN || c.mode == M_NALL || c.mode == M_NYL) no.yl[j] = ylr[j] + RZ;
            if ((c.mode == M_NFFN || c.mode == M_NALL) && c.ntok == 1) no.yp[j] = ypr[j] + 2 * RZ;
        }
        return no;
    };
    auto mixf = [&](const Cfg &c) {
        fz::MixF a{};
        const int nb = c.ns - 1;
        for (int s = 0; s < nb; ++s) { a.st[s] = stp(c, s); a.slot[s] = s + 1; }
        a.st[nb] = stp(c, nb);
        a.ns = c.ns;
        a.query = qrows + (size_t)c.qi0 * c.n; a.nq = c.nq; a.qi0 = c.qi0;
        a.tinv = tinv; a.tsc = tsc; a.T = T; a.NQA = NQA; a.mk_slot = c.mk; a.qall = qall; a.t0 = c.t0;
        return a;
    };
    auto warm_of = [&](const Cfg &c) { return c.warm ? fz::Warm{wset, 12, sink} : fz::Warm{}; };
    // arm 0: the incumbent (fast: 1 production, 0 bench_mix's control); 1 / 2: mlo::mix_live (table of NSLOT slots;
    // fallback with fast 1)
    auto launch = [&](const Cfg &c, int arm, int fast = 1, mlo::MixLivePath *path = nullptr) {
        const fz::MixF a = mixf(c);
        const fz::NormOut no = normout(c);
        if (arm == mlo::MIX_INCUMBENT) return fz::mix_fused(pq, a, c.ld, outp(c), normed(c) ? &no : nullptr, eps, c.n, c.ntok, warm_of(c), fast);
        return mlo::mix_live(pq, arm, a, NSLOT, c.ld, outp(c), normed(c) ? &no : nullptr, eps, c.n, c.ntok, warm_of(c), 1, path);
    };
    auto save_blocks = [&](const Cfg &c, int nsb) { // the blocks' table rows t0 .. t0 + ntok - 1 (role B alone, fast 0)
        for (int s = 0; s + 1 < nsb; ++s) {
            fz::MixF b{};
            b.st[0] = stp(c, s); b.ns = 1; b.nq = 0;
            b.tinv = tinv; b.tsc = tsc; b.T = T; b.NQA = NQA; b.mk_slot = s + 1; b.qall = qall; b.t0 = c.t0;
            fz::mix_fused(pq, b, c.ld, nullptr, nullptr, eps, c.n, c.ntok, fz::Warm{}, 0);
        }
    };
    auto fillb = [&](void *p, size_t bytes, int byte) { pq.memset(p, byte, bytes); };
    auto reset_out = [&](int pb) {
        fillb(outr, OUTN * 4, pb);
        for (int k = 0; k < 3; ++k) { fillb(yr[k], YN * 4, pb); fillb(ylr[k], YLN * 4, pb); fillb(ypr[k], YPN * 2, pb); }
        pq.memset(sink, 0, 16);
    };
    auto words = [&](const void *p, size_t bytes) {
        std::vector<uint32_t> v((bytes + 3) / 4, 0);
        pq.memcpy(v.data(), p, bytes).wait_and_throw();
        return v;
    };
    struct Snap { std::vector<uint32_t> out, y[3], yl[3], yp[3], tinv, tsc, sink; };
    auto snap = [&]() {
        Snap s;
        s.out = words(outr, OUTN * 4);
        for (int k = 0; k < 3; ++k) { s.y[k] = words(yr[k], YN * 4); s.yl[k] = words(ylr[k], YLN * 4); s.yp[k] = words(ypr[k], YPN * 2); }
        s.tinv = words(tinv, (size_t)NSLOT * T * 4);
        s.tsc = words(tsc, (size_t)NSLOT * T * NQA * 4);
        s.sink = words(sink, 16);
        return s;
    };
    auto all_words = [](const Snap &s) {
        std::vector<uint32_t> v = s.out;
        for (int k = 0; k < 3; ++k) { v.insert(v.end(), s.y[k].begin(), s.y[k].end()); v.insert(v.end(), s.yl[k].begin(), s.yl[k].end()); v.insert(v.end(), s.yp[k].begin(), s.yp[k].end()); }
        v.insert(v.end(), s.tinv.begin(), s.tinv.end());
        v.insert(v.end(), s.tsc.begin(), s.tsc.end());
        v.insert(v.end(), s.sink.begin(), s.sink.end());
        return v;
    };
    // table edits of data set 5 (after role B): +-Inf / NaN scores, -0 / subnormal scales on the blocks' rows
    auto edit_table = [&]() {
        std::vector<uint32_t> ti = words(tinv, (size_t)NSLOT * T * 4), ts = words(tsc, (size_t)NSLOT * T * NQA * 4);
        for (size_t i = 0; i < ts.size(); ++i) ts[i] = i % 5 == 0 ? 0x7f800000u : i % 5 == 1 ? 0xff800000u : i % 5 == 2 ? 0x7fc00000u : ts[i];
        for (size_t i = 0; i < ti.size(); ++i) ti[i] = i % 3 == 0 ? 0x80000000u : i % 3 == 1 ? 0x00000400u : ti[i];
        pq.memcpy(tinv, ti.data(), ti.size() * 4);
        pq.memcpy(tsc, ts.data(), ts.size() * 4);
        pq.wait_and_throw();
    };

    // ---- 1. exactness --------------------------------------------------------------------------------------------
    long ndiff = 0, nrz = 0, ncfg = 0, nctl = 0;
    std::map<std::string, long> per, why_fb[3];
    std::map<std::string, long> per_data_diff;
    uint64_t dig[3] = {0xcbf29ce484222325ull, 0xcbf29ce484222325ull, 0xcbf29ce484222325ull}; // incumbent, EXACT, RMS
    // coverage: arm x NS x width x kind run on the arm's own path
    long cov[3][6][9][3] = {};
    long nlive[3] = {0, 0, 0};
    auto cmpv = [&](const std::string &what, const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
        long n = a.size() == b.size() ? 0 : 1;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) n += a[i] != b[i];
        if (n) per[what] += n;
        return n;
    };
    auto rz = [&](const std::vector<uint32_t> &v, size_t lo, size_t used, uint32_t pw) {
        long n = 0;
        for (size_t i = 0; i < v.size(); ++i)
            if ((i < lo || i >= lo + used) && v[i] != pw) ++n;
        return n;
    };
    static const int PB[2] = {0xff, 0x5a};
    static const uint32_t PW[2] = {0xffffffffu, 0x5a5a5a5au};
    // one configuration. Runs (P = poison): 0 incumbent fast 1 (P0), 1 incumbent fast 0 (P0), 2 EXACT (P0), 3 RMS (P0),
    // 4 incumbent fast 1 (P1), 5 EXACT (P1), 6 RMS (P1). Gate: 2, 3 vs 0 and 5, 6 vs 4 (every word); 1 vs 0 on data set 0
    // (bench_mix's control; on the edge sets reported only); red zones of every run.
    auto check = [&](const Cfg &c, const char *group) {
        load(c.n, c.ld, c.data);
        ++ncfg;
        const int nsb = std::min(c.ns, MIX_MAX);
        fillb(tinv, (size_t)NSLOT * T * 4, 0xff); fillb(tsc, (size_t)NSLOT * T * NQA * 4, 0xff);
        save_blocks(c, nsb);
        pq.wait_and_throw();
        if (c.data == 5) edit_table();
        pq.memcpy(tinv0, tinv, (size_t)NSLOT * T * 4);
        pq.memcpy(tsc0, tsc, (size_t)NSLOT * T * NQA * 4);
        pq.wait_and_throw();
        static const int RA[7] = {0, 0, 1, 2, 0, 1, 2}, RF[7] = {1, 0, 1, 1, 1, 1, 1}, RP[7] = {0, 0, 0, 0, 1, 1, 1};
        Snap S[7];
        mlo::MixLivePath path[7];
        for (int r = 0; r < 7; ++r) {
            reset_out(PB[RP[r]]);
            pq.memcpy(tinv, tinv0, (size_t)NSLOT * T * 4);
            pq.memcpy(tsc, tsc0, (size_t)NSLOT * T * NQA * 4);
            launch(c, RA[r], RF[r], &path[r]);
            pq.wait_and_throw();
            S[r] = snap();
        }
        const std::string k = std::string(group) + ", " + mname[c.mode];
        long n = 0;
        for (int pz = 0; pz < 2; ++pz) {
            const int ri = pz ? 4 : 0;
            for (int a = 1; a <= 2; ++a) {
                const Snap &X = S[ri + (pz ? a : a + 1)];
                const std::string an = std::string(mlo::arm_name(a)) + " vs incumbent: ";
                n += cmpv(an + "out (" + k + ")", X.out, S[ri].out);
                for (int j = 0; j < 3; ++j) {
                    n += cmpv(an + "y (" + k + ")", X.y[j], S[ri].y[j]);
                    n += cmpv(an + "yl (" + k + ")", X.yl[j], S[ri].yl[j]);
                    n += cmpv(an + "yp (" + k + ")", X.yp[j], S[ri].yp[j]);
                }
                n += cmpv(an + "table after the mix", X.tinv, S[ri].tinv) + cmpv(an + "table after the mix", X.tsc, S[ri].tsc);
                n += cmpv(an + "warm sink", X.sink, S[ri].sink);
            }
        }
        {
            const std::vector<uint32_t> w0 = all_words(S[0]), w1 = all_words(S[1]);
            long nc = 0;
            for (size_t i = 0; i < w0.size() && i < w1.size(); ++i) nc += w0[i] != w1[i];
            if (c.data == 0) {
                if (nc) per["incumbent fast 0 vs fast 1 (" + k + ")"] += nc;
                n += nc;
            } else {
                nctl += nc;
            }
        }
        dig[0] = fnv(dig[0], all_words(S[0]));
        dig[1] = fnv(dig[1], all_words(S[2]));
        dig[2] = fnv(dig[2], all_words(S[3]));
        // red zones and untouched rows (every run, its poison)
        const size_t on = (size_t)c.nq * c.ntok * c.n, o0 = RZ + (c.out_mis ? 1 : 0);
        long r = 0;
        const fz::NormOut no = normout(c);
        for (int ri = 0; ri < 7; ++ri) {
            const uint32_t pw = PW[RP[ri]];
            r += rz(S[ri].out, o0, has_out(c) ? on : 0, pw);
            for (int j = 0; j < 3; ++j) {
                const bool live = normed(c) && j < c.nq;
                r += rz(S[ri].y[j], RZ, live && no.y[j] ? (size_t)c.ntok * c.n : 0, pw);
                r += rz(S[ri].yl[j], RZ, live && no.yl[j] ? (size_t)c.ntok * xlane_floats(c.n) : 0, pw);
                long rp = 0;
                const size_t lo = 2 * RZ, used = live && no.yp[j] ? (size_t)3 * c.n : 0;
                for (size_t i = 0; i < S[ri].yp[j].size() * 2; ++i) {
                    const uint32_t h = (S[ri].yp[j][i / 2] >> (16 * (i % 2))) & 0xffffu;
                    if ((i < lo || i >= lo + used) && h != (pw & 0xffffu)) ++rp;
                }
                r += rp;
            }
        }
        if (r) per["red zone or untouched row written"] += r;
        nrz += r;
        ndiff += n;
        if (n) per_data_diff[dname[c.data]] += n;
        for (int a = 1; a <= 2; ++a) {
            const mlo::MixLivePath &p = path[a + 1];
            if (p.live) {
                ++nlive[a];
                if (c.ns >= 2 && c.ns <= 5 && c.ntok >= 1 && c.ntok <= 8 && p.kind >= 0 && p.kind < 3) ++cov[a][c.ns][c.ntok][p.kind];
            } else {
                ++why_fb[a][p.why ? p.why : "?"];
            }
        }
        if (n || r)
            std::printf("  DIFF [%s] n %d ld %d ns %d nq %d ntok %d t0 %d mk %d qi0 %d %s%s%s%s, %s: %ld words, %ld red-zone\n", group, c.n, c.ld,
                        c.ns, c.nq, c.ntok, c.t0, c.mk, c.qi0, mname[c.mode], c.warm ? " warm" : "", c.st_mis ? " st+4B" : "",
                        c.out_mis ? " out+4B" : "", dname[c.data], n, r);
    };
    // a. bench_mix's 773 cases (its loops, its order; only its 6 modes)
    int rot = 0;
    const int M_BM = 6; // bench_mix's modes: M_OUT .. M_NNOW
    for (int ns = 1; ns <= MIX_MAX; ++ns)
        for (int nq : {1, 3})
            for (int mode = 0; mode < M_BM; ++mode)
                for (int wm = 0; wm < 2; ++wm)
                    for (int mk : {-1, MK}) {
                        const int qi0 = (rot++ * 7) % (NQA - nq + 1);
                        check(Cfg{2304, 2304, ns, nq, 1, 0, mk, qi0, mode, wm == 1, false, false}, "oracle engine");
                    }
    {
        const int ns_list[] = {3072, 2300, 2048, 1152, 512, 2302};
        for (int n : ns_list)
            for (int ldx = 0; ldx < 2; ++ldx)
                for (int ns = 1; ns <= MIX_MAX; ++ns) {
                    const int k = rot++;
                    static const int tk[3] = {1, 2, 4};
                    const int nq = 1 + k % 3, ntok = tk[k % 3 == 0 ? 0 : (k % 2 ? 1 : 2)], t0 = (k / 3) % 2 ? 2 : 0;
                    const int mode = k % M_BM, qi0 = (k * 11) % (NQA - nq + 1);
                    check(Cfg{n, n + 4 * ldx, ns, nq, ntok, t0, k % 4 == 1 ? MK : -1, qi0, mode, k % 5 == 2, k % 7 == 3, k % 6 == 4}, "oracle sweep");
                }
        for (int ntok : {2, 4})
            for (int t0 : {0, 2})
                for (int ns = 1; ns <= MIX_MAX; ++ns) {
                    const int k = rot++;
                    check(Cfg{2304, 2304, ns, 1 + k % 3, ntok, t0, k % 3 == 1 ? MK : -1, (k * 5) % 50, k % M_BM, false, false, false}, "oracle 2/4 tokens");
                }
        check(Cfg{2304, 2304, 4, 1, 1, 0, -1, 0, M_OUT, false, false, true}, "oracle named");
        check(Cfg{2304, 2304, 5, 3, 4, 2, -1, 3, M_OUT, false, false, false}, "oracle named");
        check(Cfg{2304, 2304, 4, 3, 6, 2, -1, 5, M_OUT, false, false, false}, "oracle named");
        check(Cfg{2304, 2304, 5, 1, 8, 0, -1, 1, M_OUT, false, false, false}, "oracle named");
        check(Cfg{2304, 2304, 4, 1, 1, 0, -1, 0, M_OUT, false, false, false}, "oracle named");
    }
    const long n_oracle = ncfg;
    std::printf("1a. bench_mix's case list: %ld configurations (773 expected; reference: this binary's incumbent): %s\n", n_oracle,
                ndiff + nrz ? "DIFF" : "same bits");
    // b. widths 1-8 x NS 2-5 x 1 / 3 queries x 7 modes, t0 0 / 3 / 8, 6 data sets (rotations decorrelated from the loops)
    {
        int k = 0;
        for (int ntok = 1; ntok <= 8; ++ntok)
            for (int ns = 2; ns <= 5; ++ns)
                for (int nq : {1, 3})
                    for (int mode = 0; mode < M_COUNT; ++mode) {
                        const int grp = k / M_COUNT, t0s = (k + 2 * grp) % 3, data = (k + grp) % ND;
                        int t0 = t0s == 0 ? 0 : (t0s == 1 ? 3 : 8);
                        if (t0 + ntok > T) t0 = T - ntok;
                        check(Cfg{2304, (k + grp / 2) % 4 == 3 ? 2308 : 2304, ns, nq, ntok, t0, -1, (k * 5) % (NQA - nq + 1), mode,
                                  ntok == 1 && k % 2 == 0, false, false, data},
                              "widths");
                        ++k;
                    }
        // every data set on the engine's most common shapes (one token, NS 2-5, the step's modes, warm)
        for (int data = 0; data < ND; ++data)
            for (int ns = 2; ns <= 5; ++ns)
                for (int mode : {M_OUT, M_NY, M_NFFN})
                    check(Cfg{2304, 2304, ns, 1 + (ns % 2) * 2, 1, data % 3, -1, ns, mode, true, false, false, data}, "edge");
    }
    std::printf("1b. widths 1-8 / edges: %ld configurations: %s\n", ncfg - n_oracle, ndiff + nrz ? "DIFF" : "same bits");
    // host guard: the route of aliased calls (mix_live_opt.hpp live_decide). out exactly on the current state's row of a
    // one-work-group call (1 query, 1 token): the incumbent's in-place case (fallback; decided on the host, not
    // launched). out over the current state's rows of a 3-query 2-token call (other work-groups read them: cross-group),
    // y on the query rows, yl on a norm weight, out on a table entry: malformed, so mlo::mix_live throws before submission
    // (launched: every output word keeps its poison, the states, queries, weights and table their values). Unaliased:
    // the arm's kernel.
    long nalias = 0, nalias_ok = 0;
    {
        load(2304, 2304, 0);
        fillb(tinv, (size_t)NSLOT * T * 4, 0xff); fillb(tsc, (size_t)NSLOT * T * NQA * 4, 0xff);
        save_blocks(Cfg{2304, 2304, MIX_MAX, 1, 8, 0, -1, 0, M_OUT, false, false, false}, MIX_MAX);
        pq.wait_and_throw();
        auto inputs = [&]() {
            std::vector<uint32_t> v = words(qrows, (size_t)NQA * 2304 * 4), w = words(wts, (size_t)3 * 2304 * 4);
            v.insert(v.end(), w.begin(), w.end());
            const std::vector<uint32_t> ti = words(tinv, (size_t)NSLOT * T * 4), ts = words(tsc, (size_t)NSLOT * T * NQA * 4);
            v.insert(v.end(), ti.begin(), ti.end());
            v.insert(v.end(), ts.begin(), ts.end());
            for (const float *sp : stb) {
                const std::vector<uint32_t> x = words(sp, STN * 4);
                v.insert(v.end(), x.begin(), x.end());
            }
            return v;
        };
        for (int arm = 1; arm <= 2; ++arm)
            for (int ns = 2; ns <= 5; ++ns) {
                const Cfg c{2304, 2304, ns, 3, 2, 3, -1, 1, M_NALL, false, false, false};
                fz::MixF a = mixf(c);
                fz::NormOut no = normout(c);
                const float *ins[4] = {a.st[ns - 1] + (size_t)c.t0 * c.ld + 64, a.query + 5, no.w[1] + 3, tsc + ((size_t)1 * T + c.t0) * NQA};
                for (int v = 0; v < 4; ++v) {
                    fz::NormOut n2 = no;
                    float *o = outp(c);
                    if (v == 0) o = const_cast<float *>(ins[0]);
                    if (v == 1) n2.y[2] = const_cast<float *>(ins[1]);
                    if (v == 2) n2.yl[0] = const_cast<float *>(ins[2]);
                    if (v == 3) o = const_cast<float *>(ins[3]);
                    const mlo::LiveDesc dd = mlo::live_desc(arm, a, NSLOT, c.ld, o, &n2, c.n, c.ntok, fz::Warm{});
                    const mlo::MixLivePath p = mlo::live_decide(dd);
                    bool ok = p.route == mlo::ROUTE_MALFORMED && !p.live;
                    if (v == 0) ok = ok && p.why && std::strstr(p.why, "cross-group");
                    reset_out(0xff);
                    pq.wait_and_throw();
                    const std::vector<uint32_t> in0 = inputs();
                    bool threw = false;
                    try {
                        mlo::mix_live(pq, arm, a, NSLOT, c.ld, o, &n2, eps, c.n, c.ntok, fz::Warm{}, 1);
                    } catch (const std::runtime_error &) { threw = true; }
                    pq.wait_and_throw();
                    const Snap s = snap();
                    long touched = 0;
                    for (uint32_t x : s.out) touched += x != 0xffffffffu;
                    for (int j = 0; j < 3; ++j) {
                        for (uint32_t x : s.y[j]) touched += x != 0xffffffffu;
                        for (uint32_t x : s.yl[j]) touched += x != 0xffffffffu;
                        for (uint32_t x : s.yp[j]) touched += x != 0xffffffffu;
                    }
                    for (uint32_t x : s.sink) touched += x != 0u;
                    const std::vector<uint32_t> in1 = inputs();
                    for (size_t i = 0; i < in0.size(); ++i) touched += in0[i] != in1[i];
                    ok = ok && threw && touched == 0;
                    if (!threw || touched) per["host guard: a malformed call launched or wrote"] += 1 + touched;
                    ++nalias;
                    nalias_ok += ok;
                }
                { // one work-group, out exactly on the current state's row t0: the incumbent's in place (host decision only)
                    const Cfg c1{2304, 2304, ns, 1, 1, 3, -1, 1, M_OUT, false, false, false};
                    const fz::MixF a1 = mixf(c1);
                    float *o = const_cast<float *>(a1.st[ns - 1] + (size_t)c1.t0 * c1.ld);
                    const mlo::MixLivePath p = mlo::live_decide(mlo::live_desc(arm, a1, NSLOT, c1.ld, o, (const fz::NormOut *)nullptr, c1.n, c1.ntok, fz::Warm{}));
                    ++nalias;
                    nalias_ok += p.route == mlo::ROUTE_FALLBACK && !p.live;
                }
                const mlo::MixLivePath p0 = mlo::live_decide(mlo::live_desc(arm, a, NSLOT, c.ld, outp(c), &no, c.n, c.ntok, fz::Warm{}));
                ++nalias;
                nalias_ok += p0.route == mlo::ROUTE_LIVE && p0.live;
            }
        if (nalias_ok != nalias) per["host guard: aliasing decisions wrong"] += nalias - nalias_ok;
    }

    // ---- the step's shapes ---------------------------------------------------------------------------------------
    struct Shape { const char *name; Cfg c; int w; int layer; }; // layer: the chain's layer (warm shapes), -1 none
    std::vector<Shape> shapes;
    auto add = [&](const char *nm, int ns, int nq, int mode, bool warm, int mk, int w) {
        // the chain's layer: mix_norm 1 / 3 queries -> p 1 / p 5; mix_out 1 / 3 queries -> p 6 / p 11 (loop core)
        const int layer = warm ? (mode == M_OUT ? 2 : 0) + (nq == 3 ? 1 : 0) : -1;
        shapes.push_back({nm, Cfg{2304, 2304, ns, nq, 1, 0, mk, 0, mode, warm, false, false}, w, layer});
    };
    // bench_mix's one-token step (inkling2-forward.md 3.6), w = launches per step (96)
    for (int ns = 2; ns <= 5; ++ns) add("attn mix_norm, 1 query (warm)", ns, 1, M_NY, true, -1, 4);
    for (int ns = 2; ns <= 5; ++ns) add("attn mix_norm, 3 queries (warm)", ns, 3, M_NY, true, -1, 1);
    for (int ns = 2; ns <= 4; ++ns) add("attn mix_norm + saved state (warm)", ns, 1, M_NY, true, MK, 1);
    for (int ns = 3; ns <= 4; ++ns) add("attn mix_out, 1 query (warm)", ns, 1, M_OUT, true, -1, 8);
    for (int ns = 2; ns <= 3; ++ns) add("attn mix_out + saved state (warm)", ns, 1, M_OUT, true, MK, 2);
    for (int ns = 3; ns <= 4; ++ns) add("attn mix_out, 3 queries (warm)", ns, 3, M_OUT, true, -1, 2);
    for (int ns = 2; ns <= 5; ++ns) add("ffn mix_norm (yl + yp)", ns, 1, M_NFFN, false, -1, 6);
    for (int ns = 3; ns <= 4; ++ns) add("ffn mix_out", ns, 1, M_OUT, false, -1, 12);
    add("output mix_norm", 5, 1, M_NY, false, -1, 1);
    {
        int wsum = 0, wlive = 0, wwarm = 0;
        for (const Shape &sh : shapes) { wsum += sh.w; wlive += sh.c.mk < 0 ? sh.w : 0; wwarm += sh.c.warm ? sh.w : 0; }
        if (wsum != 96 || wlive != 89 || wwarm != 47) die("speed: the step's shapes count " + std::to_string(wsum) + " / " + std::to_string(wlive) +
                                                          " / " + std::to_string(wwarm) + " mixes, not 96 / 89 / 47");
    }
    // one width's follower step: the shapes at ntok = w (w > 1: no warm, norm y + yl, as the engine's 2-8 token steps)
    auto at_width = [&](const Cfg &c0, int w) {
        Cfg c = c0;
        c.ntok = w;
        if (w > 1) { c.warm = false; if (c.mode == M_NY || c.mode == M_NFFN) c.mode = M_NYL; }
        return c;
    };
    // the follower's table: blocks s -> slot s + 1 of the states 0 .. 10, rows 0 .. 7; the chain's: the same blocks
    // against the engine's 56 real query rows (role B, NQA_C = 56 query rows: 7 work-groups per token, TC rows)
    load(2304, 2304, 0);
    {
        Cfg c{2304, 2304, MIX_MAX, 1, 8, 0, -1, 0, M_OUT, false, false, false};
        fillb(tinv, (size_t)NSLOT * T * 4, 0xff); fillb(tsc, (size_t)NSLOT * T * NQA * 4, 0xff);
        save_blocks(c, MIX_MAX);
        fillb(tinv_c, (size_t)NSLOT * TC * 4, 0xff); fillb(tsc_c, (size_t)NSLOT * TC * NQA_C * 4, 0xff);
        for (int s = 0; s + 1 < MIX_MAX; ++s) {
            fz::MixF b{};
            b.st[0] = stb[s]; b.ns = 1; b.nq = 0;
            b.tinv = tinv_c; b.tsc = tsc_c; b.T = TC; b.NQA = NQA_C; b.mk_slot = s + 1; b.qall = qall_c; b.t0 = 0;
            fz::mix_fused(pq, b, (size_t)E, nullptr, nullptr, hp.eps, E, TC, fz::Warm{}, 1); // (Engine::save_state's role B)
        }
        pq.memcpy(tinv_c0, tinv_c, (size_t)NSLOT * TC * 4);
        pq.memcpy(tsc_c0, tsc_c, (size_t)NSLOT * TC * NQA_C * 4);
        pq.wait_and_throw();
    }
    // a chain: the mix of shape sh at width w on its layer, the engine's attention-input preparation, the consumer
    auto chain_launch = [&](const Shape &sh, int arm, int w, mlo::MixLivePath *path = nullptr) {
        const int k = sh.layer;
        const LSpec &S = LS[k];
        Cfg c = sh.c;
        c.ntok = w;
        fz::MixF a = mixf(c);
        a.query = qry[k]; a.nq = S.nq; a.qi0 = qi0c[k];
        a.tinv = tinv_c; a.tsc = tsc_c; a.T = TC; a.NQA = NQA_C; a.qall = qall_c; a.t0 = 0;
        const fz::Warm wm = w == 1 ? fz::Warm{cset[k], 12, sink} : fz::Warm{}; // (Engine::take_warm: one-token steps)
        auto mix = [&](float *o, const fz::NormOut *no) {
            if (arm == mlo::MIX_INCUMBENT) fz::mix_fused(pq, a, (size_t)E, o, no, hp.eps, E, w, wm, 1);
            else mlo::mix_live(pq, arm, a, NSLOT, (size_t)E, o, no, hp.eps, E, w, wm, 1, path);
        };
        if (sh.c.mode != M_OUT) { // the norm follows the mix directly (no loop message)
            fz::NormOut no{};
            for (int j = 0; j < S.nq; ++j) {
                no.y[j] = inp[j];
                no.w[j] = nwt[k][j];
                if (w > 1) no.yl[j] = ainl + j * SBS;
            }
            mix(nullptr, &no);
        } else { // mixb, the loop control of the three inputs, their norms
            mix(mixb, nullptr);
            const float *in[3];
            for (int j = 0; j < 3; ++j) in[j] = mixb + (size_t)(S.swa ? 0 : j) * w * E;
            control(k, in, w);
            fz::NormJob jobs[3];
            for (int j = 0; j < 3; ++j) jobs[j] = {msg[j], inp[j], nwt[k][j], E, E, w > 1 ? ainl + j * SBS : nullptr};
            fz::rms_norm_multi(pq, jobs, 3, E, w, hp.eps);
        }
        return consume(k, w);
    };
    // 1c. the chain's bits: each warm shape at widths 1-8 in every arm, against the incumbent's chain
    long nd_chain = 0, nchain = 0, chain_holes = 0;
    uint64_t dig_c[3] = {0xcbf29ce484222325ull, 0xcbf29ce484222325ull, 0xcbf29ce484222325ull};
    std::map<std::string, long> chain_fb[3];
    {
        auto reset = [&]() {
            pq.memset(mixb, 0xff, (size_t)3 * SB * E * 4);
            for (int j = 0; j < 3; ++j) { pq.memset(inp[j], 0xff, (size_t)SB * E * 4); pq.memset(msg[j], 0xff, (size_t)SB * E * 4); }
            pq.memset(ainl, 0xff, 3 * SBS * 4);
            pq.memset(ctl_h3, 0xff, (size_t)3 * SB * 2 * E * 4);
            pq.memset(ctl_z3, 0xff, (size_t)3 * SB * R * 4);
            pq.memset(xdPe, 0xff, 4 * XE_SLOT * 2);
            for (const Layer &L : lay)
                for (const Mat &m : L.mats) pq.memset(m.y, 0xff, (size_t)SB * m.rows * 4);
            pq.memset(sink, 0, 16);
            pq.memcpy(tinv_c, tinv_c0, (size_t)NSLOT * TC * 4);
            pq.memcpy(tsc_c, tsc_c0, (size_t)NSLOT * TC * NQA_C * 4);
        };
        auto chain_words = [&](int k) {
            std::vector<uint32_t> v;
            auto put = [&](const void *p, size_t bytes) { const std::vector<uint32_t> x = words(p, bytes); v.insert(v.end(), x.begin(), x.end()); };
            put(mixb, (size_t)3 * SB * E * 4);
            for (int j = 0; j < 3; ++j) { put(msg[j], (size_t)SB * E * 4); put(inp[j], (size_t)SB * E * 4); }
            put(ainl, 3 * SBS * 4);
            put(ctl_h3, (size_t)3 * SB * 2 * E * 4);
            put(ctl_z3, (size_t)3 * SB * R * 4);
            put(xdPe, 4 * XE_SLOT * 2);
            for (const Mat &m : lay[k].mats) put(m.y, (size_t)SB * m.rows * 4);
            put(tinv_c, (size_t)NSLOT * TC * 4);
            put(tsc_c, (size_t)NSLOT * TC * NQA_C * 4);
            put(sink, 16);
            return v;
        };
        for (const Shape &sh : shapes) {
            if (sh.layer < 0) continue;
            for (int w = 1; w <= SB; ++w) {
                std::vector<uint32_t> ref;
                for (int arm = 0; arm <= 2; ++arm) {
                    reset();
                    mlo::MixLivePath p;
                    chain_launch(sh, arm, w, &p);
                    pq.wait_and_throw();
                    const std::vector<uint32_t> v = chain_words(sh.layer);
                    dig_c[arm] = fnv(dig_c[arm], v);
                    if (arm == 0) { ref = v; continue; }
                    long n = v.size() == ref.size() ? 0 : 1;
                    for (size_t i = 0; i < v.size() && i < ref.size(); ++i) n += v[i] != ref[i];
                    if (n) {
                        std::printf("  DIFF [chain] %s NS %d width %d %s: %ld words\n", sh.name, sh.c.ns, w, mlo::arm_name(arm), n);
                        per[std::string(mlo::arm_name(arm)) + " vs incumbent: chain (" + sh.name + ")"] += n;
                    }
                    nd_chain += n;
                    ++nchain;
                    if (p.live) continue;
                    ++chain_fb[arm][p.why ? p.why : "?"];
                    chain_holes += sh.c.mk < 0; // (every chain mix but a saved-state one takes the arm's kernel)
                }
            }
        }
        std::printf("1c. consumer chain (real layers %d / %d / %d / %d, widths 1-8): %ld arm runs, %s\n", lay[0].s.phys, lay[1].s.phys,
                    lay[2].s.phys, lay[3].s.phys, nchain, nd_chain ? "DIFF" : "same bits in every arm");
    }
    // coverage holes: each arm, NS 2-5 x widths 1-8 x its kinds (EXACT: out, norm-v4; RMS: out, norm-rms)
    long holes = 0;
    for (int a = 1; a <= 2; ++a)
        for (int ns = 2; ns <= 5; ++ns)
            for (int w = 1; w <= 8; ++w)
                for (int kind : {mlo::KIND_OUT, a == 1 ? mlo::KIND_NORM_V4 : mlo::KIND_NORM_RMS})
                    holes += cov[a][ns][w][kind] == 0;
    for (auto &[what, n] : per) std::printf("  %-64s %ld words differ\n", what.c_str(), n);
    for (auto &[what, n] : per_data_diff) std::printf("  data set %-40s %ld words differ\n", what.c_str(), n);
    for (int a = 1; a <= 2; ++a) {
        std::printf("  %s: %ld configurations on its own kernels, fallbacks by reason:", mlo::arm_name(a), nlive[a]);
        for (auto &[w, n] : why_fb[a]) std::printf(" [%s] %ld;", w.c_str(), n);
        std::printf(" chain fallbacks:");
        for (auto &[w, n] : chain_fb[a]) std::printf(" [%s] %ld;", w.c_str(), n);
        std::printf("\n");
    }
    std::printf("  host guard: %ld / %ld aliasing decisions right; coverage holes (arm x NS 2-5 x width 1-8 x kind): %ld, chain mixes off "
                "their arm's kernel: %ld; incumbent fast 0 vs fast 1 on the edge sets (control, not gated): %ld words\n", nalias_ok, nalias,
                holes, chain_holes, nctl);
    std::printf("  digests (FNV-1a/64, %s build): incumbent %016llx, MIX_NS_EXACT %016llx, MIX_NS_RMS %016llx%s; chain %016llx / %016llx / "
                "%016llx%s\n", build, (unsigned long long)dig[0], (unsigned long long)dig[1], (unsigned long long)dig[2],
                dig[0] == dig[1] && dig[1] == dig[2] ? " (equal)" : " (DIFFER)", (unsigned long long)dig_c[0], (unsigned long long)dig_c[1],
                (unsigned long long)dig_c[2], dig_c[0] == dig_c[1] && dig_c[1] == dig_c[2] ? " (equal)" : " (DIFFER)");
    if (ndiff || nrz || nd_chain || holes || chain_holes || nalias_ok != nalias || n_oracle != 773) {
        std::printf("bench_mix_live: EXACTNESS FAIL: %ld DIFF words, %ld red-zone words, %ld chain words, %ld coverage holes, %ld chain holes, "
                    "%ld guard errors, %ld oracle configurations, in %ld configurations\n", ndiff, nrz, nd_chain, holes, chain_holes,
                    nalias - nalias_ok, n_oracle, ncfg);
        return 1;
    }
    std::printf("bench_mix_live: exactness PASS: %ld configurations and %ld chain runs, every word the same (incumbent = MIX_NS_EXACT = "
                "MIX_NS_RMS)\n", ncfg, nchain);
    if (!speed) { std::printf("bench_mix_live: BENCH_SPEED=0: bits only (non-qualifying)\n"); return 4; }

    // ---- 2. speed ------------------------------------------------------------------------------------------------
    // a pass: sch 0..7 = the follower step at width sch + 1, 8..15 = the consumer chain at width sch - 7
    constexpr int NW = 8, NSCH = 2 * NW;
    auto pass = [&](int sch, int arm) {
        const int w = sch % NW + 1;
        if (sch >= NW) {
            for (const Shape &sh : shapes) {
                if (sh.layer < 0) continue;
                for (int r = 0; r < sh.w; ++r) { flush(); chain_launch(sh, arm, w); }
            }
            return;
        }
        for (const Shape &sh : shapes) {
            const Cfg c = at_width(sh.c, w);
            for (int r = 0; r < sh.w; ++r) {
                flush();
                launch(c, arm);
                rd(fol, FOLN);
            }
        }
    };
    auto timed = [&](int sch, int arm) { // us per pass: BENCH_REPS passes, wall clock
        pq.wait_and_throw();
        const double t0 = now_s();
        for (int r = 0; r < reps; ++r) pass(sch, arm);
        pq.wait_and_throw();
        return (now_s() - t0) * 1e6 / reps;
    };
    // diff[sch][cand]: per round (B - A) us per pass; cand 0 = A/A, 1 = EXACT, 2 = RMS
    std::vector<double> diff[NSCH][3];
    double base_us[NSCH] = {};
    for (int sch = 0; sch < NSCH; ++sch) {
        for (int arm = 0; arm <= 2; ++arm) pass(sch, arm); // warm-up
        pq.wait_and_throw();
        std::vector<double> a_all;
        for (int r = 0; r < rounds; ++r)
            for (int q = 0; q < 3; ++q) {
                const int cand = (q + r) % 3, B = cand == 0 ? (int)mlo::MIX_INCUMBENT : cand;
                double tA = 0, tB = 0;
                if (r % 2 == 0) { tA += timed(sch, 0); tB += timed(sch, B); tB += timed(sch, B); tA += timed(sch, 0); }
                else { tB += timed(sch, B); tA += timed(sch, 0); tA += timed(sch, 0); tB += timed(sch, B); }
                diff[sch][cand].push_back((tB - tA) / 2.0);
                a_all.push_back(tA / 2.0);
            }
        base_us[sch] = median_of(a_all);
        std::printf("  %-8s width %d  incumbent %9.2f us/pass; B - A (us per pass, mean / median / sd, B faster): A/A %+7.2f / %+7.2f / %5.2f; "
                    "EXACT %+7.2f / %+7.2f / %5.2f (%d/%d); RMS %+7.2f / %+7.2f / %5.2f (%d/%d)\n",
                    sch < NW ? "follower" : "chain", sch % NW + 1, base_us[sch], mean_of(diff[sch][0]), median_of(diff[sch][0]), sd_of(diff[sch][0]),
                    mean_of(diff[sch][1]), median_of(diff[sch][1]), sd_of(diff[sch][1]),
                    (int)std::count_if(diff[sch][1].begin(), diff[sch][1].end(), [](double x) { return x < 0; }), rounds, mean_of(diff[sch][2]),
                    median_of(diff[sch][2]), sd_of(diff[sch][2]),
                    (int)std::count_if(diff[sch][2].begin(), diff[sch][2].end(), [](double x) { return x < 0; }), rounds);
    }
    // the gate
    const bool qualifying = rounds >= 8;
    int npass = 0;
    for (int a = 1; a <= 2; ++a) {
        auto gain = [&](int sch) { return -mean_of(diff[sch][a]); };
        auto aa = [&](int sch) { return std::fabs(mean_of(diff[sch][0])); };
        auto net = [&](int sch) { return gain(sch) - aa(sch); };
        double fol = 0, fol_net = 0, fol3k = 0, chn = 0, chn_net = 0, chn3k = 0;
        int steps = 0, steps3k = 0;
        for (int w = 1; w <= NW; ++w) {
            const int h = HIST_SHORT[w - 1], h3 = HIST_3K[w - 1];
            fol += h * gain(w - 1); fol_net += h * net(w - 1); fol3k += h3 * gain(w - 1);
            chn += h * gain(NW + w - 1); chn_net += h * net(NW + w - 1); chn3k += h3 * gain(NW + w - 1);
            steps += h; steps3k += h3;
        }
        const bool p1 = net(0) >= 25.0, p2 = net(NW) > 0.0, p3 = chn_net > 0.0, p4 = fol_net > 0.0, pass_ = p1 && p2 && p3 && p4;
        std::printf("%s: (p1) follower width 1 %+.2f us gain, |A/A| %.2f, net %+.2f (>= 25: %s); (p2) chain width 1 %+.2f us, |A/A| %.2f, net "
                    "%+.2f (> 0: %s)\n", mlo::arm_name(a), gain(0), aa(0), net(0), p1 ? "yes" : "NO", gain(NW), aa(NW), net(NW), p2 ? "yes" : "NO");
        std::printf("  (p3) chain DSpark code256 %+.2f us per collection of %d steps = %+.2f us per step = %+.3f us per emitted token, net of "
                    "A/A %+.2f (> 0: %s); 3K/128 %+.2f us per collection of %d steps\n", chn, steps, chn / steps, chn / emit, chn_net,
                    p3 ? "yes" : "NO", chn3k, steps3k);
        std::printf("  (p4) follower DSpark code256 %+.2f us per collection = %+.2f us per step = %+.3f us per emitted token, net of A/A %+.2f "
                    "(> 0: %s); 3K/128 %+.2f us per collection\n", fol, fol / steps, fol / emit, fol_net, p4 ? "yes" : "NO", fol3k);
        std::printf("  %s %s\n", mlo::arm_name(a), !qualifying ? "DIAGNOSTIC (BENCH_ROUNDS < 8: non-qualifying)" : pass_ ? "TIER1 PASS" : "TIER1 KILL");
        npass += pass_;
    }
    if (!qualifying) { std::printf("bench_mix_live summary: non-qualifying (BENCH_ROUNDS %d < 8)\n", rounds); return 4; }
    std::printf("bench_mix_live summary: %d / 2 arms TIER1 PASS\n", npass);
    return npass ? 0 : 3;
}

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_mix_live: %s\n", e.what());
        return 2;
    }
}
