// bench_wide_dense: Tier-1 for the compact wide attention projections (src/xmx_dense_wide.hpp, steps of 9-32 tokens)
// against the path the engine runs past 8 tokens (engine.hpp mm_xe, dispatch_n > SB_MAX: xd::split to 64 padded token
// rows, once per input (xe_keep), then one xd::dense per matrix: Q8E <4,4,2,2,4,false,8,false,true>, Q6E
// <4,4,2,2,4,false,8,false,true,false,true>, BFE <4,1,2,2,4,false,8,false,false,true> on rows padded to 32), on the
// model's real attention matrices laid out as the engine lays them out at load. Nothing of ink_run changes.
//  M. the model, from the GGUF metadata alone (nothing on the card yet): 2,304 embedding, 24 / 8 heads of 128, 48
//     applications of 24 physical layers; every attention matrix's name, GGUF type and shape; its layout by the
//     engine's own load rules (Q8_0 -> Q8E, Q6_K -> Q6E, bf16 sink / conv projections -> BFE, anything else left out);
//     the inventory (125 Q8E, 18 Q6E, 32 BFE, only blk.22.attn_q left out); one step's work on every arm: 351
//     projections and 152 splits (the engine's attention inputs: one normalized input on a sliding-window application
//     outside the repeated passes, three on a full-attention application and on a sliding-window one of a repeated
//     pass, where the loop control makes three). Any difference: NO VERDICT (exit 5) before the card is opened. Then
//     the upload, every planar view checked against the metadata's prediction before any repack (exit 5 otherwise).
//  R. argument, private and spill bytes of the eight XWideEJ kernels and of the production ones, with the machine-code
//     evidence BENCH_ISA_CLEAN (the runbook's check of isa_wide_dense's IGC dump: the shapes whose two local-memory
//     classes show DPAS, numGRF=128 and no register or flag spill; "none" for no shape). A shape's resources are clean
//     only when the spill query reads 0 for both classes and the dump lists it; unset: no shape is clean.
//  A. exactness for BENCH_BS tokens x {random, witness} inputs x the 24 physical layers x every XMX matrix: the
//     production arm (xd::split + xd::dense) against each wide shape that holds the step (one job per launch), the
//     fused attention-input launch (up to 8 jobs, as the engine's 1-8-token "w:attn_in_xe"), and the 1-8-token
//     ESIMD path run on chunks of 8 tokens (xd::splite<8> + xd::dgroupej<8>). Each arm has its own output poison and
//     red zones, every parts buffer is poisoned (bf16 NaN) before its split. Every word of tokens < B bitwise; every
//     other word (tokens B..31, red zones) still the arm's poison, the production arm's own included. Mismatch counts
//     of the one-job and the fused paths against production and against chunk8, separately (diagnostic only: NaN-only
//     words or agreement between two ESIMD arms do not establish a cause). Witness rows: subnormal sums, +-2^118
//     cancellations, a NaN, an Inf, all -0. Digest lines (production outputs) for the FMA / -DINK_NO_FMA cross-check.
//  S. selection: per speed size, the shapes of its parts width (16: wide16<2,1> / <1,2>; 32: wide32<4,1> / <2,2>)
//     with clean resources (R) timed on the whole step, the faster kept. BENCH_SHAPE16 / BENCH_SHAPE32 force a shape;
//     a forced shape without clean resources is timed as a diagnostic only (no verdict).
//  B. unprofiled paired speed (ABBA order, BENCH_ROUNDS even >= 4 rounds of BENCH_ITERS steps): one step = the 48
//     applications' splits and projections, each application's followed by a 16 MiB plain read (one of four buffers
//     in turn), per-step ms. Gate per size: median paired gain >= max(2 ms, 10 %) and the wide arm faster in >= 3/4 of
//     the rounds. The fused-launch form is timed separately (diagnostic). After the timing: every application's outputs
//     of both wide arms against production, every word plus every arm's poison, as the timed buffers stand; then all
//     three arms' buffers re-poisoned, one step of each replayed outside the timer and checked the same way.
//  P. INK_PROF=1 (diagnostic): per-step ms by launch label for each arm.
// Exit status: 0 TIER1 PASS (a qualifying run: no INK_PROF, exactness on exactly {9,15,16,17,24,31,32} x both input
// sets with digests, speed sizes exactly {16, 32}, even BENCH_ROUNDS >= 4, the model above, clean resources of the timed
// shapes; both gates passed, no output fault); 1 an error (a SYCL error, synchronous or asynchronous: the bench's own
// handler records it and every queue drain checks it) or any bit difference (A, or an output fault of B in any
// configuration: it takes precedence over 3 and 5); 2 usage; 3 TIER1 KILL (a qualifying run that misses a gate or has no
// spill-free shape for a size); 5 NO VERDICT (anything else: a diagnostic or reduced configuration, another model,
// missing resource evidence). Under scripts/on-card.sh, 2 / 3 / 4 can also be on-card's own (its "on-card:" line).
//   bench_wide_dense <model.gguf> <card>   (BENCH_BS 9,15,16,17,24,31,32; BENCH_SETS 0,1; BENCH_EXACT 1; BENCH_SPEED 1;
//   BENCH_SPEED_BS 16,32; BENCH_ITERS 10; BENCH_ROUNDS 8; BENCH_SEL_ITERS 4; BENCH_DIGEST 1; BENCH_SHAPE16 / 32 -1;
//   BENCH_ISA_CLEAN unset)    bench_wide_dense --mode: the build mode (fma or INK_NO_FMA), nothing opened
//   scripts/build.sh bench_wide_dense /tmp/bench_wide_dense; INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_wide_dense ...
#include "../../src/model.hpp"
#include "../../src/xmx_dense_wide.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <random>
#include <string>

using namespace ink;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
constexpr int E = 2304, AO = 3072, NH = 24, NKV = 8, HD = 128, NAPP = 48, NPHYS = 24, BMAX = xdw::TOK_MAX, MPAD = 64, CMAX = 3072, RMAX = 3072;
constexpr int EXP_Q8 = 125, EXP_Q6 = 18, EXP_BF = 32, EXP_OUT = 1, EXP_LAUNCH = 351, EXP_SPLIT = 152;
const char *const EXP_OUT_NAME = "blk.22.attn_q.weight"; // the one attention matrix without an XMX layout (Q5_K)
constexpr size_t GUARD = 64;                     // red-zone words before and after each output
constexpr size_t YCAP = (size_t)BMAX * RMAX;     // output words of the widest matrix (tokens x row stride)
constexpr size_t YRAW = YCAP + 2 * GUARD;
// one layer's matrices in the engine's order past 8 tokens (engine.hpp: q, rel, sink, gate on in[0]; k, k conv on
// in[1]; v, v conv on in[2]; the attention output later on its own input)
enum Mx { M_Q, M_REL, M_SINK, M_GATE, M_K, M_KC, M_V, M_VC, M_O, M_N };
const char *const mx_name[M_N] = {"attn_q", "attn_rel", "attn_sink_proj", "attn_gate", "attn_k", "attn_k_conv_proj", "attn_v", "attn_v_conv_proj", "attn_output"};
const int mx_in[M_N] = {0, 0, 0, 0, 1, 1, 2, 2, 3};
const int mx_rows[M_N] = {NH * HD, 384, NH, NH * HD, NKV * HD, 32, NKV * HD, 32, E};
// the engine's one-launch order of the 1-8-token attention inputs (engine.hpp "w:attn_in_xe")
const int fused_order[8] = {M_Q, M_K, M_V, M_KC, M_VC, M_REL, M_SINK, M_GATE};
const char *const kind_name[3] = {"Q8E", "BFE", "Q6E"};
const char *const set_name[2] = {"random", "witness"};
enum Arm { A_PROD, A_WIDE, A_CHUNK, A_FUSED, A_N };
const uint8_t poison_of[A_N] = {0xA5, 0x5A, 0x3C, 0xC3};
struct Mat { int kind = -1, rows = 0, cols = 0; uint32_t type = 0; const uint8_t *p = nullptr; };
using Ev = std::vector<std::pair<std::string, sycl::event>>;

// the bench's own asynchronous error handler: Device's queue has none, and the runtime's default one ends the process
// (std::terminate) even under wait_and_throw. Here every error is recorded, and drain() turns it into an exception
std::vector<std::string> async_errors;
void on_async(sycl::exception_list el) {
    for (const std::exception_ptr &e : el) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception &x) {
            async_errors.emplace_back(x.what());
        } catch (...) {
            async_errors.emplace_back("(not a std::exception)");
        }
    }
}
void async_check() {
    if (async_errors.empty()) return;
    const std::string m = "SYCL asynchronous error (" + std::to_string(async_errors.size()) + " recorded), first: " + async_errors.front();
    async_errors.clear();
    throw std::runtime_error(m);
}
void drain(sycl::queue &q) { q.wait_and_throw(); async_check(); }
void drain(sycl::event e) { e.wait_and_throw(); async_check(); }

int envi(const char *n, int def) {
    const char *v = std::getenv(n);
    return v && *v ? std::atoi(v) : def;
}
std::vector<int> envlist(const char *n, std::vector<int> def, int lo, int hi) {
    const char *s = std::getenv(n);
    if (!s || !*s) return def;
    std::vector<int> v;
    while (*s) {
        char *e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s || x < lo || x > hi) throw std::runtime_error(std::string(n) + ": comma/space-separated values " + std::to_string(lo) + "-" + std::to_string(hi));
        v.push_back((int)x);
        s = e;
        while (*s == ',' || *s == ' ') ++s;
    }
    return v;
}
bool same_set(std::vector<int> v, std::vector<int> want) { // (a repeated value makes them differ)
    std::sort(v.begin(), v.end());
    std::sort(want.begin(), want.end());
    return v == want;
}
template <class T> void put_w(sycl::queue &q, T *dst, const T *src, size_t n) { drain(q.memcpy(dst, src, n * sizeof(T))); }
template <class T> void get_w(sycl::queue &q, T *dst, const T *src, size_t n) { drain(q.memcpy(dst, src, n * sizeof(T))); }
uint32_t pword(uint8_t b) { return 0x01010101u * b; }
uint64_t digest_mix(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h ^= w;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
    }
    for (; i < n; ++i) { h ^= b[i]; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 29; }
    h ^= (uint64_t)n;
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33);
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n ? (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0.0;
}
// words [lo, hi) of a against b (c[0]: differing words, c[1]: of those both NaN); every other word of [0, total):
// a's must be pa (c[2]), b's pb (c[3])
sycl::event region_check(sycl::queue &q, const float *a, const float *b, size_t lo, size_t hi, size_t total, uint32_t pa, uint32_t pb, int32_t *c) {
    return q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
        using AR = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
        const size_t i = id[0];
        const uint32_t av = sycl::bit_cast<uint32_t>(a[i]), bv = sycl::bit_cast<uint32_t>(b[i]);
        if (i >= lo && i < hi) {
            if (av != bv) {
                AR(c[0]).fetch_add(1);
                if ((av & 0x7fffffffu) > 0x7f800000u && (bv & 0x7fffffffu) > 0x7f800000u) AR(c[1]).fetch_add(1);
            }
        } else {
            if (av != pa) AR(c[2]).fetch_add(1);
            if (bv != pb) AR(c[3]).fetch_add(1);
        }
    });
}
struct Check { long diff = 0, nan_only = 0, ref_poison = 0, arm_poison = 0; long all() const { return diff + ref_poison + arm_poison; } };
Check check(sycl::queue &q, int32_t *cnt, const float *a, const float *b, size_t lo, size_t hi, size_t total, uint32_t pa, uint32_t pb) {
    drain(q.memset(cnt, 0, 4 * sizeof(int32_t)));
    drain(region_check(q, a, b, lo, hi, total, pa, pb, cnt));
    int32_t h[4];
    get_w(q, h, cnt, 4);
    return Check{h[0], h[1], h[2], h[3]};
}
void add(Check &t, const Check &c) { t.diff += c.diff; t.nan_only += c.nan_only; t.ref_poison += c.ref_poison; t.arm_poison += c.arm_poison; }

enum Res { RES_CLEAN, RES_SPILL, RES_NA };
const char *res_name(Res r) { return r == RES_CLEAN ? "clean" : r == RES_SPILL ? "SPILLED" : "n/a"; }
template <class KN> Res kinfo(Device &d, const char *label) {
    Res r = RES_CLEAN;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        std::printf("R. %-44s", label);
        try { std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try {
            std::printf("  private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev));
        } catch (const std::exception &) { std::printf("  private n/a"); }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
                const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
                std::printf("  spill %zu B", spill);
                if (spill) r = RES_SPILL;
            } else { std::printf("  spill n/a"); r = RES_NA; }
        } catch (const std::exception &) { std::printf("  spill n/a"); r = RES_NA; }
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("R. %s: kernel query failed (%s)\n", label, e.what()); return RES_NA; }
    return r;
}

// one step's work on an arm as a list, counted before anything runs and then launched: a split of input `in` (din[in])
// into parts slot `slot` (cols inputs), a projection of matrix m from slot `slot`, the fused attention-input launch
// (nf jobs: matrix fm[k] from slot fs[k]), the follower after an application
enum { OP_SPLIT, OP_PROJ, OP_FUSED, OP_FOLLOW };
struct SOp { int op = OP_FOLLOW, il = 0, in = 0, slot = 0, m = 0, cols = 0, nf = 0; int fm[8] = {}, fs[8] = {}; };
struct SCount { int splits = 0, proj = 0, launches = 0; };
SCount count_ops(const std::vector<SOp> &v) {
    SCount c;
    for (const SOp &o : v) {
        if (o.op == OP_SPLIT) ++c.splits;
        else if (o.op == OP_PROJ) { ++c.proj; ++c.launches; }
        else if (o.op == OP_FUSED) { c.proj += o.nf; ++c.launches; }
    }
    return c;
}

// inputs of BMAX rows x cols: random (normal, x20 outliers, -0 and 2^-140 sprinkled), witness rows by token % 6
std::vector<float> make_x(int set, int cols, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)BMAX * cols);
    for (int t = 0; t < BMAX; ++t)
        for (int k = 0; k < cols; ++k) {
            const size_t i = (size_t)t * cols + k;
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
            if (i % 257 == 3) v = -0.0f;
            else if (i % 257 == 11) v = std::ldexp(1.0f, -140);
            if (set == 1) switch (t % 6) {
                case 1: v = std::ldexp(1.0f + (float)(rng() % 1000) / 1000.0f, -(130 + k % 10)) * (rng() % 2 ? -1.0f : 1.0f); break;
                case 2: if (k % 7 == 0) v = std::ldexp((k / 7) % 2 ? -1.0f : 1.0f, 118); break;
                case 3: if (k == (37 * t) % cols) v = std::numeric_limits<float>::quiet_NaN(); break;
                case 4: if (k == (53 * t + 5) % cols) v = std::numeric_limits<float>::infinity(); break;
                case 5: v = -0.0f; break;
                default: break;
                }
            x[i] = v;
        }
    return x;
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) { std::printf("bench_wide_dense build: %s\n", BUILD_MODE); return 0; }
    if (argc != 3) {
        std::fprintf(stderr, "usage: bench_wide_dense <model.gguf> <card>  |  bench_wide_dense --mode   (exit 2: usage)\n");
        return 2;
    }
    std::printf("bench_wide_dense build: %s\n", BUILD_MODE);
    try {
        const int ITERS = envi("BENCH_ITERS", 10), ROUNDS = envi("BENCH_ROUNDS", 8), SEL_ITERS = envi("BENCH_SEL_ITERS", 4);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0, dig = envi("BENCH_DIGEST", 1) != 0;
        const int force16 = envi("BENCH_SHAPE16", -1), force32 = envi("BENCH_SHAPE32", -1);
        if (ITERS < 1 || ROUNDS < 2 || SEL_ITERS < 1 || (force16 != -1 && force16 != 0 && force16 != 1) || (force32 != -1 && force32 != 2 && force32 != 3))
            throw std::runtime_error("BENCH_ITERS >= 1, BENCH_ROUNDS >= 2, BENCH_SEL_ITERS >= 1, BENCH_SHAPE16 -1/0/1, BENCH_SHAPE32 -1/2/3");
        if (!exact && !speed) throw std::runtime_error("BENCH_EXACT=0 and BENCH_SPEED=0: nothing to run");
        const std::vector<int> bs = envlist("BENCH_BS", {9, 15, 16, 17, 24, 31, 32}, xdw::TOK_MIN, BMAX);
        const std::vector<int> sets = envlist("BENCH_SETS", {0, 1}, 0, 1);
        const std::vector<int> sbs = envlist("BENCH_SPEED_BS", {16, 32}, xdw::TOK_MIN, BMAX);
        // machine-code evidence (R): the shapes the runbook's dump check found clean, or "none"; unset: none is clean
        const char *isa_env = std::getenv("BENCH_ISA_CLEAN");
        const bool isa_given = isa_env && *isa_env;
        std::array<bool, 4> isa_clean{};
        if (isa_given && std::strcmp(isa_env, "none") != 0)
            for (int s : envlist("BENCH_ISA_CLEAN", {}, 0, 3)) isa_clean[s] = true;

        // ---- M. the model: the GGUF metadata first, nothing on the card ----
        auto no_verdict_m = [](const std::string &why) {
            std::printf("M. NO VERDICT: %s (not the profiled model: nothing went on the card)\n", why.c_str());
            return 5;
        };
        GGUF gf(argv[1]);
        HParams h;
        h.load(gf);
        if (h.n_embd != E || h.n_head != NH || h.n_head_kv != NKV || h.head_dim != HD || h.n_app != NAPP || h.n_phys != NPHYS)
            return no_verdict_m("metadata: embedding " + std::to_string(h.n_embd) + ", heads " + std::to_string(h.n_head) + " / " + std::to_string(h.n_head_kv) +
                                " of " + std::to_string(h.head_dim) + ", " + std::to_string(h.n_app) + " applications of " + std::to_string(h.n_phys) +
                                " layers (expected 2304, 24 / 8 of 128, 48 of 24)");
        for (int il = 0; il < NAPP; ++il)
            if (h.phys(il) < 0 || h.phys(il) >= NPHYS) return no_verdict_m("application " + std::to_string(il) + " has no physical layer");
        int nfull = 0, nrep = 0; // full-attention applications; sliding-window ones of a repeated pass (three inputs there)
        std::array<bool, NPHYS> full_layer{};
        for (int il = 0; il < NAPP; ++il) {
            nfull += !h.swa[il];
            nrep += h.swa[il] && h.pass(il) > 0;
            if (!h.swa[il]) full_layer[h.phys(il)] = true;
        }
        std::printf("M. metadata: %d x %d heads of %d, %d applications of %d physical layers (core %d-%d x %d): %d full-attention, %d sliding-window "
                    "of a repeated pass, %d other sliding-window\n",
                    NH, NKV, HD, NAPP, NPHYS, h.core_start, h.core_end, h.passes, nfull, nrep, NAPP - nfull - nrep);
        // every attention matrix by name, GGUF type and shape, and the layout the engine's load gives it (engine.hpp:
        // fits / q6e_fits / the bf16 copies, XE_COLS 3,072); the conv projections exist on full-attention layers only
        std::vector<std::array<Mat, M_N>> L(NPHYS);
        int inv[4] = {0, 0, 0, 0}; // Q8E, BFE, Q6E, left out
        std::vector<std::string> bad;
        for (int p = 0; p < NPHYS; ++p)
            for (int m = 0; m < M_N; ++m) {
                const std::string nm = "blk." + std::to_string(p) + "." + mx_name[m] + ".weight";
                const bool conv = m == M_KC || m == M_VC, bfm = m == M_SINK || conv;
                const Tensor *t = gf.find(nm);
                if (!t) {
                    if (!conv || full_layer[p]) bad.push_back(nm + ": missing");
                    continue;
                }
                if (conv && !full_layer[p]) { bad.push_back(nm + ": a conv projection on a layer without full attention"); continue; }
                const int want_cols = m == M_O ? AO : E;
                if (t->ne.size() != 4 || t->ne[0] != want_cols || t->ne[1] != mx_rows[m] || t->ne[2] != 1 || t->ne[3] != 1) {
                    std::string sh;
                    for (size_t i = 0; i < t->ne.size(); ++i) sh += (i ? " x " : "") + std::to_string(t->ne[i]);
                    bad.push_back(nm + ": ne " + sh + ", expected " + std::to_string(want_cols) + " x " + std::to_string(mx_rows[m]) + " x 1 x 1");
                    continue;
                }
                Mat &x = L[p][m];
                x.type = t->type; x.rows = mx_rows[m]; x.cols = want_cols;
                const bool c_ok = x.cols % 256 == 0 && x.cols <= CMAX && x.rows <= RMAX;
                if (!bfm && t->type == G_Q8_0 && c_ok && x.rows % 128 == 0) x.kind = xd::EK_Q8;
                else if (!bfm && t->type == G_Q6_K && c_ok && x.rows % 128 == 0) x.kind = xd::EK_Q6;
                else if (bfm && t->type == G_BF16 && c_ok && x.rows % 8 == 0) x.kind = xd::EK_BF;
                ++inv[x.kind < 0 ? 3 : x.kind];
                if (x.kind < 0) {
                    std::printf("M. %s: GGUF type %s: no XMX layout (left out of every arm)\n", nm.c_str(), type_name(t->type));
                    if (nm != EXP_OUT_NAME) bad.push_back(nm + ": left out (only " + EXP_OUT_NAME + " is in the profiled model)");
                }
            }
        auto xmx = [&](int il, int m) { // a projection of the step: an XMX matrix, the conv projections on full-attention applications only
            const Mat &x = L[h.phys(il)][m];
            return x.kind >= 0 && (h.swa[il] ? m != M_KC && m != M_VC : true);
        };
        int launches = 0, by_kind[3] = {0, 0, 0};
        for (int il = 0; il < NAPP; ++il)
            for (int m = 0; m < M_N; ++m)
                if (xmx(il, m)) { ++launches; ++by_kind[L[h.phys(il)][m].kind]; }
        // one step's work on arm 0 (production), 1 (wide, a launch per matrix), 2 (wide, the attention inputs fused)
        auto plan_of = [&](int arm) {
            std::vector<SOp> v;
            auto split_op = [&](int il, int in) {
                SOp o;
                o.op = OP_SPLIT; o.il = il; o.in = in; o.slot = arm == 0 ? 0 : in; o.cols = in == 3 ? AO : E;
                v.push_back(o);
            };
            auto proj_op = [&](int il, int m, int in) {
                SOp o;
                o.op = OP_PROJ; o.il = il; o.m = m; o.in = in; o.slot = arm == 0 ? 0 : in;
                v.push_back(o);
            };
            for (int il = 0; il < NAPP; ++il) {
                // the engine's attention inputs (engine.hpp, inkling2.cpp:418-444): one normalized input on a sliding-
                // window application outside the repeated passes (in[0] = in[1] = in[2]); three on a full-attention one
                // (the q / k / v input norms) and on a sliding-window one of a repeated pass (the loop control's three
                // outputs mg[] / msg[], then three norms)
                const bool share = h.swa[il] && h.pass(il) == 0;
                const int xin[4] = {0, share ? 0 : 1, share ? 0 : 2, 3};
                if (arm == 0) { // mm_xe past 8 tokens: a split whenever the input changes (xe_keep), the attention output's on its own
                    int cur = -1;
                    for (int m = 0; m < M_N; ++m) {
                        if (!xmx(il, m)) continue;
                        const int in = xin[mx_in[m]];
                        if (in != cur || m == M_O) { split_op(il, in); cur = in; }
                        proj_op(il, m, in);
                    }
                } else if (arm == 1) { // the same order, each distinct input split once into its own slot (xd::splite<MP>)
                    bool done[4] = {false, false, false, false};
                    for (int m = 0; m < M_N; ++m) {
                        if (!xmx(il, m)) continue;
                        const int in = xin[mx_in[m]];
                        if (!done[in]) { split_op(il, in); done[in] = true; }
                        proj_op(il, m, in);
                    }
                } else { // the attention inputs in one launch (each distinct input split once), then the attention output
                    bool done[4] = {false, false, false, false};
                    SOp f;
                    f.op = OP_FUSED; f.il = il;
                    for (int k = 0; k < 8; ++k) {
                        const int m = fused_order[k];
                        if (!xmx(il, m)) continue;
                        const int in = xin[mx_in[m]];
                        if (!done[in]) { split_op(il, in); done[in] = true; }
                        f.fm[f.nf] = m; f.fs[f.nf] = in; ++f.nf;
                    }
                    if (f.nf) v.push_back(f);
                    if (xmx(il, M_O)) { split_op(il, 3); proj_op(il, M_O, 3); }
                }
                SOp fo;
                fo.op = OP_FOLLOW; fo.il = il;
                v.push_back(fo);
            }
            return v;
        };
        constexpr int T_N = 3; // production, wide (one launch per matrix), wide fused (diagnostic)
        const char *const tname[T_N] = {"production", "wide", "wide-fused"};
        const std::array<std::vector<SOp>, T_N> plan = {plan_of(0), plan_of(1), plan_of(2)};
        std::array<SCount, T_N> sc{};
        bool steps_ok = true;
        for (int a = 0; a < T_N; ++a) {
            sc[a] = count_ops(plan[a]);
            steps_ok = steps_ok && sc[a].splits == EXP_SPLIT && sc[a].proj == EXP_LAUNCH && (a == 2 || sc[a].launches == EXP_LAUNCH);
        }
        const bool inv_ok = inv[xd::EK_Q8] == EXP_Q8 && inv[xd::EK_Q6] == EXP_Q6 && inv[xd::EK_BF] == EXP_BF && inv[3] == EXP_OUT && launches == EXP_LAUNCH;
        std::printf("M. inventory: %d Q8E, %d Q6E, %d BFE, %d left out (expected %d / %d / %d / %d); one step: %d XMX projections (%d Q8E, %d Q6E, %d BFE; "
                    "expected %d)\n",
                    inv[xd::EK_Q8], inv[xd::EK_Q6], inv[xd::EK_BF], inv[3], EXP_Q8, EXP_Q6, EXP_BF, EXP_OUT, launches, by_kind[xd::EK_Q8], by_kind[xd::EK_Q6],
                    by_kind[xd::EK_BF], EXP_LAUNCH);
        for (int a = 0; a < T_N; ++a)
            std::printf("M. step, %-10s arm: %d splits, %d projections in %d launches (expected %d splits, %d projections)\n", tname[a], sc[a].splits, sc[a].proj,
                        sc[a].launches, EXP_SPLIT, EXP_LAUNCH);
        for (const std::string &b : bad) std::printf("M. %s\n", b.c_str());
        if (!bad.empty() || !inv_ok || !steps_ok)
            return no_verdict_m(std::to_string(bad.size()) + " tensor mismatches, inventory " + (inv_ok ? "as profiled" : "differs") + ", step " +
                                (steps_ok ? "as profiled" : "differs"));

        // ---- the card: the attention matrices only (the rest stays in the file: planarize's own = the same set) ----
        auto is_proj = [](const std::string &nm) {
            if (nm.compare(0, 4, "blk.") != 0) return false;
            const size_t dot = nm.find('.', 4);
            if (dot == std::string::npos) return false;
            const std::string rest = nm.substr(dot + 1);
            for (int m = 0; m < M_N; ++m)
                if (rest == std::string(mx_name[m]) + ".weight") return true;
            return false;
        };
        auto skip = [&](const Tensor &t) { return !is_proj(t.name); };
        Device d(std::atoi(argv[2]));
        { // the bench's own queue (same context, device and properties as Device's), with the asynchronous error handler
            const bool profq = d.q.has_property<sycl::property::queue::enable_profiling>();
            d.q.wait();
            d.q = profq ? sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}})
                        : sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}});
        }
        Weights wt;
        wt.upload(d, gf, false, skip);
        drain(d.q);
        auto views = planarize(d, gf, wt, false, skip);
        drain(d.q);
        // every view against the metadata's prediction, before any repack
        int vbad = 0;
        for (int p = 0; p < NPHYS; ++p)
            for (int m = 0; m < M_N; ++m) {
                const Mat &x = L[p][m];
                if (x.kind < 0) continue;
                const std::string nm = "blk." + std::to_string(p) + "." + mx_name[m] + ".weight";
                const auto it = views.find(nm);
                const int want = x.kind == xd::EK_Q8 ? K_Q8_0P : x.kind == xd::EK_Q6 ? K_Q6_KP : K_RAW;
                if (it == views.end() || !it->second.t || !it->second.p || it->second.kind != want || it->second.t->type != x.type ||
                    (int)it->second.t->ne[0] != x.cols || (int)it->second.t->rows() != x.rows) {
                    std::printf("M. %s: no planar view of the predicted kind %d and shape %d x %d\n", nm.c_str(), want, x.rows, x.cols);
                    ++vbad;
                }
            }
        if (vbad) {
            std::printf("M. NO VERDICT: %d planar views differ from the metadata's prediction (nothing repacked or launched)\n", vbad);
            return 5;
        }
        // the engine's load-time layouts (engine.hpp, INK_XMX_DENSE with INK_XMX_Q6): Q8_0 -> Q8E, Q6_K -> Q6E (from the
        // Q6_KU rows), bf16 sink / conv projections -> BFE copies (rows padded to 32)
        for (int p = 0; p < NPHYS; ++p)
            for (int m = 0; m < M_N; ++m) {
                Mat &x = L[p][m];
                if (x.kind < 0) continue;
                const WView &v = views.at("blk." + std::to_string(p) + "." + mx_name[m] + ".weight");
                if (x.kind == xd::EK_Q8) {
                    uint8_t *dst = d.alloc<uint8_t>(v.rb * (size_t)x.rows);
                    xd::repack_q8e(d.q, v.p, v.rb, x.rows, x.cols, dst); // (waits)
                    x.p = dst;
                } else if (x.kind == xd::EK_Q6) {
                    const size_t urb = pl::Q6_KU::stride(x.cols);
                    uint8_t *u = d.alloc<uint8_t>(urb * (size_t)x.rows);
                    drain(pl::q6ku_from_p(d.q, v.p, v.rb, u, urb, x.cols, (size_t)x.rows));
                    uint8_t *e6 = d.alloc<uint8_t>((size_t)(x.rows / 16) * (x.cols / 256) * xd::TG6);
                    xd::repack_q6e(d.q, u, urb, x.rows, x.cols, e6); // (waits)
                    d.release(u);
                    x.p = e6;
                } else {
                    const int rp = (x.rows + 31) / 32 * 32;
                    uint16_t *c = d.alloc<uint16_t>((size_t)rp * x.cols);
                    xd::repack_bfe(d.q, reinterpret_cast<const uint16_t *>(v.p), x.rows, x.cols, rp, c); // (waits)
                    x.p = reinterpret_cast<const uint8_t *>(c);
                }
                drain(d.q);
            }

        // ---- R. resources ----
        std::array<std::array<Res, 2>, 4> rw{};
        rw[0][0] = kinfo<xdw::XWideEJ<2, 1, 9>>(d, "XWideEJ<2,1,9>   wide16<2,1>, <= 2,304 in");
        rw[0][1] = kinfo<xdw::XWideEJ<2, 1, 12>>(d, "XWideEJ<2,1,12>  wide16<2,1>, 3,072 in");
        rw[1][0] = kinfo<xdw::XWideEJ<1, 2, 9>>(d, "XWideEJ<1,2,9>   wide16<1,2>, <= 2,304 in");
        rw[1][1] = kinfo<xdw::XWideEJ<1, 2, 12>>(d, "XWideEJ<1,2,12>  wide16<1,2>, 3,072 in");
        rw[2][0] = kinfo<xdw::XWideEJ<4, 1, 9>>(d, "XWideEJ<4,1,9>   wide32<4,1>, <= 2,304 in");
        rw[2][1] = kinfo<xdw::XWideEJ<4, 1, 12>>(d, "XWideEJ<4,1,12>  wide32<4,1>, 3,072 in");
        rw[3][0] = kinfo<xdw::XWideEJ<2, 2, 9>>(d, "XWideEJ<2,2,9>   wide32<2,2>, <= 2,304 in");
        rw[3][1] = kinfo<xdw::XWideEJ<2, 2, 12>>(d, "XWideEJ<2,2,12>  wide32<2,2>, 3,072 in");
        kinfo<xd::XDense<4, 4, 2, 2, 4, false, 8, false, true, false, false>>(d, "XDense Q8E (production past 8 tokens)");
        kinfo<xd::XDense<4, 4, 2, 2, 4, false, 8, false, true, false, true>>(d, "XDense Q6E (production)");
        kinfo<xd::XDense<4, 1, 2, 2, 4, false, 8, false, false, true, false>>(d, "XDense BFE (production)");
        kinfo<xd::XDGroupEJ<8, 128, false, false>>(d, "XDGroupEJ<8> (1-8 tokens; chunk arm)");
        // a shape is clean when the spill query reads 0 for both local-memory classes (the step has 2,304- and
        // 3,072-input matrices) and the machine-code check lists it; spilled when either shows a spill
        auto shape_res = [&](int s) {
            const Res a = rw[s][0], b = rw[s][1];
            const Res rt = a == RES_SPILL || b == RES_SPILL ? RES_SPILL : a == RES_NA || b == RES_NA ? RES_NA : RES_CLEAN;
            if (rt == RES_SPILL || (isa_given && !isa_clean[s])) return RES_SPILL;
            return isa_given ? rt : RES_NA;
        };
        for (int s = 0; s < 4; ++s)
            std::printf("R. %s: spill query %s / %s, machine code %s -> %s\n", xdw::SHAPE_NAME[s], res_name(rw[s][0]), res_name(rw[s][1]),
                        !isa_given ? "no evidence (BENCH_ISA_CLEAN unset)" : isa_clean[s] ? "clean" : "SPILLED", res_name(shape_res(s)));

        // ---- buffers ----
        std::array<float *, 4> din{};
        for (auto &p : din) p = d.alloc<float>((size_t)BMAX * CMAX);
        uint16_t *xdP = d.alloc<uint16_t>((size_t)3 * MPAD * CMAX);
        std::array<uint16_t *, 4> pe{};
        for (auto &p : pe) p = d.alloc<uint16_t>((size_t)3 * BMAX * CMAX);
        uint16_t *pe8 = d.alloc<uint16_t>((size_t)3 * 8 * CMAX);
        int32_t *cnt = d.alloc<int32_t>(4);
        auto prod_dense = [&](const Mat &m, const uint16_t *P, int B, float *y) {
            const size_t pp = (size_t)MPAD * m.cols;
            if (m.kind == xd::EK_BF)
                return xd::dense<4, 1, 2, 2, 4, false, 8, false, false, true>(d.q, m.p, (m.rows + 31) / 32 * 32, m.cols, P, pp, MPAD, B, y, m.rows, nullptr, 0, m.rows);
            if (m.kind == xd::EK_Q6) return xd::dense<4, 4, 2, 2, 4, false, 8, false, true, false, true>(d.q, m.p, m.rows, m.cols, P, pp, MPAD, B, y, m.rows);
            return xd::dense<4, 4, 2, 2, 4, false, 8, false, true>(d.q, m.p, m.rows, m.cols, P, pp, MPAD, B, y, m.rows);
        };
        auto prod_split = [&](const float *x, int cols, int B) { return xd::split(d.q, x, cols, B, MPAD, cols, xdP, (size_t)MPAD * cols); };
        auto wide_one = [&](int s, const Mat &m, const uint16_t *P, int B, float *y) {
            xd::EJobs jb;
            xd::ejob_add(jb, m.p, m.rows, P, y, m.rows, m.kind);
            return xdw::wide(d.q, s, jb, m.cols, B);
        };
        auto chunked = [&](const Mat &m, const float *x, int B, float *y) { // the 1-8-token path on chunks of 8 tokens
            for (int c0 = 0; c0 < B; c0 += 8) {
                const int n = std::min(8, B - c0);
                xd::splite<8>(d.q, x + (size_t)c0 * m.cols, m.cols, n, m.cols, pe8);
                xd::EJobs jb;
                xd::ejob_add(jb, m.p, m.rows, pe8, y + (size_t)c0 * m.rows, m.rows, m.kind);
                xd::dgroupej<8>(d.q, jb, m.cols, n);
            }
        };

        // ---- A. exactness ----
        if (exact) {
            std::printf("A. production (xd::split + xd::dense, Mpad 64) against every wide shape holding the step (one job, and the fused attention-input\n"
                        "   launch) and against the 1-8-token path on chunks of 8 (splite<8> + dgroupej<8>); %zu sizes x %zu input sets x %d layers\n",
                        bs.size(), sets.size(), NPHYS);
            std::array<float *, M_N> Yp{}, Yc{};
            for (auto &p : Yp) p = d.alloc<float>(YRAW);
            for (auto &p : Yc) p = d.alloc<float>(YRAW);
            float *Yw = d.alloc<float>(YRAW);
            std::array<float *, 8> Yf{};
            for (auto &p : Yf) p = d.alloc<float>(YRAW);
            long total = 0;
            std::vector<float> yh(YCAP);
            for (int B : bs)
                for (int set : sets) {
                    Check pc;            // chunk8 against production
                    Check ow[4], owc[4]; // one-job wide shape s against production, against chunk8
                    Check fw[4], fwc[4]; // the fused launch (shape s) against production, against chunk8
                    long nmat = 0;
                    for (int p = 0; p < NPHYS; ++p) {
                        std::mt19937 rng(1000u + 131u * (unsigned)B + 17u * (unsigned)set + 5u * (unsigned)p);
                        for (int i = 0; i < 4; ++i) {
                            const int cols = i == 3 ? AO : E;
                            const std::vector<float> hx = make_x(set, cols, rng);
                            put_w(d.q, din[i], hx.data(), hx.size());
                        }
                        uint64_t lh = 0x9E3779B97F4A7C15ull;
                        for (int m = 0; m < M_N; ++m) {
                            const Mat &mt = L[p][m];
                            if (mt.kind < 0) continue;
                            ++nmat;
                            const float *x = din[mx_in[m]];
                            const size_t used = (size_t)B * mt.rows;
                            // production
                            d.q.memset(Yp[m], poison_of[A_PROD], YRAW * 4);
                            d.q.memset(xdP, 0xFF, (size_t)3 * MPAD * CMAX * 2);
                            drain(d.q);
                            prod_split(x, mt.cols, B);
                            prod_dense(mt, xdP, B, Yp[m] + GUARD);
                            drain(d.q);
                            if (dig) {
                                get_w(d.q, yh.data(), Yp[m] + GUARD, used);
                                lh = digest_mix(lh, yh.data(), used * 4);
                            }
                            // the chunked 1-8-token path (kept per matrix for the fused launch's comparison below)
                            d.q.memset(Yc[m], poison_of[A_CHUNK], YRAW * 4);
                            d.q.memset(pe8, 0xFF, (size_t)3 * 8 * CMAX * 2);
                            drain(d.q);
                            chunked(mt, x, B, Yc[m] + GUARD);
                            drain(d.q);
                            add(pc, check(d.q, cnt, Yp[m], Yc[m], GUARD, GUARD + used, YRAW, pword(poison_of[A_PROD]), pword(poison_of[A_CHUNK])));
                            // each wide shape whose parts hold the step, one job
                            for (int s = 0; s < 4; ++s) {
                                const int mp = xdw::shape_mp(s);
                                if (B > mp) continue;
                                d.q.memset(Yw, poison_of[A_WIDE], YRAW * 4);
                                d.q.memset(pe[0], 0xFF, (size_t)3 * BMAX * CMAX * 2);
                                drain(d.q);
                                xdw::split(d.q, mp, x, mt.cols, B, mt.cols, pe[0]);
                                wide_one(s, mt, pe[0], B, Yw + GUARD);
                                drain(d.q);
                                add(ow[s], check(d.q, cnt, Yp[m], Yw, GUARD, GUARD + used, YRAW, pword(poison_of[A_PROD]), pword(poison_of[A_WIDE])));
                                add(owc[s], check(d.q, cnt, Yc[m], Yw, GUARD, GUARD + used, YRAW, pword(poison_of[A_CHUNK]), pword(poison_of[A_WIDE])));
                            }
                        }
                        // the fused attention-input launch (the layer's 2,304-input matrices, each input split once)
                        for (int s = 0; s < 4; ++s) {
                            const int mp = xdw::shape_mp(s);
                            if (B > mp) continue;
                            for (auto *y : Yf) d.q.memset(y, poison_of[A_FUSED], YRAW * 4);
                            for (int i = 0; i < 3; ++i) d.q.memset(pe[i], 0xFF, (size_t)3 * BMAX * CMAX * 2);
                            drain(d.q);
                            xd::EJobs jb;
                            bool used_in[3] = {false, false, false};
                            for (int k = 0; k < 8; ++k) {
                                const int m = fused_order[k];
                                const Mat &mt = L[p][m];
                                if (mt.kind < 0) continue;
                                if (mt.cols != E) throw std::runtime_error("bench: a fused job of another width than 2,304 (M let it through)");
                                xd::ejob_add(jb, mt.p, mt.rows, pe[mx_in[m]], Yf[k] + GUARD, mt.rows, mt.kind);
                                used_in[mx_in[m]] = true;
                            }
                            for (int i = 0; i < 3; ++i)
                                if (used_in[i]) xdw::split(d.q, mp, din[i], E, B, E, pe[i]);
                            if (jb.nj) xdw::wide(d.q, s, jb, E, B);
                            drain(d.q);
                            for (int k = 0; k < 8; ++k) {
                                const int m = fused_order[k];
                                const Mat &mt = L[p][m];
                                if (mt.kind < 0) continue;
                                const size_t used = (size_t)B * mt.rows;
                                add(fw[s], check(d.q, cnt, Yp[m], Yf[k], GUARD, GUARD + used, YRAW, pword(poison_of[A_PROD]), pword(poison_of[A_FUSED])));
                                add(fwc[s], check(d.q, cnt, Yc[m], Yf[k], GUARD, GUARD + used, YRAW, pword(poison_of[A_CHUNK]), pword(poison_of[A_FUSED])));
                            }
                        }
                        if (dig) std::printf("digest B=%02d %-7s p=%02d %016llx\n", B, set_name[set], p, (unsigned long long)lh);
                    }
                    // the verdict counts: every arm against production (differing words, both sides' poison faults)
                    long dd = pc.all();
                    for (int s = 0; s < 4; ++s) dd += ow[s].all() + fw[s].all();
                    total += dd;
                    std::printf("A. B=%2d %-7s %ld matrices -> %s\n", B, set_name[set], nmat, dd ? "DIFF" : "same bits");
                    std::printf("   chunk8   vs production %ld (NaN both sides %ld), poison faults production %ld / chunk8 %ld\n", pc.diff, pc.nan_only, pc.ref_poison,
                                pc.arm_poison);
                    for (int path = 0; path < 2; ++path) {
                        const Check *vp = path ? fw : ow, *vc = path ? fwc : owc;
                        std::printf("   %-8s", path ? "fused" : "one-job");
                        for (int s = 0; s < 4; ++s)
                            if (B <= xdw::shape_mp(s))
                                std::printf(" | %s vs production %ld (NaN %ld), vs chunk8 %ld (NaN %ld), poison faults %ld / production %ld", xdw::SHAPE_NAME[s],
                                            vp[s].diff, vp[s].nan_only, vc[s].diff, vc[s].nan_only, vp[s].arm_poison, vp[s].ref_poison);
                        std::printf("\n");
                    }
                    if (dd)
                        std::printf("   (the counts above are diagnostic only: NaN-only words or agreement between two ESIMD arms do not establish a cause)\n");
                }
            std::printf("A. %s: %ld differing words or poison faults\n", total ? "DIFF" : "EXACT", total);
            if (total) return 1;
            for (auto *p : Yp) d.release(p);
            for (auto *p : Yc) d.release(p);
            for (auto *p : Yf) d.release(p);
            d.release(Yw);
        }
        if (!speed) {
            drain(d.q);
            std::printf("B. NO VERDICT (diagnostic): speed disabled\n");
            return 5;
        }

        // ---- the step ----
        // per application il, matrix m: outputs at Yt[arm] + GUARD + il * APPW + moff[m] (row stride = rows, BMAX tokens)
        size_t moff[M_N + 1] = {0};
        for (int m = 0; m < M_N; ++m) moff[m + 1] = moff[m] + (size_t)BMAX * mx_rows[m];
        const size_t APPW = moff[M_N], TW = (size_t)NAPP * APPW + 2 * GUARD;
        const uint8_t tpoison[T_N] = {0x91, 0x92, 0x93};
        std::array<float *, T_N> Yt{};
        for (auto &p : Yt) p = d.alloc<float>(TW);
        for (int i = 0; i < 4; ++i) {
            std::mt19937 rng(777u + (unsigned)i);
            const std::vector<float> hx = make_x(0, i == 3 ? AO : E, rng);
            put_w(d.q, din[i], hx.data(), hx.size());
        }
        const size_t FN = (size_t)4 << 20; // the follower: a 16 MiB plain read (uint32 values), one of four buffers in turn
        std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); drain(d.q.memset(b, 1, FN * 4)); }
        uint32_t *fo = d.alloc<uint32_t>(FN / 256);
        auto follower = [&](int i) {
            const uint32_t *buf = fb[i & 3];
            return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
                uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
                if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };
        auto lab = [](const char *what, int kind) { return std::string(what) + " " + kind_name[kind]; };
        // one step of B tokens on arm 0 (production), 1 (wide, shape s, a launch per matrix) or 2 (wide fused): its plan
        auto step = [&](int arm, int s, int B, int it, Ev *ev) {
            auto pr = [&](const std::string &n, sycl::event e) { if (ev) ev->emplace_back(n, e); };
            const int mp = xdw::shape_mp(s);
            for (const SOp &o : plan[arm]) {
                const int p = h.phys(o.il);
                float *ya = Yt[arm] + GUARD + (size_t)o.il * APPW;
                switch (o.op) {
                case OP_SPLIT:
                    if (arm == 0) pr("xd_split", prod_split(din[o.in], o.cols, B));
                    else pr("splite", xdw::split(d.q, mp, din[o.in], o.cols, B, o.cols, pe[o.slot]));
                    break;
                case OP_PROJ: {
                    const Mat &mt = L[p][o.m];
                    if (arm == 0) pr(lab("dense", mt.kind), prod_dense(mt, xdP, B, ya + moff[o.m]));
                    else pr(lab("wide", mt.kind), wide_one(s, mt, pe[o.slot], B, ya + moff[o.m]));
                    break;
                }
                case OP_FUSED: {
                    xd::EJobs jb;
                    for (int k = 0; k < o.nf; ++k) {
                        const Mat &mt = L[p][o.fm[k]];
                        xd::ejob_add(jb, mt.p, mt.rows, pe[o.fs[k]], ya + moff[o.fm[k]], mt.rows, mt.kind);
                    }
                    pr("wide attn_in", xdw::wide(d.q, s, jb, E, B));
                    break;
                }
                default: pr("follower", follower(it * NAPP + o.il)); break;
                }
            }
        };
        auto time_steps = [&](int arm, int s, int B, int n) { // ms per step
            const double t0 = now_s();
            for (int i = 0; i < n; ++i) step(arm, s, B, i, nullptr);
            drain(d.q);
            return (now_s() - t0) / n * 1e3;
        };
        // every application's outputs of arm a against production (tokens < B), every other word each arm's poison
        auto outputs = [&](int a, int B) {
            long f = 0;
            for (int il = 0; il < NAPP; ++il)
                for (int m = 0; m < M_N; ++m) {
                    const size_t o = GUARD + (size_t)il * APPW + moff[m], used = xmx(il, m) ? (size_t)B * mx_rows[m] : 0;
                    f += check(d.q, cnt, Yt[0] + o, Yt[a] + o, 0, used, (size_t)BMAX * mx_rows[m], pword(tpoison[0]), pword(tpoison[a])).all();
                }
            const size_t tail = GUARD + (size_t)NAPP * APPW;
            f += check(d.q, cnt, Yt[0], Yt[a], 0, 0, GUARD, pword(tpoison[0]), pword(tpoison[a])).all();
            f += check(d.q, cnt, Yt[0] + tail, Yt[a] + tail, 0, 0, GUARD, pword(tpoison[0]), pword(tpoison[a])).all();
            return f;
        };
        auto poison_all = [&]() {
            for (int a = 0; a < T_N; ++a) d.q.memset(Yt[a], tpoison[a], TW * 4);
            drain(d.q);
        };
        const bool prof = d.q.has_property<sycl::property::queue::enable_profiling>();
        const bool speed_matrix = same_set(sbs, {16, 32});
        const bool exact_cover = exact && dig && same_set(bs, {9, 15, 16, 17, 24, 31, 32}) && same_set(sets, {0, 1});
        const bool qualifying = !prof && exact_cover && speed_matrix && ROUNDS >= 4 && ROUNDS % 2 == 0;
        std::printf("B. one step = %d applications x (their splits + projections: %d splits + %d projections on every arm) + a 16 MiB follower after each; "
                    "%d rounds x %d steps%s\n",
                    NAPP, EXP_SPLIT, EXP_LAUNCH, ROUNDS, ITERS, prof ? " (profiled diagnostic)" : "");
        int gates = 0, passed = 0;
        long output_faults = 0;
        bool res_spill = false, res_na = false, forced_unclean = false;
        for (int B : sbs) {
            // S. the shape: only a shape with clean resources is timed for a verdict
            const int c0 = B <= 16 ? 0 : 2, forced = B <= 16 ? force16 : force32;
            int s = forced;
            if (s >= 0) {
                if (shape_res(s) != RES_CLEAN) {
                    forced_unclean = true;
                    std::printf("S. B=%d %s forced with resources %s: timed as a diagnostic only (no verdict)\n", B, xdw::SHAPE_NAME[s], res_name(shape_res(s)));
                }
            } else {
                double best = 1e30;
                int nspill = 0;
                for (int c = c0; c < c0 + 2; ++c) {
                    const Res r = shape_res(c);
                    if (r != RES_CLEAN) {
                        std::printf("S. B=%d %s: resources %s, not a candidate\n", B, xdw::SHAPE_NAME[c], res_name(r));
                        nspill += r == RES_SPILL;
                        continue;
                    }
                    step(1, c, B, 0, nullptr);
                    drain(d.q);
                    std::vector<double> u;
                    for (int r2 = 0; r2 < 2; ++r2) u.push_back(time_steps(1, c, B, SEL_ITERS));
                    const double mu = median(u);
                    std::printf("S. B=%d %s: %.3f ms per step\n", B, xdw::SHAPE_NAME[c], mu);
                    if (mu < best) { best = mu; s = c; }
                }
                if (s < 0) {
                    if (nspill == 2) {
                        std::printf("S. B=%d: both shapes spill: no shape to time (KILL)\n", B);
                        res_spill = true;
                    } else {
                        std::printf("S. B=%d: no shape with clean resource evidence (no verdict)\n", B);
                        res_na = true;
                    }
                    continue;
                }
            }
            const bool size_diag = shape_res(s) != RES_CLEAN; // (a forced shape without clean resources)
            std::printf("S. B=%d: %s %s (resources %s)\n", B, xdw::SHAPE_NAME[s], forced >= 0 ? "forced" : "selected", res_name(shape_res(s)));
            poison_all();
            for (int i = 0; i < 2; ++i) { step(0, s, B, i, nullptr); step(1, s, B, i, nullptr); step(2, s, B, i, nullptr); }
            drain(d.q);
            std::vector<double> us[2], gain;
            int wins = 0;
            for (int rnd = 0; rnd < ROUNDS; ++rnd) {
                double u[2];
                for (int j = 0; j < 2; ++j) {
                    const int arm = (rnd & 1) ? 1 - j : j; // 01, 10, 01, ...
                    u[arm] = time_steps(arm, s, B, ITERS);
                }
                us[0].push_back(u[0]); us[1].push_back(u[1]);
                gain.push_back(u[0] - u[1]);
                wins += u[1] < u[0];
            }
            std::vector<double> uf; // (diagnostic, after the paired rounds: it cannot perturb them)
            for (int rnd = 0; rnd < ROUNDS; ++rnd) uf.push_back(time_steps(2, s, B, ITERS));
            const double m0 = median(us[0]), m1 = median(us[1]), mf = median(uf), g = median(gain);
            std::printf("B. B=%d %s: production min/med %.3f/%.3f ms per step, wide %.3f/%.3f, wide-fused med %.3f | paired gain %.3f ms (%.1f%%), wins %d/%d\n", B,
                        xdw::SHAPE_NAME[s], *std::min_element(us[0].begin(), us[0].end()), m0, *std::min_element(us[1].begin(), us[1].end()), m1, mf, g,
                        100.0 * g / m0, wins, ROUNDS);
            const bool ok = g >= std::max(2.0, 0.10 * m0) && 4 * wins >= 3 * ROUNDS;
            ++gates; passed += ok;
            std::printf("   %s B=%d: %s (gain >= max(2 ms, 10%%) per step, wide faster in >= 3/4 rounds)\n", qualifying && !size_diag ? "TIER1" : "DIAG", B,
                        ok ? "PASS" : "KILL");
            // the outputs: (1) as the timed steps left them; (2) re-poisoned, one step of each arm replayed outside the
            // timer: a write a timed step skipped would otherwise hide behind the warm-up's correct words
            long cf = 0;
            for (int a = 1; a < T_N; ++a) {
                const long f = outputs(a, B);
                std::printf("   outputs after the timing: %s vs %s, every application / matrix / word + both arms' poison: %ld faults\n", tname[0], tname[a], f);
                cf += f;
            }
            poison_all();
            for (int a = 0; a < T_N; ++a) step(a, s, B, 0, nullptr);
            drain(d.q);
            for (int a = 1; a < T_N; ++a) {
                const long f = outputs(a, B);
                std::printf("   outputs of a re-poisoned replay: %s vs %s, every application / matrix / word + both arms' poison: %ld faults\n", tname[0], tname[a], f);
                cf += f;
            }
            output_faults += cf;
            if (prof) {
                namespace ep = sycl::info::event_profiling;
                for (int arm = 0; arm < T_N; ++arm) {
                    Ev ev;
                    step(arm, s, B, 0, &ev);
                    drain(d.q);
                    std::map<std::string, std::pair<double, int>> kt;
                    for (auto &[n, e] : ev) {
                        auto &k = kt[n];
                        k.first += (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-6;
                        ++k.second;
                    }
                    std::printf("   P. %-10s ms per step:", tname[arm]);
                    double sum = 0.0;
                    for (auto &[n, t] : kt) {
                        std::printf("  %s %.3f (%d)", n.c_str(), t.first, t.second);
                        if (n != "follower") sum += t.first;
                    }
                    std::printf("  (kernels without the follower %.3f)\n", sum);
                }
            }
        }
        drain(d.q);
        if (output_faults) { // (before any verdict: a bit difference ends every configuration, diagnostic ones included)
            std::printf("B. DIFF: %ld output faults after the timing or in the re-poisoned replay\n", output_faults);
            return 1;
        }
        if (!qualifying || res_na || forced_unclean) {
            std::printf("B. NO VERDICT (diagnostic): need no INK_PROF, BENCH_EXACT=1 with digests on exactly {9,15,16,17,24,31,32} x both input sets, speed "
                        "sizes {16,32}, even BENCH_ROUNDS >= 4, clean resource evidence of every timed shape (BENCH_ISA_CLEAN); local gates %d/%d, output "
                        "faults 0%s%s\n",
                        passed, gates, res_na ? ", resource evidence missing" : "", forced_unclean ? ", a forced shape without clean resources" : "");
            return 5;
        }
        if (passed != gates || gates != 2 || res_spill) {
            std::printf("B. TIER1 KILL: %d/%d speed gates, outputs identical, %s\n", passed, gates, res_spill ? "a size with no spill-free shape" : "timed shapes clean");
            return 3;
        }
        std::printf("B. TIER1 PASS: 2/2 speed gates, outputs identical (after the timing and in a re-poisoned replay), timed shapes clean; the "
                    "-DINK_NO_FMA build's digest lines still to match\n");
        return 0;
    } catch (const sycl::exception &e) {
        std::fprintf(stderr, "bench_wide_dense: SYCL: %s\n", e.what());
        std::printf("bench_wide_dense: ERROR (SYCL): %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_wide_dense: %s\n", e.what());
        std::printf("bench_wide_dense: ERROR: %s\n", e.what());
        return 1;
    }
}
