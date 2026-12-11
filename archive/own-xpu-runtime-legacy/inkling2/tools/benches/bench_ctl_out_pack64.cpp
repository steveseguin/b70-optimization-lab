// bench_ctl_out_pack64: Tier-1 real-model screen on card 0 for Round 16 rank 2 (src/ctl_out_pack64.hpp): the loop
// controls' certified-F32 gain|forget output (multi.hpp CtlRows<true>, 48 launches per one-token step: 24 three-module
// attention controls + 24 one-module MLP controls) against CTL64_ORIG and CTL64_PACK16.
//
//   scripts/build.sh bench_ctl_out_pack64 /tmp/bench_ctl_out_pack64
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_ctl_out_pack64 /tmp/bench_ctl_out_pack64_nofma
//   /tmp/bench_ctl_out_pack64 /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf
//   bench_ctl_out_pack64 --mode                     (build mode only; no model or device opened)
// Knobs: BENCH_ROUNDS (even, >= 8; default 8), BENCH_STEPS (steps per timed sample, default 20), BENCH_CTL64_WG
// (candidate work-group size, default 64 = ctl_rows'), BENCH_DSPARK_EMIT (emitted tokens per DSpark step for the
// us/token line). Its default is the code256 trace's emitted tokens over its steps, 255 / 88 (audit #81). The 300
// positions those 88 steps check (sum of width x steps) include rejected draft positions, so they are not emitted
// tokens.
// Non-qualifying (exit 2, nothing measured):
//   - --synthetic; BENCH_PROF or INK_PROF set to anything but 0;
//   - a card other than 0 (--card N, BENCH_CARD, a ZE_AFFINITY_MASK other than 0, an ONEAPI_DEVICE_SELECTOR other
//     than level_zero:0);
//   - a model file other than Inkling-2-Mini-UD-IQ4_XS.gguf;
//   - an engine knob that changes the timed chain's destinations, turned off: INK_SB, INK_MULTI, INK_XL, INK_SB_MOE,
//     INK_XMX, INK_XMX_Q, INK_DEC, INK_PLANAR or INK_CTL_BATCH set to 0 (the chain reproduces the default engine).
// Exit codes:
//   0  exactness PASS and Tier-1 PASS
//   1  an exactness failure or any error
//   2  non-qualifying
//   3  exactness PASS, Tier-1 KILL (the speed gate missed)
//
// 1. Model, before anything goes on the card: inkling2, n_embd 2304, gate_rank 64, 12 loop layers, 3 passes (24
//    control applications); every one of the 144 loop_<attn|k|v|mlp>_<down|gain|forget> descriptors checked (F32, 2-D
//    shape, byte size, file extent, cert half_target, pair_check) and cert::inkling2::plan_groups must group them as
//    certify_half does. Each gain|forget pair is certified with cert::certify_group_f32_hi16 (both members or neither:
//    a pair that does not certify stops the bench, the engine would keep it FP32 / CtlRows<false>), each down product
//    on its own (K_F32H if it certifies, else FP32 K_RAW, as the engine).
// 2. Card layout = certify_half's: every member in its own FP32-sized slot (589,824 bytes), its halfwords in the first
//    half; repack_ctl64_home writes the packed copy into the second half: 0 extra bytes. Every slot is poisoned first,
//    then read back whole: all 96 x 73,728 packed words and the untouched first halves checked word by word.
// 3. Exactness: every 32-bit word of all four outputs strictly equal, NaN sign and payload included, in every data
//    set. The four: production CtlRows<true> via ctl_rows (CtlOp outputs); a verbatim copy of CtlRows<true> with the
//    op as a template parameter (IncRows: CtlOp outputs, which must equal the production kernel's, and the raw
//    gain / forget dot values); CTL64_ORIG and CTL64_PACK16 (CtlOp and dot values).
//    Cases:
//      - all 48 invocations in pass order (the 12 physical layers twice) x M = 1..8, for every data set;
//      - engine job shapes (control_multi: ldx 64; control(), MLP M = 1: ldx 0); the swa applications' shared cur
//        pointer; a shared-x variant (attention, real and edge data, M = 1..8);
//      - real z (the production down kernels on the bench's inputs) and crafted z / cur / msg: cancellation, +-0,
//        subnormals, signed-zero chunk sums, Inf and the card's default NaN, NaN payloads and sNaN.
//    Every case runs every arm twice, with every output allocation refilled with 0x7fc0beef and then 0x7fc0cafe.
//    Each arm must equal the reference of the same run, and the references must agree across the two runs. So no
//    unwritten word can pass, even where the expected value is a NaN.
//    Checks per case:
//      - z right after down(): every word outside the live M x 64 values still its original poison;
//      - red zones and unused token rows: the run's poison;
//      - the inputs unchanged after both runs.
//    The weights are checked after the exactness and the speed phases. The first differing words are printed with
//    the arm, case, module, token and row. FNV-1a/64 digests per arm cover every data set (FMA vs -DINK_NO_FMA
//    builds: compare the printed DIGEST lines across the two binaries' logs).
// 4. Speed (unprofiled wall clock, first submission to wait_and_throw): the live sequence of every invocation, down
//    product -> control output -> following RMS, all 48 invocations per step with the 12 layers' real weights
//    rotating, M = 1 and every DSpark width 2..8. The RMS writes the destinations the default engine writes:
//      - attention (engine.hpp:2479-2484): rms_norm_multi of the three outputs, plain, plus lane order (ainl) at
//        2..8 tokens;
//      - MLP (engine.hpp:3092-3108): ops::rms_norm. One token: lane order only (fxl), plus the three bf16 parts (xP)
//        on layers whose experts the XMX kernels read (an NVFP4 pair, or an XQ pair). 2..8 tokens: plain (fx) plus
//        lane order (fxls).
//    Reciprocal ABBA / BAAB rounds for CTL64_PACK16 and CTL64_ORIG against the incumbent, and an A/A control,
//    interleaved round by round. Preregistered Tier-1: CTL64_PACK16 gains >= 0.5 us per control invocation at M = 1
//    (>= 24 us per plain step) beyond the A/A |drift|, AND a positive weighted multi-row DSpark gain (widths 2..8
//    weighted 30, 18, 12, 5, 5, 5, 5 of the distribution [8, 30, 18, 12, 5, 5, 5, 5]).
#include "../../src/model.hpp"
#include "../../src/fused.hpp"
#include "../../src/ctl_out_pack64.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;
namespace c64 = ink::ctl64;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
constexpr int E = c64::ROWS, R = c64::COLS, SB = 8, NLOOP = 12, NINV = 48;
constexpr size_t G = 64; // red-zone floats on each side of every module region
constexpr int DSW[8] = {8, 30, 18, 12, 5, 5, 5, 5};
constexpr int DS_STEPS = 88, DS_EMITTED = 255; // the code256 trace: 255 tokens emitted over its 88 DSpark steps (not the 300 checked)
const char *const MODS[4] = {"attn", "k", "v", "mlp"};
const char *const MODEL_FILE = "Inkling-2-Mini-UD-IQ4_XS.gguf";
constexpr uint32_t P_IN = 0x7fa5a5a5u;                 // input red zones and unused rows (signalling pattern)
constexpr uint32_t P_SLOT = 0xa5a5a5a5u;               // weight slots before upload / repack
constexpr uint32_t POISON[2] = {0x7fc0beefu, 0x7fc0cafeu}; // every output allocation, run 0 / run 1 of each case
const char *const ARM_Y[4] = {"CtlRows<true>", "IncRows (verbatim copy)", "CTL64_ORIG", "CTL64_PACK16"};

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
void need(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("bench_ctl_out_pack64: " + what);
}
bool env_zero_or_unset(const char *name) {
    const char *v = std::getenv(name);
    return !v || std::strcmp(v, "0") == 0;
}
int env_int(const char *name, int def, int lo, int hi) {
    const char *s = std::getenv(name);
    if (!s || !*s) return def;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    need(end && *end == 0 && v >= lo && v <= hi, std::string(name) + " must be an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
    return (int)v;
}
double env_pos(const char *name, double def) {
    const char *s = std::getenv(name);
    if (!s || !*s) return def;
    char *end = nullptr;
    const double v = std::strtod(s, &end);
    need(end && *end == 0 && v > 0.0 && v < 1e6, std::string(name) + " must be a positive number");
    return v;
}
double median(std::vector<double> v) {
    need(!v.empty(), "median of no samples");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
double mean(const std::vector<double> &v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / v.size();
}
uint32_t fb(float x) { return std::bit_cast<uint32_t>(x); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }
struct Fnv {
    uint64_t h = 14695981039346656037ull;
    void add(uint32_t w) {
        for (int b = 0; b < 4; ++b) { h ^= (w >> (8 * b)) & 0xffu; h *= 1099511628211ull; }
    }
};
int nonqual(const std::string &why) {
    std::printf("NON-QUALIFYING: %s (nothing measured)\n", why.c_str());
    return 2;
}

} // namespace

// ---- multi.hpp CtlRows<true>::operator(), verbatim but for the op type (so the dot values can be read out) ----------
// (a named namespace: the kernel functor's type must be nameable for the SYCL integration header)
namespace ctl64_bench {
template <class Op> struct IncJob {
    const uint8_t *A, *B;
    size_t rb;
    int rows, cols;
    const float *x;
    Op op;
    int sg0;
    int ldx = 0;
};
template <class Op> struct IncJobs {
    IncJob<Op> j[4];
    int nj = 0, nsg = 0;
    int nt = 1;
};
template <class Op> struct IncRows {
    IncJobs<Op> m;
    void operator()(sycl::nd_item<1> it) const {
        const int s0 = (int)it.get_global_id(0);
        if (s0 >= m.nsg * m.nt) return;
        const int t = s0 / m.nsg, s = s0 - t * m.nsg;
        int k = 0;
        for (int i = 1; i < 4; ++i) if (i < m.nj && m.j[i].sg0 <= s) k = i;
        const IncJob<Op> &g = m.j[k];
        const int r = s - g.sg0, nc = g.cols / 32;
        const float *xt = g.x + (size_t)t * g.ldx;
        float va[SG], vb[SG];
        for (int l = 0; l < SG; ++l) { va[l] = 0.0f; vb[l] = 0.0f; }
        for (int c = 0; c < nc; ++c) {
            float xs[32];
            load_x32(xt + 32 * c, xs);
            for (int j = 0; j < 2; ++j) {
                float sm = 0.0f;
                using V = sycl::vec<uint32_t, 4>;
                const uint32_t *wr = (const uint32_t *)((j ? g.B : g.A) + (size_t)r * g.rb) + 16 * c;
                for (int q = 0; q < 4; ++q) {
                    const V v = *(const V *)(wr + 4 * q);
                    for (int k = 0; k < 4; ++k) {
                        sm = mac(sm, cert::f32_even_from_pair(v[k]), xs[8 * q + 2 * k]);
                        sm = mac(sm, cert::f32_odd_from_pair(v[k]), xs[8 * q + 2 * k + 1]);
                    }
                }
                if (j) vb[c % SG] += sm; else va[c % SG] += sm;
            }
        }
        for (int off = SG / 2; off > 0; off >>= 1) {
            float ta[SG], tb[SG];
            for (int l = 0; l < SG; ++l) { ta[l] = va[l] + va[l ^ off]; tb[l] = vb[l] + vb[l ^ off]; }
            for (int l = 0; l < SG; ++l) { va[l] = ta[l]; vb[l] = tb[l]; }
        }
        g.op(t, r, va[0], vb[0]);
    }
};
template <class Op> IncJobs<Op> inc_jobs(const CtlJobs &cj, const std::array<Op, 3> &ops) {
    IncJobs<Op> m;
    for (int j = 0; j < cj.nj; ++j) {
        const CJob &s = cj.j[j];
        m.j[j] = IncJob<Op>{s.A, s.B, s.rb, s.rows, s.cols, s.x, ops[j], s.sg0, s.ldx};
    }
    m.nj = cj.nj;
    m.nsg = cj.nsg;
    m.nt = cj.nt;
    return m;
}
template <class Op> sycl::event inc_rows(sycl::queue &q, const IncJobs<Op> &m) { // ctl_rows' launch shape
    const int ngr = (m.nsg * m.nt + 63) / 64;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)ngr * 64), sycl::range<1>(64)), IncRows<Op>{m});
}
} // namespace ctl64_bench
using ctl64_bench::inc_jobs;
using ctl64_bench::inc_rows;

namespace {

// ---- weights on the card --------------------------------------------------------------------------------------------
struct Member { // a gain or forget: certified halfwords in its own FP32-sized slot, the packed copy in the second half
    const Tensor *t = nullptr;
    uint8_t *slot = nullptr;
    std::vector<uint16_t> hi16;
    WView view() const { return WView{t, slot, (size_t)2 * R, K_F32H}; }
};
struct Down {
    const Tensor *t = nullptr;
    uint8_t *slot = nullptr;
    int kind = K_RAW;
    size_t rb = 0;
    std::vector<uint8_t> card; // the bytes uploaded (halfwords or FP32)
    WView view() const { return WView{t, slot, rb, kind}; }
};
struct LoopLayer {
    Member g[4], f[4];
    Down dn[4];
    const float *n_attn = nullptr, *n_q = nullptr, *n_k = nullptr, *n_v = nullptr, *n_ffn = nullptr;
};
std::vector<uint32_t> packed_ref(const std::vector<uint16_t> &h) { // host reference from the values (pack_index)
    std::vector<uint32_t> p(c64::PACK_WORDS);
    for (int r = 0; r < E; ++r)
        for (int w = 0; w < c64::WORDS; ++w)
            p[c64::pack_index(r, w)] = (uint32_t)h[(size_t)r * R + 2 * w] | ((uint32_t)h[(size_t)r * R + 2 * w + 1] << 16);
    return p;
}
// whole slot read back: first half = the uploaded halfwords, second half = the packed reference, word by word
size_t verify_slot(sycl::queue &q, const Member &m, const char *phase) {
    std::vector<uint32_t> back(c64::F32_BYTES / 4);
    drain(q.memcpy(back.data(), m.slot, c64::F32_BYTES));
    std::vector<uint32_t> first(c64::PACK_WORDS);
    std::memcpy(first.data(), m.hi16.data(), c64::HI16_BYTES);
    const std::vector<uint32_t> ref = packed_ref(m.hi16);
    for (size_t i = 0; i < c64::PACK_WORDS; ++i) {
        need(back[i] == first[i], std::string(phase) + ": " + m.t->name + " K_F32H word " + std::to_string(i) + " changed");
        need(back[c64::PACK_WORDS + i] == ref[i], std::string(phase) + ": " + m.t->name + " packed word " + std::to_string(i) +
                                                       " is not the repack of the rows");
    }
    return c64::PACK_WORDS;
}

// ---- module regions with red zones ------------------------------------------------------------------------------------
struct Regions { // nm module regions of per floats (rows of rl), G red-zone floats before, between and after
    float *raw = nullptr;
    size_t per = 0;
    int nm = 0, rl = E;
    size_t total() const { return G + (size_t)nm * (per + G); }
    float *mod(int j) const { return raw + G + (size_t)j * (per + G); }
};
Regions regions(Device &d, int nm, size_t per, int rl) {
    Regions r;
    r.nm = nm;
    r.per = per;
    r.rl = rl;
    r.raw = d.alloc<float>(r.total());
    return r;
}
void poison(sycl::queue &q, const Regions &r, uint32_t w) { drain(q.fill(reinterpret_cast<uint32_t *>(r.raw), w, r.total())); }
std::vector<uint32_t> read(sycl::queue &q, const Regions &r) {
    std::vector<uint32_t> v(r.total());
    drain(q.memcpy(v.data(), r.raw, r.total() * 4));
    return v;
}
// live words: module j's first `live` floats, j < nm_live
bool is_live(const Regions &r, size_t i, int nm_live, size_t live) {
    if (i < G) return false;
    const size_t k = (i - G) / (r.per + G), o = (i - G) % (r.per + G);
    return (int)k < nm_live && o < live;
}

struct Tally {
    size_t diff = 0, nan_both = 0, guard = 0, values = 0, cases = 0;
};
// the first faults, printed as they are found (at most MAX_REPORT lines), and the very first for the RESULT line
constexpr int MAX_REPORT = 24;
int n_reported = 0;
std::string first_fault;
std::string where(const Regions &r, size_t i) {
    char s[96];
    if (i < G) std::snprintf(s, sizeof s, "leading red zone word %zu", i);
    else {
        const size_t k = (i - G) / (r.per + G), o = (i - G) % (r.per + G);
        if (o >= r.per) std::snprintf(s, sizeof s, "red zone after module %zu word %zu", k, o - r.per);
        else std::snprintf(s, sizeof s, "module %zu token %zu %s %zu", k, o / (size_t)r.rl, r.rl == E ? "row" : "column", o % (size_t)r.rl);
    }
    return s;
}
void report(const char *kind, const std::string &what, const Regions &r, size_t i, uint32_t want, uint32_t got) {
    char s[64];
    std::snprintf(s, sizeof s, ": want %08x got %08x", want, got);
    const std::string line = std::string(kind) + " " + what + ", " + where(r, i) + s;
    if (first_fault.empty()) first_fault = line;
    if (n_reported++ < MAX_REPORT) std::printf("    %s\n", line.c_str());
}
// arm b against reference a on the live words, strictly: every unequal 32-bit word is a difference, NaN sign and
// payload included (nan_both: how many of them are NaN vs NaN; they fail like the rest)
void compare(const Regions &r, int nm, size_t live, const std::vector<uint32_t> &a, const std::vector<uint32_t> &b, Tally &t,
             const std::string &what) {
    for (size_t i = 0; i < r.total(); ++i) {
        if (!is_live(r, i, nm, live)) continue;
        ++t.values;
        if (a[i] == b[i]) continue;
        ++t.diff;
        t.nan_both += std::isnan(bf(a[i])) && std::isnan(bf(b[i]));
        report("DIFF", what, r, i, a[i], b[i]);
    }
}
// every word of v outside the live words (red zones, unused token rows, unused modules) still the poison
void guards(const Regions &r, int nm, size_t live, const std::vector<uint32_t> &v, uint32_t poison, Tally &t, const std::string &what) {
    for (size_t i = 0; i < r.total(); ++i)
        if (!is_live(r, i, nm, live) && v[i] != poison) {
            ++t.guard;
            report("GUARD", what, r, i, poison, v[i]);
        }
}
std::string hex32(uint32_t w) {
    char s[16];
    std::snprintf(s, sizeof s, "%08x", w);
    return s;
}
// the engine's knobs that change the timed chain (all on by default; the engine reads "set and atoi == 0" as off)
bool engine_knob_off(const char *name) {
    const char *v = std::getenv(name);
    return v && std::atoi(v) == 0;
}
// engine.hpp:3094-3096 (xp1): one-token MLP norms also write the three bf16 parts when the layer's experts run on the
// XMX kernels at the engine defaults: an NVFP4 gate|up and down pair (planarize: K_NVFP4P), or a pair the XQ layout
// takes (engine.hpp:945-950: gate|up Q5_K / Q4_K / IQ4_XS with ne0 % 256 == 0, down Q5_0 / IQ4_NL; K_XQ)
bool xmx_parts_layer(const Tensor &gu, const Tensor &dn) {
    if (gu.type == G_NVFP4 && dn.type == G_NVFP4) return true;
    const bool gu_xq = (gu.type == G_Q5_K || gu.type == G_Q4_K || gu.type == G_IQ4_XS) && gu.ne[0] % 256 == 0;
    const bool dn_xq = dn.type == G_Q5_0 || dn.type == G_IQ4_NL;
    return gu_xq && dn_xq;
}

// ---- the 48 invocations of a step ------------------------------------------------------------------------------------
struct Inv {
    int il, phys, pass;
    bool attn, swa;
};
std::vector<Inv> invocations(const HParams &hp) {
    std::vector<Inv> v;
    const int L = hp.loop_len();
    for (int il = hp.core_start + L; il < hp.core_start + hp.passes * L; ++il) {
        const int ip = hp.phys(il);
        v.push_back({il, ip, hp.pass(il), true, (bool)hp.swa[il]});
        v.push_back({il, ip, hp.pass(il), false, (bool)hp.swa[il]});
    }
    return v;
}

enum Data { X_REAL, X_CANCEL, X_ZERO, X_SUBNORMAL, X_NEGZERO, X_EDGE, X_PAYLOAD, X_COUNT };
const char *const DATA_NAME[X_COUNT] = {"real z (production down kernels)", "cancellation", "+-0", "subnormals",
                                        "signed-zero chunk sums", "Inf + default NaN", "NaN payloads + sNaN"};
struct Gen {
    std::mt19937 rng;
    uint32_t dnan;
    float normal(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }
    uint32_t u32() { return (uint32_t)rng(); }
    float pick(const std::vector<uint32_t> &pool) { return bf(pool[u32() % pool.size()]); }
    std::vector<uint32_t> edge_pool(bool payload) const {
        std::vector<uint32_t> p = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
                                   0x80800000u, 0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, dnan};
        if (payload) p.insert(p.end(), {0x7FC00001u, 0xFFC12345u, 0x7FA00001u, 0xFF800001u, 0x7FFFFFFFu});
        return p;
    }
    float z(int data) {
        switch (data) {
        case X_CANCEL: return (u32() % 64 < 48) ? (u32() & 1 ? 1.0f : -1.0f) * std::ldexp(1.0f, 60 + (int)(u32() % 8)) + normal(1.0f)
                                                 : normal(1e-3f);
        case X_ZERO: return u32() & 1 ? -0.0f : 0.0f;
        case X_SUBNORMAL: return u32() % 4 ? bf((u32() & 0x80000000u) | (1u + u32() % 0x7FFFFFu)) : normal(1e-30f);
        case X_NEGZERO: return -bf(1u + u32() % 4);
        case X_EDGE: return u32() % 5 ? normal(1.0f) : pick(edge_pool(false));
        case X_PAYLOAD: return u32() % 5 ? normal(1.0f) : pick(edge_pool(true));
        default: return normal(1.0f);
        }
    }
    float act(int data) {
        switch (data) {
        case X_ZERO: return u32() % 3 ? normal(1.0f) : (u32() & 1 ? -0.0f : 0.0f);
        case X_SUBNORMAL: return u32() % 3 ? normal(1.0f) : bf((u32() & 0x80000000u) | (1u + u32() % 0x7FFFFFu));
        case X_EDGE: return u32() % 9 ? normal(1.0f) : pick(edge_pool(false));
        case X_PAYLOAD: return u32() % 9 ? normal(1.0f) : pick(edge_pool(true));
        default: return normal(1.0f);
        }
    }
};

// the engine's down product of one invocation (control_multi: gemv_multi / gemv_multi_m; control(), MLP M = 1: mm ->
// gemv_split) from h (module j at h + j * SB * 2E, token stride 2E) into z (module j at zmod(j), token stride R)
template <class ZM> sycl::event down(sycl::queue &q, const LoopLayer &L, const Inv &iv, int M, const float *h, ZM zmod) {
    if (!iv.attn && M == 1) {
        SplitJobs sj;
        split_add(sj, L.dn[3].view(), h, zmod(0));
        return gemv_split(q, sj);
    }
    MultiJobs mj;
    const int nm = iv.attn ? 3 : 1;
    for (int j = 0; j < nm; ++j) multi_add(mj, L.dn[iv.attn ? j : 3].view(), h + (size_t)j * SB * 2 * E, zmod(j), 1, 2 * E, R);
    return M == 1 ? gemv_multi(q, mj, 2) : gemv_multi_m(q, mj, M, false, 2);
}
// control_multi / control()'s job list: ctl_add per module, ldx R (control_multi) or 0 (control(), MLP M = 1)
CtlJobs engine_jobs(const LoopLayer &L, const Inv &iv, int M, const float *const *x, const float *const *cur, const float *const *msg,
                    float *const *y) {
    CtlJobs cj;
    const int nm = iv.attn ? 3 : 1;
    for (int j = 0; j < nm; ++j) {
        const int k = iv.attn ? j : 3;
        need(ctl_join_ok(cj, L.g[k].view(), L.f[k].view()), "gain|forget pair rejected by ctl_join_ok");
        ctl_add(cj, L.g[k].view(), L.f[k].view(), x[j], CtlOp{cur[j], msg[j], y[j], E});
        cj.j[j].ldx = (iv.attn || M > 1) ? R : 0;
    }
    cj.nt = M;
    need(ctl_rows_ok(cj), "ctl_rows_ok");
    return cj;
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) {
        std::printf("bench_ctl_out_pack64 build: %s\n", BUILD_MODE);
        return 0;
    }
    // ---- qualification -------------------------------------------------------------------------------------------
    const char *model = nullptr;
    int card = env_zero_or_unset("BENCH_CARD") ? 0 : -1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--synthetic") == 0) return nonqual("--synthetic: the Tier-1 screen runs on the real model only");
        if (std::strcmp(argv[i], "--card") == 0 && i + 1 < argc) {
            if (std::strcmp(argv[++i], "0") != 0) card = -1;
            continue;
        }
        if (argv[i][0] == '-' || model) {
            std::fprintf(stderr, "usage: bench_ctl_out_pack64 <%s> [--card 0] | --mode\n", MODEL_FILE);
            return 2;
        }
        model = argv[i];
    }
    if (!model) {
        std::fprintf(stderr, "usage: bench_ctl_out_pack64 <%s> [--card 0] | --mode\n", MODEL_FILE);
        return 2;
    }
    if (!env_zero_or_unset("BENCH_PROF")) return nonqual("BENCH_PROF is set: the gate is unprofiled wall clock");
    if (!env_zero_or_unset("INK_PROF")) return nonqual("INK_PROF is set: profiling queues change every launch's cost");
    if (card != 0) return nonqual("card 0 only (--card / BENCH_CARD)");
    if (!env_zero_or_unset("ZE_AFFINITY_MASK")) return nonqual("ZE_AFFINITY_MASK remaps card 0");
    if (const char *s = std::getenv("ONEAPI_DEVICE_SELECTOR"); s && std::strcmp(s, "level_zero:0") != 0)
        return nonqual("ONEAPI_DEVICE_SELECTOR remaps card 0");
    for (const char *k : {"INK_SB", "INK_MULTI", "INK_XL", "INK_SB_MOE", "INK_XMX", "INK_XMX_Q", "INK_DEC", "INK_PLANAR", "INK_CTL_BATCH"})
        if (engine_knob_off(k))
            return nonqual(std::string(k) + "=0: the timed chain reproduces the default engine's control and RMS destinations");
    {
        const std::string p = model, base = p.substr(p.find_last_of('/') == std::string::npos ? 0 : p.find_last_of('/') + 1);
        if (base != MODEL_FILE) return nonqual(std::string("model file ") + base + " is not " + MODEL_FILE);
    }
    try {
        const int rounds = env_int("BENCH_ROUNDS", 8, 8, 1000), steps = env_int("BENCH_STEPS", 20, 1, 10000);
        const int wg = env_int("BENCH_CTL64_WG", c64::WG_DEFAULT, 16, 1024);
        need(rounds % 2 == 0, "BENCH_ROUNDS must be even (ABBA / BAAB pairs)");
        need(wg % 16 == 0 && E % wg == 0, "BENCH_CTL64_WG must be a multiple of 16 dividing 2304");
        double wsum = 0.0;
        for (int m = 1; m <= 8; ++m) wsum += DSW[m - 1];
        need((int)wsum == DS_STEPS, "the DSpark width distribution must hold the trace's 88 steps");
        // emitted tokens per DSpark step: the trace's 255 emitted / 88 steps (not the 300 checked positions / 88)
        const double emit = env_pos("BENCH_DSPARK_EMIT", (double)DS_EMITTED / DS_STEPS);

        // ---- 1. the model's descriptors, before anything is uploaded ----------------------------------------------
        GGUF gf(model);
        need(half_arch(gf), "not an inkling2 GGUF");
        HParams hp;
        hp.load(gf);
        need(hp.n_embd == E && hp.gate_rank == R, "n_embd 2304 and loop.gate_rank 64 expected");
        need(hp.loop_len() == NLOOP && hp.passes == 3, "12 loop layers and 3 passes expected (24 control applications)");
        const std::vector<Inv> inv = invocations(hp);
        need((int)inv.size() == NINV, "48 control invocations per step expected");
        const uint64_t data_bytes = gf.file_size - gf.data_off;
        auto f32_2d = [&](const std::string &name, int64_t ne0, int64_t ne1) {
            const Tensor *t = gf.find(name);
            need(t != nullptr, "missing " + name);
            need(t->type == G_F32, name + " is not F32");
            need(t->n_dims == 2 && t->ne.size() == 4 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 && t->ne[3] == 1,
                 name + " has shape [" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]) + "], expected [" +
                     std::to_string(ne0) + "," + std::to_string(ne1) + "]");
            need(t->bytes == (uint64_t)ne0 * ne1 * 4 && t->row_bytes() == (uint64_t)ne0 * 4, name + " byte size");
            need(t->off <= data_bytes && t->bytes <= data_bytes - t->off, name + " extends past the file");
            need(half_target(*t), name + " is not a cert half_target");
            return t;
        };
        auto f32_vec = [&](const std::string &name) -> const Tensor * {
            const Tensor *t = gf.find(name);
            if (!t) return nullptr;
            need(t->type == G_F32 && t->ne[0] == E && t->nel() == E && t->bytes == (uint64_t)E * 4, name + " is not F32 [2304]");
            need(t->off <= data_bytes && t->bytes <= data_bytes - t->off, name + " extends past the file");
            return t;
        };
        std::vector<LoopLayer> L(NLOOP);
        struct NormT { const Tensor *a, *q, *k, *v, *ffn; };
        std::vector<NormT> nt(NLOOP);
        std::array<bool, NLOOP> xparts{}; // the one-token MLP norm also writes the bf16 parts (engine xp1)
        for (int i = 0; i < NLOOP; ++i) {
            const int ip = hp.core_start + i;
            auto n = [&](const std::string &s) { return "blk." + std::to_string(ip) + "." + s; };
            for (int m = 0; m < 4; ++m) {
                const std::string base = std::string("loop_") + MODS[m];
                L[i].dn[m].t = f32_2d(n(base + "_down.weight"), 2 * E, R);
                L[i].g[m].t = f32_2d(n(base + "_gain.weight"), R, E);
                L[i].f[m].t = f32_2d(n(base + "_forget.weight"), R, E);
                const Tensor &tg = *L[i].g[m].t, &tf = *L[i].f[m].t;
                const std::string why = cert::inkling2::pair_check(tg.type == G_F32, tg.ne.data(), tg.ne.size(), tg.bytes, tf.type == G_F32, tf.ne.data(),
                                                                   tf.ne.size(), tf.bytes, hp.gate_rank, hp.n_embd);
                need(why.empty(), tg.name + " / " + tf.name + ": " + why);
            }
            nt[i] = NormT{f32_vec(n("attn_norm.weight")), f32_vec(n("attn_q_inp_norm.weight")), f32_vec(n("attn_k_inp_norm.weight")),
                          f32_vec(n("attn_v_inp_norm.weight")), f32_vec(n("ffn_norm.weight"))};
            need(nt[i].ffn != nullptr, n("ffn_norm.weight") + " missing");
            const Tensor *gu = gf.find(n("ffn_gate_up_exps.weight")), *dx = gf.find(n("ffn_down_exps.weight"));
            need(gu && dx, n("ffn_gate_up_exps.weight") + " / ffn_down_exps.weight missing (the MLP norm's destinations follow them)");
            xparts[i] = xmx_parts_layer(*gu, *dx);
        }
        for (const Inv &iv : inv) { // the following RMS of every attention application: attn_norm (swa) or q/k/v_inp_norm
            const NormT &w = nt[iv.phys - hp.core_start];
            need(iv.swa ? w.a != nullptr : (w.q && w.k && w.v),
                 "application " + std::to_string(iv.il) + ": the norm weights after its attention control are missing");
        }
        { // certify_half's planner groups these tensors the same way: each pair one group, each down product its own
            std::vector<cert::inkling2::TDesc> descs;
            for (auto &t : gf.tensors) descs.push_back(half_desc(t));
            const auto groups = cert::inkling2::plan_groups(descs, hp.gate_rank, hp.n_embd);
            size_t pairs = 0, downs = 0;
            for (const auto &ix : groups) {
                std::vector<std::string> names;
                for (size_t k : ix) names.push_back(gf.tensors[k].name);
                for (int i = 0; i < NLOOP; ++i)
                    for (int m = 0; m < 4; ++m) {
                        if (names.size() == 2 && names[0] == L[i].g[m].t->name && names[1] == L[i].f[m].t->name) ++pairs;
                        if (names.size() == 1 && names[0] == L[i].dn[m].t->name) ++downs;
                    }
            }
            need(pairs == 4 * NLOOP && downs == 4 * NLOOP, "cert plan_groups does not hold the 48 pairs and 48 down products");
        }
        std::printf("MODEL %s: 12 loop layers (%d..%d) x 4 modules, 144 loop tensors validated before upload; build=%s\n", model,
                    hp.core_start, hp.core_end - 1, BUILD_MODE);

        // host bytes and certificates (still nothing on the card)
        auto file_f32 = [&](const Tensor *t) {
            std::vector<uint32_t> v((size_t)t->nel());
            gf.read_at(v.data(), t->bytes, gf.data_off + t->off);
            return v;
        };
        size_t n_downs_h = 0;
        for (int i = 0; i < NLOOP; ++i)
            for (int m = 0; m < 4; ++m) {
                Member &g = L[i].g[m], &f = L[i].f[m];
                const std::vector<uint32_t> sg = file_f32(g.t), sf = file_f32(f.t);
                const size_t n = sg.size();
                g.hi16.resize(n);
                f.hi16.resize(n);
                const std::vector<cert::Certificate> cr = cert::certify_group_f32_hi16(
                    {g.t->name, f.t->name}, {sg.data(), sf.data()}, {n, n}, {g.hi16.data(), f.hi16.data()}, {n, n});
                need(cr.size() == 2 && cr[0].layout == cert::Layout::F32_HI16 && cr[1].layout == cert::Layout::F32_HI16,
                     g.t->name + " / " + f.t->name + " do not certify as F32_HI16 (the engine keeps them FP32: not this kernel)");
                Down &dn = L[i].dn[m];
                const std::vector<uint32_t> sd = file_f32(dn.t);
                std::vector<uint16_t> hd(sd.size());
                const std::vector<cert::Certificate> cd =
                    cert::certify_group_f32_hi16({dn.t->name}, {sd.data()}, {sd.size()}, {hd.data()}, {hd.size()});
                if (cd.size() == 1 && cd[0].layout == cert::Layout::F32_HI16) {
                    dn.kind = K_F32H;
                    dn.rb = (size_t)2 * dn.t->ne[0];
                    dn.card.resize(hd.size() * 2);
                    std::memcpy(dn.card.data(), hd.data(), dn.card.size());
                    ++n_downs_h;
                } else {
                    dn.kind = K_RAW;
                    dn.rb = dn.t->row_bytes();
                    dn.card.resize(sd.size() * 4);
                    std::memcpy(dn.card.data(), sd.data(), dn.card.size());
                }
            }
        std::printf("CERT 48 gain|forget pairs F32_HI16 (certify_group_f32_hi16); down products: %zu K_F32H, %zu FP32\n", n_downs_h,
                    (size_t)4 * NLOOP - n_downs_h);

        // ---- 2. the card: certify_half's slots, the packed copies in their second halves ----------------------------
        Device d(0);
        d.q = sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}});
        std::printf("DEVICE card 0: %s pci=%s\n", d.name().c_str(), d.pci.c_str());
        const size_t mem0 = d.allocated;
        for (int i = 0; i < NLOOP; ++i)
            for (int m = 0; m < 4; ++m) {
                for (Member *mb : {&L[i].g[m], &L[i].f[m]}) {
                    mb->slot = d.alloc<uint8_t>(c64::F32_BYTES); // the tensor's own FP32 slot, as Weights::upload gives it
                    need(reinterpret_cast<uintptr_t>(mb->slot) % 64 == 0, "slot not 64-byte aligned");
                    drain(d.q.fill(reinterpret_cast<uint32_t *>(mb->slot), P_SLOT, c64::F32_BYTES / 4));
                    drain(d.q.memcpy(mb->slot, mb->hi16.data(), c64::HI16_BYTES));
                    drain(c64::repack_ctl64_home(d.q, mb->slot, c64::F32_BYTES));
                }
                Down &dn = L[i].dn[m];
                dn.slot = d.alloc<uint8_t>(dn.t->bytes);
                drain(d.q.memcpy(dn.slot, dn.card.data(), dn.card.size()));
            }
        const size_t weight_bytes = d.allocated - mem0;
        size_t words = 0;
        for (int i = 0; i < NLOOP; ++i)
            for (int m = 0; m < 4; ++m) words += verify_slot(d.q, L[i].g[m], "repack") + verify_slot(d.q, L[i].f[m], "repack");
        std::printf("REPACK %zu packed words verified one by one (96 slots), K_F32H halves untouched; weights %.3f MB on the card "
                    "= the FP32 slots certify_half uses; extra VRAM for the packed copies: 0 bytes\n",
                    words, weight_bytes / 1e6);
        need(weight_bytes == (size_t)NLOOP * 4 * (2 * c64::F32_BYTES + (size_t)2 * E * R * 4), "weight slot accounting");
        for (int i = 0; i < NLOOP; ++i) { // the following RMS norms' weights
            auto up = [&](const Tensor *t) -> const float * {
                if (!t) return nullptr;
                std::vector<float> v(E);
                gf.read_at(v.data(), t->bytes, gf.data_off + t->off);
                float *p = d.alloc<float>(E);
                drain(d.q.memcpy(p, v.data(), (size_t)E * 4));
                return p;
            };
            L[i].n_attn = up(nt[i].a); L[i].n_q = up(nt[i].q); L[i].n_k = up(nt[i].k); L[i].n_v = up(nt[i].v); L[i].n_ffn = up(nt[i].ffn);
        }
        uint32_t dnan = 0;
        {
            float *nb = d.alloc<float>(4);
            const float hb[4] = {INFINITY, INFINITY, 0.0f, 0.0f};
            drain(d.q.memcpy(nb, hb, sizeof hb));
            drain(d.q.single_task([=]() { nb[2] = nb[0] - nb[1]; }));
            float back[4];
            drain(d.q.memcpy(back, nb, sizeof back));
            dnan = fb(back[2]);
            need(std::isnan(back[2]), "Inf - Inf on the card is not a NaN");
        }
        std::printf("card default NaN (Inf - Inf): %08x\n", dnan);
        auto layer = [&](const Inv &iv) -> const LoopLayer & { return L[iv.phys - hp.core_start]; };

        // ---- 3. exactness -------------------------------------------------------------------------------------------
        float *h3 = d.alloc<float>((size_t)3 * SB * 2 * E);
        Regions zr = regions(d, 3, (size_t)SB * R, R), cr = regions(d, 3, (size_t)SB * E, E), mr = regions(d, 3, (size_t)SB * E, E);
        std::array<Regions, 4> yr;
        std::array<Regions, 3> gr, fr;
        for (auto &r : yr) r = regions(d, 3, (size_t)SB * E, E);
        for (auto &r : gr) r = regions(d, 3, (size_t)SB * E, E);
        for (auto &r : fr) r = regions(d, 3, (size_t)SB * E, E);
        std::array<Fnv, 4> dig_y;
        std::array<Fnv, 3> dig_g, dig_f;
        std::array<Tally, X_COUNT> tally{};
        Gen gen{std::mt19937(0x16c7064u), dnan};
        auto run_case = [&](const Inv &iv, int M, int data, bool share_x) {
            const LoopLayer &LL = layer(iv);
            const int nm = iv.attn ? 3 : 1;
            const bool share_cur = iv.attn && iv.swa; // the engine's in[0] = in[1] = in[2] on sliding-window layers
            Tally &t = tally[data];
            ++t.cases;
            // inputs (red zones and the unused token rows poisoned)
            std::vector<uint32_t> hz(zr.total(), P_IN), hc(cr.total(), P_IN), hm(mr.total(), P_IN);
            for (int j = 0; j < nm; ++j)
                for (int i = 0; i < M * E; ++i) {
                    hc[G + (size_t)j * (cr.per + G) + i] = fb(gen.act(data));
                    hm[G + (size_t)j * (mr.per + G) + i] = fb(gen.act(data));
                }
            drain(d.q.memcpy(cr.raw, hc.data(), hc.size() * 4));
            drain(d.q.memcpy(mr.raw, hm.data(), hm.size() * 4));
            drain(d.q.memcpy(zr.raw, hz.data(), hz.size() * 4));
            if (data == X_REAL) {
                std::vector<float> hh((size_t)3 * SB * 2 * E, 0.0f);
                for (int j = 0; j < nm; ++j)
                    for (int i = 0; i < M * 2 * E; ++i) hh[(size_t)j * SB * 2 * E + i] = gen.normal(1.0f);
                drain(d.q.memcpy(h3, hh.data(), hh.size() * 4));
                drain(down(d.q, LL, iv, M, h3, [&](int j) { return zr.mod(j); }));
            } else {
                for (int j = 0; j < nm; ++j)
                    for (int i = 0; i < M * R; ++i) hz[G + (size_t)j * (zr.per + G) + i] = fb(gen.z(data));
                drain(d.q.memcpy(zr.raw, hz.data(), hz.size() * 4));
            }
            const std::string tag = std::string(DATA_NAME[data]) + (share_x ? " shared-x" : "") + " app " + std::to_string(iv.il) +
                                    (iv.attn ? " attn" : " mlp") + " M=" + std::to_string(M);
            // z right after its producer, against the ORIGINAL poison: real z, down() wrote exactly the live M x 64 values
            // of each module; crafted z, exactly the uploaded words
            const std::vector<uint32_t> in_z = read(d.q, zr);
            for (size_t i = 0; i < in_z.size(); ++i) {
                const bool lv = is_live(zr, i, nm, (size_t)M * R);
                if (data == X_REAL ? (!lv && in_z[i] != P_IN) : in_z[i] != hz[i]) {
                    ++t.guard;
                    report("GUARD", "z after down() " + tag, zr, i, data == X_REAL ? P_IN : hz[i], in_z[i]);
                }
            }
            const float *x[3], *cur[3], *msg[3];
            for (int j = 0; j < 3; ++j) {
                x[j] = zr.mod(share_x ? 0 : j);
                cur[j] = cr.mod(share_cur ? 0 : j);
                msg[j] = mr.mod(j);
            }
            std::array<CtlJobs, 4> cj;
            for (int a = 0; a < 4; ++a) {
                float *y[3] = {yr[a].mod(0), yr[a].mod(1), yr[a].mod(2)};
                cj[a] = engine_jobs(LL, iv, M, x, cur, msg, y);
            }
            auto dot_ops = [&](int a) {
                std::array<c64::DotOp, 3> o{};
                for (int j = 0; j < 3; ++j) o[j] = c64::DotOp{gr[a].mod(j), fr[a].mod(j), E};
                return o;
            };
            auto dot_jobs = [&](const c64::JobsT<CtlOp> &jc, int a) {
                c64::JobsT<c64::DotOp> jd;
                jd.nm = jc.nm; jd.nt = jc.nt; jd.wg = jc.wg;
                const auto o = dot_ops(a);
                for (int j = 0; j < jc.nm; ++j) jd.m[j] = c64::ModT<c64::DotOp>{jc.m[j].g, jc.m[j].f, jc.m[j].x, jc.m[j].ldx, o[j]};
                return jd;
            };
            // arm 0: production; arm 1: the verbatim copy (CtlOp and dots); arms 2, 3: ORIG and PACK16 (CtlOp and dots).
            // Two runs, every output allocation poisoned with POISON[run]: each arm against the same run's reference, and
            // the references (production y, IncRows dots) against themselves across the runs
            const size_t live = (size_t)M * E;
            std::array<std::vector<uint32_t>, 4> y0;
            std::array<std::vector<uint32_t>, 3> g0, f0;
            for (int run = 0; run < 2; ++run) {
                const uint32_t pz = POISON[run];
                for (auto &r : yr) poison(d.q, r, pz);
                for (int a = 0; a < 3; ++a) { poison(d.q, gr[a], pz); poison(d.q, fr[a], pz); }
                ctl_rows(d.q, cj[0]);
                {
                    std::array<CtlOp, 3> ops{};
                    for (int j = 0; j < cj[1].nj; ++j) ops[j] = cj[1].j[j].op;
                    inc_rows(d.q, inc_jobs(cj[1], ops));
                    inc_rows(d.q, inc_jobs(cj[1], dot_ops(0)));
                }
                for (int a = 2; a < 4; ++a) {
                    const int arm = a == 2 ? c64::CTL64_ORIG : c64::CTL64_PACK16;
                    const c64::JobsT<CtlOp> jc = c64::from_ctl_jobs(cj[a], wg);
                    c64::run(d.q, c64::make_plan(jc, arm));
                    c64::run(d.q, c64::make_plan(dot_jobs(jc, a - 1), arm));
                }
                drain(d.q);
                const std::string rt = " " + tag + " (run " + std::to_string(run) + ", poison " + hex32(pz) + ")";
                std::array<std::vector<uint32_t>, 4> y;
                for (int a = 0; a < 4; ++a) {
                    y[a] = read(d.q, yr[a]);
                    guards(yr[a], nm, live, y[a], pz, t, std::string("y ") + ARM_Y[a] + rt);
                }
                std::array<std::vector<uint32_t>, 3> g, f;
                for (int a = 0; a < 3; ++a) {
                    g[a] = read(d.q, gr[a]);
                    f[a] = read(d.q, fr[a]);
                    guards(gr[a], nm, live, g[a], pz, t, std::string("gain dot ") + ARM_Y[a + 1] + rt);
                    guards(fr[a], nm, live, f[a], pz, t, std::string("forget dot ") + ARM_Y[a + 1] + rt);
                }
                for (int a = 1; a < 4; ++a) compare(yr[a], nm, live, y[0], y[a], t, std::string("y ") + ARM_Y[a] + " vs " + ARM_Y[0] + rt);
                for (int a = 1; a < 3; ++a) {
                    compare(gr[a], nm, live, g[0], g[a], t, std::string("gain dot ") + ARM_Y[a + 1] + " vs " + ARM_Y[1] + rt);
                    compare(fr[a], nm, live, f[0], f[a], t, std::string("forget dot ") + ARM_Y[a + 1] + " vs " + ARM_Y[1] + rt);
                }
                if (run == 0) {
                    y0 = std::move(y);
                    g0 = std::move(g);
                    f0 = std::move(f);
                } else { // the references wrote every live word: the same words under both poisons
                    compare(yr[0], nm, live, y0[0], y[0], t, std::string("y ") + ARM_Y[0] + " run 0 vs run 1 " + tag);
                    compare(gr[0], nm, live, g0[0], g[0], t, std::string("gain dot ") + ARM_Y[1] + " run 0 vs run 1 " + tag);
                    compare(fr[0], nm, live, f0[0], f[0], t, std::string("forget dot ") + ARM_Y[1] + " run 0 vs run 1 " + tag);
                }
            }
            // the inputs were only read: z as it was after down(), cur and msg as uploaded
            need(read(d.q, zr) == in_z && read(d.q, cr) == hc && read(d.q, mr) == hm, "an arm wrote its inputs: " + tag);
            // digests over every data set (run 0's words; run 1's are equal or the case failed)
            for (size_t i = 0; i < yr[0].total(); ++i)
                if (is_live(yr[0], i, nm, live)) {
                    for (int a = 0; a < 4; ++a) dig_y[a].add(y0[a][i]);
                    for (int a = 0; a < 3; ++a) { dig_g[a].add(g0[a][i]); dig_f[a].add(f0[a][i]); }
                }
        };
        const double tx0 = now_s();
        for (const Inv &iv : inv)
            for (int M = 1; M <= SB; ++M) run_case(iv, M, X_REAL, false);
        for (int data = X_CANCEL; data < X_COUNT; ++data)
            for (const Inv &iv : inv)
                for (int M = 1; M <= SB; ++M) run_case(iv, M, data, false);
        for (int data : {(int)X_REAL, (int)X_EDGE})
            for (const Inv &iv : inv)
                if (iv.attn)
                    for (int M = 1; M <= SB; ++M) run_case(iv, M, data, true);
        size_t ndiff = 0, nan_both = 0, guard = 0, cases = 0, values = 0;
        for (int data = 0; data < X_COUNT; ++data) {
            const Tally &t = tally[data];
            std::printf("EXACT %-34s cases=%5zu values=%10zu diff=%zu (NaN vs NaN %zu) guard=%zu %s\n", DATA_NAME[data], t.cases, t.values,
                        t.diff, t.nan_both, t.guard, t.diff || t.guard ? "FAIL" : "PASS");
            ndiff += t.diff; nan_both += t.nan_both; guard += t.guard; cases += t.cases; values += t.values;
        }
        for (int a = 0; a < 4; ++a)
            std::printf("DIGEST build=%s all data sets y %-24s fnv1a64=%016llx\n", BUILD_MODE, ARM_Y[a], (unsigned long long)dig_y[a].h);
        for (int a = 0; a < 3; ++a)
            std::printf("DIGEST build=%s all data sets dots %-21s fnv1a64=%016llx / %016llx\n", BUILD_MODE, ARM_Y[a + 1],
                        (unsigned long long)dig_g[a].h, (unsigned long long)dig_f[a].h);
        size_t wv = 0;
        for (int i = 0; i < NLOOP; ++i)
            for (int m = 0; m < 4; ++m) wv += verify_slot(d.q, L[i].g[m], "after exactness") + verify_slot(d.q, L[i].f[m], "after exactness");
        const bool exact = ndiff == 0 && guard == 0;
        std::printf("RESULT EXACTNESS %s: %zu cases x 2 poisons, %zu compared 32-bit words (strict, every data set), %zu differ "
                    "(%zu of them NaN vs NaN), %zu guard faults; weights intact (%zu packed words); %.1f s\n",
                    exact ? "PASS" : "FAIL", cases, values, ndiff, nan_both, guard, wv, now_s() - tx0);
        if (!exact) {
            std::printf("RESULT first fault: %s\n", first_fault.c_str());
            return 1;
        }

        // ---- 4. speed ------------------------------------------------------------------------------------------------
        float *th3 = d.alloc<float>((size_t)3 * SB * 2 * E), *tz3 = d.alloc<float>((size_t)3 * SB * R);
        float *tcur = d.alloc<float>((size_t)3 * SB * E), *tmsg = d.alloc<float>((size_t)3 * SB * E);
        float *tout = d.alloc<float>((size_t)3 * SB * E), *trms = d.alloc<float>((size_t)3 * SB * E);
        float *mh = d.alloc<float>((size_t)SB * 2 * E), *mz = d.alloc<float>((size_t)SB * R), *mcur = d.alloc<float>((size_t)SB * E);
        float *mmsg = d.alloc<float>((size_t)SB * E), *my = d.alloc<float>((size_t)SB * E), *mrms = d.alloc<float>((size_t)SB * E);
        // the following norms' other destinations, as the engine allocates them (engine.hpp:1002, 1014-1015, 854)
        const size_t xlf = xlane_floats(E), sbs = (size_t)SB * xlf;
        float *tainl = d.alloc<float>(3 * sbs);           // ainl: the attention norms' outputs in lane order (2-8 tokens)
        float *mfxl = d.alloc<float>(xlf);                // fxl: the one-token MLP norm's output, lane order only
        float *mfxls = d.alloc<float>(sbs);               // fxls: the 2-8-token MLP norm's lane-order copy
        uint16_t *mxp = d.alloc<uint16_t>((size_t)3 * E); // xP: the one-token MLP norm's three bf16 parts (XMX expert layers)
        {
            std::vector<float> h((size_t)3 * SB * 2 * E);
            for (float &v : h) v = gen.normal(1.0f);
            drain(d.q.memcpy(th3, h.data(), h.size() * 4));
            drain(d.q.memcpy(mh, h.data(), (size_t)SB * 2 * E * 4));
            drain(d.q.memcpy(tcur, h.data(), (size_t)3 * SB * E * 4));
            drain(d.q.memcpy(tmsg, h.data() + (size_t)3 * SB * E, (size_t)3 * SB * E * 4));
            drain(d.q.memcpy(mcur, h.data() + (size_t)SB * E, (size_t)SB * E * 4));
            drain(d.q.memcpy(mmsg, h.data() + (size_t)2 * SB * E, (size_t)SB * E * 4));
        }
        // one invocation's timed chain: down -> control -> the engine's following norm with the engine's destinations
        //   attention (engine.hpp:2479-2484): rms_norm_multi, job j = {msg[j], inp[j], w[j], E, E, sb ? ainl + j * sbs : null},
        //     sb = 2..8 tokens (INK_SB and INK_MULTI on)
        //   MLP (engine.hpp:3092-3108): rms_norm(ctl_y, fxl1 ? null : fx, ffn_norm, E, M, eps, -1, -1, fyl, xp1):
        //     M = 1: fxl1 = fxl (INK_XL on), so no plain output, lane order fxl, and xp1 = xP on the XMX expert layers;
        //     M = 2..8: plain fx, lane order fxls (INK_SB and INK_SB_MOE on), no parts
        struct Prep {
            const LoopLayer *L;
            Inv iv;
            CtlJobs cj;
            c64::Plan<CtlOp> orig, pack;
            std::array<fz::NormJob, 3> nj;
            float *mlp_y, *mlp_yl;
            uint16_t *mlp_yp;
        };
        std::vector<std::vector<Prep>> prep(SB + 1);
        int n_parts = 0;
        std::string parts_layers;
        for (int i = 0; i < NLOOP; ++i)
            if (xparts[i]) { ++n_parts; parts_layers += (parts_layers.empty() ? "" : ",") + std::to_string(hp.core_start + i); }
        for (int M = 1; M <= SB; ++M)
            for (const Inv &iv : inv) {
                const LoopLayer *LP = &layer(iv);
                const float *x[3], *cur[3], *msg[3];
                float *y[3];
                for (int j = 0; j < 3; ++j) {
                    if (iv.attn) {
                        x[j] = tz3 + (size_t)j * SB * R;
                        cur[j] = tcur + (size_t)(iv.swa ? 0 : j) * SB * E;
                        msg[j] = tmsg + (size_t)j * SB * E;
                        y[j] = tout + (size_t)j * SB * E;
                    } else {
                        x[j] = mz; cur[j] = mcur; msg[j] = mmsg; y[j] = my;
                    }
                }
                const CtlJobs cj = engine_jobs(*LP, iv, M, x, cur, msg, y);
                const c64::JobsT<CtlOp> jc = c64::from_ctl_jobs(cj, wg);
                const float *wn[3] = {LP->n_attn, LP->n_attn, LP->n_attn};
                if (!iv.swa) { wn[0] = LP->n_q; wn[1] = LP->n_k; wn[2] = LP->n_v; }
                std::array<fz::NormJob, 3> nj{};
                for (int j = 0; j < 3; ++j)
                    nj[j] = fz::NormJob{tout + (size_t)j * SB * E, trms + (size_t)j * SB * E, wn[j], E, E, M >= 2 ? tainl + (size_t)j * sbs : nullptr};
                float *mlp_y = M == 1 ? nullptr : mrms, *mlp_yl = M == 1 ? mfxl : mfxls;
                uint16_t *mlp_yp = M == 1 && xparts[iv.phys - hp.core_start] ? mxp : nullptr;
                prep[M].push_back(Prep{LP, iv, cj, c64::make_plan(jc, c64::CTL64_ORIG), c64::make_plan(jc, c64::CTL64_PACK16), nj, mlp_y,
                                       mlp_yl, mlp_yp});
            }
        std::printf("RMS destinations (the default engine's): attention M=1 plain, M=2..8 plain + lane order (ainl); MLP M=1 lane order "
                    "only (fxl) + bf16 parts (xP) on %d of 12 layers [%s], M=2..8 plain (fx) + lane order (fxls)\n",
                    n_parts, parts_layers.empty() ? "none" : parts_layers.c_str());
        // arm: 0 incumbent, 1 CTL64_ORIG, 2 CTL64_PACK16
        auto step = [&](int arm, int M) {
            for (const Prep &p : prep[M]) {
                if (p.iv.attn) down(d.q, *p.L, p.iv, M, th3, [&](int j) { return tz3 + (size_t)j * SB * R; });
                else down(d.q, *p.L, p.iv, M, mh, [&](int) { return mz; });
                if (arm == 0) ctl_rows(d.q, p.cj);
                else c64::run(d.q, arm == 1 ? p.orig : p.pack);
                if (p.iv.attn) fz::rms_norm_multi(d.q, p.nj.data(), 3, E, M, hp.eps);
                else ops::rms_norm(d.q, my, p.mlp_y, p.L->n_ffn, E, M, hp.eps, -1, -1, p.mlp_yl, p.mlp_yp);
            }
        };
        struct Sample { double us, submit; };
        auto sample = [&](int arm, int M) {
            const double t0 = now_s();
            for (int s = 0; s < steps; ++s) step(arm, M);
            const double t1 = now_s();
            drain(d.q);
            const double t2 = now_s();
            return Sample{(t2 - t0) * 1e6 / steps, (t1 - t0) / (t2 - t0)};
        };
        const char *const PAIR[3] = {"A/A control", "CTL64_PACK16", "CTL64_ORIG"};
        const int PB[3] = {0, 2, 1};
        std::array<std::array<double, SB + 1>, 3> gain_med{}, gain_mean{};
        std::array<double, SB + 1> base_med{};
        double submit_max = 0.0;
        std::printf("SPEED protocol: unprofiled wall clock, %d ABBA/BAAB rounds x 3 interleaved pairs x 4 samples of %d steps "
                    "(48 x down -> ctl_out -> RMS per step), candidate wg=%d\n", rounds, steps, wg);
        for (int M = 1; M <= SB; ++M) {
            for (int w = 0; w < 2; ++w) for (int arm = 0; arm < 3; ++arm) sample(arm, M); // warm-up
            std::array<std::vector<double>, 3> gains;
            std::array<int, 3> wins{};
            std::vector<double> base;
            for (int r = 0; r < rounds; ++r)
                for (int p = 0; p < 3; ++p) {
                    const int a = 0, b = PB[p];
                    Sample s[4];
                    const bool abba = (r & 1) == 0;
                    const int order[4] = {abba ? a : b, abba ? b : a, abba ? b : a, abba ? a : b};
                    for (int k = 0; k < 4; ++k) s[k] = sample(order[k], M);
                    double sa = 0.0, sbv = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        const bool is_a = abba ? (k == 0 || k == 3) : (k == 1 || k == 2);
                        (is_a ? sa : sbv) += s[k].us / 2;
                        submit_max = std::max(submit_max, s[k].submit);
                    }
                    gains[p].push_back(sa - sbv);
                    wins[p] += sbv < sa;
                    if (p == 1) base.push_back(sa);
                }
            base_med[M] = median(base);
            for (int p = 0; p < 3; ++p) {
                gain_med[p][M] = median(gains[p]);
                gain_mean[p][M] = mean(gains[p]);
                const auto [mn, mx] = std::minmax_element(gains[p].begin(), gains[p].end());
                std::printf("SPEED M=%d %-13s incumbent %9.2f us/step  gain median %+8.2f us/step (%+7.3f us/invocation) mean %+8.2f "
                            "range [%+.2f, %+.2f] wins %d/%d\n",
                            M, PAIR[p], base_med[M], gain_med[p][M], gain_med[p][M] / NINV, gain_mean[p][M], *mn, *mx, wins[p], rounds);
            }
        }
        if (submit_max > 0.9)
            std::printf("WARNING host submission reached %.0f%% of a sample's wall time: the host may bound the chain, compressing "
                        "every gain\n", 100.0 * submit_max);
        else
            std::printf("host submission at most %.0f%% of a sample's wall time (the card bounds the chain)\n", 100.0 * submit_max);
        size_t n_after = 0;
        for (int i = 0; i < NLOOP; ++i)
            for (int m = 0; m < 4; ++m) n_after += verify_slot(d.q, L[i].g[m], "after speed") + verify_slot(d.q, L[i].f[m], "after speed");
        std::printf("weights intact after the speed phase (%zu packed words)\n", n_after);

        // weighted results and the preregistered gate
        double wmulti = 0.0;
        for (int m = 2; m <= 8; ++m) wmulti += DSW[m - 1];
        bool tier1 = false;
        for (int p : {1, 2}) {
            const double plain = gain_med[p][1] / NINV, drift = std::abs(gain_med[0][1]) / NINV;
            double ds = 0.0, dsm = 0.0, dsd = 0.0;
            for (int m = 1; m <= 8; ++m) {
                ds += DSW[m - 1] * gain_med[p][m] / NINV;
                dsd += DSW[m - 1] * std::abs(gain_med[0][m]) / NINV;
                if (m >= 2) dsm += DSW[m - 1] * gain_med[p][m] / NINV;
            }
            ds /= wsum; dsd /= wsum; dsm /= wmulti;
            const bool g_plain = plain - drift >= 0.5, g_ds = dsm > 0.0;
            std::printf("WEIGHTED %-12s plain: %+.3f us/invocation = %+.2f us/plain step (|A/A| %.3f us/inv; margin %+.3f vs 0.500) | "
                        "DSpark [8,30,18,12,5,5,5,5]: %+.3f us/invocation = %+.2f us/DSpark step = %+.2f us/emitted token "
                        "(%.3f emitted tokens/step; |A/A| %.3f us/inv) | multi-row (M 2..8) %+.3f us/invocation\n",
                        PAIR[p], plain, plain * NINV, drift, plain - drift, ds, ds * NINV, ds * NINV / emit, emit, dsd, dsm);
            std::printf("TIER1 %-12s plain >= 0.5 us/inv beyond |A/A|: %s; weighted multi-row DSpark gain > 0: %s => %s%s\n", PAIR[p],
                        g_plain ? "PASS" : "FAIL", g_ds ? "PASS" : "FAIL", g_plain && g_ds ? "PASS" : "FAIL",
                        p == 1 ? " (preregistered candidate)" : " (fixed-rank codegen only; secondary)");
            if (p == 1) tier1 = g_plain && g_ds;
        }
        std::printf("RESULT TIER1 CTL64_PACK16: %s (exactness PASS, build=%s; exit %d)\n", tier1 ? "PASS" : "KILL", BUILD_MODE, tier1 ? 0 : 3);
        return tier1 ? 0 : 3; // 3: exact, but the preregistered speed gate missed
    } catch (const sycl::exception &e) {
        std::fprintf(stderr, "bench_ctl_out_pack64: SYCL: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_ctl_out_pack64: %s\n", e.what());
        return 1;
    }
}
