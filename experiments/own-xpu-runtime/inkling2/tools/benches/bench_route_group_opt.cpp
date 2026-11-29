// bench_route_group_opt: Tier-1 real-model screen (card 0) of src/moe_route_group_opt.hpp against the incumbent
// moe_group.hpp moe_route_group, the 2-8-token grouped router engine.hpp runs for DSpark checks and multi-token steps.
// Arms: rgo::Arm::SORT_ONLY (Arm 1), SORT_PLUS_GRP (Arm 2), SORT_PLUS_MASK (Arm 3, diagnostic), all through the header's
// dispatcher rgo::moe_route_group_opt (its host validation, capacities included, in the timings). Every launch declares
// exact-fit capacities (each output array's own sub-span of its arena, logits spans of 8 x 128, bias 128); once, before
// the exactness runs, rgo::device_caps (the Device's allocation table) confirms every sub-span lies inside its real
// allocation at the largest shape.
//
// Model: Inkling-2-Mini-UD-IQ4_XS.gguf. Before anything goes to the card: the metadata (inkling2, 128 experts, top 8,
// 2,304 inputs, 48 applications of 24 physical layers), all 24 routers blk.N.ffn_gate_inp.weight (F32 [2304, 128], file
// extent, cert::inkling2::half_target) and all 24 routing biases blk.N.exp_probs_b.bias (the tensor engine.hpp passes as
// moe_route_group's bias: model.hpp l.exp_probs_b; F32 [128], finite) are validated, every router is read and certified
// lossless as its upper halfwords with cert::certify_group_f32_hi16 (each router its own group, as certify_half plans
// them); only then are the halfwords uploaded and viewed as K_F32H (rows of 2 x 2,304 bytes): the engine's router.
// The router GEMV is engine.hpp mm() for 2-8 tokens with a K_F32H weight: tune_m = Tune{1, 4, false, 4, true}, one
// gemv_v over the whole blocks of 4 vectors and one over the rest (x plain, ldx 2,304, ldy 128).
//
// A. Exactness (outside timing). Every output of a launch lives in one card arena: ids, weights, count, exp, off, slots,
//    ecount, ntiles, tile_exp, tile_s0, tile_n, sloc, each followed by 16 guard words; before every launch the whole
//    arena is filled with per-word signalling-NaN poison (one pattern for the incumbent, another for the arm). After a
//    throwing drain the arenas are compared word for word: equal where the incumbent wrote, poisoned at exactly the
//    words it left alone (guards included), so a value difference, a missing write or a stray write all count.
//      real:     M = 2..8 tokens x all 48 applications (24 routers, phys(il)) x sloc {allocated, null}: logits from the
//                K_F32H router GEMV of build-independent inputs (x rows il..il+M-1), the real bias of phys(il);
//      crafted:  M = 2..8 x ties, all equal, all-same / all-distinct experts, +-0, NaN / +-Inf logits, all -Inf biases
//                (expert 0 picked K times: up to 4 tiles), few finite biases + NaN heads, an all-NaN token, all NaN,
//                zero p (logits -100..-104: exp overflows, p = +0), subnormal p (logits -88..-88.5: p ~3.7e-39 ..
//                ~6.05e-39 with gradual underflow; if the card flushes subnormals both kernels see the same zeros),
//                subnormal logits, +-FLT_MAX biases, NaN / 0 / negative wscale, null and real biases, sloc both;
//      reject:   M = 0, 1, 9, 16, 32: both throw std::runtime_error before any submit, both arenas stay poisoned;
//      replay:   after the timings, the real matrix again (re-poisoned).
//    DIGEST lines (FNV-1a/64 of the incumbent's arenas, every line labelled build=fma / INK_NO_FMA): "crafted" must be
//    the same in the FMA and -DINK_NO_FMA builds (neither route kernel multiplies-adds); "real" and "logits" differ
//    between them by design (the router GEMV adds its products with mac()), and in each build the arms equal the
//    incumbent bit for bit.
// B. Speed (unprofiled wall clock): for each M = 2..8 and each pair (A/A control: incumbent vs incumbent on its own
//    buffers; each arm vs incumbent), BENCH_ROUNDS (>= 8, even) reciprocal rounds A B B A / B A A B; a sample is
//    BENCH_ITERS back-to-back chains of the 48 applications then one throwing drain, reported per application. Chains:
//      route         48 x moe_route_group (each application its precomputed logits and its layer's bias);
//      router+route  48 x (K_F32H router GEMV + moe_route_group), the engine's pair;
//      router+route+L2  48 x (16 MiB all-sub-group follower read + router GEMV + route): the router's weights and the
//                    bias cold in L2 as in a decode step, the follower's cost cancels in the paired difference.
//    Per (chain, M, pair): medians, paired gain (us / app), wins / rounds, us / check (48 applications). DSpark mix:
//    checks of M = 1..8 tokens [8, 30, 18, 12, 5, 5, 5, 5] (the 80 of M >= 2 run moe_route_group; M = 1 does not):
//    weighted gain over the 80 checks, per check, per emitted token (BENCH_DSP_EMITTED tokens per mix; unset: an ASSUMED
//    256, labelled so) and the implied tok/s from BENCH_DSP_TOKS (unset: an assumed 158.56; an estimate: other kernels
//    unchanged).
//    Gate per (arm, chain): weighted gain > 0 and > 2 x |A/A weighted gain|, and the arm faster in >= 3/4 of the rounds
//    at >= 5 of the 7 sizes. An arm passes when the SAME arm passes the required pair -- route AND router+route (the
//    engine's GEMV + route) -- and the follower chain router+route+L2 as well. TIER1 PASS: exact and some arm passes.
//
//   scripts/build.sh bench_route_group_opt /tmp/bench_route_group_opt
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_route_group_opt /tmp/bench_route_group_opt_nofma
//   /tmp/bench_route_group_opt /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf 0
//   bench_route_group_opt --mode                     (build mode only; no model or card opened)
// Exit: 0 TIER1 PASS; 1 DIFF / ERROR; 2 usage or a non-qualifying configuration, refused before the GGUF is opened
// (--synthetic, BENCH_PROF or INK_PROF set to anything but 0, a card other than 0, ZE_AFFINITY_MASK set to anything but
// 0 or ONEAPI_DEVICE_SELECTOR to anything but level_zero:0 (either can make another physical card "card 0"), another
// model file, BENCH_ROUNDS < 8 or odd); 3 qualifying TIER1 KILL (exact, no arm passes route AND router+route AND
// router+route+L2; in particular whenever no arm passes route AND router+route).
#include "../../src/moe_route_group_opt.hpp"
#include "../../src/model.hpp"
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif
constexpr int NE = 128, NU = 8, E = 2304, NPHYS = 24, NAPP = 48, MMAX = 8, XROWS = NAPP + MMAX;
constexpr int DSP_COUNT[MMAX + 1] = {0, 8, 30, 18, 12, 5, 5, 5, 5}; // DSpark checks per size M = 1..8
constexpr const char *MODEL_FILE = "Inkling-2-Mini-UD-IQ4_XS.gguf";
constexpr int NARM = 3; // rgo arms 1..3
constexpr rgo::Arm ARMS[NARM] = {rgo::Arm::SORT_ONLY, rgo::Arm::SORT_PLUS_GRP, rgo::Arm::SORT_PLUS_MASK};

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
    if (!ok) throw std::runtime_error("bench_route_group_opt: " + what);
}
[[noreturn]] void non_qualifying(const std::string &why) {
    std::printf("NON-QUALIFYING: %s (exit 2)\n", why.c_str());
    std::fflush(stdout);
    std::exit(2);
}
long env_int(const char *name, long def, long lo, long hi) {
    const char *s = std::getenv(name);
    if (!s) return def;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!*s || !end || *end || v < lo || v > hi) non_qualifying(std::string(name) + " must be an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
    return v;
}
double env_pos(const char *name, double def) {
    const char *s = std::getenv(name);
    if (!s) return def;
    char *end = nullptr;
    const double v = std::strtod(s, &end);
    if (!*s || !end || *end || !(v > 0.0) || !std::isfinite(v)) non_qualifying(std::string(name) + " must be a positive number");
    return v;
}
double median(std::vector<double> v) {
    need(!v.empty(), "median of no samples");
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
struct Fnv {
    uint64_t h = 14695981039346656037ull;
    void word(uint32_t w) {
        for (int b = 0; b < 4; ++b) { h ^= (w >> (8 * b)) & 0xFFu; h *= 1099511628211ull; }
    }
    void words(const uint32_t *w, size_t n) { for (size_t i = 0; i < n; ++i) word(w[i]); }
    void u64(uint64_t v) { word((uint32_t)v); word((uint32_t)(v >> 32)); }
};
uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// ---- the output arena (one card allocation per output set) ----
enum { A_IDS, A_WTS, A_COUNT, A_EXP, A_OFF, A_SLOTS, A_ECOUNT, A_NTILES, A_TEXP, A_TS0, A_TN, A_SLOC, A_N };
const char *const A_NAME[A_N] = {"ids", "weights", "count", "exp", "off", "slots", "ecount", "ntiles", "tile_exp", "tile_s0",
                                 "tile_n", "sloc"};
constexpr size_t GUARD = 16;
struct Layout {
    int K = 0;
    size_t base[A_N] = {}, n[A_N] = {}, total = 0;
};
Layout layout_for(int M) { // M = 2..8 (rejection runs use M = 8's layout: nothing may be written)
    Layout L;
    L.K = M * NU;
    const size_t K = (size_t)L.K, T = (size_t)MoeGroups::max_tiles(NE, L.K);
    const size_t n[A_N] = {K, K, 1, (size_t)NE, (size_t)NE + 1, K, (size_t)NE, 1, T, T, T, K};
    size_t at = GUARD;
    for (int a = 0; a < A_N; ++a) { L.base[a] = at; L.n[a] = n[a]; at += n[a] + GUARD; }
    L.total = at;
    return L;
}
const size_t ARENA_WORDS = layout_for(MMAX).total;
uint32_t poison(bool ref, size_t i) { return (ref ? 0x7fa00000u : 0x7f900000u) | (uint32_t)(i & 0xFFFFFu); } // sNaN patterns
struct OutSet {
    uint32_t *arena = nullptr; // ARENA_WORDS
    float *rlog = nullptr;     // MMAX x NE router logits (paired chains)
    int32_t *ids(const Layout &L) const { return reinterpret_cast<int32_t *>(arena + L.base[A_IDS]); }
    float *wts(const Layout &L) const { return reinterpret_cast<float *>(arena + L.base[A_WTS]); }
    MoeGroups groups(const Layout &L, bool sloc) const {
        MoeGroups g;
        auto p = [&](int a) { return reinterpret_cast<int32_t *>(arena + L.base[a]); };
        g.count = p(A_COUNT); g.exp = p(A_EXP); g.off = p(A_OFF); g.slots = p(A_SLOTS); g.ecount = p(A_ECOUNT);
        g.ntiles = p(A_NTILES); g.tile_exp = p(A_TEXP); g.tile_s0 = p(A_TS0); g.tile_n = p(A_TN);
        g.sloc = sloc ? p(A_SLOC) : nullptr;
        return g;
    }
};
// a launch's declared capacities: each output array its own exact sub-span of the arena (layout_for(M)), the logits a
// span of MMAX x NE (every source: lgv per application, rlog, clog), the bias NE (when there is one)
rgo::BufCaps span_caps(const Layout &L, bool has_bias, bool sloc) {
    rgo::BufCaps c;
    c.logits = (size_t)MMAX * NE; c.bias = has_bias ? (size_t)NE : 0;
    c.ids = L.n[A_IDS]; c.weights = L.n[A_WTS]; c.count = L.n[A_COUNT]; c.exp = L.n[A_EXP]; c.off = L.n[A_OFF];
    c.slots = L.n[A_SLOTS]; c.ecount = L.n[A_ECOUNT]; c.ntiles = L.n[A_NTILES]; c.tile_exp = L.n[A_TEXP];
    c.tile_s0 = L.n[A_TS0]; c.tile_n = L.n[A_TN]; c.sloc = sloc ? L.n[A_SLOC] : 0;
    return c;
}
void fill_poison(sycl::queue &q, const OutSet &o, bool ref) {
    std::vector<uint32_t> h(ARENA_WORDS);
    for (size_t i = 0; i < h.size(); ++i) h[i] = poison(ref, i);
    drain(q.memcpy(o.arena, h.data(), h.size() * sizeof(uint32_t)));
}
std::vector<uint32_t> read_arena(sycl::queue &q, const OutSet &o) {
    std::vector<uint32_t> h(ARENA_WORDS);
    drain(q.memcpy(h.data(), o.arena, h.size() * sizeof(uint32_t)));
    return h;
}
struct Cmp {
    size_t diff = 0, written_set = 0, guard = 0, first = SIZE_MAX;
    uint32_t want = 0, got = 0;
    size_t faults() const { return diff + written_set + guard; }
};
bool in_array(const Layout &L, size_t i) {
    for (int a = 0; a < A_N; ++a) if (i >= L.base[a] && i < L.base[a] + L.n[a]) return true;
    return false;
}
Cmp compare(const Layout &L, const std::vector<uint32_t> &ref, const std::vector<uint32_t> &arm) {
    Cmp c;
    for (size_t i = 0; i < ARENA_WORDS; ++i) {
        const bool rp = ref[i] == poison(true, i), ap = arm[i] == poison(false, i);
        bool bad = false;
        if (!in_array(L, i)) { if (!rp || !ap) { ++c.guard; bad = true; } }
        else if (rp != ap) { ++c.written_set; bad = true; }
        else if (!rp && ref[i] != arm[i]) { ++c.diff; bad = true; }
        if (bad && c.first == SIZE_MAX) { c.first = i; c.want = ref[i]; c.got = arm[i]; }
    }
    return c;
}
std::string where(const Layout &L, size_t i) {
    for (int a = 0; a < A_N; ++a)
        if (i >= L.base[a] && i < L.base[a] + L.n[a]) return std::string(A_NAME[a]) + "[" + std::to_string(i - L.base[a]) + "]";
    return "guard word " + std::to_string(i);
}

// The lab's plain 16 MiB read: each of 16,384 subgroups reads 1,024 bytes and writes a checksum (bench_wide_output).
struct Follower {
    static constexpr size_t FN = (size_t)4 << 20; // uint32_t words = 16 MiB
    static constexpr size_t NSG = FN / 256;
    Device &d;
    std::array<uint32_t *, 4> buf{};
    uint32_t *out = nullptr;
    uint64_t serial = 0;
    explicit Follower(Device &dev) : d(dev) {
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = d.alloc<uint32_t>(FN);
            drain(d.q.memset(buf[i], (int)(i + 1), FN * sizeof(uint32_t)));
        }
        out = d.alloc<uint32_t>(NSG);
        verify();
    }
    sycl::event one(int i) {
        const uint32_t *src = buf[i & 3];
        uint32_t *const dst = out;
        return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)),
                                [src, dst](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
            uint32_t acc = 0;
            for (int k = 0; k < 16; ++k) acc += src[base + k * 16 + sg.get_local_id()[0]];
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
            if (sg.leader()) dst[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
        });
    }
    sycl::event run() { return one((int)(serial++ & 3)); }
    void verify() {
        std::vector<uint32_t> h(NSG);
        for (int i = 0; i < 4; ++i) {
            drain(d.q.memset(out, 0, NSG * sizeof(uint32_t)));
            drain(one(i));
            drain(d.q.memcpy(h.data(), out, NSG * sizeof(uint32_t)));
            const uint32_t expected = (uint32_t)(i + 1) * 0x01010101u * 256u;
            const size_t bad = (size_t)std::count_if(h.begin(), h.end(), [&](uint32_t v) { return v != expected; });
            need(bad == 0, "16 MiB follower checksum, buffer " + std::to_string(i) + ": " + std::to_string(bad) + " bad subgroups");
        }
        std::printf("FOLLOWER 16 MiB x 4 buffers: %zu/%zu subgroup checksums exact per buffer\n", NSG, NSG);
    }
};

// ---- the model: descriptors validated and routers certified before any upload ----
struct RouterSet {
    HParams hp;
    std::array<const Tensor *, NPHYS> rt{}, bt{};
    std::array<std::vector<uint16_t>, NPHYS> half; // certified upper halfwords, row-major [128][2304]
    std::array<std::vector<float>, NPHYS> bias;
    std::array<uint64_t, NPHYS> src_fnv{};
};
void file_extent(const GGUF &g, const Tensor &t) {
    need(t.off <= g.file_size && g.data_off <= g.file_size - t.off && t.bytes <= g.file_size - g.data_off - t.off,
         t.name + ": data past the end of the file");
}
RouterSet load_model(const GGUF &g) {
    RouterSet m;
    need(g.has("general.architecture") && g.s("general.architecture") == "inkling2", "general.architecture is not inkling2");
    m.hp.load(g);
    const HParams &h = m.hp;
    need(h.n_expert == NE && h.n_used == NU && h.n_embd == E && h.n_app == NAPP && h.n_phys == NPHYS,
         "metadata is not Inkling-2-Mini (128 experts, top 8, 2304 inputs, 48 applications of 24 layers)");
    need(std::isfinite(h.expert_scale), "expert_weights_scale is not finite");
    std::array<int, NPHYS> visits{};
    for (int il = 0; il < NAPP; ++il) {
        const int ip = h.phys(il);
        need(ip >= 0 && ip < NPHYS, "application " + std::to_string(il) + " maps to physical layer " + std::to_string(ip));
        ++visits[ip];
    }
    for (int ip = 0; ip < NPHYS; ++ip) need(visits[ip] > 0, "physical layer " + std::to_string(ip) + " is never applied");
    for (int ip = 0; ip < NPHYS; ++ip) { // every descriptor first
        const std::string p = "blk." + std::to_string(ip) + ".";
        const Tensor *r = g.find(p + "ffn_gate_inp.weight"), *b = g.find(p + "exp_probs_b.bias");
        need(r != nullptr, p + "ffn_gate_inp.weight missing");
        need(b != nullptr, p + "exp_probs_b.bias missing (the engine's routing bias)");
        need(r->type == G_F32 && r->n_dims == 2 && r->ne.size() == 4 && r->ne[0] == E && r->ne[1] == NE && r->ne[2] == 1 && r->ne[3] == 1 &&
                 r->rows() == NE && r->row_bytes() == (uint64_t)E * 4 && r->bytes == (uint64_t)E * NE * 4,
             r->name + ": expected F32 [2304, 128]");
        need(cert::inkling2::half_target(r->name, true, r->ne.data(), r->ne.size(), r->bytes), r->name + ": not a certification target");
        need(b->type == G_F32 && b->n_dims == 1 && b->ne.size() == 4 && b->ne[0] == NE && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                 b->bytes == (uint64_t)NE * 4,
             b->name + ": expected F32 [128]");
        file_extent(g, *r);
        file_extent(g, *b);
        m.rt[ip] = r; m.bt[ip] = b;
    }
    size_t packed = 0;
    for (int ip = 0; ip < NPHYS; ++ip) { // then the bytes: certify (host) and keep the halfwords for the upload
        const size_t n = (size_t)E * NE;
        std::vector<float> src(n);
        g.read_at(src.data(), n * sizeof(float), g.data_off + m.rt[ip]->off);
        m.half[ip].assign(n, 0);
        const std::vector<cert::Certificate> cr = cert::certify_group_f32_hi16({m.rt[ip]->name}, {src.data()}, {n},
                                                                               {m.half[ip].data()}, {m.half[ip].size()});
        need(cr.size() == 1 && cr[0].layout == cert::Layout::F32_HI16 && cr[0].check.ok && cr[0].check.n_bad == 0 && cr[0].elems == n,
             m.rt[ip]->name + ": not certified F32_HI16 (the engine would keep it K_RAW; this bench measures the K_F32H router)");
        m.src_fnv[ip] = cr[0].src_fnv;
        packed += cr[0].dst_bytes();
        m.bias[ip].resize(NE);
        g.read_at(m.bias[ip].data(), NE * sizeof(float), g.data_off + m.bt[ip]->off);
        for (float x : m.bias[ip]) need(std::isfinite(x), m.bt[ip]->name + ": non-finite bias");
    }
    std::printf("MODEL %d routers F32 [2304,128] certified F32_HI16 (%.2f MB of halfwords), %d biases F32 [128]; %d applications; "
                "expert_weights_scale %g; build=%s\n", NPHYS, packed / 1e6, NPHYS, NAPP, (double)m.hp.expert_scale, BUILD_MODE);
    return m;
}

// build-independent inputs: integers scaled by powers of two (exact in every build)
struct Lcg {
    uint32_t s;
    uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 8; }
    float unit(int span, float scale) { return (float)((int)(next() % (uint32_t)(2 * span + 1)) - span) * scale; } // k * scale
};
struct Crafted {
    std::string name;
    std::vector<float> logits; // M x 128
    int bias_kind;             // 0 null, 1 a real bias (layer M % 24), 2 the crafted one below
    std::vector<float> bias;   // 128 (kind 2)
    float wscale;
};
std::vector<Crafted> crafted_cases(int M, float ws) {
    std::vector<Crafted> v;
    constexpr float QN = std::numeric_limits<float>::quiet_NaN(), INF = std::numeric_limits<float>::infinity();
    Lcg r{0x2468aceu + (uint32_t)M * 977u};
    auto L = [&](auto f) { std::vector<float> x((size_t)M * NE); for (int t = 0; t < M; ++t) for (int e = 0; e < NE; ++e) x[(size_t)t * NE + e] = f(t, e); return x; };
    auto B = [&](auto f) { std::vector<float> x(NE); for (int e = 0; e < NE; ++e) x[(size_t)e] = f(e); return x; };
    auto real = [&](int t, int e) { (void)t; (void)e; return r.unit(512, 1.0f / 128.0f); };
    v.push_back({"all equal", L([](int, int) { return 0.25f; }), 0, {}, ws});
    v.push_back({"ties {-1,0,1} + bias {0,+-1/4}", L([&](int, int) { return (float)((int)(r.next() % 3) - 1); }), 2,
                 B([&](int) { const int k = (int)(r.next() % 6); return k < 4 ? 0.0f : (k == 4 ? 0.25f : -0.25f); }), ws});
    { std::vector<float> row(NE); for (int e = 0; e < NE; ++e) row[(size_t)e] = r.unit(512, 1.0f / 128.0f);
      v.push_back({"all-same experts (identical rows)", L([&](int, int e) { return row[(size_t)e]; }), 1, {}, ws}); }
    v.push_back({"all-distinct experts (token t: 8t..8t+7)",
                 L([](int t, int e) { return e / 8 == t ? 6.0f - 0.125f * (float)(e % 8) : -6.0f + (float)e / 64.0f; }), 0, {}, ws});
    v.push_back({"signed zeros", L([](int t, int e) { return ((t + e) & 1) ? -0.0f : 0.0f; }), 2, B([](int e) { return e % 3 ? 0.0f : -0.0f; }), ws});
    auto naninf = [&](int t, int e) { const int k = (e * 7 + t * 3) % 11; return k == 0 ? QN : k == 1 ? INF : k == 2 ? -INF : (float)(e % 13) * 0.25f - 1.5f; };
    v.push_back({"NaN / +-Inf logits, real bias", L(naninf), 1, {}, ws});
    v.push_back({"NaN / +-Inf logits, no bias", L(naninf), 0, {}, ws});
    v.push_back({"all -Inf biases (expert 0 x K)", L(real), 2, B([&](int) { return -INF; }), ws});
    v.push_back({"3 finite biases + NaN heads", L(real), 2, B([&](int e) { return e % 16 == 0 ? QN : (e == 5 || e == 77 || e == 120) ? 0.0f : -INF; }), ws});
    v.push_back({"an all-NaN token", L([&](int t, int) { return t == M / 2 ? QN : r.unit(512, 1.0f / 128.0f); }), 1, {}, ws});
    v.push_back({"all NaN", L([&](int, int) { return QN; }), 0, {}, ws});
    v.push_back({"zero p (logits -100..-104: exp overflows)", L([](int t, int e) { return -100.0f - (float)((e + t) % 5); }), 0, {}, ws});
    v.push_back({"subnormal p (logits -88..-88.5)", L([](int t, int e) { return -88.0f - 0.125f * (float)((e + t) % 5); }), 0, {}, ws});
    v.push_back({"subnormal logits", L([](int t, int e) { return ((e + t) % 3 == 0 ? -1.0f : 1.0f) * std::numeric_limits<float>::denorm_min() * (float)(e % 7); }), 0, {}, ws});
    v.push_back({"+-FLT_MAX biases", L(real), 2, B([&](int e) { return e % 29 == 0 ? FLT_MAX : e % 31 == 0 ? -FLT_MAX : r.unit(64, 1.0f / 1024.0f); }), ws});
    v.push_back({"+Inf logits (p = 1 ties)", L([](int t, int e) { return (e + t) % 3 ? INF : 0.0f; }), 1, {}, ws});
    v.push_back({"NaN wscale", L(real), 1, {}, std::numeric_limits<float>::quiet_NaN()});
    v.push_back({"zero wscale", L(real), 1, {}, 0.0f});
    v.push_back({"negative wscale", L(real), 1, {}, -2.5f});
    for (int s = 0; s < 4; ++s) v.push_back({"real-like " + std::to_string(s), L(real), s & 1 ? 1 : 0, {}, ws});
    return v;
}
} // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--synthetic") == 0) non_qualifying("--synthetic: Tier-1 runs the real model's routers only");
    if (argc == 2 && std::strcmp(argv[1], "--mode") == 0) {
        std::printf("bench_route_group_opt build: %s\n", BUILD_MODE);
        return 0;
    }
    if (argc != 3) {
        std::fprintf(stderr, "usage: bench_route_group_opt <%s> 0 | --mode\n", MODEL_FILE);
        return 2;
    }
    for (const char *v : {"BENCH_PROF", "INK_PROF"}) {
        const char *s = std::getenv(v);
        if (s && std::strcmp(s, "0") != 0) non_qualifying(std::string(v) + "=" + s + ": timing is unprofiled (unset it or set 0)");
    }
    if (std::strcmp(argv[2], "0") != 0) non_qualifying(std::string("card ") + argv[2] + ": Tier-1 is card 0");
    // physical card 0: Device(0) opens the first visible Level Zero GPU, so no remapping of the visible set
    if (const char *s = std::getenv("ZE_AFFINITY_MASK"); s && std::strcmp(s, "0") != 0)
        non_qualifying(std::string("ZE_AFFINITY_MASK=") + s + ": Tier-1 is physical card 0 (unset it or set 0)");
    if (const char *s = std::getenv("ONEAPI_DEVICE_SELECTOR"); s && std::strcmp(s, "level_zero:0") != 0)
        non_qualifying(std::string("ONEAPI_DEVICE_SELECTOR=") + s + ": Tier-1 is physical card 0 (unset it or set level_zero:0)");
    {
        const std::string path = argv[1];
        const size_t sl = path.find_last_of('/');
        if ((sl == std::string::npos ? path : path.substr(sl + 1)) != MODEL_FILE) non_qualifying("model file is not " + std::string(MODEL_FILE));
    }
    const int rounds = (int)env_int("BENCH_ROUNDS", 8, 1, 1000), iters = (int)env_int("BENCH_ITERS", 4, 1, 1000);
    if (rounds < 8 || rounds % 2) non_qualifying("BENCH_ROUNDS must be even and >= 8 (ABBA / BAAB)");
    const double emitted = env_pos("BENCH_DSP_EMITTED", 256.0), base_toks = env_pos("BENCH_DSP_TOKS", 158.56);
    const bool emitted_set = std::getenv("BENCH_DSP_EMITTED") != nullptr, toks_set = std::getenv("BENCH_DSP_TOKS") != nullptr;
    try {
        GGUF gf(argv[1]);
        RouterSet md = load_model(gf); // everything validated and certified before the card is opened
        const HParams &hp = md.hp;

        Device d(0);
        d.q = sycl::queue(d.ctx, d.dev, on_async, sycl::property_list{sycl::property::queue::in_order{}});
        std::printf("DEVICE card 0: %s pci=%s\n", d.name().c_str(), d.pci.empty() ? "?" : d.pci.c_str());
        std::array<WView, NPHYS> rv{};
        std::array<float *, NPHYS> bias{};
        for (int ip = 0; ip < NPHYS; ++ip) {
            uint16_t *p = d.alloc<uint16_t>(md.half[ip].size());
            need((uintptr_t)p % 64 == 0, "router allocation not 64-byte aligned (pl::F32H loads)");
            drain(d.q.memcpy(p, md.half[ip].data(), md.half[ip].size() * sizeof(uint16_t)));
            rv[ip] = WView{md.rt[ip], reinterpret_cast<const uint8_t *>(p), (size_t)2 * E, K_F32H};
            bias[ip] = d.alloc<float>(NE);
            drain(d.q.memcpy(bias[ip], md.bias[ip].data(), NE * sizeof(float)));
        }
        {   // the halfwords on the card are the certified ones (read back)
            std::vector<uint16_t> back(md.half[0].size());
            for (int ip = 0; ip < NPHYS; ++ip) {
                drain(d.q.memcpy(back.data(), rv[ip].p, back.size() * sizeof(uint16_t)));
                need(back == md.half[ip], md.rt[ip]->name + ": card halfwords differ from the certified ones");
            }
        }
        // x: XROWS rows of 2304 build-independent values in [-2, 2) (k / 256)
        std::vector<float> hx((size_t)XROWS * E);
        Lcg xr{0x6d2b79f5u};
        for (float &v : hx) v = xr.unit(511, 1.0f / 256.0f);
        float *x = d.alloc<float>(hx.size());
        drain(d.q.memcpy(x, hx.data(), hx.size() * sizeof(float)));
        // the engine's router for M tokens: mm() with tune_m(K_F32H) = Tune{1, 4, false, 4, true}
        auto router = [&](int ip, int M, const float *xs, float *y) {
            const Tune tm{1, 4, false, 4, true};
            const int nfull = M / tm.mr * tm.mr, rem = M - nfull;
            if (nfull) gemv_v(d.q, rv[ip], xs, E, y, NE, nfull, tm);
            if (rem) {
                Tune tr = tm;
                tr.mr = rem;
                gemv_v(d.q, rv[ip], xs + (size_t)nfull * E, E, y + (size_t)nfull * NE, NE, rem, tr);
            }
        };
        // output sets: 0 incumbent, 1 incumbent (A/A partner), 2..4 arms 1..3
        constexpr int NSET = 2 + NARM;
        std::array<OutSet, NSET> os{};
        for (OutSet &o : os) { o.arena = d.alloc<uint32_t>(ARENA_WORDS); o.rlog = d.alloc<float>((size_t)MMAX * NE); }
        float *lgv = d.alloc<float>((size_t)NAPP * MMAX * NE); // per application: its M x 128 logits
        float *clog = d.alloc<float>((size_t)MMAX * NE), *cbias = d.alloc<float>(NE);
        {   // every buffer is USM of the queue's context, and every declared sub-span lies inside its real allocation at
            // the largest shape (rgo::device_caps: the rest of the Device allocation holding each pointer)
            const Layout L8 = layout_for(MMAX);
            for (const OutSet &o : os) {
                rgo::check_usm(d.q, lgv, bias[0], o.ids(L8), o.wts(L8), o.groups(L8, true));
                const rgo::BufCaps sub = span_caps(L8, true, true);
                const float *lsrc[3] = {lgv + (size_t)(NAPP - 1) * MMAX * NE, o.rlog, clog};
                const float *bsrc[2] = {bias[NPHYS - 1], cbias};
                for (const float *lg : lsrc)
                    for (const float *b : bsrc) {
                        const rgo::BufCaps dc = rgo::device_caps(d, lg, b, o.ids(L8), o.wts(L8), o.groups(L8, true));
                        const rgo::Check c = rgo::launch_check(lg, b, NE, NU, MMAX, o.ids(L8), o.wts(L8), rgo::group_ptrs(o.groups(L8, true)), dc);
                        need(!c.what, "allocation capacities at M = 8: " + rgo::check_text(c));
                        need(dc.logits >= sub.logits && dc.bias >= sub.bias && dc.ids >= sub.ids && dc.weights >= sub.weights &&
                                 dc.count >= sub.count && dc.exp >= sub.exp && dc.off >= sub.off && dc.slots >= sub.slots &&
                                 dc.ecount >= sub.ecount && dc.ntiles >= sub.ntiles && dc.tile_exp >= sub.tile_exp &&
                                 dc.tile_s0 >= sub.tile_s0 && dc.tile_n >= sub.tile_n && dc.sloc >= sub.sloc,
                             "a declared sub-span runs past its allocation");
                    }
            }
            std::printf("CAPS every declared sub-span inside its Device allocation (device_caps), %d output sets\n", NSET);
        }
        // one launch: set 0 / 1 the incumbent, set >= 2 arm set - 1
        auto route = [&](int set, const float *lg, const float *b, float ws, int M, bool sloc) {
            const Layout L = layout_for(std::min(std::max(M, 2), MMAX));
            const OutSet &o = os[(size_t)set];
            if (set < 2) return moe_route_group(d.q, lg, b, hp.n_expert, hp.n_used, ws, o.ids(L), o.wts(L), M, o.groups(L, sloc));
            return rgo::moe_route_group_opt(d.q, lg, b, hp.n_expert, hp.n_used, ws, o.ids(L), o.wts(L), M, o.groups(L, sloc),
                                            span_caps(L, b != nullptr, sloc), ARMS[set - 2]);
        };
        auto logits_for = [&](int M) { // every application's logits at size M (the engine's router), then drained
            for (int il = 0; il < NAPP; ++il) router(hp.phys(il), M, x + (size_t)il * E, lgv + (size_t)il * MMAX * NE);
            drain(d.q);
        };

        // ================================ A. exactness ================================
        size_t faults = 0, compared = 0;
        Fnv dg_real, dg_crafted, dg_logits;
        auto exact_one = [&](const char *what, int M, const float *lg, const float *b, float ws, bool sloc, Fnv *dg) {
            const Layout L = layout_for(M);
            fill_poison(d.q, os[0], true);
            route(0, lg, b, ws, M, sloc);
            drain(d.q);
            const std::vector<uint32_t> ref = read_arena(d.q, os[0]);
            if (dg) dg->words(ref.data(), ref.size());
            for (int a = 0; a < NARM; ++a) {
                fill_poison(d.q, os[(size_t)a + 2], false);
                route(a + 2, lg, b, ws, M, sloc);
                drain(d.q);
                const Cmp c = compare(L, ref, read_arena(d.q, os[(size_t)a + 2]));
                ++compared;
                if (c.faults()) {
                    if (faults < 20)
                        std::printf("  DIFF %s M=%d sloc=%d arm=%s: diff=%zu written_set=%zu guard=%zu first %s ref=%08x arm=%08x\n", what, M,
                                    (int)sloc, rgo::arm_name(ARMS[a]), c.diff, c.written_set, c.guard, where(L, c.first).c_str(), c.want, c.got);
                    faults += c.faults();
                }
            }
        };
        auto real_matrix = [&](bool digest) {
            for (int M = 2; M <= MMAX; ++M) {
                logits_for(M);
                if (digest) {
                    std::vector<uint32_t> hl((size_t)NAPP * MMAX * NE);
                    drain(d.q.memcpy(hl.data(), lgv, hl.size() * sizeof(uint32_t)));
                    for (int il = 0; il < NAPP; ++il) dg_logits.words(hl.data() + (size_t)il * MMAX * NE, (size_t)M * NE);
                }
                Fnv dm;
                for (int il = 0; il < NAPP; ++il)
                    for (int sl = 1; sl >= 0; --sl)
                        exact_one("real", M, lgv + (size_t)il * MMAX * NE, bias[(size_t)hp.phys(il)], hp.expert_scale, sl != 0,
                                  digest ? &dm : nullptr);
                if (digest) {
                    std::printf("DIGEST real M=%d fnv1a64=%016llx build=%s (48 applications x sloc both; router GEMV mac(): build-specific)\n",
                                M, (unsigned long long)dm.h, BUILD_MODE);
                    dg_real.u64(dm.h);
                }
            }
        };
        std::printf("A. EXACTNESS: every output word, poison and guards, incumbent vs %d arms\n", NARM);
        real_matrix(true);
        const size_t real_cmp = compared;
        for (int M = 2; M <= MMAX; ++M) {
            Fnv dm;
            const std::vector<Crafted> cs = crafted_cases(M, hp.expert_scale);
            for (const Crafted &c : cs) {
                drain(d.q.memcpy(clog, c.logits.data(), c.logits.size() * sizeof(float)));
                const float *b = nullptr;
                if (c.bias_kind == 1) b = bias[(size_t)(M % NPHYS)];
                if (c.bias_kind == 2) { drain(d.q.memcpy(cbias, c.bias.data(), NE * sizeof(float))); b = cbias; }
                for (int sl = 1; sl >= 0; --sl) exact_one(c.name.c_str(), M, clog, b, c.wscale, sl != 0, &dm);
            }
            std::printf("DIGEST crafted M=%d fnv1a64=%016llx build=%s (%zu cases x sloc both; must match across FMA / INK_NO_FMA)\n", M,
                        (unsigned long long)dm.h, BUILD_MODE, cs.size());
            dg_crafted.u64(dm.h);
        }
        // rejection parity: M outside 2..8, nothing launched by either, both arenas untouched
        size_t reject_faults = 0;
        for (int M : {0, 1, 9, 16, 32}) {
            const Layout L8 = layout_for(MMAX);
            for (int set = 0; set < NSET; ++set) {
                if (set == 1) continue;
                const bool ref = set == 0;
                fill_poison(d.q, os[(size_t)set], ref);
                bool threw = false;
                try {
                    const OutSet &o = os[(size_t)set];
                    if (ref) moe_route_group(d.q, lgv, bias[0], NE, NU, hp.expert_scale, o.ids(L8), o.wts(L8), M, o.groups(L8, true));
                    else rgo::moe_route_group_opt(d.q, lgv, bias[0], NE, NU, hp.expert_scale, o.ids(L8), o.wts(L8), M, o.groups(L8, true),
                                                  span_caps(L8, true, true), ARMS[set - 2]);
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                drain(d.q);
                const std::vector<uint32_t> h = read_arena(d.q, os[(size_t)set]);
                size_t touched = 0;
                for (size_t i = 0; i < h.size(); ++i) touched += h[i] != poison(ref, i);
                if (!threw || touched) {
                    std::printf("  REJECT FAULT M=%d set=%d threw=%d touched=%zu\n", M, set, (int)threw, touched);
                    ++reject_faults;
                }
            }
        }
        std::printf("REJECT M=0/1/9/16/32: incumbent and %d arms all throw before any submit, arenas untouched: %s\n", NARM,
                    reject_faults ? "FAIL" : "PASS");
        faults += reject_faults;
        std::printf("DIGEST logits fnv1a64=%016llx build=%s (router GEMV output, M = 2..8 x 48 applications; build-specific)\n",
                    (unsigned long long)dg_logits.h, BUILD_MODE);
        std::printf("DIGEST real fnv1a64=%016llx crafted fnv1a64=%016llx build=%s\n", (unsigned long long)dg_real.h,
                    (unsigned long long)dg_crafted.h, BUILD_MODE);
        std::printf("EXACT compared %zu arm launches (%zu real, %zu crafted): %zu faulty words\n", compared, real_cmp, compared - real_cmp, faults);
        if (faults) {
            std::printf("RESULT EXACTNESS FAIL\n");
            return 1;
        }
        std::printf("RESULT EXACTNESS PASS: 0 differing bits, 0 written-set / guard faults, rejection parity\n");

        // ================================ B. speed ================================
        Follower follower(d);
        enum { CH_ROUTE, CH_PAIR, CH_PAIR_L2, CH_N };
        const char *const CH_NAME[CH_N] = {"route", "router+route", "router+route+L2"};
        double enq_s = 0.0, wall_s = 0.0; // route chain host enqueue vs wall (host-bound diagnostic)
        auto chain = [&](int ch, int M, int set) {
            const OutSet &o = os[(size_t)set];
            for (int il = 0; il < NAPP; ++il) {
                const int ip = hp.phys(il);
                if (ch == CH_ROUTE) {
                    route(set, lgv + (size_t)il * MMAX * NE, bias[(size_t)ip], hp.expert_scale, M, true);
                    continue;
                }
                if (ch == CH_PAIR_L2) follower.run();
                router(ip, M, x + (size_t)il * E, o.rlog);
                route(set, o.rlog, bias[(size_t)ip], hp.expert_scale, M, true);
            }
        };
        auto sample = [&](int ch, int M, int set) { // us per application
            const double t0 = now_s();
            for (int i = 0; i < iters; ++i) chain(ch, M, set);
            const double te = now_s();
            drain(d.q);
            const double t1 = now_s();
            if (ch == CH_ROUTE) { enq_s += te - t0; wall_s += t1 - t0; }
            return (t1 - t0) * 1e6 / iters / NAPP;
        };
        struct Res { double ref_med = 0, arm_med = 0, gain = 0; int wins = 0; };
        // res[ch][M][pair]: pair 0 A/A, 1..3 arms
        std::vector<std::vector<std::array<Res, NARM + 1>>> res(CH_N, std::vector<std::array<Res, NARM + 1>>(MMAX + 1));
        std::printf("B. SPEED: %d reciprocal ABBA/BAAB rounds x %d chains of %d applications per sample, unprofiled wall clock, "
                    "us per application\n", rounds, iters, NAPP);
        for (int ch = 0; ch < CH_N; ++ch)
            for (int M = 2; M <= MMAX; ++M) {
                logits_for(M); // the route chain's inputs (the paired chains compute their own)
                for (int pr = 0; pr <= NARM; ++pr) {
                    const int A = 0, B = pr == 0 ? 1 : pr + 1;
                    for (int w = 0; w < 2; ++w) { sample(ch, M, A); sample(ch, M, B); } // warm both
                    std::vector<double> rt, at, gains;
                    int wins = 0;
                    for (int r = 0; r < rounds; ++r) {
                        double ra[2], ba[2];
                        if (!(r & 1)) { ra[0] = sample(ch, M, A); ba[0] = sample(ch, M, B); ba[1] = sample(ch, M, B); ra[1] = sample(ch, M, A); }
                        else { ba[0] = sample(ch, M, B); ra[0] = sample(ch, M, A); ra[1] = sample(ch, M, A); ba[1] = sample(ch, M, B); }
                        const double rm = 0.5 * (ra[0] + ra[1]), bm = 0.5 * (ba[0] + ba[1]);
                        rt.push_back(rm); at.push_back(bm); gains.push_back(rm - bm);
                        wins += bm < rm;
                    }
                    Res &rr = res[(size_t)ch][(size_t)M][(size_t)pr];
                    rr.ref_med = median(rt); rr.arm_med = median(at); rr.gain = median(gains); rr.wins = wins;
                    std::printf("SPEED chain=%s M=%d arm=%s ref_med=%.4f arm_med=%.4f gain=%+.4f us/app (%+.2f%%) %+.3f us/check wins=%d/%d\n",
                                CH_NAME[ch], M, pr == 0 ? "A/A-control" : rgo::arm_name(ARMS[pr - 1]), rr.ref_med, rr.arm_med, rr.gain,
                                100.0 * rr.gain / rr.ref_med, rr.gain * NAPP, wins, rounds);
                }
            }
        follower.verify();
        std::printf("HOST route chain: enqueue %.1f%% of wall time%s\n", 100.0 * enq_s / wall_s,
                    enq_s > 0.9 * wall_s ? " -- HOST-BOUND: card-side gains are understated" : "");

        // DSpark mix: the 80 checks of 2..8 tokens
        int nchk = 0;
        for (int M = 2; M <= MMAX; ++M) nchk += DSP_COUNT[M];
        auto weighted = [&](int ch, int pr) { double s = 0; for (int M = 2; M <= MMAX; ++M) s += DSP_COUNT[M] * NAPP * res[(size_t)ch][(size_t)M][(size_t)pr].gain; return s; };
        std::printf("DSPARK mix M=1..8 checks [8, 30, 18, 12, 5, 5, 5, 5] (%d grouped), %.0f emitted tokens per mix (%s), base %.2f tok/s "
                    "(%s)\n", nchk, emitted, emitted_set ? "BENCH_DSP_EMITTED" : "ASSUMED default; set BENCH_DSP_EMITTED", base_toks,
                    toks_set ? "BENCH_DSP_TOKS" : "assumed default; set BENCH_DSP_TOKS");
        // every chain is gated; an arm passes only if the same arm passes route AND router+route (the required pair) AND
        // the router+route+L2 follower chain
        int best = -1, pair_passes = 0;
        double best_gain = 0.0;
        for (int pr = 0; pr <= NARM; ++pr) {
            bool ok_ch[CH_N] = {};
            for (int ch = 0; ch < CH_N; ++ch) {
                const double wg = weighted(ch, pr), aa = weighted(ch, 0), per_tok = wg / emitted;
                int sizes_won = 0;
                for (int M = 2; M <= MMAX; ++M) sizes_won += 4 * res[(size_t)ch][(size_t)M][(size_t)pr].wins >= 3 * rounds;
                const bool ok = wg > 0.0 && wg > 2.0 * std::fabs(aa) && sizes_won >= 5;
                ok_ch[ch] = ok;
                const double toks = 1e6 / (1e6 / base_toks - per_tok);
                std::printf("DSPARK chain=%s arm=%s gain %+.2f us / mix, %+.3f us / check, %+.3f us / emitted token (-> ~%.2f tok/s), "
                            "sizes won >= 3/4: %d/7%s\n", CH_NAME[ch], pr == 0 ? "A/A-control" : rgo::arm_name(ARMS[pr - 1]), wg, wg / nchk,
                            per_tok, toks, sizes_won, pr == 0 ? "" : (ok ? " GATE PASS" : " GATE MISS"));
            }
            if (pr > 0) {
                const bool pair_ok = ok_ch[CH_ROUTE] && ok_ch[CH_PAIR], pass = pair_ok && ok_ch[CH_PAIR_L2];
                pair_passes += pair_ok;
                std::printf("VERDICT arm=%s: route %s, router+route %s (required pair %s), router+route+L2 %s -> %s\n",
                            rgo::arm_name(ARMS[pr - 1]), ok_ch[CH_ROUTE] ? "PASS" : "MISS", ok_ch[CH_PAIR] ? "PASS" : "MISS",
                            pair_ok ? "PASS" : "MISS", ok_ch[CH_PAIR_L2] ? "PASS" : "MISS", pass ? "PASS" : "KILL");
                const double g = weighted(CH_PAIR, pr);
                if (pass && (best < 0 || g > best_gain)) { best = pr; best_gain = g; }
            }
        }

        // post-timing replay of the real matrix (re-poisoned), every arm
        const size_t before = faults;
        real_matrix(false);
        drain(d.q);
        if (faults != before) {
            std::printf("RESULT REPLAY FAIL: %zu faulty words after the timings\n", faults - before);
            return 1;
        }
        std::printf("REPLAY real matrix after timings: exact\n");
        if (best < 0) {
            std::printf("RESULT TIER1 KILL: exact, %s (exit 3)\n",
                        pair_passes ? "an arm passes route + router+route but misses the router+route+L2 follower"
                                    : "no arm passes route AND router+route");
            return 3;
        }
        std::printf("RESULT TIER1 PASS: exact; best arm %s (%+.2f us per DSpark mix on router+route, %+.2f on router+route+L2)\n",
                    rgo::arm_name(ARMS[best - 1]), best_gain, weighted(CH_PAIR_L2, best));
        return 0;
    } catch (const sycl::exception &e) {
        std::fprintf(stderr, "bench_route_group_opt: SYCL: %s\n", e.what());
        return 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_route_group_opt: %s\n", e.what());
        return 1;
    }
}
