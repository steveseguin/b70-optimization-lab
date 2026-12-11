// bench_prod2_ppair: Tier-1 study of src/xmx_prod2_ppair.hpp (Round 15 XPROD2-PPAIR) on the model's 20 NVFP4 layers (card 0
// by default), against the engine's prompt expert chain (engine.hpp, steps of more than SB_MAX = 8 tokens: moe_group,
// xm::super_tiles, xm::split_gather8_once (>= 64 tokens) or split_gather8, xm::prod2<4, 4, 4, 0> gate|up -> Hp,
// xm::prod2<4, 4, 4, 1> down -> yk) = "inc". Arms (each its own kernels, no shared code path with another arm):
//   inc     xm::XProd2<4, 4, 4, MODE>                  (production)
//   prod    pp2::XProd2PP<4, 4, 4, MODE, PROD, 1>      (ARM 1: the PPAIR producer, XProd2's joint_matrix consumer)
//   direct  pp2::XProd2PP<4, 4, 4, MODE, DIRECT, 1>    (ARM 2: the PPAIR producer, the dpas.8x8 builtin consumer)
// Sections:
//  M. the model: metadata; BEFORE the upload, the file descriptors of the 40 NVFP4 expert tensors of layers 0-19 (rank 3,
//     (2304, 2304, 128) / (1152, 2304, 128)) and of their 40 F32 rank-1 [128] scales; after it, the planar views (NVFP4P,
//     scales raw) and every scale finite; the tile layout in place (xm::repack_tiles, as the engine).
//     Routes: the captured routing of a real 3,127-token prompt (BENCH_ROUTES, default the R12 capture
//     /mnt/fast-ai/inkling-cache/tmp/r12c-routes: ffn_moe_topk-<layer>.f32 = 3,127 x 8 expert ids stored as f32, engine
//     INK_DUMP), layer l's route for layer l; every id integral, in 0-127, 8 distinct per token; provenance tokens 3127.
//  R. the eight kernels' arguments, private and spill bytes (any spill: no verdict)
//  Q. the A probe: ARM 2 hands joint_matrix A elements to the builtin in work-item element order (element i = row i,
//     column = lane); one sub-group checks the values against the source and the coordinates IGC reports for each element
//  A. exactness (BENCH_EXACT): shapes x layers 0-19; per shape and layer the production grouping, super-tiles and split
//     (all metadata and P poisoned first), then twice (poison bytes 0xA7 and 0x5C over every output allocation, guards
//     included): each arm's gate|up into its own Hp, each arm's down from inc's Hp into its own y. Every 32-bit word of
//     every arm's whole Hp / y allocation (red zones of 4,096 words on both sides, the unused tiles and slots after the
//     valid region) equals inc's (the same poison: so the same words written with the same bits, and nothing else);
//     the red zones and the unused region keep the poison in every arm; inc's valid region has the same digest under both
//     poisons (every word of it written). Digest lines "D. <shape> L<l> hp=<fnv> y=<fnv>" (inc's valid Hp / y, FNV-1a
//     64 over 4,096-word blocks folded in order: integer only) for an external FMA vs -DINK_NO_FMA diff.
//     Shapes: real windows [c0, c0 + T) of the 3K route: r3127 (the whole prompt: the single-card 3K step), r896a / b / c
//     and r439 (INK_UBATCH=896's four steps), r512, r256, r128, r100, r33, r9 (the smallest step on this path); synthetic:
//     hot128 (every token on experts 0-7: full tiles, full super-tiles), spread66 (every expert 4-5 slots: one partial tile
//     per expert), skew777 (Zipf 1.2 experts per layer). Tiles of 1-16 slots and super-tiles of 1-4 tiles all occur.
//  B. unprofiled reciprocal speed (BENCH_SPEED): per T in BENCH_SPEED_T (default 512, 896, 3127; real routes, tokens
//     [0, T)), one "app" = layers 0-19, each: grouping + super-tiles + split, gate|up, down, then a 16 MiB L2 follower read
//     by every sub-group (the next kernel's cache state); a slot = BENCH_ITERS apps, drained with wait_and_throw and the
//     async check, timed on the host clock. Variants: base (inc + inc), pre (grouping + split + follower only: the
//     non-product floor), <arm>.gu (arm gate|up + inc down), <arm>.dn (inc gate|up + arm down), <arm>.both. Each variant
//     against base in rounds ABBA (even rounds) / BAAB (odd rounds); per round gain = mean(base slots) - mean(arm slots).
//     Reported per T: median µs per app and per 44 apps (the 44 NVFP4 layers of a forward pass), the median paired gain,
//     wins, its share of the chain and of the product kernels (base - pre), and the 3K forecast from Win #27's 2,002.7
//     tok/s (1,561.39 ms per 3,127-token prompt): T = 3127 directly (the single-card 3K prompt is one step of 3,127
//     tokens: ink_run's step for a 3K context is 4,096 tokens), T = 512 / 896 scaled per token (an approximation).
//     Preregistered Tier-1 gate per arm, on its .both variant: at T = 3127 and T = 896 a median paired gain >= max(0.5 %
//     of base, 20 µs per app) with wins in >= 3/4 of the rounds, and at T = 512 a median not slower than 0.5 % of base.
//     .gu / .dn are attribution only.
//  P. BENCH_PROF=1 or INK_PROF=1: a profiled queue (diagnostic: never a verdict).
// Qualifying (exit 0 / 3) only with: no profiling, the real routes, BENCH_NL = 20, BENCH_EXACT=1 with every default shape
// EXACT over all 20 layers and every digest line, the A probe passed, no spills, BENCH_ROUNDS even and >= 4, and all
// three default T. --synthetic is refused (this bench is real-weights only).
// Exit: 0 TIER1 PASS (at least one arm), 1 DIFF / ERROR, 2 usage, 3 qualifying TIER1 KILL, 5 NO VERDICT (diagnostic).
//   bench_prod2_ppair <Inkling-2-Mini-UD-IQ4_XS.gguf> [card = 0]
//   (BENCH_ROUTES <dir>, BENCH_NL 20, BENCH_EXACT 1, BENCH_SPEED 1, BENCH_ITERS 4, BENCH_ROUNDS 8, BENCH_SPEED_T 512,896,3127,
//    BENCH_EXACT_SHAPES all | name,..., BENCH_PROF 0)
//   scripts/build.sh bench_prod2_ppair /tmp/bench_prod2_ppair_fma
//   INK_CFLAGS=-DINK_NO_FMA scripts/build.sh bench_prod2_ppair /tmp/bench_prod2_ppair_nofma
#include "../../src/xmx_prod2_ppair.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>

using namespace ink;

namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, NLMAX = 20, NAPP = 44, PT = 3127, KMAX = PT * KU;
constexpr double TPS3K = 2002.7, MS3K = PT / TPS3K * 1000.0; // Win #27 3K prompt (card 0): 1,561.39 ms per prompt
constexpr size_t GW = 4096;                                  // red-zone words before and after each output allocation
enum ArmId { A_INC, A_PROD, A_DIRECT, A_N };
const char *const aname[A_N] = {"inc", "prod", "direct"};

int envi(const char *n, int def) {
    const char *v = std::getenv(n);
    return v && *v ? std::atoi(v) : def;
}
std::string envs(const char *n, const char *def) {
    const char *v = std::getenv(n);
    return v && *v ? std::string(v) : std::string(def);
}
std::vector<std::string> split_list(const std::string &s) {
    std::vector<std::string> v;
    std::string cur;
    for (char ch : s) {
        if (ch == ',' || ch == ' ') { if (!cur.empty()) v.push_back(cur); cur.clear(); }
        else cur += ch;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}
// the bench's own asynchronous error handler (Device's queue has none)
struct BenchAsync {
    mutable std::mutex mu;
    std::exception_ptr first;
    long n = 0;
    void operator()(sycl::exception_list list) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mu);
            for (const auto &ep : list) { if (!first) first = ep; ++n; }
        } catch (...) {}
    }
    void check() const {
        std::exception_ptr ep;
        { std::lock_guard<std::mutex> lock(mu); ep = first; }
        if (ep) std::rethrow_exception(ep);
    }
};
template <class T> void put_w(sycl::queue &q, const BenchAsync &a, T *dst, const T *src, size_t n) {
    q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
    a.check();
}
template <class T> void get_w(sycl::queue &q, const BenchAsync &a, T *dst, const T *src, size_t n) {
    q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
    a.check();
}
inline void bump(int32_t *c) {
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*c).fetch_add(1);
}
// words of [a, a + n) that differ from [b, b + n)
sycl::event ne_words(sycl::queue &q, const uint32_t *a, const uint32_t *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { if (a[i] != b[i]) bump(cnt); });
}
// words of [a, a + n) that differ from v
sycl::event ne_val(sycl::queue &q, const uint32_t *a, size_t n, uint32_t v, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { if (a[i] != v) bump(cnt); });
}
// FNV-1a 64 of each block of 4,096 words (the last one shorter), folded in order on the host: an integer digest
constexpr size_t DBLK = 4096;
uint64_t digest(sycl::queue &q, const BenchAsync &as, const uint32_t *a, size_t n, uint64_t *scratch, size_t scratch_n) {
    const size_t nb = (n + DBLK - 1) / DBLK;
    if (nb > scratch_n) throw std::runtime_error("digest: scratch too small");
    q.parallel_for(sycl::range<1>(nb), [=](sycl::id<1> id) {
        const size_t b = id[0], e = sycl::min(n, (b + 1) * DBLK);
        uint64_t h = 0xCBF29CE484222325ull;
        for (size_t i = b * DBLK; i < e; ++i) {
            const uint32_t w = a[i];
            for (int k = 0; k < 4; ++k) { h ^= (w >> (8 * k)) & 0xFFu; h *= 0x100000001B3ull; }
        }
        scratch[b] = h;
    });
    std::vector<uint64_t> hb(nb);
    get_w(q, as, hb.data(), scratch, nb);
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint64_t x : hb)
        for (int k = 0; k < 8; ++k) { h ^= (x >> (8 * k)) & 0xFFu; h *= 0x100000001B3ull; }
    h ^= (uint64_t)n; h *= 0x100000001B3ull;
    return h;
}
template <class KN> bool kinfo(Device &d, const char *label) {
    bool ok = true;
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        std::printf("R. %-34s", label);
        try { std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try {
            std::printf("  private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev));
        } catch (const std::exception &) { std::printf("  private n/a"); }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
                const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
                std::printf("  spill %zu B", spill);
                ok = spill == 0;
            } else { std::printf("  spill n/a"); ok = false; }
        } catch (const std::exception &) { std::printf("  spill n/a"); ok = false; }
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("R. %s: kernel query failed (%s)\n", label, e.what()); return false; }
    return ok;
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n ? (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2])) : 0.0;
}

// ---- routes ----
struct Routes { std::vector<std::vector<int32_t>> ids; bool ok = false; std::string why; uint64_t fnv = 0; };
Routes load_routes(const std::string &dir, int NL) {
    Routes r;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) { r.why = dir + ": not a directory"; return r; }
    {
        std::ifstream pf(dir + "/provenance.tsv");
        std::string k, v;
        bool tok = false;
        while (pf >> k >> v) if (k == "tokens") tok = v == std::to_string(PT);
        if (!tok) { r.why = dir + "/provenance.tsv: no 'tokens 3127' line"; return r; }
    }
    uint64_t h = 0xCBF29CE484222325ull;
    for (int l = 0; l < NL; ++l) {
        const std::string p = dir + "/ffn_moe_topk-" + std::to_string(l) + ".f32";
        std::ifstream f(p, std::ios::binary);
        std::vector<float> v((size_t)KMAX);
        if (!f.read(reinterpret_cast<char *>(v.data()), (std::streamsize)(v.size() * 4))) { r.why = p + ": shorter than 3127 x 8 f32"; return r; }
        if (f.peek() != EOF) { r.why = p + ": longer than 3127 x 8 f32"; return r; }
        std::vector<int32_t> ids((size_t)KMAX);
        for (int t = 0; t < PT; ++t) {
            std::set<int32_t> seen;
            for (int k = 0; k < KU; ++k) {
                const float x = v[(size_t)t * KU + k];
                if (!std::isfinite(x) || x != std::floor(x) || x < 0.0f || x >= (float)NE) { r.why = p + ": an id is not an integer in 0-127"; return r; }
                const int32_t id = (int32_t)x;
                if (!seen.insert(id).second) { r.why = p + ": a token repeats an expert"; return r; }
                ids[(size_t)t * KU + k] = id;
                h ^= (uint64_t)(uint32_t)id; h *= 0x100000001B3ull;
            }
        }
        r.ids.push_back(std::move(ids));
    }
    r.ok = true; r.fnv = h;
    return r;
}
enum Kind { R_REAL, R_HOT, R_SPREAD, R_SKEW };
struct Shape { const char *name; int kind, c0, T; };
const Shape xshapes_all[] = {{"r3127", R_REAL, 0, 3127},   {"r896a", R_REAL, 0, 896},    {"r896b", R_REAL, 896, 896}, {"r896c", R_REAL, 1792, 896},
                             {"r439", R_REAL, 2688, 439},  {"r512", R_REAL, 0, 512},     {"r256", R_REAL, 1000, 256}, {"r128", R_REAL, 2000, 128},
                             {"r100", R_REAL, 555, 100},   {"r33", R_REAL, 301, 33},     {"r9", R_REAL, 17, 9},       {"hot128", R_HOT, 0, 128},
                             {"spread66", R_SPREAD, 0, 66}, {"skew777", R_SKEW, 0, 777}};
constexpr int NXS = (int)(sizeof(xshapes_all) / sizeof(xshapes_all[0]));
std::vector<int32_t> synth_ids(int kind, int T, int l) {
    std::vector<int32_t> ids((size_t)T * KU);
    std::mt19937 rng(4242u + 97u * (unsigned)l + 7u * (unsigned)kind);
    std::vector<int> perm(NE);
    for (int i = 0; i < NE; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<double> w(NE);
    for (int i = 0; i < NE; ++i) w[i] = 1.0 / std::pow((double)(i + 1), 1.2);
    for (int t = 0; t < T; ++t) {
        if (kind == R_HOT) { for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = k; continue; }
        if (kind == R_SPREAD) { for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = (t * KU + k * 17 + l) % NE; continue; }
        std::set<int> seen; // R_SKEW: 8 distinct experts by Zipf rank, the ranks permuted per layer
        std::discrete_distribution<int> dd(w.begin(), w.end());
        int k = 0;
        while (k < KU) { const int e = perm[(size_t)dd(rng)]; if (seen.insert(e).second) ids[(size_t)t * KU + k++] = e; }
    }
    return ids;
}
struct Stat { double base = 0, arm = 0, gain = 0, gmin = 0, pct = 0, ej_base = 0, ej_arm = 0; int wins = 0, rounds = 0; };
} // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--synthetic") == 0) {
            std::puts("bench_prod2_ppair: --synthetic is not a qualifying mode (real weights and the real 3K route only); refused");
            return 2;
        }
    if (argc < 2) { std::fprintf(stderr, "usage: bench_prod2_ppair <Inkling-2-Mini-UD-IQ4_XS.gguf> [card = 0]\n"); return 2; }
    try {
        const int card = argc > 2 ? std::atoi(argv[2]) : 0;
        const int NL = envi("BENCH_NL", NLMAX), ITERS = envi("BENCH_ITERS", 4), ROUNDS = envi("BENCH_ROUNDS", 8);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0;
        const bool prof = envi("BENCH_PROF", 0) != 0 || envi("INK_PROF", 0) != 0;
        if (NL < 1 || NL > NLMAX || ITERS < 1 || ROUNDS < 2) throw std::runtime_error("BENCH_NL 1-20, BENCH_ITERS >= 1, BENCH_ROUNDS >= 2");
        std::vector<int> sts;
        for (const std::string &s : split_list(envs("BENCH_SPEED_T", "512,896,3127"))) {
            const int T = std::atoi(s.c_str());
            if (T < 9 || T > PT) throw std::runtime_error("BENCH_SPEED_T: token counts 9-3127");
            if (std::find(sts.begin(), sts.end(), T) == sts.end()) sts.push_back(T);
        }
        std::vector<int> xsel;
        {
            const std::string xs = envs("BENCH_EXACT_SHAPES", "all");
            for (int i = 0; i < NXS; ++i) {
                bool want = xs == "all";
                for (const std::string &t : split_list(xs)) want |= t == xshapes_all[i].name;
                if (want) xsel.push_back(i);
            }
            if (xsel.empty()) throw std::runtime_error("BENCH_EXACT_SHAPES: all or names of section A");
        }
#ifdef INK_NO_FMA
        std::puts("M. build mode=INK_NO_FMA");
#else
        std::puts("M. build mode=fma");
#endif
        std::printf("M. preregistered Tier-1 gate (per arm, on <arm>.both): T 3127 and 896: median paired gain >= max(0.5 %%, 20 us/app), "
                    "wins >= 3/4 rounds; T 512: median >= -0.5 %%; exactness EXACT on every shape x 20 layers, A probe, 0 spills\n");
        // ---- M. the model: descriptors before anything is uploaded ----
        GGUF gf(argv[1]);
        {
            const std::string a = "inkling2.";
            const long ne_ = (long)gf.i(a + "expert_count"), nu_ = (long)gf.i(a + "expert_used_count");
            const long ff_ = (long)gf.i(a + "expert_feed_forward_length"), em_ = (long)gf.i(a + "embedding_length");
            const float sb = (float)gf.f(a + "activation.situ_beta"), sl = (float)gf.f(a + "activation.situ_linear_beta");
            if (ne_ != NE || nu_ != KU || ff_ != NFF || em_ != E || sb != 4.0f || sl != 25.0f)
                throw std::runtime_error("model metadata: experts " + std::to_string(ne_) + " used " + std::to_string(nu_) + " ff " + std::to_string(ff_) +
                                         " embd " + std::to_string(em_) + " (expected 128 / 8 / 1152 / 2304 / SITU 4 / 25)");
            for (int l = 0; l < NLMAX; ++l) {
                const std::string b = "blk." + std::to_string(l) + ".";
                const Tensor *g = gf.find(b + "ffn_gate_up_exps.weight"), *dn = gf.find(b + "ffn_down_exps.weight");
                if (!g || !dn || g->type != G_NVFP4 || dn->type != G_NVFP4 || g->n_dims != 3 || dn->n_dims != 3 || g->ne.size() != 4 || dn->ne.size() != 4 ||
                    g->ne[0] != E || g->ne[1] != 2 * NFF || g->ne[2] != NE || g->ne[3] != 1 || dn->ne[0] != NFF || dn->ne[1] != E || dn->ne[2] != NE || dn->ne[3] != 1)
                    throw std::runtime_error("file: layer " + std::to_string(l) + " experts are not NVFP4 rank 3 (2304, 2304, 128) / (1152, 2304, 128)");
                for (const char *w : {"ffn_gate_up_exps.scale", "ffn_down_exps.scale"}) {
                    const Tensor *s = gf.find(b + w);
                    if (!s || s->type != G_F32 || s->n_dims != 1 || s->ne.size() != 4 || s->ne[0] != NE || s->nel() != NE || s->bytes != (uint64_t)NE * 4)
                        throw std::runtime_error("file: " + b + w + " is not F32 rank-1 [128]");
                    std::vector<float> hs(NE);
                    gf.read_at(hs.data(), s->bytes, gf.data_off + s->off);
                    for (float f : hs)
                        if (!std::isfinite(f)) throw std::runtime_error("file: " + b + w + " contains non-finite scale before upload");
                }
            }
            std::printf("M. file: %d experts, %d used, %d x %d, SITU %.0f / %.0f; layers 0-19: 40 NVFP4 rank-3 expert tensors and 40 F32 [128] "
                        "scales as expected (checked before the upload)\n", NE, KU, E, NFF, sb, sl);
        }
        // the real routes, checked before the upload too
        const std::string rdir = envs("BENCH_ROUTES", "/mnt/fast-ai/inkling-cache/tmp/r12c-routes");
        const Routes routes = load_routes(rdir, NLMAX);
        if (routes.ok) std::printf("M. routes: %s, layers 0-19 x 3127 tokens x 8 ids (fnv %016llx)\n", rdir.c_str(), (unsigned long long)routes.fnv);
        else std::printf("M. routes: %s: SKIPPED every real-route shape and speed (no verdict)\n", routes.why.c_str());
        const float situ_beta = 4.0f, situ_lbeta = 25.0f;
        BenchAsync async;
        Device d(card);
        {
            auto handler = [&async](sycl::exception_list list) { async(list); };
            if (prof) d.q = sycl::queue(d.ctx, d.dev, handler, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
            else d.q = sycl::queue(d.ctx, d.dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
        }
        auto drain = [&]() { d.q.wait_and_throw(); async.check(); };
        std::printf("M. card %d (%s)%s\n", card, d.name().c_str(), prof ? " PROFILED (diagnostic: no verdict)" : "");
        Weights wt;
        wt.upload(d, gf, false);
        drain();
        auto views = planarize(d, gf, wt, false);
        drain();
        std::vector<WView> gu(NLMAX), dn(NLMAX);
        std::vector<const float *> gus(NLMAX), dns(NLMAX);
        auto scale = [&](int l, const char *what) -> const float * {
            const std::string nm = "blk." + std::to_string(l) + "." + what;
            const auto it = views.find(nm);
            if (it == views.end() || !it->second.t || !it->second.p) throw std::runtime_error(nm + ": missing after the upload");
            const WView &v = it->second;
            if (v.t->type != G_F32 || v.kind != K_RAW || v.t->n_dims != 1 || v.t->ne[0] != NE || v.t->nel() != NE)
                throw std::runtime_error(nm + ": not F32 rank-1 [128] in the file layout on the card");
            std::vector<float> h(NE);
            get_w(d.q, async, h.data(), reinterpret_cast<const float *>(v.p), (size_t)NE);
            for (float f : h)
                if (!std::isfinite(f)) throw std::runtime_error(nm + ": a scale is not finite");
            return reinterpret_cast<const float *>(v.p);
        };
        for (int l = 0; l < NLMAX; ++l) {
            gus[l] = scale(l, "ffn_gate_up_exps.scale");
            dns[l] = scale(l, "ffn_down_exps.scale");
            gu[l] = views.at("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
            dn[l] = views.at("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            if (gu[l].kind != K_NVFP4P || dn[l].kind != K_NVFP4P || !gu[l].p || !dn[l].p || gu[l].rb != (size_t)E / 2 + E / 16 || dn[l].rb != (size_t)NFF / 2 + NFF / 16)
                throw std::runtime_error("layer " + std::to_string(l) + ": the experts' planar views are not NVFP4P with rows of cols / 2 + cols / 16 bytes");
        }
        std::printf("M. card: layers 0-19 NVFP4P views; all 40 F32 [128] scales raw and finite\n");
        const size_t gub = gu[0].rb * (size_t)gu[0].t->ne[1], dnb = dn[0].rb * (size_t)dn[0].t->ne[1];
        {
            uint8_t *tmp = d.alloc<uint8_t>(std::max(gub, dnb));
            for (int l = 0; l < NL; ++l) {
                xm::repack_tiles(d.q, const_cast<uint8_t *>(gu[l].p), gu[l].rb, 2 * NFF, E, NE, tmp);
                xm::repack_tiles(d.q, const_cast<uint8_t *>(dn[l].p), dn[l].rb, E, NFF, NE, tmp);
            }
            drain();
            d.release(tmp);
        }
        std::printf("M. layers 0-%d in the tile layout\n", NL - 1);

        // ---- buffers ----
        std::mt19937 rng(12);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t)PT * E);
        for (size_t i = 0; i < hx.size(); ++i) {
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
            if (i % 257 == 3) v = -0.0f;
            else if (i % 257 == 11) v = std::ldexp(1.0f, -140);
            hx[i] = v;
        }
        float *dx = d.alloc<float>(hx.size());
        put_w(d.q, async, dx, hx.data(), hx.size());
        std::vector<int32_t *> rids(NLMAX, nullptr);
        if (routes.ok)
            for (int l = 0; l < NLMAX; ++l) { rids[l] = d.alloc<int32_t>(KMAX); put_w(d.q, async, rids[l], routes.ids[(size_t)l].data(), (size_t)KMAX); }
        int32_t *sids = d.alloc<int32_t>(KMAX), *cnt = d.alloc<int32_t>(1);
        MoeGroups grp;
        grp.alloc(d, NE, KMAX);
        grp.sloc = d.alloc<int32_t>(KMAX);
        xm::Super xst;
        xst.alloc(d, NE, KMAX, 4);
        const size_t tmax = (size_t)MoeGroups::max_tiles(NE, KMAX), stn = (size_t)xm::Super::bound(NE, KMAX, 4);
        const size_t pn = tmax * 3 * MOE_TS * E, hw = tmax * 3 * MOE_TS * NFF / 2, yw = (size_t)KMAX * E; // P halfwords, Hp / y words
        uint16_t *P = d.alloc<uint16_t>(pn);
        std::array<uint32_t *, A_N> Hraw{}, Yraw{};
        std::array<uint16_t *, A_N> Hp{};
        std::array<float *, A_N> Y{};
        for (int a = 0; a < A_N; ++a) {
            Hraw[a] = d.alloc<uint32_t>(hw + 2 * GW); Yraw[a] = d.alloc<uint32_t>(yw + 2 * GW);
            Hp[a] = reinterpret_cast<uint16_t *>(Hraw[a] + GW); Y[a] = reinterpret_cast<float *>(Yraw[a] + GW);
        }
        const size_t dsn = (std::max(hw, yw) + DBLK - 1) / DBLK;
        uint64_t *dscr = d.alloc<uint64_t>(dsn);
        const size_t FN = (size_t)4 << 20; // the follower: a 16 MiB plain read (uint32), one of four buffers in turn
        std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4); }
        uint32_t *fo = d.alloc<uint32_t>(FN / 256);
        drain();
        auto follower = [&](int i) {
            const uint32_t *buf = fb[(size_t)(i & 3)];
            return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
                uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
                if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };

        // ---- the chain (engine.hpp's prompt path for one pass of T tokens) ----
        using EvL = std::vector<std::pair<std::string, sycl::event>>;
        auto prep = [&](const int32_t *ids, int T, const float *x, EvL *ev) {
            const int K = T * KU, tiles = MoeGroups::max_tiles(NE, K);
            auto pr = [&](const char *n, sycl::event e) { if (ev) ev->emplace_back(n, e); };
            pr("moe_group", moe_group(d.q, ids, K, NE, grp));
            pr("moe_super", xm::super_tiles(d.q, grp, NE, xst));
            pr("moe_tiles", T >= 64 ? xm::split_gather8_once(d.q, grp, tiles, T, x, E, KU, E, P) : xm::split_gather8(d.q, grp, tiles, x, E, KU, E, P));
        };
        auto gate_up = [&](int arm, int l, int T, uint16_t *H) -> sycl::event {
            const int stb = xm::Super::bound(NE, T * KU, 4);
            const xm::ActOp aop{gus[l], situ_beta, situ_lbeta};
            if (arm == A_INC) return xm::prod2<4, 4, 4, 0>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, xst, stb, P, aop, H, nullptr, 0);
            if (arm == A_PROD) return pp2::prod2pp<4, 4, 4, 0, pp2::PROD>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, xst, stb, P, aop, H, nullptr, 0);
            return pp2::prod2pp<4, 4, 4, 0, pp2::DIRECT, 1>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, xst, stb, P, aop, H, nullptr, 0);
        };
        auto down = [&](int arm, int l, int T, const uint16_t *H, float *y) -> sycl::event {
            const int stb = xm::Super::bound(NE, T * KU, 4);
            const xm::ActOp aop{gus[l], situ_beta, situ_lbeta};
            if (arm == A_INC) return xm::prod2<4, 4, 4, 1>(d.q, dn[l].p, dnb, NFF, NFF, E / 32, grp, xst, stb, H, aop, nullptr, y, E);
            if (arm == A_PROD) return pp2::prod2pp<4, 4, 4, 1, pp2::PROD>(d.q, dn[l].p, dnb, NFF, NFF, E / 32, grp, xst, stb, H, aop, nullptr, y, E);
            return pp2::prod2pp<4, 4, 4, 1, pp2::DIRECT, 1>(d.q, dn[l].p, dnb, NFF, NFF, E / 32, grp, xst, stb, H, aop, nullptr, y, E);
        };

        // ---- R. kernels ----
        bool nospill = true;
        nospill &= kinfo<xm::XProd2<4, 4, 4, 0>>(d, "inc    XProd2<4,4,4,0> gate|up");
        nospill &= kinfo<xm::XProd2<4, 4, 4, 1>>(d, "inc    XProd2<4,4,4,1> down");
        nospill &= kinfo<pp2::XProd2PP<4, 4, 4, 0, pp2::PROD, 1>>(d, "prod   XProd2PP<..,0,PROD> gate|up");
        nospill &= kinfo<pp2::XProd2PP<4, 4, 4, 1, pp2::PROD, 1>>(d, "prod   XProd2PP<..,1,PROD> down");
        nospill &= kinfo<pp2::XProd2PP<4, 4, 4, 0, pp2::DIRECT, 1>>(d, "direct XProd2PP<..,0,DIRECT> gate|up");
        nospill &= kinfo<pp2::XProd2PP<4, 4, 4, 1, pp2::DIRECT, 1>>(d, "direct XProd2PP<..,1,DIRECT> down");
        kinfo<pp2::AProbe>(d, "probe  AProbe");
        std::printf("R. spills: %s\n", nospill ? "none in the six product kernels" : "PRESENT (no verdict)");

        // ---- Q. the A probe ----
        bool probe_ok = false;
        {
            constexpr int LD = 32;
            std::vector<uint16_t> src((size_t)8 * LD);
            for (int i = 0; i < 8; ++i)
                for (int c = 0; c < LD; ++c) src[(size_t)i * LD + c] = (uint16_t)(0x3C00u + (uint32_t)i * 64u + (uint32_t)c); // distinct finite bf16
            uint16_t *ds = d.alloc<uint16_t>(src.size()), *dout = d.alloc<uint16_t>(128);
            uint32_t *drc = d.alloc<uint32_t>(256);
            put_w(d.q, async, ds, src.data(), src.size());
            d.q.memset(dout, 0xFF, 256); d.q.memset(drc, 0xFF, 1024);
            pp2::a_probe(d.q, ds, LD, dout, drc);
            drain();
            std::vector<uint16_t> o(128);
            std::vector<uint32_t> rc(256);
            get_w(d.q, async, o.data(), dout, 128);
            get_w(d.q, async, rc.data(), drc, 256);
            int bad_v = 0, bad_rc = 0;
            for (int n = 0; n < 16; ++n)
                for (int i = 0; i < 8; ++i) {
                    bad_v += o[(size_t)n * 8 + i] != src[(size_t)i * LD + n];
                    bad_rc += rc[((size_t)n * 8 + i) * 2] != (uint32_t)i || rc[((size_t)n * 8 + i) * 2 + 1] != (uint32_t)n;
                }
            probe_ok = bad_v == 0 && bad_rc == 0;
            std::printf("Q. A probe: element i of lane n == A[i][n]: %d of 128 differ; IGC coordinates == (i, n): %d of 128 differ%s: %s\n", bad_v, bad_rc,
                        pp2::PROBE_COORD ? "" : " (PP2_PROBE_COORD=0: coordinates not queried, values only)", probe_ok ? "PASS" : "FAIL");
        }

        // ---- A. exactness ----
        long xdiff = 0, ndig = 0;
        std::set<int> xdone;
        if (exact) {
            std::printf("A. %zu shapes x layers 0-%d: Hp (gate|up) and y (down from inc's Hp) of prod and direct vs inc, whole allocations, poisons 0xA7 / 0x5C\n",
                        xsel.size(), NL - 1);
            for (int xi : xsel) {
                const Shape &s = xshapes_all[xi];
                if (s.kind == R_REAL && !routes.ok) { std::printf("A. %-9s SKIPPED (no real routes)\n", s.name); continue; }
                const int T = s.T, K = T * KU;
                long sdiff = 0;
                for (int l = 0; l < NL; ++l) {
                    const int32_t *ids = nullptr;
                    if (s.kind == R_REAL) ids = rids[l] + (size_t)s.c0 * KU;
                    else { const std::vector<int32_t> h = synth_ids(s.kind, T, l); put_w(d.q, async, sids, h.data(), h.size()); ids = sids; }
                    // poisoned metadata and inputs, then the production grouping, super-tiles and split
                    d.q.memset(P, 0x96, pn * 2);
                    d.q.memset(grp.count, 0x98, 4); d.q.memset(grp.exp, 0x98, NE * 4); d.q.memset(grp.off, 0x98, (NE + 1) * 4);
                    d.q.memset(grp.slots, 0x98, (size_t)KMAX * 4); d.q.memset(grp.ecount, 0x98, NE * 4); d.q.memset(grp.ntiles, 0x98, 4);
                    d.q.memset(grp.tile_exp, 0x98, tmax * 4); d.q.memset(grp.tile_s0, 0x98, tmax * 4); d.q.memset(grp.tile_n, 0x98, tmax * 4);
                    d.q.memset(grp.sloc, 0x98, (size_t)KMAX * 4);
                    d.q.memset(xst.t0, 0x99, stn * 4); d.q.memset(xst.n, 0x99, stn * 4); d.q.memset(xst.count, 0x99, 4);
                    prep(ids, T, dx + (size_t)(s.kind == R_REAL ? s.c0 : 0) * E, nullptr);
                    int32_t nt = 0;
                    get_w(d.q, async, &nt, grp.ntiles, 1);
                    if (nt <= 0 || (size_t)nt > tmax) throw std::runtime_error(std::string(s.name) + ": tile count out of range");
                    const size_t hv = (size_t)nt * 3 * MOE_TS * NFF / 2, yv = (size_t)K * E; // valid words
                    uint64_t dg_h[2] = {0, 0}, dg_y[2] = {0, 0};
                    long dH[A_N] = {0, 0, 0}, dY[A_N] = {0, 0, 0}, dG = 0;
                    for (int pass = 0; pass < 2; ++pass) {
                        const uint8_t pz = pass ? 0x5C : 0xA7;
                        const uint32_t pw = 0x01010101u * pz;
                        for (int a = 0; a < A_N; ++a) { d.q.memset(Hraw[a], pz, (hw + 2 * GW) * 4); d.q.memset(Yraw[a], pz, (yw + 2 * GW) * 4); }
                        for (int a = 0; a < A_N; ++a) gate_up(a, l, T, Hp[a]);
                        for (int a = 0; a < A_N; ++a) down(a, l, T, Hp[A_INC], Y[a]);
                        for (int a = A_PROD; a < A_N; ++a) {
                            int32_t c = 0;
                            d.q.memset(cnt, 0, 4);
                            ne_words(d.q, Hraw[A_INC], Hraw[a], hw + 2 * GW, cnt);
                            get_w(d.q, async, &c, cnt, 1);
                            dH[a] += c;
                            d.q.memset(cnt, 0, 4);
                            ne_words(d.q, Yraw[A_INC], Yraw[a], yw + 2 * GW, cnt);
                            get_w(d.q, async, &c, cnt, 1);
                            dY[a] += c;
                        }
                        for (int a = 0; a < A_N; ++a) { // red zones and the unused region keep the poison
                            int32_t c = 0;
                            d.q.memset(cnt, 0, 4);
                            ne_val(d.q, Hraw[a], GW, pw, cnt);
                            ne_val(d.q, Hraw[a] + GW + hv, hw - hv + GW, pw, cnt);
                            ne_val(d.q, Yraw[a], GW, pw, cnt);
                            ne_val(d.q, Yraw[a] + GW + yv, yw - yv + GW, pw, cnt);
                            get_w(d.q, async, &c, cnt, 1);
                            dG += c;
                        }
                        dg_h[pass] = digest(d.q, async, Hraw[A_INC] + GW, hv, dscr, dsn);
                        dg_y[pass] = digest(d.q, async, Yraw[A_INC] + GW, yv, dscr, dsn);
                    }
                    const bool cover = dg_h[0] == dg_h[1] && dg_y[0] == dg_y[1];
                    const long dd = dH[A_PROD] + dH[A_DIRECT] + dY[A_PROD] + dY[A_DIRECT] + dG + (cover ? 0 : 1);
                    sdiff += dd;
                    std::printf("D. %s L%d hp=%016llx y=%016llx\n", s.name, l, (unsigned long long)dg_h[0], (unsigned long long)dg_y[0]);
                    ++ndig;
                    if (dd)
                        std::printf("A. %-9s L%-2d DIFF: hp prod %ld direct %ld, y prod %ld direct %ld, poison kept %s (%ld), inc covers its valid region %s\n", s.name, l,
                                    dH[A_PROD], dH[A_DIRECT], dY[A_PROD], dY[A_DIRECT], dG ? "NO" : "yes", dG, cover ? "yes" : "NO");
                }
                drain();
                std::printf("A. %-9s T %4d (tokens %d-%d): %s over layers 0-%d\n", s.name, T, s.c0, s.c0 + T - 1, sdiff ? "DIFF" : "EXACT", NL - 1);
                xdiff += sdiff;
                if (!sdiff) xdone.insert(xi);
            }
            drain();
            std::printf("A. EXACT %zu of %zu shapes, %ld digest lines%s\n", xdone.size(), xsel.size(), ndig, xdiff ? " (DIFF: exit 1)" : "");
            if (xdiff) return 1;
        }

        // ---- B. speed ----
        struct SV { std::string name; int g, dv; };
        std::vector<SV> svs = {{"base", A_INC, A_INC}, {"pre", -1, -1}};
        for (int a = A_PROD; a < A_N; ++a) {
            svs.push_back({std::string(aname[a]) + ".gu", a, A_INC});
            svs.push_back({std::string(aname[a]) + ".dn", A_INC, a});
            svs.push_back({std::string(aname[a]) + ".both", a, a});
        }
        std::map<std::pair<int, std::string>, Stat> st; // (T, variant)
        std::map<int, double> xprod;                     // T -> median (base - pre) per app
        bool speed_done = false;
        if (speed && routes.ok) {
            auto app = [&](const SV &v, int T, int it) {
                for (int l = 0; l < NL; ++l) {
                    prep(rids[l], T, dx, nullptr);
                    if (v.g >= 0) gate_up(v.g, l, T, Hp[v.g]);
                    if (v.dv >= 0) down(v.dv, l, T, Hp[v.g >= 0 ? v.g : A_INC], Y[v.dv]);
                    follower(it * NL + l);
                }
            };
            auto slot = [&](const SV &v, int T, double &ej) {
                const double e0 = d.energy_j(), t0 = now_s();
                for (int i = 0; i < ITERS; ++i) app(v, T, i);
                drain();
                const double t1 = now_s(), e1 = d.energy_j();
                ej = e0 >= 0.0 && e1 >= e0 ? (e1 - e0) / ITERS : -1.0;
                return (t1 - t0) / ITERS * 1e6; // µs per app (NL layers)
            };
            std::printf("B. unprofiled reciprocal ABBA / BAAB, %d rounds x %d apps per slot, layers 0-%d, real route tokens [0, T)%s\n", ROUNDS, ITERS, NL - 1,
                        prof ? " (PROFILED: diagnostic)" : "");
            for (int T : sts) {
                { double ej; for (const SV &v : svs) slot(v, T, ej); } // one untimed slot per variant (first launches)
                for (size_t vi = 1; vi < svs.size(); ++vi) {
                    const SV &v = svs[vi];
                    std::vector<double> gb, ga, gg, eb, ea;
                    int wins = 0;
                    for (int r = 0; r < ROUNDS; ++r) {
                        double b[2], a[2], ebj[2], eaj[2];
                        if (r % 2 == 0) { b[0] = slot(svs[0], T, ebj[0]); a[0] = slot(v, T, eaj[0]); a[1] = slot(v, T, eaj[1]); b[1] = slot(svs[0], T, ebj[1]); }
                        else { a[0] = slot(v, T, eaj[0]); b[0] = slot(svs[0], T, ebj[0]); b[1] = slot(svs[0], T, ebj[1]); a[1] = slot(v, T, eaj[1]); }
                        const double bm = 0.5 * (b[0] + b[1]), am = 0.5 * (a[0] + a[1]);
                        gb.push_back(bm); ga.push_back(am); gg.push_back(bm - am);
                        eb.push_back(0.5 * (ebj[0] + ebj[1])); ea.push_back(0.5 * (eaj[0] + eaj[1]));
                        wins += bm - am > 0.0;
                    }
                    Stat s;
                    s.base = median(gb); s.arm = median(ga); s.gain = median(gg); s.gmin = *std::min_element(gg.begin(), gg.end());
                    s.pct = s.base > 0.0 ? 100.0 * s.gain / s.base : 0.0; s.wins = wins; s.rounds = ROUNDS;
                    s.ej_base = median(eb); s.ej_arm = median(ea);
                    st[{T, v.name}] = s;
                    if (v.name == "pre") xprod[T] = s.gain; // base - pre: the two product kernels of 20 layers
                    std::printf("B. T %4d %-12s base %10.1f us/app  arm %10.1f  gain %+9.1f us (%+6.2f %%, min %+8.1f)  wins %d/%d  44 apps: %8.2f -> %8.2f ms  "
                                "energy %.2f -> %.2f J/app\n", T, v.name.c_str(), s.base, s.arm, s.gain, s.pct, s.gmin, wins, ROUNDS,
                                NAPP * s.base / NL / 1000.0, NAPP * s.arm / NL / 1000.0, s.ej_base, s.ej_arm);
                }
            }
            speed_done = true;
        } else if (speed) std::printf("B. SKIPPED: no real routes\n");

        // ---- forecast and verdict ----
        if (speed_done) {
            std::printf("B. per-app numbers are %d layers; x %d / %d gives a forward pass's 44 NVFP4 layers. 3K: %.2f ms per prompt at %.1f tok/s (Win #27)\n", NL, NAPP, NL, MS3K, TPS3K);
            for (int T : sts) {
                const double xp = xprod.count(T) ? xprod[T] : 0.0;
                std::printf("B. T %4d: product kernels (base - pre) %.1f us per %d layers = %.2f ms per 44 apps", T, xp, NL, NAPP * xp / NL / 1000.0);
                if (T == PT) std::printf(" (the 3K prompt's XProd2 time; the brief's estimate is ~734 ms)");
                std::printf("\n");
                for (int a = A_PROD; a < A_N; ++a)
                    for (const char *sfx : {".gu", ".dn", ".both"}) {
                        const auto it = st.find({T, std::string(aname[a]) + sfx});
                        if (it == st.end()) continue;
                        const double g44 = NAPP * it->second.gain / NL / 1000.0;  // ms per 44 apps of T tokens
                        const double g3k = g44 * (double)PT / (double)T;           // per 3,127-token prompt (T = 3127: direct)
                        const double ms = MS3K - g3k;
                        std::printf("B. T %4d %-12s gain %+7.2f ms / 44 apps = %+6.2f %% of the products; 3K forecast %s%.1f tok/s (%+.2f %%)\n", T,
                                    (std::string(aname[a]) + sfx).c_str(), g44, xp > 0.0 ? 100.0 * it->second.gain / xp : 0.0, T == PT ? "" : "(scaled) ",
                                    PT / ms * 1000.0, 100.0 * (MS3K / ms - 1.0));
                    }
            }
        }
        const std::set<int> need_t = {512, 896, 3127};
        const bool all_t = std::all_of(need_t.begin(), need_t.end(), [&](int T) { return std::find(sts.begin(), sts.end(), T) != sts.end(); });
        const bool all_x = exact && (int)xdone.size() == NXS && (int)xsel.size() == NXS && ndig == (long)NXS * NL;
        const bool qualifying = !prof && routes.ok && NL == NLMAX && all_x && probe_ok && nospill && ROUNDS >= 4 && ROUNDS % 2 == 0 && all_t && speed_done;
        if (!probe_ok) std::printf("V. the A probe failed: ARM 2's operand order is not what it assumes\n");
        if (!qualifying) {
            std::printf("V. NO VERDICT (diagnostic): need no profiling (%s), real routes (%s), BENCH_NL 20 (%d), every shape EXACT with digests (%zu/%d, %ld/%d), "
                        "A probe (%s), no spills (%s), even BENCH_ROUNDS >= 4 (%d), T 512 / 896 / 3127 timed (%s)\n",
                        prof ? "NO" : "yes", routes.ok ? "yes" : "NO", NL, xdone.size(), NXS, ndig, NXS * NL, probe_ok ? "yes" : "NO", nospill ? "yes" : "NO",
                        ROUNDS, all_t && speed_done ? "yes" : "NO");
            drain();
            return 5;
        }
        int pass = 0;
        for (int a = A_PROD; a < A_N; ++a) {
            const std::string nm = std::string(aname[a]) + ".both";
            bool ok = true;
            for (int T : {3127, 896}) {
                const Stat &s = st.at({T, nm});
                const bool g = s.gain >= std::max(0.005 * s.base, 20.0) && 4 * s.wins >= 3 * s.rounds;
                std::printf("V. %-12s T %4d: gain %+.1f us (%+.2f %%), wins %d/%d: %s\n", nm.c_str(), T, s.gain, s.pct, s.wins, s.rounds, g ? "pass" : "FAIL");
                ok &= g;
            }
            const Stat &s5 = st.at({512, nm});
            const bool g5 = s5.gain >= -0.005 * s5.base;
            std::printf("V. %-12s T  512: gain %+.1f us (%+.2f %%): %s\n", nm.c_str(), s5.gain, s5.pct, g5 ? "pass (not slower than 0.5 %)" : "FAIL");
            ok &= g5;
            std::printf("V. %s: TIER1 %s\n", aname[a], ok ? "PASS" : "KILL");
            pass += ok;
        }
        drain();
        return pass ? 0 : 3;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_prod2_ppair: %s\n", e.what());
        std::printf("V. ERROR: %s\n", e.what());
        return 1;
    }
}
