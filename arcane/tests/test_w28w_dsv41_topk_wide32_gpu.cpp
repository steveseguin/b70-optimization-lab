// Wave-28W: select_lightning_topk_wide in one launch per stage for 17..32 slots against the two 16-slot slices.
// Modes: gate (memcmp of every output and all scratch) | abba (whole call) | stage (per stage) | iters (scorer sweep).
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() { return 0; }
#else
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_unsloth_bal_decode.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace wd = b70::dsv41_attn::wide_detail;
using hf = sycl::half;
namespace {
constexpr int W = kMaxWideSlots, B = kCandTopKBlocks, S = detail::kTile + kTopK + B, IQ = kIdxHeads * kIdxDim;
constexpr int GUARD = 64;
enum Kind { plain, pick, restricted, mixed };
const char* kind_name[] = {"plain", "pick", "restricted", "mixed"};

struct Pool {
    sycl::queue& q;
    std::vector<void*> v;
    template<class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    ~Pool() { q.wait(); for (void* p : v) sycl::free(p, q); }
};
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
template<class T> void fill(sycl::queue& q, T* p, size_t n, uint32_t seed, float s) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
        p[i] = T((float(r & 0xffff) + float(r >> 16)) / 65536.f * s - s);
    });
}

struct Bench {
    sycl::queue& q;
    Pool pool{q, {}};
    int cap;                      // compressed rows per slot
    hf* comp;
    float *iq, *iw;
    int32_t* cand;
    struct Out { float* scores; int32_t *ids, *top, *cand; } o[2];
    uint32_t *evict, *sink;
    static constexpr size_t evict_words = (96u << 20) / 4;

    Bench(sycl::queue& queue, int rows) : q(queue), cap(rows) {
        comp = pool.get<hf>(size_t(W) * cap * kCompRowHalfs);
        iq = pool.get<float>(W * IQ);
        iw = pool.get<float>(W * kIdxHeads);
        cand = pool.get<int32_t>(W * B);
        for (auto& x : o) x = {pool.get<float>((W + 1) * S + GUARD), pool.get<int32_t>(W * S + GUARD),
                               pool.get<int32_t>(W * kTopK + GUARD), pool.get<int32_t>(W * B + GUARD)};
        evict = pool.get<uint32_t>(evict_words);
        sink = pool.get<uint32_t>(16);
        q.memset(evict, 0, evict_words * 4);
        inputs(1, false);
    }
    void inputs(uint32_t seed, bool special) {
        fill(q, comp, size_t(W) * cap * kCompRowHalfs, seed, 1.7f);
        fill(q, iq, W * IQ, seed + 1, 1.7f);
        fill(q, iw, W * kIdxHeads, seed + 2, .02f);
        q.wait();
        if (!special) return;
        // Exact ties (rows 8..23 equal), a zero head, and non-finite query, weight and key values.
        q.parallel_for(sycl::range<2>(W * 16, kCompRowHalfs), [comp = comp, cap = cap](sycl::id<2> i) {
            hf* c = comp + (i[0] / 16) * size_t(cap) * kCompRowHalfs;
            c[(8 + i[0] % 16) * kCompRowHalfs + i[1]] = c[i[1]];
        });
        const float bad[3] = {NAN, INFINITY, -INFINITY};
        const hf hbad[3] = {hf(NAN), hf(INFINITY), hf(-INFINITY)};
        q.memset(iq + 2 * IQ, 0, kIdxDim * 4);
        q.memcpy(iq + 5 * IQ + 200, bad, 12);
        q.memcpy(iq + 18 * IQ + 300, bad, 12);
        q.memcpy(iw + 19 * kIdxHeads + 3, bad, 12);
        q.memcpy(comp + (size_t(20) * cap + 3) * kCompRowHalfs + kHeadDim + 7, hbad, 6);
        q.wait();
    }
    // n[m]: compressed rows of slot m. A ragged list has an empty entry, an out-of-range one and a duplicate.
    WideTopkSlots slots(const std::vector<int>& n, int ratio, Kind kind, int blocks, bool ragged) {
        WideTopkSlots s{};
        std::vector<int32_t> lists(W * B, -1);
        for (int m = 0; m < int(n.size()); ++m) {
            const int nc = ratio == 1 ? std::max(1, n[m]) : n[m], nb = (nc + 7) / 8;   // ratio 1 always has a row
            const bool list = nc && (kind == restricted || (kind == mixed && m % 2));
            const int kb = !list ? 0 : std::clamp(ragged ? (blocks ? blocks : nb) - 3 * m : (blocks ? blocks : nb), 5, B);
            for (int j = 0; j < kb; ++j) lists[m * B + j] = ragged ? int((j * 37u + m) % unsigned(nb)) : j;
            if (list && ragged) {
                lists[m * B + 1] = -1;
                lists[m * B + 2] = nb + 3;
                lists[m * B + kb - 1] = lists[m * B];
            }
            s.comp_rows_f16[m] = nc ? comp + size_t(m) * cap * kCompRowHalfs : nullptr;
            s.n_comp[m] = nc;
            s.pos[m] = ratio == 2 ? std::max(0, 2 * nc - 1 + (nc ? m % 2 : 0)) : nc - 1;
            s.k_blk_in[m] = kb;
            s.cand_in[m] = kb ? cand + m * B : nullptr;
        }
        q.memcpy(cand, lists.data(), lists.size() * 4).wait();
        return s;
    }
    void bind(WideTopkSlots& s, int M, Kind kind, int arm) {
        for (int m = 0; m < M; ++m) {
            s.topk_out[m] = s.n_comp[m] ? o[arm].top + m * kTopK : nullptr;
            s.cand_out[m] = kind == pick && s.n_comp[m] ? o[arm].cand + m * B : nullptr;
        }
    }
    void run(WideTopkSlots& s, int M, int ratio, Kind kind, int arm) {
        if (!select_lightning_topk_wide(q, s, iq, iw, M, ratio, kind == pick, o[arm].scores, size_t(M) * S,
                                        o[arm].ids, size_t(M) * S, kTopK, kCandBlockSize, B, true, true, arm == 1))
            throw std::runtime_error("wide declined");
    }
    template<class T> bool same(const T* a, const T* b, size_t n) {
        std::vector<T> x(n), y(n);
        q.wait();
        q.memcpy(x.data(), a, n * sizeof(T)).wait();
        q.memcpy(y.data(), b, n * sizeof(T)).wait();
        return !std::memcmp(x.data(), y.data(), n * sizeof(T));
    }
    bool parity(const WideTopkSlots& base, int M, int ratio, Kind kind) {
        WideTopkSlots s[2] = {base, base};
        for (int arm = 0; arm < 2; ++arm) {
            auto& x = o[arm];
            q.memset(x.scores, 0xff, (W * S + GUARD) * 4);
            q.memset(x.ids, 0xff, (W * S + GUARD) * 4);
            q.memset(x.top, 0xff, (W * kTopK + GUARD) * 4);
            q.memset(x.cand, 0xff, (W * B + GUARD) * 4);
            bind(s[arm], M, kind, arm);
            if (arm && std::getenv("W28W_BREAK")) q.memset(iq + 16 * IQ + 1, 0, 4);   // negative control
            run(s[arm], M, ratio, kind, arm);
        }
        q.wait_and_throw();
        return !std::memcmp(s[0].k_sel_out, s[1].k_sel_out, sizeof s[0].k_sel_out) &&
               !std::memcmp(s[0].k_blk_out, s[1].k_blk_out, sizeof s[0].k_blk_out) &&
               !std::memcmp(s[0].k_blk_in, s[1].k_blk_in, sizeof s[0].k_blk_in) &&
               same(o[0].top, o[1].top, W * kTopK + GUARD) && same(o[0].cand, o[1].cand, W * B + GUARD) &&
               same(o[0].scores, o[1].scores, W * S + GUARD) && same(o[0].ids, o[1].ids, W * S + GUARD);
    }
    // Read-only eviction, so no write-back is billed to the timed call.
    template<class F> double cold(F&& f) {
        q.parallel_for(sycl::range<1>(4096), [f = evict, s = sink](sycl::id<1> i) {
            uint32_t a = 0;
            for (size_t j = i[0]; j < evict_words / 16; j += 4096) a += f[j * 16];
            if (a == 0x12345678u) *s = a;
        }).wait();
        const auto t = std::chrono::steady_clock::now();
        f();
        q.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    }
};
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template<class A, class C> std::pair<double, double> abba(Bench& b, int rounds, A&& f0, C&& f1) {
    std::vector<double> x, y;
    b.cold(f0); b.cold(f1);
    for (int r = 0; r < rounds; ++r) {
        x.push_back(b.cold(f0)); y.push_back(b.cold(f1));
        y.push_back(b.cold(f1)); x.push_back(b.cold(f0));
    }
    return {med(x), med(y)};
}

// One stage of one tile, as the launchers submit it. slice = true: 16-slot kernels over [0,16), [16,M).
struct Stage {
    Bench& b;
    WideTopkSlots s;
    int M, count;
    Kind kind;
    detail::Layout lay = detail::layout(kTopK, B);
    wd::TopkTile t{lay.stride(), lay.block_offset(), kCandBlockSize, detail::kTile, 0};
    int kr() const { int v = 0; for (int m = 0; m < M; ++m) v = std::max(v, s.k_sel_out[m]); return v; }
    int kb() const { int v = 0; for (int m = 0; m < M; ++m) v = std::max(v, s.k_blk_out[m]); return v; }
    int max_in() const { int v = 0; for (int m = 0; m < M; ++m) v = std::max(v, s.k_blk_in[m]); return v; }
    template<class F> void slices(F&& f) {
        for (int i = 0; i < wide_slice_count(M); ++i) {
            const auto x = wide_slice(M, i);
            f(x.count, wd::Selection{b.iq + size_t(x.first) * IQ, b.iw + size_t(x.first) * kIdxHeads,
                                     slice_wide_slots(s, x), b.o[0].scores + size_t(x.first) * S,
                                     b.o[0].ids + size_t(x.first) * S, lay, kCandBlockSize, detail::kTile, 0});
        }
    }
    void dedup_old() { slices([&](int n, const wd::Selection& a) { b.q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tmp(detail::sort_size(max_in()), h);
        h.parallel_for(sycl::nd_range<1>{size_t(n) * 256, 256}, wd::TopkDedupWideKernel{a, tmp}); }); }); }
    void score_old() { slices([&](int n, const wd::Selection& a) { const int w = detail::ceil_div(count, 128);
        b.q.parallel_for(sycl::nd_range<1>{size_t(n) * w * 16, 16}, wd::TopkDpasWideKernel{a, w}); }); }
    int cap() const { return detail::sort_size(std::max(count + kr(), kb() ? detail::ceil_div(count, 8) + kb() : 0)); }
    void merge_old() { slices([&](int n, const wd::Selection& a) { b.q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> keys(cap(), h);
        h.parallel_for(sycl::nd_range<1>{size_t(n) * (kb() ? 2 : 1) * 256, 256}, wd::TopkMergeWideKernel{a, n, keys}); }); }); }
    void dedup_new(size_t L = 256) { wd::TopkDedupWide32Args a{}; for (int m = 0; m < M; ++m) { a.cand_in[m] = s.cand_in[m]; a.n_comp[m] = s.n_comp[m]; a.k_blk_in[m] = s.k_blk_in[m]; }
        a.ids = b.o[0].ids; a.stride = t.stride; a.block_offset = t.block_offset; a.bs = 8;
        b.q.submit([&](sycl::handler& h) { sycl::local_accessor<uint32_t, 1> tmp(detail::sort_size(max_in()), h);
            h.parallel_for(sycl::nd_range<1>{size_t(M) * L, L}, wd::TopkDedupWide32Kernel{a, tmp}); }); }
    void score_new(int iters) { wd::TopkDpasWide32Args a{}; for (int m = 0; m < M; ++m) { a.comp_rows_f16[m] = s.comp_rows_f16[m]; a.n_comp[m] = s.n_comp[m]; a.k_blk_in[m] = s.k_blk_in[m]; }
        a.iq = b.iq; a.iw = b.iw; a.scores = b.o[0].scores; a.ids = b.o[0].ids; a.t = t; a.iters = iters; a.wgs = detail::ceil_div(count, 128 * iters);
        b.q.parallel_for(sycl::nd_range<1>{size_t(M) * a.wgs * 16, 16}, wd::TopkDpasWide32Kernel{a}); }
    void merge_new(size_t L = 0) { if (!L) L = wd::topk_wide32_merge_lanes(cap()); wd::TopkMergeWide32Args a{}; for (int m = 0; m < M; ++m) { a.cand_out[m] = s.cand_out[m]; a.topk_out[m] = s.topk_out[m]; a.n_comp[m] = s.n_comp[m]; a.k_blk_in[m] = s.k_blk_in[m]; a.k_blk_out[m] = s.k_blk_out[m]; a.k_sel_out[m] = s.k_sel_out[m]; }
        a.scores = b.o[0].scores; a.ids = b.o[0].ids; a.t = t; a.M = M;
        b.q.submit([&](sycl::handler& h) { sycl::local_accessor<uint64_t, 1> keys(cap(), h);
            h.parallel_for(sycl::nd_range<1>{size_t(M) * (kb() ? 2 : 1) * L, L}, wd::TopkMergeWide32Kernel{a, keys}); }); }
};
Stage stage(Bench& b, int M, int nc, Kind kind) {
    Stage x{b, b.slots(std::vector<int>(M, nc), 1, kind, 0, false), M, std::min(nc, detail::kTile), kind};
    b.bind(x.s, M, kind, 0);
    b.run(x.s, M, 1, kind, 0);   // fills the host widths and valid scratch
    b.q.wait();
    return x;
}
} // namespace

int main(int ac, char** av) try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::ext::intel::info::device::pci_address>().find("a3:00") == std::string::npos)
        throw std::runtime_error("Card 4 only");
    const std::string mode = ac > 1 ? av[1] : "gate";
    const int rounds = ac > 2 ? std::atoi(av[2]) : 10;
    const int widths[] = {17, 20, 24, 28, 32};
    if (mode == "gate") {
        Bench b(q, 4200);
        const int N[] = {1550, 0, 1, 127, 128, 129, 2048, 4096, 511, 512, 513, 7, 8, 9, 2049, 1024, 4100};
        int cases = 0, bad = 0;
        const auto one = [&](const std::vector<int>& n, int ratio, Kind k, int blocks, bool ragged, const char* tag) {
            const int M = int(n.size());
            const bool ok = b.parity(b.slots(n, ratio, k, blocks, ragged), M, ratio, k);
            ++cases;
            if (!ok && bad++ < 10) std::printf("  DIFF M=%d ratio=%d %s %s blocks=%d\n", M, ratio, kind_name[k], tag, blocks);
        };
        for (bool special : {false, true}) {
            b.inputs(special ? 77 : 1, special);
            for (int M : widths) for (int ratio : {1, 2}) for (Kind k : {plain, pick, restricted, mixed}) {
                for (int off = 0; off < 17; off += 2) {
                    std::vector<int> n(M);
                    for (int m = 0; m < M; ++m) n[m] = N[(m * 5 + off) % 17];
                    one(n, ratio, k, 0, true, "mixed-n");
                }
                if (!special) for (int nc : {0, 1, 127, 128, 129, 1550, 2048, 4096}) one(std::vector<int>(M, nc), ratio, k, 0, false, "same-n");
                // Only the last slot has work; and lists longer than one tile next to short ones.
                std::vector<int> n(M, 0); n[M - 1] = 4096;
                one(n, ratio, k, 0, true, "last-only");
                if (k >= restricted) one(std::vector<int>(M, 4096), ratio, k, 2048, true, "blocks-2048");
            }
        }
        std::printf("%s gate memcmp %d/%d\n", bad ? "FAIL" : "PASS", cases - bad, cases);
        return bad != 0;
    }
    if (mode == "rope") {
        // The step's RoPE tables sit in scores row M: ratios 1 and 2 must agree, and no top-k may touch the row.
        Bench b(q, 4200);
        namespace bal = b70::dsv41_unsloth_bal;
        int32_t* pos = b.pool.get<int32_t>(W);
        float* ref = b.pool.get<float>(3 * W * 64);
        std::vector<int32_t> p(W);
        for (int m = 0; m < W; ++m) p[m] = (m * 1237 + 5) % 9000;
        q.memcpy(pos, p.data(), W * 4).wait();
        int cases = 0, bad = 0;
        for (int M : widths) {
            for (int r = 0; r < 3; ++r) if (!bal::try_launch_rope_cs_table(q, ref + r * W * 64, 0, M, r, pos)) throw std::runtime_error("table declined");
            ++cases; bad += !b.same(ref + W * 64, ref + 2 * W * 64, size_t(M) * 64);
            for (int arm : {0, 1}) for (int ratio : {1, 2}) for (Kind k : {plain, pick, restricted, mixed}) for (int nc : {1, 1550, 4096}) {
                float* cs = b.o[arm].scores + select_scratch_floats_needed(M);
                for (int t = 0; t < 2; ++t) if (!bal::try_launch_rope_cs_table(q, cs + t * W * 64, 0, M, t, pos)) throw std::runtime_error("table declined");
                auto s = b.slots(std::vector<int>(M, nc), ratio, k, 0, false);
                b.bind(s, M, k, arm);
                b.run(s, M, ratio, k, arm);
                ++cases; bad += !b.same(cs, ref, size_t(M) * 64) || !b.same(cs + W * 64, ref + W * 64, size_t(M) * 64);
            }
        }
        std::printf("%s rope tables %d/%d\n", bad ? "FAIL" : "PASS", cases - bad, cases);
        for (int M : widths) {   // cost of one table inside a run of 20 dependent launches
            std::vector<double> v;
            for (int r = 0; r < 20; ++r) {
                const auto t = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) bal::try_launch_rope_cs_table(q, ref, 0, M, 1, pos);
                q.wait();
                v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 20);
            }
            std::printf("rope table M=%d %.2f us each\n", M, med(v));
        }
        return bad != 0;
    }
    if (mode == "null") {   // old against old: the timing floor
        Bench b(q, 2100);
        for (int M : widths) { auto s = b.slots(std::vector<int>(M, 1550), 1, plain, 0, false); b.bind(s, M, plain, 0);
            const auto f = [&] { b.run(s, M, 1, plain, 0); }; const auto [x, y] = abba(b, rounds, f, f);
            std::printf("null M=%d %.1f %.1f %.3fx\n", M, x, y, x / y); }
        return 0;
    }
    if (mode == "iters") {
        Bench b(q, 2100);
        for (int nc : {512, 1024, 1550, 2048}) for (int M : {17, 20, 22, 24, 28, 30, 32}) {
            Stage x = stage(b, M, nc, plain);
            std::printf("score M=%d n=%d old %.1f", M, nc, med([&] { std::vector<double> v; for (int r = 0; r < rounds; ++r) v.push_back(b.cold([&] { x.score_old(); })); return v; }()));
            std::vector<std::vector<double>> v(9);
            for (int r = 0; r < rounds; ++r) for (int i : {1, 2, 3, 4, 5, 6, 8, 8, 6, 5, 4, 3, 2, 1}) v[i].push_back(b.cold([&] { x.score_new(i); }));
            for (int i : {1, 2, 3, 4, 5, 6, 8}) std::printf(" | i%d %.1f", i, med(v[i]));
            std::printf(" | rule i%d", wd::topk_wide32_iters(x.t, x.s.n_comp, x.s.k_blk_in, M));
            std::printf("\n");
        }
        return 0;
    }
    if (mode == "lanes") {
        Bench b(q, 2100);
        for (Kind k : {plain, pick, restricted}) for (int nc : {256, 512, 1024, 1550}) for (int M : {4, 8, 16, 17, 24, 32}) {
            Stage x = stage(b, M, nc, k);
            std::vector<double> d[3], g[3];
            for (int r = 0; r < rounds; ++r) for (int i : {0, 1, 2, 2, 1, 0}) {
                if (k == restricted) d[i].push_back(b.cold([&] { x.dedup_new(256u << i); }));
                g[i].push_back(b.cold([&] { x.merge_new(256u << i); }));
            }
            std::printf("lanes %-10s n=%d M=%d merge", kind_name[k], nc, M);
            for (auto& v : g) std::printf(" %.1f", med(v));
            if (k == restricted) { std::printf(" | dedup"); for (auto& v : d) std::printf(" %.1f", med(v)); }
            std::printf("   (256 / 512 / 1024)\n");
        }
        return 0;
    }
    Bench b(q, 4200);
    for (Kind k : {plain, pick, restricted}) for (int nc : {1550, 2048, 4096}) for (int M : widths) {
        if (mode == "abba") {
            auto s0 = b.slots(std::vector<int>(M, nc), 1, k, 0, false), s1 = s0;
            b.bind(s0, M, k, 0); b.bind(s1, M, k, 1);
            const auto [x, y] = abba(b, rounds, [&] { b.run(s0, M, 1, k, 0); }, [&] { b.run(s1, M, 1, k, 1); });
            std::printf("total %-10s n=%d M=%d old %.1f new %.1f %.3fx\n", kind_name[k], nc, M, x, y, x / y);
        } else if (nc == 1550) {
            Stage x = stage(b, M, nc, k);
            std::printf("stage %-10s n=%d M=%d", kind_name[k], nc, M);
            const auto show = [&](const char* n, std::pair<double, double> t) { std::printf(" | %s %.1f->%.1f %.2fx", n, t.first, t.second, t.first / t.second); };
            if (k == restricted) show("dedup", abba(b, rounds, [&] { x.dedup_old(); }, [&] { x.dedup_new(); }));
            show("score", abba(b, rounds, [&] { x.score_old(); }, [&] { x.score_new(wd::topk_wide32_iters(x.t, x.s.n_comp, x.s.k_blk_in, M)); }));
            show("merge", abba(b, rounds, [&] { x.merge_old(); }, [&] { x.merge_new(); }));
            std::printf("\n");
        }
        std::fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC %s\n", e.what());
    return 2;
}
#endif
