// Wave-20Y Track A: DSV41 Lightning top-k XMX DPAS scorer (opt-in, lossy order).
// -DB70_SHARED_HOST_ONLY: CPU argument checks. GPU: A1 stage profile, parity
// against the FP32 scorer, determinism, default-path identity, ABBA.
#include "../include/kernels/attention/xe2_dsv41_attn.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace b70::dsv41_attn;

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
template<class Fn> static void rejects(Fn fn, const char* what) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    check(false, what);
}
[[maybe_unused]] static std::vector<float> samples(size_t n, uint32_t seed, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        x = float(int(seed >> 8) - 8388608) * (scale / 8388608);
    }
    return v;
}

#ifdef B70_SHARED_HOST_ONLY
int main() {
    check(detail::layout(512, 2048).stride() == 4608, "layout");
    rejects([] { detail::layout(0, 1); }, "top 0");
    rejects([] { detail::layout(513, 1); }, "top 513");
    rejects([] { select_scratch_floats(0, 1, 1); }, "M 0");
    rejects([] { select_scratch_floats(1, 1, 3); }, "ratio 3");
    check(detail::candidate_row(nullptr, 5, 8, 4) == 5, "unrestricted row");
    const int32_t list[2] = {1, -1};
    check(detail::candidate_row(list, 3, 8, 12) == 11 && detail::candidate_row(list, 9, 8, 12) == 12 &&
          detail::candidate_row(list, 4, 8, 12) == 12, "restricted rows");
    std::puts("CPU PASS w20y topk args");
}
#else
namespace {
sycl::queue& Q() {
    static sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    return q;
}
template<class T> struct Buf {
    T* p = nullptr; size_t n = 0;
    explicit Buf(size_t c) : n(c) { p = sycl::malloc_device<T>(std::max<size_t>(c, 1), Q()); Q().memset(p, 0, std::max<size_t>(c, 1) * sizeof(T)).wait(); }
    Buf(const std::vector<T>& v) : Buf(v.size()) { Q().memcpy(p, v.data(), v.size() * sizeof(T)).wait(); }
    ~Buf() { sycl::free(p, Q()); }
    std::vector<T> read(size_t c = 0) const { std::vector<T> v(c ? c : n); Q().memcpy(v.data(), p, v.size() * sizeof(T)).wait(); return v; }
};

enum Mode { PICK, RESTR, PLAIN };
const char* mode_name(Mode m) { return m == PICK ? "pick" : m == RESTR ? "restr64" : "plain"; }

struct Case {
    int M, n_comp, ratio, pos0; Mode mode; float qscale;
    int blocks() const { return (n_comp + 7) / 8; }
};

struct Fixture {
    Case c; size_t cap; int kb_max, kr_max;
    Buf<sycl::half> comp; Buf<float> iq, iw, scores; Buf<int32_t> idx, cand_in, blk, rows;
    explicit Fixture(Case cs)
        : c(cs), cap(select_scratch_floats(cs.M, cs.pos0 + cs.M, cs.ratio)),
          kb_max(std::min(cs.blocks(), kCandTopKBlocks)), kr_max(std::min(cs.n_comp, kTopK)),
          comp(make_comp(cs)), iq(samples(size_t(cs.M) * 4096, 7 + cs.M, cs.qscale)),
          iw(samples(size_t(cs.M) * 32, 11 + cs.n_comp, 1.0f / 64)), scores(cap), idx(cap),
          cand_in(make_cand(cs)), blk(size_t(cs.M) * kb_max), rows(size_t(cs.M) * kr_max) {}
    static std::vector<sycl::half> make_comp(const Case& c) {
        auto v = samples(size_t(c.n_comp) * kCompRowHalfs, 3 + c.n_comp, 2.0f);
        return std::vector<sycl::half>(v.begin(), v.end());
    }
    static std::vector<int32_t> make_cand(const Case& c) {
        if (c.mode != RESTR) return {};
        std::vector<int32_t> v(size_t(c.M) * 64);
        uint32_t s = 99 + c.n_comp;
        for (size_t i = 0; i < v.size(); ++i) { s = s * 1664525u + 1013904223u; v[i] = int32_t((s >> 8) % uint32_t(c.blocks())); }
        if (v.size() > 3) { v[1] = -1; v[2] = v[0]; }
        return v;
    }
    void run(bool fast, bool dpas, unsigned stages = 7u) {
        int kb = -1, kr = -1;
        const bool restr = c.mode == RESTR;
        select_lightning_topk(Q(), comp.p, iq.p, iw.p, c.pos0, c.M, c.ratio, c.mode == PICK,
                              restr ? cand_in.p : nullptr, restr ? 64 : 0, c.mode == PICK ? blk.p : nullptr, kb,
                              rows.p, kr, scores.p, cap, idx.p, cap, kTopK, kCandBlockSize, kCandTopKBlocks,
                              fast, dpas, stages);
    }
    double time_us(bool fast, bool dpas, unsigned stages, int reps) {
        run(fast, dpas, stages); Q().wait();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) run(fast, dpas, stages);
        Q().wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
};

int reps_for(const Case& c) { const double w = double(c.M) * c.n_comp; return w > 1e6 ? 5 : w > 1e5 ? 20 : 100; }

std::vector<Case> grid() {
    std::vector<Case> v;
    for (Mode mode : {PICK, RESTR})
        for (int M : {1, 6, 256, 512})
            for (int n : {256, 1024, 4096, 8192}) v.push_back({M, n, 1, n - M, mode, 1.0f});
    return v;
}

void profile() {
    for (const auto& c : grid()) {
        if (c.pos0 < 0) { std::printf("A1 SKIPPED M=%d n_comp=%d (M > context)\n", c.M, c.n_comp); continue; }
        Fixture f(c);
        const int r = reps_for(c);
        const double e2e_ref = f.time_us(false, false, 7, r), e2e_fast = f.time_us(true, false, 7, r);
        const double uniq = c.mode == RESTR ? f.time_us(true, false, 1, r) : 0.0;
        const double sc_ref = f.time_us(false, false, 2, r), sc_fast = f.time_us(true, false, 2, r);
        const double merge = f.time_us(true, false, 4, r);
        std::printf("A1 %s M=%d n_comp=%d e2e_ref_us=%.1f e2e_fast_us=%.1f scorer_ref_us=%.1f scorer_fast_us=%.1f "
                    "merge_sort_us=%.1f unique_blocks_us=%.1f merge_share_fast=%.1f%%\n",
                    mode_name(c.mode), c.M, c.n_comp, e2e_ref, e2e_fast, sc_ref, sc_fast, merge, uniq,
                    100.0 * merge / e2e_fast);
    }
}

struct Stats { double min_cos = 1, min_rows = 1, min_blocks = 1; long cases = 0, exact = 0, repeats = 0; };

double overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int M, int k) {
    double worst = 1;
    for (int m = 0; m < M && k; ++m) {
        std::set<int32_t> s(a.begin() + size_t(m) * k, a.begin() + size_t(m + 1) * k);
        int hit = 0;
        for (int i = 0; i < k; ++i) hit += s.count(b[size_t(m) * k + i]);
        worst = std::min(worst, double(hit) / k);
    }
    return worst;
}

void parity_case(const Case& c, Stats& st) {
    Fixture f(c);
    const int kr = f.kr_max, kb = c.mode == PICK ? f.kb_max : 0;
    const size_t nr = size_t(c.M) * kr, nb = size_t(c.M) * kb;
    // Default-path identity: explicit dpas=false equals the pre-Wave-20Y signature call.
    int kb0 = -1, kr0 = -1;
    const bool restr = c.mode == RESTR;
    select_lightning_topk(Q(), f.comp.p, f.iq.p, f.iw.p, c.pos0, c.M, c.ratio, c.mode == PICK,
                          restr ? f.cand_in.p : nullptr, restr ? 64 : 0, c.mode == PICK ? f.blk.p : nullptr, kb0,
                          f.rows.p, kr0, f.scores.p, f.cap, f.idx.p, f.cap, kTopK, kCandBlockSize, kCandTopKBlocks, true);
    const auto rows_def = f.rows.read(nr), blk_def = f.blk.read(nb);
    for (bool fast : {false, true}) {
        f.run(fast, false);
        const auto r = f.rows.read(nr), b = f.blk.read(nb);
        if (fast) { check(!std::memcmp(r.data(), rows_def.data(), nr * 4) && !std::memcmp(b.data(), blk_def.data(), nb * 4), "dpas=false 0-ULP"); st.exact += 2; }
    }
    // Scores of the last tile (dedup + score only), FP32 scorer vs DPAS.
    f.run(false, false, 3u);
    const auto s_ref = f.scores.read();
    const auto i_ref = f.idx.read();
    f.run(false, true, 3u);
    const auto s_dp = f.scores.read();
    const auto i_dp = f.idx.read();
    const int total = restr ? 64 * 8 : c.n_comp, count = total - (total - 1) / detail::kTile * detail::kTile;
    const int stride = detail::layout(kTopK, kCandTopKBlocks).stride();
    const int batch_last = c.M - (c.M - 1) / detail::kQueries * detail::kQueries;
    for (int t = 0; t < batch_last; ++t) {
        double dot = 0, na = 0, nb2 = 0;
        for (int i = 0; i < count; ++i) {
            const size_t k = size_t(t) * stride + i;
            check(i_ref[k] == i_dp[k], "tile row ids");
            check(std::isinf(s_ref[k]) == std::isinf(s_dp[k]), "mask positions");
            if (std::isinf(s_ref[k])) continue;
            dot += double(s_ref[k]) * s_dp[k]; na += double(s_ref[k]) * s_ref[k]; nb2 += double(s_dp[k]) * s_dp[k];
        }
        if (na > 0) st.min_cos = std::min(st.min_cos, dot / std::sqrt(na * nb2));
    }
    // Full selection: DPAS vs FP32, then DPAS determinism.
    f.run(true, true);
    const auto r1 = f.rows.read(nr), b1 = f.blk.read(nb);
    f.run(true, true);
    const auto r2 = f.rows.read(nr), b2 = f.blk.read(nb);
    check(!std::memcmp(r1.data(), r2.data(), nr * 4) && !std::memcmp(b1.data(), b2.data(), nb * 4), "dpas repeat memcmp");
    st.repeats += 2;
    st.min_rows = std::min(st.min_rows, overlap(rows_def, r1, c.M, kr));
    st.min_blocks = std::min(st.min_blocks, overlap(blk_def, b1, c.M, kb));
    ++st.cases;
}

void parity() {
    Stats st;
    for (int ratio : {1, 2})
        for (Mode mode : {PICK, RESTR, PLAIN})
            for (int M : {1, 6, 64, 256, 512})
                for (int n : {128, 512, 2048, 4096, 8192}) {
                    const int pos0 = n * ratio - M;
                    if (pos0 < 0) continue;
                    parity_case({M, n, ratio, pos0, mode, 1.0f}, st);
                }
    // Causal edges (pos0 = 0, partially visible) and query scaling extremes.
    for (Mode mode : {PICK, RESTR, PLAIN}) {
        parity_case({512, 256, 2, 0, mode, 1.0f}, st);
        parity_case({256, 256, 1, 0, mode, 1.0f}, st);
        parity_case({6, 4100, 1, 4094, mode, 1e-6f}, st);
        parity_case({6, 4100, 1, 4094, mode, 3e3f}, st);
    }
    std::printf("PARITY cases=%ld min_cos=%.9f min_row_overlap=%.4f min_block_overlap=%.4f dpas_false_exact=%ld repeats_exact=%ld\n",
                st.cases, st.min_cos, st.min_rows, st.min_blocks, st.exact, st.repeats);
    check(st.min_cos >= 0.99999 && st.min_rows >= 0.995 && st.min_blocks >= 0.995, "parity thresholds");
}

void abba() {
    for (const auto& c : grid()) {
        if (c.pos0 < 0) continue;
        Fixture f(c);
        const int r = reps_for(c);
        double ea = 0, eb = 0, sa = 0, sb = 0;
        for (int k = 0; k < 2; ++k) {  // A B B A
            ea += f.time_us(true, false, 7, r); eb += f.time_us(true, true, 7, r);
            eb += f.time_us(true, true, 7, r); ea += f.time_us(true, false, 7, r);
            sa += f.time_us(true, false, 2, r); sb += f.time_us(true, true, 2, r);
            sb += f.time_us(true, true, 2, r); sa += f.time_us(true, false, 2, r);
        }
        std::printf("ABBA %s M=%d n_comp=%d e2e_fast_us=%.1f e2e_dpas_us=%.1f e2e_speedup=%.3fx scorer_fast_us=%.1f "
                    "scorer_dpas_us=%.1f scorer_speedup=%.3fx\n", mode_name(c.mode), c.M, c.n_comp, ea / 4, eb / 4,
                    ea / eb, sa / 4, sb / 4, sa / sb);
    }
}
} // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    std::printf("device %s\n", Q().get_device().get_info<sycl::info::device::name>().c_str());
    if (what == "profile" || what == "all") profile();
    if (what == "parity" || what == "all") parity();
    if (what == "abba" || what == "all") abba();
    std::puts("GPU PASS w20y topk");
}
#endif
