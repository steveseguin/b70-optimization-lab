// Wave-2V: the fused sampler of muse_glimmer_sample.hpp against sampler::sample_rows_1rank and sampler::sample_cpu_reference, token
// by token, and top_p_target_u64 against sampler::top_p_target. Decoupled: only that header is included. Synthetic logits only.
// Flags of build.sh: -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//   -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// Arguments: any of target | parity | bench. Default: all.
#include "../src/models/muse_glimmer_sample.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <thread>

namespace fs = b70::muse::fsample;
namespace sm = b70::sampler;

namespace {
constexpr uint32_t kVocab = 202048;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
// Not Muse's own values: close enough to its range for the masses to look alike.
constexpr fs::Softcap kCap{30.0f, 0.75f};

uint64_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { f(n * t / nt, n * (t + 1) / nt); });
    for (auto& t : ts) t.join();
}

// ---------------------------------------------------------------- top_p_target_u64
// Only pairs for which the FP64 conversion of the reference is defined.
bool defined(uint64_t total, float p) {
    const double x = double(total) * double(p);
    return x > -1.0 && x < 18446744073709551616.0;
}

struct TargetKernel {
    const uint64_t* total; const float* p; uint64_t* out;
    void operator()(sycl::id<1> i) const { out[i] = fs::top_p_target_u64(total[i], p[i]); }
};

void test_target(sycl::queue& q) {
    std::vector<uint64_t> totals{0, 1, 2, 3, ~0ull, ~0ull - 1, 0xFFFFFFFFFFFFFC00ull, 0xFFFFFFFFFFFFFBFFull};
    for (int b = 0; b < 64; ++b)
        for (int64_t d : {-1025, -1024, -513, -512, -2, -1, 0, 1, 2, 3, 511, 512, 513, 1023, 1024, 1025, 1536}) totals.push_back((1ull << b) + uint64_t(d));
    std::mt19937_64 rng(7);
    for (int i = 0; i < 400; ++i) totals.push_back(rng() >> (rng() % 64));
    std::vector<uint32_t> ps{0u, 1u, 2u, 3u, 0x007FFFFFu, 0x00800000u, 0x00800001u, 0x7F7FFFFFu, 0x7F800000u, 0x7FC00000u,
                             0x80000000u, 0x80000001u, 0xBF800000u, 0xFF800000u, 0x3F800000u, 0x3F7FFFFFu, 0x3F800001u, 0x3F000000u};
    for (float f : {0.95f, 0.9f, 0.1f, 0.5f, 0.99f, 0.999f, 1e-6f, 1e-20f, 2.0f, 1e10f})
        for (int d = -2; d <= 2; ++d) ps.push_back(std::bit_cast<uint32_t>(f) + uint32_t(d));
    for (uint32_t e = 1; e < 255; ++e) ps.push_back((e << 23) | uint32_t(rng() & 0x7FFFFF));
    for (int i = 0; i < 300; ++i) ps.push_back(uint32_t(rng()));

    // Every total by every top_p, on both sides.
    std::vector<uint64_t> t; std::vector<float> p;
    for (uint64_t a : totals) for (uint32_t b : ps) if (const float f = std::bit_cast<float>(b); defined(a, f)) { t.push_back(a); p.push_back(f); }
    const size_t n = t.size();
    struct DevBufs {
        sycl::queue& q;
        uint64_t* dt = nullptr;
        float* dp = nullptr;
        uint64_t* d_out = nullptr;
        ~DevBufs() {
            try { q.wait(); } catch (...) {}
            if (dt) sycl::free(dt, q);
            if (dp) sycl::free(dp, q);
            if (d_out) sycl::free(d_out, q);
        }
    } db{q};
    db.dt = sycl::malloc_device<uint64_t>(n, q);
    db.dp = sycl::malloc_device<float>(n, q);
    db.d_out = sycl::malloc_device<uint64_t>(n, q);
    if (!db.dt || !db.dp || !db.d_out) throw std::runtime_error("test_target allocation failed");
    std::vector<uint64_t> got(n);
    struct TargetDrain {
        sycl::queue& q;
        int before = std::uncaught_exceptions();
        ~TargetDrain() { if (std::uncaught_exceptions() > before) try { q.wait(); } catch (...) {} }
    } tdrain{q};
    q.memcpy(db.dt, t.data(), n * 8); q.memcpy(db.dp, p.data(), n * 4);
    q.parallel_for(sycl::range<1>(n), TargetKernel{db.dt, db.dp, db.d_out});
    q.memcpy(got.data(), db.d_out, n * 8).wait_and_throw();
    size_t bad_cpu = 0, bad_gpu = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t want = sm::top_p_target(t[i], p[i]);
        bad_cpu += fs::top_p_target_u64(t[i], p[i]) != want;
        bad_gpu += got[i] != want;
    }
    checks += 2 * n; failures += bad_cpu + bad_gpu;
    std::printf("target: grid %zu pairs, mismatches cpu=%zu gpu=%zu\n", n, bad_cpu, bad_gpu);

    // Every float in (0, 1] by some totals, and random totals over the whole range by random valid top_p.
    std::atomic<uint64_t> bad{0};
    const std::vector<uint64_t> fixed{1ull << 40, (1ull << 53) + 1, (3ull << 52) + 3, 202048ull << 40, 0xFFFFFFFFFFFFF7FFull, ~0ull, 0x9E3779B97F4A7C15ull, 1};
    constexpr size_t kOne = 0x3F800000u;
    for (uint64_t a : fixed)
        parallel(kOne, [&bad, a](size_t b, size_t e) {
            uint64_t m = 0;
            for (size_t i = b; i < e; ++i) { const float f = std::bit_cast<float>(uint32_t(i + 1)); m += defined(a, f) && fs::top_p_target_u64(a, f) != sm::top_p_target(a, f); }
            bad += m;
        });
    constexpr size_t kRandom = size_t(1) << 31;
    parallel(kRandom, [&bad](size_t b, size_t e) {
        uint64_t m = 0, s = b * 0x9E3779B97F4A7C15ull + 1;
        const auto next = [&s] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
        for (size_t i = b; i < e; ++i) {
            const uint64_t r = next(), a = next() >> (r & 63);
            const float f = std::bit_cast<float>(uint32_t((r >> 8) % kOne) + 1);
            m += defined(a, f) && fs::top_p_target_u64(a, f) != sm::top_p_target(a, f);
        }
        bad += m;
    });
    // UINT64_MAX * 1.0 rounds to 2^64, which no uint64_t holds: the one pair above without a defined reference. It saturates.
    check(!defined(~0ull, 1.0f) && fs::top_p_target_u64(~0ull, 1.0f) == ~0ull, "2^64 saturates");
    const uint64_t many = fixed.size() * kOne + kRandom;
    checks += many; failures += bad;
    std::printf("target: %zu totals x all %zu floats in (0,1] + %zu random pairs, mismatches=%llu\n", fixed.size(), kOne, kRandom, (unsigned long long)bad.load());
}

// ---------------------------------------------------------------- tokens
struct Rig {
    sycl::queue& q;
    float *raw = nullptr, *a = nullptr, *b = nullptr;       // [32][kVocab]
    std::byte* ws = nullptr; size_t ws_bytes = 0;
    int32_t *picks = nullptr, *pinned = nullptr;
    sm::SamplerScratch sa, sb;
    void cleanup() noexcept {
        try { q.wait(); } catch (...) {}
        for (void* p : {(void*)raw, (void*)a, (void*)b, (void*)ws, (void*)picks, (void*)pinned})
            if (p) sycl::free(p, q);
        raw = a = b = nullptr; ws = nullptr; picks = pinned = nullptr;
    }
    explicit Rig(sycl::queue& qq) : q(qq) {
        try {
            raw = sycl::malloc_device<float>(size_t(32) * kVocab, q);
            a = sycl::malloc_device<float>(size_t(32) * kVocab, q);
            b = sycl::malloc_device<float>(size_t(32) * kVocab, q);
            ws_bytes = size_t(512) * 19968 * 4;   // about a.up of the graph
            ws = static_cast<std::byte*>(sycl::aligned_alloc_device(64, ws_bytes, q));
            picks = sycl::malloc_device<int32_t>(32, q);
            pinned = sycl::malloc_host<int32_t>(32, q);
            if (!raw || !a || !b || !ws || !picks || !pinned) throw std::runtime_error("allocation failed");
        } catch (...) {
            cleanup();
            throw;
        }
    }
    ~Rig() { cleanup(); }
};

using Hist = std::vector<std::vector<int32_t>>;
void reference(Rig& r, float* logits, uint32_t M, uint32_t V, const sm::SamplingParams& p, const uint64_t* pos, const Hist& h, uint32_t* out) {
    const int count = int(M * V);
    r.q.parallel_for(sycl::nd_range<1>((size_t(count) + 255) / 256 * 256, 256), b70::MuseSampleLogits{logits, count, kCap.cap, kCap.pre_scale});
    sm::sample_rows_1rank(r.q, logits, M, V, p, pos, h, out, &r.sa);
}

struct Opt { bool pinned = true, cpu = true; size_t ws_bytes = ~size_t(0); size_t ws_off = 0; int want_fast = 1; int min_fallback = 0; int max_fallback = -1; };
uint64_t fallback_rows = 0, fast_calls = 0, cpu_rows = 0;

void compare(Rig& r, const std::string& name, const std::vector<float>& rows, uint32_t M, uint32_t V, const sm::SamplingParams& p,
             const Hist& h, const Opt& o = {}) {
    const size_t bytes = size_t(M) * V * 4;
    std::vector<float> la(size_t(M) * V), lb(la.size());
    uint8_t tail[4096]; uint8_t after[32 * 4];
    struct LocalDrain {
        sycl::queue& q;
        int before = std::uncaught_exceptions();
        ~LocalDrain() { if (std::uncaught_exceptions() > before) try { q.wait(); } catch (...) {} }
    } ldrain{r.q};
    r.q.memcpy(r.a, rows.data(), bytes); r.q.memcpy(r.b, rows.data(), bytes);
    // Garbage in everything the sampler borrows: it must not depend on what was there.
    r.q.memset(r.ws, 0xA5, std::min(r.ws_bytes, size_t(8 << 20))); r.q.memset(r.picks, 0xA5, 32 * 4);
    uint64_t pos[32];
    for (uint32_t m = 0; m < 32; ++m) pos[m] = 1000 + m * 7 + (m == 3 ? uint64_t(1) << 33 : 0);
    uint32_t want[32], got[32];
    reference(r, r.a, M, V, p, pos, h, want);
    fs::Trace tr;
    const size_t ws_cap = o.ws_off < r.ws_bytes ? std::min(o.ws_bytes, r.ws_bytes - o.ws_off) : 0;
    fs::sample_rows(r.q, r.b, M, V, kCap, p, pos, h, got,
                    {r.ws + o.ws_off, ws_cap, r.picks, o.pinned ? r.pinned : nullptr}, &r.sb, &tr);
    r.q.memcpy(la.data(), r.a, bytes); r.q.memcpy(lb.data(), r.b, bytes).wait_and_throw();
    check(std::memcmp(la.data(), lb.data(), bytes) == 0, name + ": logits left behind");
    fast_calls += tr.fast; fallback_rows += tr.fallback_rows;
    // Nothing behind the tables (and the uploads of a penalized call) or behind the picks is written.
    if (tr.fast) {
        size_t end = o.ws_off + fs::fast_sample_workspace_bytes(M, V);
        if (p.has_rep() || p.n_banned > 0) {
            size_t widest = 1;
            if (p.has_rep())
                for (const auto& one : h) widest = std::max(widest, p.repetition_last_n < 0 ? one.size() : std::min(one.size(), size_t(p.repetition_last_n)));
            end += 4 * (M + M * widest + (p.n_banned > 0 ? size_t(p.n_banned) : 0));
        }
        r.q.memcpy(tail, r.ws + end, sizeof(tail)); r.q.memcpy(after, r.picks, sizeof(after)).wait_and_throw();
        check(std::all_of(tail, tail + sizeof(tail), [](uint8_t c) { return c == 0xA5; }), name + ": write behind the workspace");
        check(std::all_of(after + M * 4, after + sizeof(after), [](uint8_t c) { return c == 0xA5; }), name + ": write behind the picks");
    }
    check(tr.fast == (o.want_fast != 0), name + ": route");
    check(int(tr.fallback_rows) >= o.min_fallback, name + ": fallback rows " + std::to_string(tr.fallback_rows));
    if (o.max_fallback >= 0) check(int(tr.fallback_rows) <= o.max_fallback, name + ": fallback rows > max " + std::to_string(tr.fallback_rows));
    for (uint32_t m = 0; m < M; ++m)
        check(got[m] == want[m], name + " row " + std::to_string(m) + ": " + std::to_string(got[m]) + " != " + std::to_string(want[m]));
    if (!o.cpu) return;
    // The transformed logits of the device: tanh of the host may differ in the last bit. Penalties are in them already.
    sm::SamplingParams c = p;
    c.repetition_penalty = 1.0f; c.banned_tokens = nullptr; c.n_banned = 0;
    uint32_t ref[32];
    parallel(M, [&](size_t b, size_t e) { for (size_t m = b; m < e; ++m) ref[m] = sm::sample_cpu_reference(la.data() + m * V, V, c, pos[m]); });
    for (uint32_t m = 0; m < M; ++m)
        check(got[m] == ref[m], name + " row " + std::to_string(m) + " cpu: " + std::to_string(got[m]) + " != " + std::to_string(ref[m]));
    cpu_rows += M;
}

// kind 0: peaked, as a language model; 1: mid; 2: broad; 3: flat (one value); 4: quantized (many ties)
std::vector<float> make_rows(uint32_t M, uint32_t V, int kind, uint32_t seed) {
    std::vector<float> v(size_t(M) * V);
    parallel(M, [&](size_t b, size_t e) {
        for (size_t m = b; m < e; ++m) {
            std::mt19937 g(seed * 131 + uint32_t(m));
            std::normal_distribution<float> n(0.0f, kind == 0 ? 3.0f : kind == 1 ? 6.0f : 1.0f);
            float* const x = &v[m * V];
            for (uint32_t i = 0; i < V; ++i) x[i] = kind == 3 ? 1.5f : n(g);
            if (kind == 4) for (uint32_t i = 0; i < V; ++i) x[i] = std::round(x[i] * 2.0f) * 0.5f;
            if (kind == 0) for (int k = 0; k < 12; ++k) x[g() % V] = 14.0f + 0.9f * float(k) + 0.1f * n(g);
        }
    });
    return v;
}

struct Case { const char* name; sm::SamplingParams p; bool hist; };
std::vector<Case> cases() {
    static const std::vector<int32_t> banned{0, 5, 5, 6, 4095, 4096, 202047, -1, 999999};
    std::vector<Case> c;
    const auto add = [&](const char* name, float t, float top_p, int top_k, float min_p, float rep = 1.0f, bool ban = false, int last_n = 64) {
        sm::SamplingParams p;
        p.temperature = t; p.top_p = top_p; p.top_k = top_k; p.min_p = min_p; p.repetition_penalty = rep; p.repetition_last_n = last_n;
        p.seed = 0x1234567890ABCDEFull + c.size();
        if (ban) { p.banned_tokens = banned.data(); p.n_banned = int32_t(banned.size()); }
        c.push_back({name, p, rep != 1.0f});
    };
    add("t.7 p.95", 0.7f, 0.95f, 0, 0);
    add("greedy", 0, 1, 0, 0);
    add("greedy rep", 0, 1, 0, 0, 1.15f);
    add("k1", 0.7f, 1, 1, 0);
    add("k40", 0.7f, 1, 40, 0);
    add("k256", 1.0f, 1, 256, 0);
    add("k500", 1.0f, 1, 500, 0);
    add("k500 p.5", 0.7f, 0.5f, 500, 0);
    add("k40 p.95", 0.7f, 0.95f, 40, 0);
    add("k40 p.95 mp.05", 0.7f, 0.95f, 40, 0.05f);
    add("mp.05", 0.7f, 1, 0, 0.05f);
    add("mp1e-20", 1.3f, 1, 0, 1e-20f);
    add("p.95 mp.05", 0.9f, 0.95f, 0, 0.05f);
    add("p.95 mp1e-20", 0.9f, 0.95f, 0, 1e-20f);
    add("gumbel", 1.0f, 1, 0, 0);
    add("p.999 t1.5", 1.5f, 0.999f, 0, 0);
    add("p1e-6", 0.7f, 1e-6f, 0, 0);
    add("rep ban p.95", 0.7f, 0.95f, 0, 0, 1.15f, true);
    add("rep all k40", 0.7f, 1, 40, 0, 1.15f, false, -1);
    add("ban only gumbel", 0.8f, 1, 0, 0, 1.0f, true);
    add("rep last0 ban", 0.8f, 0.9f, 0, 0, 1.15f, true, 0);
    return c;
}
Hist make_hist(const std::vector<float>& rows, uint32_t M, uint32_t V, uint32_t n) {
    Hist h(M);
    std::mt19937 g(99);
    for (uint32_t m = 0; m < M; ++m) {
        const float* const x = &rows[size_t(m) * V];
        const int32_t top = int32_t(std::max_element(x, x + V, [](float a, float b) { return !(a >= b) && b == b; }) - x);
        for (uint32_t i = 0; i < n + m; ++i) h[m].push_back(i % 3 == 0 ? top : i % 7 == 1 ? -1 : int32_t(g() % V));
    }
    return h;
}

void test_parity(Rig& r) {
    const auto cs = cases();
    for (uint32_t V : {1u, 7u, 4095u, 4096u, 4097u, kVocab}) {
        for (uint32_t M : {1u, 2u, 15u, 16u, 17u, 32u}) {
            const bool big = V == kVocab;
            for (int kind = 0; kind < 5; ++kind) {
                // The bisection of flat full rows takes the CPU reference seconds, so the wide ones run against the device sampler.
                const auto rows = make_rows(M, V, kind, V + M);
                const auto h = make_hist(rows, M, V, 90);
                for (const auto& c : cs)
                    compare(r, std::string(c.name) + " V" + std::to_string(V) + " M" + std::to_string(M) + " kind" + std::to_string(kind),
                            rows, M, V, c.p, c.hist ? h : Hist(M), {.cpu = !big || (M <= 2 && kind < 3) || (M == 32 && kind == 0)});
            }
        }
        std::printf("parity: V=%u done, checks=%llu failures=%llu\n", V, (unsigned long long)checks, (unsigned long long)failures);
    }

    // Poison: one row each.
    for (uint32_t V : {4097u, kVocab}) {
        constexpr uint32_t M = 16;
        auto rows = make_rows(M, V, 0, 5);
        const auto row = [&](uint32_t m) { return &rows[size_t(m) * V]; };
        std::fill_n(row(0), V, -kInf);
        std::fill_n(row(1), V, kNan);
        for (uint32_t i = 0; i < V; ++i) row(2)[i] = i % 3 == 0 ? kNan : i % 3 == 1 ? kInf : -kInf;
        for (uint32_t i = 0; i < V; i += 5) row(3)[i] = kNan;
        for (uint32_t i = 0; i < V; ++i) row(4)[i] = (i & 1) ? -0.0f : 0.0f;
        std::fill_n(row(5), V, -kInf); row(5)[V - 1] = -3.0f;
        std::fill_n(row(6), V, -kInf); for (uint32_t i : {11u, 12u, V - 1}) row(6)[i] = 2.0f;             // exact ties, lower ID
        std::fill_n(row(7), V, 0.0f); row(7)[V / 2] = 1e30f;
        std::fill_n(row(8), V, -1e38f);
        for (uint32_t i = 0; i < V; ++i) row(9)[i] = -float(i % 997) * 1e-38f;                             // subnormal
        // Masses around 0 and 1 of the integer scale: x = -27.7 .. -29.1 below one peak, for the temperature of the case.
        for (uint32_t m : {10u, 11u, 12u}) {
            const float t = m == 10 ? 0.7f : m == 11 ? 1.0f : 0.9f;
            for (uint32_t i = 0; i < V; ++i) row(m)[i] = std::atanh((15.0f - t * (27.7f + 1.4f * float(i % 4001) / 4000.0f)) / kCap.cap) * kCap.cap / kCap.pre_scale;
            row(m)[V / 3] = std::atanh(15.0f / kCap.cap) * kCap.cap / kCap.pre_scale;
        }
        std::fill_n(row(13), V, 1.0f); for (uint32_t i = 0; i < 256; ++i) row(13)[(i * 7919u) % V] = 3.0f;  // 256 ties in front
        std::fill_n(row(14), V, -20.0f); for (uint32_t i = 0; i < 257; ++i) row(14)[(i * 7919u) % V] = 25.0f; // one more than fits
        for (uint32_t i = 0; i < V; ++i) row(15)[i] = 1e-4f * float(i % 4096);                             // rising within a tile
        const auto h = make_hist(rows, M, V, 40);
        for (const auto& c : cs) compare(r, std::string("poison ") + c.name + " V" + std::to_string(V), rows, M, V, c.p, c.hist ? h : Hist(M));
    }
    std::printf("parity: poison done, checks=%llu failures=%llu\n", (unsigned long long)checks, (unsigned long long)failures);

    // Unresolved rows, next to resolved ones, must come from the already penalized logits, once.
    {
        constexpr uint32_t M = 16;
        auto rows = make_rows(M, kVocab, 0, 11);
        for (uint32_t m : {0u, 3u, 4u, 5u, 15u}) for (uint32_t i = 0; i < kVocab; ++i) rows[size_t(m) * kVocab + i] = 2.0f + 1e-3f * float(i % 11);
        const auto h = make_hist(rows, M, kVocab, 64);
        for (const auto& c : cs)
            if (std::string(c.name) == "rep ban p.95") {
                compare(r, "no double penalty", rows, M, kVocab, c.p, h, {.min_fallback = 5, .max_fallback = 5});
                compare(r, "no double penalty, memcpy", rows, M, kVocab, c.p, h, {.pinned = false, .min_fallback = 5, .max_fallback = 5});
                sm::SamplingParams p = c.p;
                p.temperature = 0.02f; p.repetition_penalty = 1.8f;
                compare(r, "no double penalty, cold", rows, M, kVocab, p, h, {.min_fallback = 1});
            }
    }
    // Other routes.
    {
        const auto rows = make_rows(16, kVocab, 0, 12);
        const auto h = make_hist(rows, 16, kVocab, 300);
        const size_t need = fs::fast_sample_workspace_bytes(16, kVocab);
        for (const auto& c : cs) {
            const auto& hh = c.hist ? h : Hist(16);
            compare(r, std::string("memcpy ") + c.name, rows, 16, kVocab, c.p, hh, {.pinned = false, .cpu = false});
            compare(r, std::string("small workspace ") + c.name, rows, 16, kVocab, c.p, hh, {.cpu = false, .ws_bytes = need - 1, .want_fast = 0});
            compare(r, std::string("unaligned workspace ") + c.name, rows, 16, kVocab, c.p, hh, {.cpu = false, .ws_off = 4, .want_fast = 0});
            const bool pen = c.p.has_rep() || c.p.n_banned > 0;
            compare(r, std::string("exact workspace ") + c.name, rows, 16, kVocab, c.p, hh, {.cpu = false, .ws_bytes = need, .want_fast = !pen});
            setenv("B70_MUSE_FAST_SAMPLE", "0", 1);
            compare(r, std::string("switched off ") + c.name, rows, 16, kVocab, c.p, hh, {.cpu = false, .want_fast = 0});
            unsetenv("B70_MUSE_FAST_SAMPLE");
        }
        check(!fs::fast_sample_shape_ok(33, kVocab) && !fs::fast_sample_shape_ok(0, 1) && !fs::fast_sample_shape_ok(1, 0) &&
              fs::fast_sample_shape_ok(1, 1u << 20) && !fs::fast_sample_shape_ok(1, (1u << 20) + 1), "shape limits");
    }
}

// ---------------------------------------------------------------- time
struct FlushKernel { float* p; void operator()(sycl::id<1> i) const { p[i] += 1.0f; } };

void bench(Rig& r) {
    const size_t n = (size_t(128) << 20) / 4;
    float* const junk = sycl::malloc_device<float>(n, r.q);
    if (!junk) throw std::runtime_error("allocation failed");
    r.q.memset(junk, 0, n * 4).wait();
    const std::set<std::string> names{"t.7 p.95", "greedy rep", "k40", "k40 p.95", "gumbel", "mp.05", "rep ban p.95", "k500"};
    for (uint32_t M : {1u, 16u, 32u})
        for (int kind : {0, 2}) {
            const auto rows = make_rows(M, kVocab, kind, 3);
            const auto h = make_hist(rows, M, kVocab, 64);
            r.q.memcpy(r.raw, rows.data(), rows.size() * 4).wait();
            uint64_t pos[32];
            for (uint32_t m = 0; m < 32; ++m) pos[m] = 5000 + m;
            for (const auto& c : cases()) {
                if (!names.count(c.name)) continue;
                const auto& hh = c.hist ? h : Hist(M);
                uint32_t out[2][32];
                fs::Trace tr;
                const auto run = [&](bool fast) {
                    float* const x = fast ? r.b : r.a;
                    r.q.memcpy(x, r.raw, rows.size() * 4);
                    r.q.parallel_for(sycl::range<1>(n), FlushKernel{junk});
                    r.q.wait_and_throw();
                    const auto t0 = std::chrono::steady_clock::now();
                    if (fast) fs::sample_rows(r.q, x, M, kVocab, kCap, c.p, pos, hh, out[1], {r.ws, r.ws_bytes, r.picks, r.pinned}, &r.sb, &tr);
                    else reference(r, x, M, kVocab, c.p, pos, hh, out[0]);
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                };
                run(false); run(true);
                std::vector<double> t[2];
                const int rounds = 12;
                for (int i = 0; i < rounds; ++i) for (int f : {0, 1, 1, 0}) t[f].push_back(run(f != 0));
                for (auto& v : t) std::sort(v.begin(), v.end());
                const double a = t[0][rounds], b = t[1][rounds];
                check(tr.fast, std::string("bench fast route ") + c.name);
                if (kind == 0 && (std::string(c.name) == "gumbel" || std::string(c.name) == "greedy rep"))
                    check(tr.fallback_rows == 0, std::string("bench zero fallback ") + c.name);
                check(std::equal(out[0], out[0] + M, out[1]), std::string("bench ") + c.name);
                std::printf("bench M=%-2u %-6s %-13s old %9.1f us  fast %9.1f us  %6.2fx  saved %9.1f us  fallback %u/%u\n", M, kind ? "broad" : "peaked",
                            c.name, a, b, a / b, a - b, tr.fallback_rows, M);
            }
        }
    sycl::free(junk, r.q);
}
} // namespace

int main(int argc, char** argv) try {
    std::set<std::string> only(argv + 1, argv + argc);
    const auto on = [&](const char* s) { return only.empty() || only.count(s); };
    for (const auto& s : only) if (s != "target" && s != "parity" && s != "bench") throw std::invalid_argument("unknown group " + s);
    unsetenv("B70_MUSE_FAST_SAMPLE");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("device: %s, workspace M=32: %zu bytes\n", q.get_device().get_info<sycl::info::device::name>().c_str(), fs::fast_sample_workspace_bytes(32, kVocab));
    if (on("target")) test_target(q);
    Rig r(q);
    if (on("parity")) test_parity(r);
    if (on("bench")) bench(r);
    std::printf("GPU_MUSE_2V_SAMPLE %s checks=%llu failures=%llu fast_calls=%llu fallback_rows=%llu cpu_rows=%llu\n", failures ? "FAIL" : "PASS",
                (unsigned long long)checks, (unsigned long long)failures, (unsigned long long)fast_calls, (unsigned long long)fallback_rows,
                (unsigned long long)cpu_rows);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("EXCEPTION %s\n", e.what());
    return 2;
}
