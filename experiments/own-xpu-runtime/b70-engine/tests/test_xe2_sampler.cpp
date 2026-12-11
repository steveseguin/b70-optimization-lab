// b70-engine/tests/test_xe2_sampler.cpp — Wave-15M Track B: standalone CPU + live single-card (Card 4)
// conformance suite for shared/xe2_sampler.hpp (Backlog Milestone #1, Phase-1 seeded engine sampler).
//
// What it checks (every check is exact unless it says "statistical"):
//   1. Philox-4x32-10 known answers, open-interval uniforms, finite Gumbels.
//   2. CPU law vs live GPU (sample_rows_tp) token parity over vocab 248320, B = 1..8 (+ B = 32 rows),
//      the full grid temperature {0, .2, .6, 1, 1.5} x top_k {0, 1, 10, 40, 256, 512} x top_p {1, .9, .95, .999}
//      x min_p {0, .05, .2} x repetition_penalty {1, 1.15}, three logit families (tied quantized normal with
//      dead -inf/NaN tokens, continuous normal, and a flat 5000-token plateau that forces the bisection
//      fallback), history with duplicate / out-of-range ids and per-row ancestors, bans and the allowed mask.
//   3. TP parity: TP=1 vs simulated TP=2 vs TP=4 with uneven shards, on the CPU protocol and on the GPU.
//      Candidate path vs forced bisection agree. GPU reruns (fresh call-local scratch) agree.
//   4. Greedy guardrail: temperature 0 returns the plain argmax (lowest id on ties) of the penalized,
//      masked row, so callers with temperature 0 and no penalty/bans/mask can skip the sampler entirely.
//   5. Speculative parity on the GPU: spec=0 vs MTP chain (k=1) vs DFlash-2-style chain (k=8) vs a
//      4-branch DDTree (17 verify rows) give bit-identical sequences, with ancestor-aware repetition penalty.
//   6. Statistical: Monte Carlo over 20000 (seed, pos) draws of a 16-class row: total variation < 0.015
//      vs the exact filtered target, and DDTree root acceptance = sum_{c in children} p~(c) within 4.5 sigma.
//      The same 20000 draws are also checked CPU == GPU token by token.
//
// Build (binary stays outside the repo tree):
//   source /opt/intel/oneapi/setvars.sh
//   N=/mnt/fast-ai/neo-26.44; [ -x $N/bin/ocloc ] && export PATH=$N/bin:$PATH \
//       LD_LIBRARY_PATH=$N/root/usr/local/lib:$N/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-overriding-option -fp-model=precise \
//       -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31 \
//       experiments/own-xpu-runtime/b70-engine/tests/test_xe2_sampler.cpp -o /tmp/w15m_opus/test_xe2_sampler
// Run (one card only; without --cpu-only the binary refuses to start unless exactly one GPU is visible):
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 /tmp/w15m_opus/test_xe2_sampler [--cpu-only] [--quick]
// Spill audit of the sampler kernels (.ze_info: grf_count, spill/private/scratch):
//   clang-offload-extract --output=/tmp/w15m_opus/img /tmp/w15m_opus/test_xe2_sampler
//   python3 experiments/own-xpu-runtime/notes/w8l-gdn-xmx-bench/zeinfo_audit.py '/tmp/w15m_opus/img*' sampler
#include "../../shared/xe2_sampler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace S = b70::sampler;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kV = 248320;
constexpr float kInf = std::numeric_limits<float>::infinity();

std::atomic<int> g_fail{0};
std::atomic<long> g_checks{0};
std::mutex g_print_mu;

#define CHECK(cond, ...)                                                                   \
    do {                                                                                   \
        g_checks.fetch_add(1, std::memory_order_relaxed);                                  \
        if (!(cond)) {                                                                     \
            const int n_ = g_fail.fetch_add(1);                                            \
            if (n_ < 40) {                                                                 \
                std::lock_guard<std::mutex> lk_(g_print_mu);                               \
                std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
                std::fprintf(stderr, __VA_ARGS__);                                         \
                std::fprintf(stderr, "\n");                                                \
            }                                                                              \
        }                                                                                  \
    } while (0)

double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
// Irwin-Hall(4) of 16-bit uniforms, mean 0, variance 1.
float approx_normal(uint64_t h) {
    const float s = float(h & 0xFFFFu) + float((h >> 16) & 0xFFFFu) + float((h >> 32) & 0xFFFFu) + float(h >> 48);
    return (s * (1.0f / 65536.0f) - 2.0f) * 1.7320508f;
}

enum class Fam : uint32_t { Tied, Normal, Flat5k };
const char* fam_name(Fam f) { return f == Fam::Tied ? "tied" : f == Fam::Normal ? "normal" : "flat5k"; }

void fill_row(float* r, uint32_t V, uint64_t key, Fam f) {
    const uint64_t k = mix(key);
    for (uint32_t i = 0; i < V; ++i) {
        const uint64_t h = mix(k ^ (uint64_t(i) * 0x100000001B3ull));
        const float z = approx_normal(h);
        float L;
        switch (f) {
        case Fam::Tied: {  // step 1/32 -> hundreds of exact ties everywhere, plus dead tokens
            const float q = z * 64.0f;
            L = float(int(q + (q >= 0.0f ? 0.5f : -0.5f))) * (1.0f / 32.0f);
            if (h % 4093u == 7u) L = -kInf;
            if (h % 65521u == 11u) L = std::numeric_limits<float>::quiet_NaN();
            break;
        }
        case Fam::Normal: L = z * 3.0f; break;
        default:  // 5000 tied tokens at 1.0 spread over every shard, tail far below
            L = (i % 49u == uint32_t(key % 49u) && i < 49u * 5000u) ? 1.0f : -12.0f + 0.5f * z;
            break;
        }
        r[i] = L;
    }
}

std::vector<uint32_t> split_sizes(uint32_t V, uint32_t tp) {
    if (tp == 1) return {V};
    if (V >= 200000) {
        if (tp == 2) return {V / 2 + 3001u, V - (V / 2 + 3001u)};
        return {60001u, 64000u, 61999u, V - 186000u};
    }
    std::vector<uint32_t> s(tp, V / tp);
    s[0] -= 1; s[1] += 1;  // uneven small split, e.g. 16 -> {3, 5, 4, 4}
    s[tp - 1] += V - std::accumulate(s.begin(), s.end(), 0u);
    return s;
}

std::vector<uint32_t> top_ids(const float* row, uint32_t V, uint32_t n) {
    std::vector<uint32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0u);
    auto key = [&](uint32_t i) { return S::live_logit(row[i]) ? S::order_key(row[i], i) : ~0ull; };
    n = std::min(n, V);
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
    idx.resize(n);
    return idx;
}

// CPU law: mask -> penalty/bans (full row) -> TP shard protocol.
uint32_t cpu_sample(const float* row_in, uint32_t V, const std::vector<uint32_t>& sizes, const S::SamplingParams& p,
                    uint64_t pos, const std::vector<int32_t>& hist, const uint32_t* mask,
                    S::SampleTrace* tr = nullptr, bool force_bisection = false, std::vector<float>* penalized = nullptr) {
    std::vector<float> row(row_in, row_in + V);
    S::apply_allowed_mask_cpu(row.data(), V, 0, mask, 0, V);
    S::apply_rep_penalty_and_ban_cpu(row.data(), V, 0, hist.data(), int32_t(hist.size()), p.repetition_last_n,
                                     nullptr, 0, p.banned_tokens, p.n_banned, p.repetition_penalty);
    std::vector<S::ShardView> sh;
    uint32_t off = 0;
    for (uint32_t s : sizes) { sh.push_back(S::ShardView{row.data() + off, s, off}); off += s; }
    const uint32_t t = S::sample_tp_reference(sh, p, pos, S::kMaxCand, tr, force_bisection);
    if (penalized) *penalized = std::move(row);
    return t;
}

template <class F>
void par_for(uint32_t n, F&& f) {
    const uint32_t T = std::max(1u, std::min(n, std::thread::hardware_concurrency()));
    std::atomic<uint32_t> next{0};
    std::exception_ptr err;
    std::mutex mu;
    std::vector<std::thread> th;
    for (uint32_t t = 0; t < T; ++t)
        th.emplace_back([&] {
            for (uint32_t i; (i = next.fetch_add(1)) < n;) {
                try { f(i); } catch (...) { std::lock_guard<std::mutex> lk(mu); if (!err) err = std::current_exception(); }
            }
        });
    for (auto& x : th) x.join();
    if (err) std::rethrow_exception(err);
}

// ------------------------------------------------------------------------------------------- GPU rig
struct Gpu {
    sycl::device dev;
    sycl::context ctx;
    std::vector<sycl::queue> q;
    std::vector<float*> d;
    std::vector<size_t> cap;
    std::vector<std::vector<float>> stage;
    uint32_t* d_mask = nullptr;
    size_t mask_cap = 0;
    S::SamplerScratch scratch;

    explicit Gpu(const sycl::device& dv) : dev(dv), ctx(dv) {
        // Same queue properties as production (shared/device.hpp): in-order + discard_events.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        for (int r = 0; r < 4; ++r)
            q.emplace_back(ctx, dev, sycl::property_list{sycl::property::queue::in_order{},
                                                         sycl::ext::oneapi::property::queue::discard_events{}});
#pragma clang diagnostic pop
        d.assign(4, nullptr);
        cap.assign(4, 0);
        stage.resize(4);
    }
    ~Gpu() {
        for (auto& x : q) { try { x.wait(); } catch (...) {} }
        scratch.release();
        for (size_t r = 0; r < d.size(); ++r) if (d[r]) sycl::free(d[r], ctx);
        if (d_mask) sycl::free(d_mask, ctx);
    }
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    float* buf(size_t r, size_t n) {
        if (n > cap[r]) {
            if (d[r]) { q[r].wait(); sycl::free(d[r], ctx); d[r] = nullptr; cap[r] = 0; }
            d[r] = sycl::malloc_device<float>(n, dev, ctx);
            if (!d[r]) throw std::bad_alloc();
            cap[r] = n;
        }
        return d[r];
    }
    uint32_t* mask_buf(size_t n) {
        if (n > mask_cap) {
            if (d_mask) { q[0].wait(); sycl::free(d_mask, ctx); d_mask = nullptr; mask_cap = 0; }
            d_mask = sycl::malloc_device<uint32_t>(n, dev, ctx);
            if (!d_mask) throw std::bad_alloc();
            mask_cap = n;
        }
        return d_mask;
    }

    // rows: host [M][V]. mask: nullptr, one bitset (broadcast) or M bitsets of mask_words(V) words.
    std::vector<uint32_t> sample(const float* rows, uint32_t M, uint32_t V, const std::vector<uint32_t>& sizes,
                                 const S::SamplingParams& p, const std::vector<uint64_t>& pos,
                                 const std::vector<std::vector<int32_t>>& hist, const std::vector<uint32_t>* mask,
                                 bool use_scratch = true) {
        const size_t R = sizes.size();
        std::vector<S::RankLogits> ranks;
        uint32_t off = 0;
        for (size_t r = 0; r < R; ++r) {
            const uint32_t lv = sizes[r];
            float* dr = buf(r, size_t(M) * lv);
            auto& st = stage[r];
            st.resize(size_t(M) * lv);
            for (uint32_t m = 0; m < M; ++m)
                std::memcpy(st.data() + size_t(m) * lv, rows + size_t(m) * V + off, sizeof(float) * lv);
            q[r].memcpy(dr, st.data(), sizeof(float) * st.size());
            ranks.push_back(S::RankLogits{&q[r], dr, lv, off});
            off += lv;
        }
        if (mask) {
            const uint32_t words = S::mask_words(V);
            const uint32_t stride = mask->size() == words ? 0u : words;
            uint32_t* dm = mask_buf(mask->size());
            q[0].memcpy(dm, mask->data(), sizeof(uint32_t) * mask->size());
            q[0].wait_and_throw();
            for (size_t r = 0; r < R; ++r)
                S::launch_apply_allowed_mask(q[r], ranks[r].logits, M, ranks[r].local_V, ranks[r].vocab_offset, dm,
                                             stride, 0, V);
        }
        for (size_t r = 0; r < R; ++r) q[r].wait_and_throw();
        std::vector<uint32_t> out(M, 0xDEADBEEFu);
        S::sample_rows_tp(ranks, M, p, pos.data(), hist, out.data(), use_scratch ? &scratch : nullptr);
        return out;
    }
};

std::vector<uint32_t> random_mask(uint32_t V, uint64_t key, uint32_t keep_percent) {
    std::vector<uint32_t> m(S::mask_words(V), 0);
    for (uint32_t i = 0; i < V; ++i)
        if (mix(key ^ i) % 100u < keep_percent) m[i >> 5] |= 1u << (i & 31u);
    return m;
}

// ------------------------------------------------------------------------------------------- 1. primitives
void test_primitives() {
    auto a = S::philox4x32_10(0, 0, 0, 0, 0, 0);
    CHECK(a.v[0] == 0x6627e8d5u && a.v[1] == 0xe169c58du && a.v[2] == 0xbc57ac4cu && a.v[3] == 0x9b00dbd8u, "philox KAT 0");
    auto b = S::philox4x32_10(~0u, ~0u, ~0u, ~0u, ~0u, ~0u);
    CHECK(b.v[0] == 0x408f276du && b.v[1] == 0x41c83b0eu && b.v[2] == 0xa20bc7c6u && b.v[3] == 0x6d5451fdu, "philox KAT 1");
    auto c = S::philox4x32_10(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u, 0xa4093822u, 0x299f31d0u);
    CHECK(c.v[0] == 0xd16cfe09u && c.v[1] == 0x94fdccebu && c.v[2] == 0x5001e420u && c.v[3] == 0x24126ea1u, "philox KAT pi");
    for (uint32_t r : {0u, 1u, 511u, 512u, 0x7FFFFFFFu, 0xFFFFFE00u, 0xFFFFFFFFu}) {
        const float u = S::uniform_from_bits(r);
        CHECK(u > 0.0f && u < 1.0f, "uniform out of (0,1) for %08x", r);
        CHECK(std::isfinite(S::gumbel_from_uniform(u)), "gumbel not finite for %08x", r);
    }
    // Keyed on (seed, pos, id): changing any one changes the draw; the same key repeats.
    CHECK(S::philox_gumbel(1, 2, 3) == S::philox_gumbel(1, 2, 3), "gumbel not repeatable");
    CHECK(S::philox_gumbel(1, 2, 3) != S::philox_gumbel(2, 2, 3), "seed ignored");
    CHECK(S::philox_gumbel(1, 2, 3) != S::philox_gumbel(1, 2 + (1ull << 32), 3), "pos high word ignored");
    CHECK(S::philox_gumbel(1ull << 40, 2, 3) != S::philox_gumbel(0, 2, 3), "seed high word ignored");
    // Mask helper edges.
    std::vector<uint32_t> m(2, 0);
    m[0] = 1u << 5; m[1] = 1u << 1;  // bits 5 and 33
    CHECK(S::mask_words(0) == 0 && S::mask_words(1) == 1 && S::mask_words(32) == 1 && S::mask_words(33) == 2, "mask_words");
    CHECK(S::mask_allows(m.data(), 0, 34, 5) && S::mask_allows(m.data(), 0, 34, 33) && !S::mask_allows(m.data(), 0, 34, 6), "mask bits");
    CHECK(!S::mask_allows(m.data(), 0, 33, 33), "mask range end");
    CHECK(S::mask_allows(m.data(), 100, 34, 105) && !S::mask_allows(m.data(), 100, 34, 5), "mask base");
    // Ancestor-aware penalty: base history + ancestors == concatenated history whenever the window holds both.
    std::vector<float> r1(64), r2;
    for (uint32_t i = 0; i < 64; ++i) r1[i] = float(int(i) - 30) * 0.25f;
    r2 = r1;
    const std::vector<int32_t> base{3, 40, 3, 7, -1, 99}, anc{40, 41, 2};
    std::vector<int32_t> cat = base;
    cat.insert(cat.end(), anc.begin(), anc.end());
    for (int32_t last_n : {-1, 9, 64}) {
        std::vector<float> x = r1, y = r1;
        S::apply_rep_penalty_and_ban_cpu(x.data(), 64, 0, base.data(), int32_t(base.size()), last_n, anc.data(),
                                         int32_t(anc.size()), nullptr, 0, 1.15f);
        S::apply_rep_penalty_and_ban_cpu(y.data(), 64, 0, cat.data(), int32_t(cat.size()), last_n, nullptr, 0, nullptr, 0, 1.15f);
        CHECK(x == y, "ancestor penalty != concatenated history (last_n=%d)", last_n);
        int changed = 0;
        for (uint32_t i = 0; i < 64; ++i) changed += x[i] != r1[i];
        CHECK(changed == 5, "penalty touched %d tokens, want the 5 distinct in-range ids (last_n=%d)", changed, last_n);
    }
    // Documented pitfall: with a finite window shorter than history + ancestors the two forms differ
    // (the anc form windows the base only). Sequential decoding = the concatenated form (sample_rows_tp).
    {
        std::vector<float> x = r1, y = r1;
        S::apply_rep_penalty_and_ban_cpu(x.data(), 64, 0, base.data(), int32_t(base.size()), 4, anc.data(),
                                         int32_t(anc.size()), nullptr, 0, 1.15f);
        S::apply_rep_penalty_and_ban_cpu(y.data(), 64, 0, cat.data(), int32_t(cat.size()), 4, nullptr, 0, nullptr, 0, 1.15f);
        CHECK(x != y && x[3] != r1[3] && y[3] == r1[3], "finite-window ancestor semantics changed");
    }
}

// ------------------------------------------------------------------------------------------- 2-4. grid
struct GridStats {
    long rows = 0, gpu_cmp = 0, tp_cpu = 0, forced = 0, greedy_plain = 0;
    long path[6] = {0, 0, 0, 0, 0, 0};
};

struct Cfg {
    S::SamplingParams p;
    Fam fam;
    uint32_t B;
    bool mask, ban, cpu_tp, force, rerun;
    uint64_t key;
};

void run_cfg(const Cfg& cfg, Gpu* gpu, GridStats& st, uint32_t idx) {
    const uint32_t B = cfg.B, V = kV;
    std::vector<float> rows(size_t(B) * V);
    for (uint32_t m = 0; m < B; ++m) fill_row(rows.data() + size_t(m) * V, V, cfg.key * 64 + m, cfg.fam);
    // History: the row-0 top tokens (so the penalty matters) with duplicates, a negative and an
    // out-of-range id, then per-row ancestors (verify row m sees ancestors[0..m)).
    const std::vector<uint32_t> top = top_ids(rows.data(), V, 6);
    std::vector<int32_t> base;
    for (uint32_t j = 0; j < 30; ++j) {
        const uint64_t h = mix(cfg.key * 131 + j);
        base.push_back(h % 3 ? int32_t(top[h % top.size()]) : int32_t(h % V));
    }
    base.push_back(-1);
    base.push_back(int32_t(V + 5));
    base.push_back(int32_t(top[0]));
    std::vector<std::vector<int32_t>> hist(B);
    for (uint32_t m = 0; m < B; ++m) {
        hist[m] = base;
        for (uint32_t j = 0; j < m; ++j) hist[m].push_back(int32_t(top[(j + 1) % top.size()]));
    }
    std::vector<uint64_t> pos(B);
    const uint64_t pos0 = 4294967290ull + uint64_t(idx) * 37u;  // crosses the 2^32 boundary
    for (uint32_t m = 0; m < B; ++m) pos[m] = pos0 + m;
    std::vector<int32_t> bans;
    S::SamplingParams p = cfg.p;
    if (cfg.ban) {
        bans = {int32_t(top[1]), int32_t(top[1]), int32_t(top[2]), -3, int32_t(V + 1), 17};
        p.banned_tokens = bans.data();
        p.n_banned = int32_t(bans.size());
    }
    std::vector<uint32_t> mask;
    if (cfg.mask) mask = random_mask(V, cfg.key, 35);
    const uint32_t* mp = cfg.mask ? mask.data() : nullptr;

    std::vector<uint32_t> ref(B), ref2(B, 0), ref4(B, 0), forced(B, 0), plain(B, 0);
    std::vector<S::SampleTrace> tr(B);
    const auto s1 = split_sizes(V, 1), s2 = split_sizes(V, 2), s4 = split_sizes(V, 4);
    par_for(B, [&](uint32_t m) {
        const float* row = rows.data() + size_t(m) * V;
        std::vector<float> pen;
        ref[m] = cpu_sample(row, V, s1, p, pos[m], hist[m], mp, &tr[m], false, &pen);
        if (p.is_greedy()) {  // guardrail: plain argmax, lowest id on ties
            uint32_t best = S::kNoToken;
            for (uint32_t i = 0; i < V; ++i)
                if (S::live_logit(pen[i]) && (best == S::kNoToken || pen[i] > pen[best])) best = i;
            plain[m] = best;
        }
        if (cfg.cpu_tp) {
            ref2[m] = cpu_sample(row, V, s2, p, pos[m], hist[m], mp);
            ref4[m] = cpu_sample(row, V, s4, p, pos[m], hist[m], mp);
        }
        if (cfg.force) forced[m] = cpu_sample(row, V, s1, p, pos[m], hist[m], mp, nullptr, true);
    });
    for (uint32_t m = 0; m < B; ++m) {
        ++st.rows;
        ++st.path[uint32_t(tr[m].path)];
        CHECK(ref[m] != S::kNoToken, "cfg %u row %u: no live token", idx, m);
        if (p.is_greedy()) { ++st.greedy_plain; CHECK(ref[m] == plain[m], "cfg %u row %u: greedy %u != argmax %u", idx, m, ref[m], plain[m]); }
        if (cfg.cpu_tp) {
            st.tp_cpu += 2;
            CHECK(ref2[m] == ref[m] && ref4[m] == ref[m], "cfg %u row %u: CPU TP1 %u TP2 %u TP4 %u", idx, m, ref[m], ref2[m], ref4[m]);
        }
        if (cfg.force) { ++st.forced; CHECK(forced[m] == ref[m], "cfg %u row %u: forced bisection %u != %u", idx, m, forced[m], ref[m]); }
        if (mp && ref[m] != S::kNoToken) CHECK(S::mask_allows(mp, 0, V, ref[m]), "cfg %u row %u: masked token %u", idx, m, ref[m]);
        if (cfg.ban) CHECK(ref[m] != top[1] && ref[m] != top[2] && ref[m] != 17u, "cfg %u row %u: banned token", idx, m);
    }
    if (!gpu) return;
    const std::vector<uint32_t>* mk = cfg.mask ? &mask : nullptr;
    for (uint32_t tp : {1u, 2u, 4u}) {
        const auto g = gpu->sample(rows.data(), B, V, split_sizes(V, tp), p, pos, hist, mk);
        for (uint32_t m = 0; m < B; ++m) {
            ++st.gpu_cmp;
            CHECK(g[m] == ref[m], "cfg %u (T=%g k=%d p=%g minp=%g rep=%g %s B=%u) row %u GPU TP%u %u != CPU %u (path %u)",
                  idx, p.temperature, p.top_k, p.top_p, p.min_p, p.repetition_penalty, fam_name(cfg.fam), B, m, tp, g[m],
                  ref[m], uint32_t(tr[m].path));
        }
    }
    if (cfg.rerun) {
        const auto g = gpu->sample(rows.data(), B, V, s4, p, pos, hist, mk, false);
        for (uint32_t m = 0; m < B; ++m) { ++st.gpu_cmp; CHECK(g[m] == ref[m], "cfg %u row %u rerun %u != %u", idx, m, g[m], ref[m]); }
    }
}

void test_grid(Gpu* gpu, bool quick) {
    const float temps[] = {0.0f, 0.2f, 0.6f, 1.0f, 1.5f};
    const int32_t topks[] = {0, 1, 10, 40, 256, 512};
    const float topps[] = {1.0f, 0.9f, 0.95f, 0.999f};
    const float minps[] = {0.0f, 0.05f, 0.2f};
    const float reps[] = {1.0f, 1.15f};
    const int32_t lastn[] = {64, -1, 4};
    GridStats st;
    const auto t0 = Clock::now();
    uint32_t idx = 0, ran = 0;
    for (float T : temps) for (int32_t k : topks) for (float tp : topps) for (float mp : minps) for (float rp : reps) {
        const uint32_t i = idx++;
        if (quick && i % 7 != 0) continue;
        Cfg c{};
        c.p.temperature = T; c.p.top_k = k; c.p.top_p = tp; c.p.min_p = mp; c.p.repetition_penalty = rp;
        c.p.repetition_last_n = lastn[(i / 3) % 3];
        c.p.seed = mix(0x5EED0000ull + i);
        c.fam = Fam(i % 3);
        c.B = 1 + i % 8;
        c.mask = i % 7 == 3;
        c.ban = i % 11 == 5;
        c.cpu_tp = i % 4 == 0;
        c.force = i % 6 == 1 && T > 0.0f && (k > 0 || tp < 1.0f);
        c.rerun = i % 5 == 0;
        c.key = 1000 + i;
        run_cfg(c, gpu, st, i);
        ++ran;
        if (ran % 60 == 0) std::printf("  grid %u/%u configs, %.1f s, fails %d\n", ran, quick ? 103u : 720u, secs(t0), g_fail.load());
    }
    // Wide batches: B = 32 rows.
    const struct { float T; int32_t k; float tp, mp, rp; Fam f; } wide[] = {
        {1.0f, 40, 1.0f, 0.0f, 1.0f, Fam::Tied}, {0.6f, 0, 0.9f, 0.05f, 1.15f, Fam::Normal},
        {1.5f, 0, 0.95f, 0.0f, 1.0f, Fam::Flat5k}, {0.0f, 0, 1.0f, 0.0f, 1.15f, Fam::Tied}};
    for (uint32_t w = 0; w < 4; ++w) {
        Cfg c{};
        c.p.temperature = wide[w].T; c.p.top_k = wide[w].k; c.p.top_p = wide[w].tp; c.p.min_p = wide[w].mp;
        c.p.repetition_penalty = wide[w].rp; c.p.seed = mix(0xB32 + w);
        c.fam = wide[w].f; c.B = 32; c.mask = w == 1; c.ban = w == 2; c.cpu_tp = w == 0; c.rerun = w == 3;
        c.key = 900000 + w;
        run_cfg(c, gpu, st, 10000 + w);
        ++ran;
    }
    std::printf("[grid] %u configs, %ld rows, %ld GPU token comparisons, %ld CPU TP comparisons, %ld forced-bisection, "
                "%ld greedy-argmax checks, %.1f s\n", ran, st.rows, st.gpu_cmp, st.tp_cpu, st.forced, st.greedy_plain, secs(t0));
    std::printf("[grid] paths: greedy %ld, gumbel-all %ld, min-p-only %ld, host-candidates %ld, bisection %ld, empty %ld\n",
                st.path[0], st.path[1], st.path[2], st.path[3], st.path[4], st.path[5]);
    if (!quick) for (int k = 0; k < 5; ++k) CHECK(st.path[k] > 0, "sampler path %d never exercised", k);
}

// ------------------------------------------------------------------------------------------- edge cases
void test_edges(Gpu* gpu) {
    const uint32_t V = kV;
    std::vector<float> row(V);
    auto both = [&](const char* what, const S::SamplingParams& p, const std::vector<uint32_t>* mask, uint32_t want_or_any,
                    bool exact) {
        const uint32_t* mp = mask ? mask->data() : nullptr;
        const uint32_t c1 = cpu_sample(row.data(), V, split_sizes(V, 1), p, 77, {}, mp);
        const uint32_t c4 = cpu_sample(row.data(), V, split_sizes(V, 4), p, 77, {}, mp);
        CHECK(c1 == c4, "%s: CPU TP1 %u TP4 %u", what, c1, c4);
        if (exact) CHECK(c1 == want_or_any, "%s: got %u want %u", what, c1, want_or_any);
        else CHECK(c1 < want_or_any, "%s: got %u want < %u", what, c1, want_or_any);
        if (gpu)
            for (uint32_t tp : {1u, 2u, 4u}) {
                const auto g = gpu->sample(row.data(), 1, V, split_sizes(V, tp), p, {77}, {{}}, mask);
                CHECK(g[0] == c1, "%s: GPU TP%u %u != CPU %u", what, tp, g[0], c1);
            }
    };
    S::SamplingParams greedy{}, hot{}, nucleus{}, topk{};
    hot.temperature = 1.0f; hot.seed = 9;
    nucleus.temperature = 1.0f; nucleus.top_p = 0.9f; nucleus.seed = 10;
    topk.temperature = 1.0f; topk.top_k = 10; topk.seed = 11;
    // All dead.
    std::fill(row.begin(), row.end(), -kInf);
    for (const auto* p : {&greedy, &hot, &nucleus, &topk}) both("all-dead", *p, nullptr, S::kNoToken, true);
    // One live token at a shard boundary of the uneven TP=4 split.
    row[60001] = -5.0f;
    for (const auto* p : {&greedy, &hot, &nucleus, &topk}) both("single-live", *p, nullptr, 60001, true);
    // Everything tied: greedy -> id 0; top_k 10 keeps ids 0..9; a mask of odd ids -> greedy 1.
    std::fill(row.begin(), row.end(), 0.5f);
    both("all-tied greedy", greedy, nullptr, 0, true);
    both("all-tied top_k=10", topk, nullptr, 10, false);
    std::vector<uint32_t> odd(S::mask_words(V), 0xAAAAAAAAu);
    both("all-tied odd-mask greedy", greedy, &odd, 1, true);
    std::vector<uint32_t> none(S::mask_words(V), 0u);
    both("mask allows nothing", hot, &none, S::kNoToken, true);
    // top_k larger than the live count (100 live tokens), forcing the candidates to be incomplete per rank.
    std::fill(row.begin(), row.end(), -kInf);
    for (uint32_t j = 0; j < 100; ++j) row[(j * 2477u) % V] = float(j % 7) * 0.3f;
    S::SamplingParams big = topk;
    big.top_k = 512;
    both("top_k > live", big, nullptr, V, false);
    // Rank-local masks (mask_base = vocab_offset) == the global mask, on the GPU.
    if (gpu) {
        fill_row(row.data(), V, 4242, Fam::Normal);
        const auto gmask = random_mask(V, 77, 20);
        const auto sz = split_sizes(V, 4);
        const uint32_t want = gpu->sample(row.data(), 1, V, sz, hot, {5}, {{}}, &gmask)[0];
        std::vector<S::RankLogits> ranks;
        uint32_t off = 0;
        struct DevMaskGuard {
            sycl::context& ctx;
            std::vector<uint32_t*> ptrs;
            ~DevMaskGuard() { for (auto* p : ptrs) if (p) sycl::free(p, ctx); }
        } dl{gpu->ctx, {}};
        for (size_t r = 0; r < 4; ++r) {
            float* dr = gpu->buf(r, sz[r]);
            gpu->q[r].memcpy(dr, row.data() + off, sizeof(float) * sz[r]);
            std::vector<uint32_t> local(S::mask_words(sz[r]), 0);
            for (uint32_t i = 0; i < sz[r]; ++i)
                if (S::mask_allows(gmask.data(), 0, V, off + i)) local[i >> 5] |= 1u << (i & 31u);
            uint32_t* dm = sycl::malloc_device<uint32_t>(local.size(), gpu->dev, gpu->ctx);
            if (!dm) throw std::bad_alloc();
            dl.ptrs.push_back(dm);
            gpu->q[r].memcpy(dm, local.data(), sizeof(uint32_t) * local.size());
            gpu->q[r].wait_and_throw();
            S::launch_apply_allowed_mask(gpu->q[r], dr, 1, sz[r], off, dm, 0, off, sz[r]);
            gpu->q[r].wait_and_throw();
            ranks.push_back(S::RankLogits{&gpu->q[r], dr, sz[r], off});
            off += sz[r];
        }
        uint32_t got = 0;
        const uint64_t p5 = 5;
        S::sample_rows_tp(ranks, 1, hot, &p5, {{}}, &got, &gpu->scratch);
        CHECK(got == want, "rank-local mask %u != global mask %u", got, want);
        // Non-zero mask_stride batch test: disjoint per-row masks + one empty-mask row.
        {
            const uint32_t BM = 4;
            const uint32_t words = S::mask_words(V);
            std::vector<float> batch(size_t(BM) * V);
            std::vector<uint32_t> per_row_mask(size_t(BM) * words, 0u);
            const uint32_t expect_tok[BM] = {7u, 1025u, S::kNoToken, V - 3u};
            for (uint32_t m = 0; m < BM; ++m) {
                fill_row(batch.data() + size_t(m) * V, V, 5100 + m, Fam::Normal);
                if (expect_tok[m] != S::kNoToken) {
                    const uint32_t tok = expect_tok[m];
                    per_row_mask[size_t(m) * words + (tok >> 5)] |= 1u << (tok & 31u);
                }
            }
            const auto out = gpu->sample(batch.data(), BM, V, sz, hot, {11, 12, 13, 14}, {{}, {}, {}, {}}, &per_row_mask);
            for (uint32_t m = 0; m < BM; ++m)
                CHECK(out[m] == expect_tok[m], "per-row mask row %u: got %u != expect %u", m, out[m], expect_tok[m]);
        }
        // Runtime guards: out-of-order queue rejected; short mask stride rejected.
        sycl::queue ooo(gpu->ctx, gpu->dev);
        bool threw = false;
        try { S::sample_rows_tp({S::RankLogits{&ooo, gpu->d[0], 16, 0}}, 1, hot, &p5, {{}}, &got); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "out-of-order queue accepted");
        threw = false;
        try { S::launch_apply_allowed_mask(gpu->q[0], gpu->d[0], 2, 64, 0, gpu->d_mask ? gpu->d_mask : reinterpret_cast<uint32_t*>(gpu->d[0]), 1, 0, 64); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "short mask stride accepted");
    }
    std::printf("[edges] all-dead, single-live, all-tied, odd/empty masks, top_k > live, rank-local mask, queue guards: done\n");
}

// ------------------------------------------------------------------------------------------- 5. speculative parity
uint64_t ctx_hash(const std::vector<int32_t>& ctx) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t t : ctx) { h ^= uint32_t(t); h *= 1099511628211ull; }
    return h;
}
void toy_row(float* out, const std::vector<int32_t>& ctx) { fill_row(out, kV, ctx_hash(ctx), Fam::Tied); }

struct SpecStats { long steps = 0, accepted = 0, emitted = 0; };

void test_spec(Gpu& gpu) {
    const uint32_t V = kV, N = 24;
    const struct { float T; int32_t k; float tp, mp, rp; int32_t ln; const char* name; } cfgs[] = {
        {0.6f, 40, 1.0f, 0.0f, 1.0f, 64, "T0.6 top_k40"},
        {1.0f, 0, 0.95f, 0.05f, 1.15f, 64, "T1 top_p.95 min_p.05 rep1.15"},
        {0.2f, 0, 1.0f, 0.0f, 1.15f, -1, "T0.2 rep1.15 all-history"},
        {0.0f, 0, 1.0f, 0.0f, 1.15f, 4, "greedy rep1.15 last_n4"},
        {1.5f, 256, 0.9f, 0.0f, 1.0f, 64, "T1.5 top_k256 top_p.9"},
    };
    const auto t0 = Clock::now();
    for (uint32_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        S::SamplingParams p{};
        p.temperature = cfgs[ci].T; p.top_k = cfgs[ci].k; p.top_p = cfgs[ci].tp; p.min_p = cfgs[ci].mp;
        p.repetition_penalty = cfgs[ci].rp; p.repetition_last_n = cfgs[ci].ln; p.seed = mix(0xACCE57 + ci);
        std::vector<int32_t> prompt;
        for (uint32_t j = 0; j < 12; ++j) prompt.push_back(int32_t(mix(ci * 100 + j % 7) % V));  // duplicates
        const auto s2 = split_sizes(V, 2), s4 = split_sizes(V, 4);
        // spec = 0 reference: one token per step (GPU TP=2, checked against the CPU law each step).
        std::vector<int32_t> ctx = prompt, ref;
        std::vector<float> row(V);
        for (uint32_t s = 0; s < N; ++s) {
            toy_row(row.data(), ctx);
            const uint64_t pos = ctx.size();
            const uint32_t g = gpu.sample(row.data(), 1, V, s2, p, {pos}, {ctx}, nullptr)[0];
            const uint32_t c = cpu_sample(row.data(), V, split_sizes(V, 1), p, pos, ctx, nullptr);
            CHECK(g == c, "spec %s step %u: GPU %u != CPU %u", cfgs[ci].name, s, g, c);
            ref.push_back(int32_t(c));
            ctx.push_back(int32_t(c));
        }
        // Chains: MTP (k = 1) and DFlash-2 style blocks (k = 8). Drafts are right ~70% of the time.
        for (uint32_t k : {1u, 8u}) {
            SpecStats ss;
            std::vector<int32_t> cx = prompt, out;
            uint64_t dr = mix(ci * 7 + k);
            while (out.size() < N) {
                std::vector<uint32_t> draft(k);
                for (uint32_t j = 0; j < k; ++j) {
                    dr = mix(dr);
                    const size_t at = out.size() + j;
                    draft[j] = (dr % 10 < 7 && at < N) ? uint32_t(ref[at]) : uint32_t(dr % V);
                }
                std::vector<float> rows(size_t(k + 1) * V);
                std::vector<std::vector<int32_t>> hist(k + 1);
                std::vector<uint64_t> pos(k + 1);
                for (uint32_t j = 0; j <= k; ++j) {
                    hist[j] = cx;
                    for (uint32_t a = 0; a < j; ++a) hist[j].push_back(int32_t(draft[a]));  // ancestors
                    toy_row(rows.data() + size_t(j) * V, hist[j]);
                    pos[j] = cx.size() + j;
                }
                const auto win = gpu.sample(rows.data(), k + 1, V, s4, p, pos, hist, nullptr);
                const auto res = S::spec_accept_gumbel_chain(draft.data(), k, win.data());
                for (uint32_t a = 0; a < res.n_accepted; ++a) { cx.push_back(int32_t(draft[a])); out.push_back(int32_t(draft[a])); }
                cx.push_back(int32_t(res.bonus));
                out.push_back(int32_t(res.bonus));
                ++ss.steps; ss.accepted += res.n_accepted; ss.emitted += res.n_accepted + 1;
            }
            out.resize(N);
            CHECK(out == ref, "spec %s chain k=%u differs from spec=0", cfgs[ci].name, k);
            std::printf("  [spec] %-32s chain k=%u: %ld steps, %.2f tokens/step, %s\n", cfgs[ci].name, k, ss.steps,
                        double(ss.emitted) / double(ss.steps), out == ref ? "identical" : "DIFFERENT");
        }
        // DDTree: 4 branches per level, spine depth 4 (17 verify rows). Children = top-4 raw logits of the
        // parent's context; level 2 carries a duplicate sibling token (lowest node index must win).
        {
            SpecStats ss;
            std::vector<int32_t> cx = prompt, out;
            while (out.size() < N) {
                std::vector<int32_t> parent{-1};
                std::vector<uint32_t> token{0}, depth{0};
                std::vector<std::vector<int32_t>> hist{cx};
                std::vector<float> rows(V);
                toy_row(rows.data(), cx);
                uint32_t cur = 0;
                for (uint32_t d = 1; d <= 4; ++d) {
                    const auto top = top_ids(rows.data() + size_t(cur) * V, V, 4);
                    const uint32_t first = uint32_t(parent.size());
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint32_t t = (d == 2 && c == 3) ? top[0] : top[c];
                        parent.push_back(int32_t(cur));
                        token.push_back(t);
                        depth.push_back(d);
                        hist.push_back(hist[cur]);
                        hist.back().push_back(int32_t(t));
                        rows.resize(rows.size() + V);
                        toy_row(rows.data() + rows.size() - V, hist.back());
                    }
                    cur = first;  // expand the highest-logit child
                }
                const uint32_t n = uint32_t(parent.size());
                std::vector<uint64_t> pos(n);
                for (uint32_t i = 0; i < n; ++i) pos[i] = cx.size() + depth[i];
                const auto win = gpu.sample(rows.data(), n, V, s2, p, pos, hist, nullptr);
                const auto res = S::spec_accept_gumbel_tree(parent.data(), token.data(), n, win.data());
                for (uint32_t t : res.emitted) { cx.push_back(int32_t(t)); out.push_back(int32_t(t)); }
                ++ss.steps; ss.accepted += long(res.nodes.size()); ss.emitted += long(res.emitted.size());
            }
            out.resize(N);
            CHECK(out == ref, "spec %s DDTree differs from spec=0", cfgs[ci].name);
            std::printf("  [spec] %-32s DDTree 4x4: %ld steps, %.2f tokens/step, %s\n", cfgs[ci].name, ss.steps,
                        double(ss.emitted) / double(ss.steps), out == ref ? "identical" : "DIFFERENT");
        }
    }
    std::printf("[spec] spec=0 vs chain k=1 / k=8 vs DDTree, 5 configs x %u tokens: %.1f s\n", N, secs(t0));
}

// ------------------------------------------------------------------------------------------- 6. statistics
// Independent double-precision target p~ (same reference as shared/test_shared_cpu.cpp, Wave-10A).
std::vector<double> ref_probs(const std::vector<float>& row, const S::SamplingParams& p) {
    const uint32_t V = uint32_t(row.size());
    std::vector<uint32_t> ord;
    for (uint32_t i = 0; i < V; ++i) if (std::isfinite(row[i])) ord.push_back(i);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::vector<double> out(V, 0.0);
    if (ord.empty()) return out;
    const double mx = row[ord[0]], T = p.temperature;
    std::vector<double> w(ord.size());
    double tot = 0;
    for (size_t j = 0; j < ord.size(); ++j) { w[j] = std::exp((row[ord[j]] - mx) / T); tot += w[j]; }
    size_t n = ord.size();
    if (p.top_k > 0) n = std::min<size_t>(n, size_t(p.top_k));
    if (p.top_p < 1.0f) {
        double c = 0;
        size_t j = 0;
        for (; j < ord.size(); ++j) { c += w[j]; if (c >= p.top_p * tot) break; }
        n = std::min(n, j + 1);
    }
    if (p.min_p > 0.0f) {
        size_t j = 0;
        while (j < ord.size() && w[j] >= p.min_p) ++j;
        n = std::min(n, std::max<size_t>(j, 1));
    }
    double kt = 0;
    for (size_t j = 0; j < n; ++j) kt += w[j];
    for (size_t j = 0; j < n; ++j) out[ord[j]] = w[j] / kt;
    return out;
}

void test_statistics(Gpu* gpu) {
    const std::vector<float> L{2.0f, 1.7f, 1.5f, 1.1f, 1.0f, 0.6f, 0.4f, 0.1f, -0.2f, -0.5f, -0.9f, -1.3f, -1.6f, -2.0f, -2.5f, -3.0f};
    const uint32_t V = 16, N = 20000, RB = 32;  // GPU: 32 positions per call, one seed per call
    const std::vector<int32_t> hist{0, 3, 3};
    const std::vector<uint32_t> children{1, 4, 7, 9};
    const struct { float T; int32_t k; float tp, mp, rp; } cfgs[] = {
        {1.0f, 0, 1.0f, 0.0f, 1.0f}, {0.6f, 10, 1.0f, 0.0f, 1.0f}, {1.5f, 0, 0.9f, 0.0f, 1.0f},
        {1.0f, 0, 1.0f, 0.05f, 1.0f}, {0.8f, 12, 0.95f, 0.0f, 1.15f}};
    const auto t0 = Clock::now();
    for (uint32_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        S::SamplingParams p{};
        p.temperature = cfgs[ci].T; p.top_k = cfgs[ci].k; p.top_p = cfgs[ci].tp; p.min_p = cfgs[ci].mp;
        p.repetition_penalty = cfgs[ci].rp;
        std::vector<float> pen = L;
        S::apply_rep_penalty_and_ban_cpu(pen.data(), V, 0, hist.data(), int32_t(hist.size()), -1, nullptr, 0, nullptr, 0, p.repetition_penalty);
        const auto target = ref_probs(pen, p);
        std::vector<uint32_t> cpu(N), gtok(N, 0);
        const auto s1 = split_sizes(V, 1);
        par_for(N / RB, [&](uint32_t b) {
            S::SamplingParams q = p;
            q.seed = mix(0x7A11 + ci * 100000ull + b);
            for (uint32_t r = 0; r < RB; ++r) cpu[b * RB + r] = cpu_sample(L.data(), V, s1, q, 1000 + r, hist, nullptr);
        });
        if (gpu) {
            std::vector<float> rows(size_t(RB) * V);
            for (uint32_t r = 0; r < RB; ++r) std::copy(L.begin(), L.end(), rows.begin() + size_t(r) * V);
            std::vector<uint64_t> pos(RB);
            for (uint32_t r = 0; r < RB; ++r) pos[r] = 1000 + r;
            const std::vector<std::vector<int32_t>> hs(RB, hist);
            const auto s4 = split_sizes(V, 4);
            for (uint32_t b = 0; b < N / RB; ++b) {
                S::SamplingParams q = p;
                q.seed = mix(0x7A11 + ci * 100000ull + b);
                const auto g = gpu->sample(rows.data(), RB, V, s4, q, pos, hs, nullptr);
                std::copy(g.begin(), g.end(), gtok.begin() + size_t(b) * RB);
            }
            long diff = 0;
            for (uint32_t i = 0; i < N; ++i) diff += gtok[i] != cpu[i];
            CHECK(diff == 0, "stats cfg %u: %ld of %u GPU draws differ from CPU", ci, diff, N);
        }
        std::vector<double> hgram(V, 0.0);
        for (uint32_t t : cpu) {
            CHECK(t < V, "stats cfg %u: invalid token %u >= V=%u", ci, t, V);
            hgram[t] += 1.0 / N;
        }
        double tv = 0, q = 0, acc = 0;
        for (uint32_t i = 0; i < V; ++i) tv += 0.5 * std::fabs(hgram[i] - target[i]);
        for (uint32_t c : children) { q += target[c]; acc += hgram[c]; }
        const double tol = 4.5 * std::sqrt(q * (1 - q) / N) + 1e-3;
        CHECK(tv < 0.015, "stats cfg %u: TV %.4f >= 0.015", ci, tv);
        CHECK(std::fabs(acc - q) <= tol, "stats cfg %u: DDTree acceptance %.4f vs theory %.4f (tol %.4f)", ci, acc, q, tol);
        std::printf("  [stats] T=%.1f k=%d p=%.2f min_p=%.2f rep=%.2f: TV %.4f, 4-branch acceptance %.4f vs sum p~(c) %.4f%s\n",
                    p.temperature, p.top_k, p.top_p, p.min_p, p.repetition_penalty, tv, acc, q, gpu ? ", GPU == CPU on all draws" : "");
    }
    std::printf("[stats] %u draws x 5 configs: %.1f s\n", N, secs(t0));
}

// ------------------------------------------------------------------------------------------- informational timing
void time_paths(Gpu& gpu) {
    const uint32_t V = kV;
    std::vector<float> row(V), flat(V);
    fill_row(row.data(), V, 31337, Fam::Normal);
    fill_row(flat.data(), V, 31338, Fam::Flat5k);
    struct { const char* name; float T; int32_t k; float tp, mp; const float* r; } cases[] = {
        {"greedy", 0.0f, 0, 1.0f, 0.0f, row.data()}, {"path A: T0.6 min_p.05", 0.6f, 0, 1.0f, 0.05f, row.data()},
        {"path B: top_k40", 0.6f, 40, 1.0f, 0.0f, row.data()}, {"bisection: flat top_p.9", 1.0f, 0, 0.9f, 0.0f, flat.data()}};
    for (const auto& c : cases) {
        S::SamplingParams p{};
        p.temperature = c.T; p.top_k = c.k; p.top_p = c.tp; p.min_p = c.mp; p.seed = 1;
        for (uint32_t tp : {1u, 4u}) {
            const auto sz = split_sizes(V, tp);
            gpu.sample(c.r, 1, V, sz, p, {1}, {{}}, nullptr);
            const int reps = 20;
            double best = 1e9;
            for (int i = 0; i < reps; ++i) {
                const auto t0 = Clock::now();
                gpu.sample(c.r, 1, V, sz, p, {uint64_t(i)}, {{}}, nullptr);
                best = std::min(best, secs(t0));
            }
            std::printf("  [time] %-26s TP=%u B=1: best %.3f ms per call incl. logits upload (informational)\n", c.name, tp, best * 1e3);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false, quick = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu-only") cpu_only = true;
        else if (a == "--quick") quick = true;
        else { std::fprintf(stderr, "usage: %s [--cpu-only] [--quick]\n", argv[0]); return 2; }
    }
    const auto t0 = Clock::now();
    try {
        std::unique_ptr<Gpu> gpu;
        if (!cpu_only) {
            const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
            if (!sel || std::string(sel).rfind("level_zero:", 0) != 0 || std::string(sel).find(',') != std::string::npos) {
                std::fprintf(stderr, "refusing to run: set ONEAPI_DEVICE_SELECTOR=level_zero:<one card> (or pass --cpu-only)\n");
                return 2;
            }
            const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
            if (devs.size() != 1) { std::fprintf(stderr, "refusing to run: %zu GPUs visible, want exactly 1\n", devs.size()); return 2; }
            gpu = std::make_unique<Gpu>(devs[0]);
            std::string pci = "?";
            if (devs[0].has(sycl::aspect::ext_intel_pci_address)) pci = devs[0].get_info<sycl::ext::intel::info::device::pci_address>();
            std::printf("device: %s (selector %s, pci %s), driver %s, 4 in-order discard_events queues\n",
                        devs[0].get_info<sycl::info::device::name>().c_str(), sel, pci.c_str(),
                        devs[0].get_info<sycl::info::device::driver_version>().c_str());
        }
        test_primitives();
        std::printf("[primitives] Philox KATs, open-interval uniforms, keying, mask helpers, ancestor penalty: done\n");
        test_edges(gpu.get());
        test_statistics(gpu.get());
        if (gpu) test_spec(*gpu);
        test_grid(gpu.get(), quick);
        if (gpu) time_paths(*gpu);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "exception: %s\n", e.what());
        return 1;
    }
    const int f = g_fail.load();
    std::printf("%s: %ld checks, %d failures, %.1f s%s\n", f ? "FAIL" : "PASS", g_checks.load(), f, secs(t0),
                cpu_only ? " (CPU only)" : "");
    return f ? 1 : 0;
}
