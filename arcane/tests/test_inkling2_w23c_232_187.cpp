// tests/test_inkling2_w23c_232_187.cpp — Wave-23C Track B (#232): the depth-mix save role's selective query groups
// (MixArgs::save_qg_mask) on one card. Driven by test_inkling2_w23c_232_187.py --gpu (Card 4 only).
//
// Gate: every case runs twice from tables whose every entry is poisoned with NaN (0x7fc00000): arm A saves every
// query group (save_qg_mask = 0, the incumbent), arm B saves only the mask's groups. Each arm saves the NS - 1 block
// states (save-only launches, as Inkling2WideGraph::block_mix_args does) and then runs one table launch that mixes
// nq queries of the current state against those tables and saves the current state's row in the same launch.
// Pass: the mix outputs (o, y, bf16 parts) and every scale are bit-identical (memcmp), every kept score equals arm A,
// every skipped score still holds the poison (never written, never read), rows outside the step untouched.
// Matrix: n 2304 / 2560 / 4096, M 1..8, 16, 32, NS 1..5, NORM off / on, nq 1 / 3, nine masks (Inkling's six sources,
// single groups, alternating, stray high bits), NQA 56 (and 53, 128 at n = 2304).
// Bench (argument "bench"): one Inkling decode step's six boundary saves at n = 2304, NQA = 56 (masks 0x7f 0x7e 0x38
// 0x38 0x78 0x60 vs all 0), interleaved A B B A rounds, wall and kernel (event) time per step.
#include "device.hpp"
#include "xe2_depth_mix.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace dm = b70::depth_mix;
namespace dd = b70::depth_mix::detail;

// The host packing (launch_mix -> MixLiveK::qg_packed): ascending kept groups, 4 bits each.
static_assert(dd::save_groups(0u, 7).mask == 0x7fu && dd::save_groups(0u, 7).active == 7 &&
              dd::save_groups(0u, 7).packed == 0x6543210ull);
static_assert(dd::save_groups(0x7fu, 7).packed == 0x6543210ull && dd::save_groups(0x7fu, 7).active == 7);
static_assert(dd::save_groups(0x7eu, 7).packed == 0x654321ull && dd::save_groups(0x7eu, 7).active == 6);
static_assert(dd::save_groups(0x38u, 7).packed == 0x543ull && dd::save_groups(0x38u, 7).active == 3);
static_assert(dd::save_groups(0x78u, 7).packed == 0x6543ull && dd::save_groups(0x78u, 7).active == 4);
static_assert(dd::save_groups(0x60u, 7).packed == 0x65ull && dd::save_groups(0x60u, 7).active == 2);
static_assert(dd::save_groups(0xffffff38u, 7).mask == 0x38u && dd::save_groups(0xffffff38u, 7).packed == 0x543ull);
static_assert(dd::save_groups(0x80u, 7).mask == 0u && dd::save_groups(0x80u, 7).active == 0);
static_assert(dd::save_groups(0u, 16).packed == 0xfedcba9876543210ull && dd::save_groups(0u, 16).active == 16);
static_assert(dd::save_groups(0x8001u, 16).packed == 0xf0ull && dd::save_groups(0x8001u, 16).active == 2);
static_assert(dd::save_groups(0u, 17).active == 0 && dd::save_groups(0u, 0).active == 0);

namespace {

constexpr uint32_t POISON = 0x7fc00000u;
constexpr int MAXM = 32, NSLOT = 5, TMAX = MAXM + 1, NQA_MAX = 128;

struct Bufs {
    sycl::queue &q;
    int n = 0, nqa = 0;
    float *states = nullptr;   // [NSLOT][MAXM][n]
    float *queries = nullptr;  // [NQA_MAX][n]
    const float **qall = nullptr;
    float *w = nullptr;        // [3][n]
    float *tinv = nullptr, *tsc = nullptr;
    float *out = nullptr, *y = nullptr;  // [3][MAXM][n]
    uint16_t *parts = nullptr;           // [3][3][MAXM][n]
    Bufs(sycl::queue &qq, int nn, int nq) : q(qq), n(nn), nqa(nq) {
        const size_t cells = size_t(MAXM) * size_t(n);
        states = sycl::malloc_device<float>(size_t(NSLOT) * cells, q);
        queries = sycl::malloc_device<float>(size_t(NQA_MAX) * size_t(n), q);
        qall = sycl::malloc_device<const float *>(NQA_MAX, q);
        w = sycl::malloc_device<float>(3 * size_t(n), q);
        tinv = sycl::malloc_device<float>(size_t(NSLOT) * TMAX, q);
        tsc = sycl::malloc_device<float>(size_t(NSLOT) * TMAX * NQA_MAX, q);
        out = sycl::malloc_device<float>(3 * cells, q);
        y = sycl::malloc_device<float>(3 * cells, q);
        parts = sycl::malloc_device<uint16_t>(9 * cells, q);
        if (!states || !queries || !qall || !w || !tinv || !tsc || !out || !y || !parts)
            throw std::runtime_error("device allocation");
        std::mt19937 rng(uint32_t(0x232u * 977u + uint32_t(n) * 31u + uint32_t(nq)));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> h(size_t(NSLOT) * cells);
        for (size_t s = 0; s < size_t(NSLOT); ++s)  // per-state scale, so the softmax weights differ
            for (size_t i = 0; i < cells; ++i) h[s * cells + i] = nd(rng) * (0.5f + 0.4f * float(s));
        q.memcpy(states, h.data(), h.size() * 4).wait();
        std::vector<float> hq(size_t(NQA_MAX) * size_t(n));
        for (auto &v : hq) v = nd(rng) * 0.05f;
        q.memcpy(queries, hq.data(), hq.size() * 4).wait();
        std::vector<const float *> ptrs(NQA_MAX);
        for (int j = 0; j < NQA_MAX; ++j) ptrs[size_t(j)] = queries + size_t(j) * size_t(n);
        q.memcpy(qall, ptrs.data(), ptrs.size() * sizeof(const float *)).wait();
        std::vector<float> hw(3 * size_t(n));
        for (auto &v : hw) v = 1.0f + 0.25f * nd(rng);
        q.memcpy(w, hw.data(), hw.size() * 4).wait();
    }
    ~Bufs() {
        for (void *p : {(void *)states, (void *)queries, (void *)qall, (void *)w, (void *)tinv, (void *)tsc, (void *)out,
                        (void *)y, (void *)parts})
            sycl::free(p, q);
    }
    const float *state(int s) const { return states + size_t(s) * MAXM * size_t(n); }
};

struct Result {
    std::vector<uint32_t> tinv, tsc;
    std::vector<float> out, y;
    std::vector<uint16_t> parts;
};

struct Case {
    int M = 1, NS = 1, nq = 1, qi0 = 0;
    bool norm = false;
    uint32_t mask = 0;
};

// one arm: poisoned tables, the NS - 1 block saves, then the table mix + current-state save
Result run_arm(Bufs &b, const Case &c, uint32_t arm_mask) {
    auto &q = b.q;
    const int n = b.n, M = c.M, T = M + 1, t0 = 1;
    const size_t cells = size_t(M) * size_t(n);
    q.fill(reinterpret_cast<uint32_t *>(b.tinv), POISON, size_t(NSLOT) * TMAX);
    q.fill(reinterpret_cast<uint32_t *>(b.tsc), POISON, size_t(NSLOT) * TMAX * NQA_MAX);
    q.fill(reinterpret_cast<uint32_t *>(b.out), POISON, 3 * cells);
    q.fill(reinterpret_cast<uint32_t *>(b.y), POISON, 3 * cells);
    q.fill(b.parts, uint16_t(0x7fc0), 9 * cells);
    for (int blk = 0; blk + 1 < c.NS; ++blk) {
        dm::MixArgs s{};
        s.ntok = M; s.n = n; s.ns = 1; s.nq = 0; s.st[0] = b.state(blk); s.st_ld = size_t(n);
        s.T = T; s.t0 = t0; s.tinv = b.tinv; s.tsc = b.tsc; s.NQA = b.nqa; s.qall = b.qall;
        s.save_slot = blk; s.save_qg_mask = arm_mask;
        dm::launch_mix(q, s, ::b70::prof_emit);
    }
    dm::MixArgs a{};
    a.ntok = M; a.n = n; a.ns = c.NS; a.nq = c.nq;
    for (int s = 0; s < c.NS; ++s) a.st[s] = b.state(s);
    a.query = b.queries + size_t(c.qi0) * size_t(n);
    for (int j = 0; j < c.nq; ++j) a.out[j] = b.out + size_t(j) * cells;
    if (c.norm) {
        a.norm = true; a.eps = 1e-6f;
        for (int j = 0; j < c.nq; ++j) {
            a.norm_w[j] = j == 1 ? nullptr : b.w + size_t(j) * size_t(n);   // query 1: the no-weight path
            a.y[j] = b.y + size_t(j) * cells;
            a.parts[j] = b.parts + size_t(j) * 3 * cells;
        }
        a.ps = cells;   // planes of one query's parts are cells apart, queries 3 cells apart
    }
    a.tinv = b.tinv; a.tsc = b.tsc; a.T = T; a.t0 = t0; a.NQA = b.nqa; a.qi0 = c.qi0;
    for (int s = 0; s + 1 < c.NS; ++s) a.slot[s] = s;
    a.save_slot = c.NS - 1; a.qall = b.qall; a.save_qg_mask = arm_mask;
    dm::launch_mix(q, a, ::b70::prof_emit);
    q.wait_and_throw();
    Result r;
    r.tinv.resize(size_t(NSLOT) * TMAX);
    r.tsc.resize(size_t(NSLOT) * TMAX * size_t(b.nqa));
    r.out.resize(3 * cells);
    r.y.resize(3 * cells);
    r.parts.resize(9 * cells);
    q.memcpy(r.tinv.data(), b.tinv, r.tinv.size() * 4);
    q.memcpy(r.tsc.data(), b.tsc, r.tsc.size() * 4);   // (the first NSLOT * TMAX * nqa entries: row stride nqa)
    q.memcpy(r.out.data(), b.out, r.out.size() * 4);
    q.memcpy(r.y.data(), b.y, r.y.size() * 4);
    q.memcpy(r.parts.data(), b.parts, r.parts.size() * 2);
    q.wait_and_throw();
    return r;
}

struct Tally {
    long cases = 0, exact = 0, kept = 0, poison_kept = 0, scales = 0, mismatches = 0, nonfinite = 0;
};

// qi0 for nq rows inside the kept groups (nq = 3: across two kept neighbours when there are some, like Inkling's
// rows 23..25; nq = 1: the last row of the highest kept group)
int pick_qi0(uint32_t eff, int nqa, int nq) {
    const int ngq = (nqa + 7) / 8;
    if (nq == 3) {
        for (int g = 0; g + 1 < ngq; ++g)
            if ((eff >> g & 1u) && (eff >> (g + 1) & 1u) && 8 * g + 9 <= nqa) return 8 * g + 6;
        for (int g = 0; g < ngq; ++g)
            if ((eff >> g & 1u) && std::min(8, nqa - 8 * g) >= 4) return 8 * g + 1;
        return -1;
    }
    for (int g = ngq - 1; g >= 0; --g)
        if (eff >> g & 1u) return std::min(8 * g + 7, nqa - 1);
    return -1;
}

void check_case(Bufs &b, const Case &c, Tally &t) {
    const int ngq = (b.nqa + 7) / 8;
    const uint32_t eff = dd::save_groups(c.mask, ngq).mask;
    const Result A = run_arm(b, c, 0u), B = run_arm(b, c, c.mask);
    const int M = c.M, T = M + 1, t0 = 1;
    const size_t cells = size_t(M) * size_t(b.n);
    bool ok = true;
    auto bad = [&](const char *what, long at) {
        if (t.mismatches < 12)
            std::printf("MISMATCH n=%d nqa=%d M=%d NS=%d nq=%d qi0=%d norm=%d mask=0x%x: %s at %ld\n", b.n, b.nqa, M,
                        c.NS, c.nq, c.qi0, int(c.norm), c.mask, what, at);
        ++t.mismatches;
        ok = false;
    };
    // the mix outputs
    const size_t used = size_t(c.nq) * cells;
    if (std::memcmp(A.out.data(), B.out.data(), used * 4)) bad("o", -1);
    if (c.norm) {
        if (std::memcmp(A.y.data(), B.y.data(), used * 4)) bad("y", -1);
        if (std::memcmp(A.parts.data(), B.parts.data(), 3 * used * 2)) bad("parts", -1);
    }
    for (size_t i = 0; i < used; ++i)
        if (!std::isfinite(A.out[i]) || (c.norm && !std::isfinite(A.y[i]))) { ++t.nonfinite; ok = false; break; }
    // the scales: every slot's rows, bit for bit (rows outside the step keep the poison in both arms)
    if (std::memcmp(A.tinv.data(), B.tinv.data(), A.tinv.size() * 4)) bad("tinv", -1);
    for (int s = 0; s < c.NS; ++s)
        for (int r = 0; r < T; ++r) {
            const uint32_t a = A.tinv[size_t(s) * T + size_t(r)];
            const bool written = r >= t0 && r < t0 + M;
            if (written == (a == POISON)) bad("tinv written rows", long(s) * T + r);
            if (written) ++t.scales;
        }
    // the scores
    for (int s = 0; s < NSLOT; ++s)
        for (int r = 0; r < T; ++r)
            for (int qq = 0; qq < b.nqa; ++qq) {
                const size_t at = (size_t(s) * size_t(T) + size_t(r)) * size_t(b.nqa) + size_t(qq);
                const uint32_t a = A.tsc[at], bb = B.tsc[at];
                const bool written = s < c.NS && r >= t0 && r < t0 + M;
                const bool keep = (eff >> (qq / 8)) & 1u;
                if (!written) {
                    if (a != POISON || bb != POISON) bad("tsc outside the step", long(at));
                } else if (keep) {
                    if (a != bb || a == POISON) bad("tsc kept", long(at));
                    ++t.kept;
                } else {
                    if (a == POISON) bad("tsc reference unwritten", long(at));
                    if (bb != POISON) bad("tsc skipped group written", long(at));
                    ++t.poison_kept;
                }
            }
    ++t.cases;
    if (ok) ++t.exact;
}

int gate(sycl::queue &q) {
    const uint32_t masks[] = {0u, 0x7eu, 0x38u, 0x78u, 0x60u, 0x01u, 0x40u, 0x55u, 0xffffff38u};
    const int ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};
    long fails = 0;
    auto matrix = [&](int n, int nqa, const uint32_t *mk, int nmk, const int *mm, int nm) {
        Bufs b(q, n, nqa);
        Tally t;
        for (int mi = 0; mi < nm; ++mi)
            for (int NS = 1; NS <= 5; ++NS)
                for (int norm = 0; norm < 2; ++norm)
                    for (int k = 0; k < nmk; ++k)
                        for (int nq : {1, 3}) {
                            Case c;
                            c.M = mm[mi]; c.NS = NS; c.norm = norm != 0; c.mask = mk[k]; c.nq = nq;
                            c.qi0 = pick_qi0(dd::save_groups(c.mask, (nqa + 7) / 8).mask, nqa, nq);
                            if (c.qi0 < 0) continue;
                            check_case(b, c, t);
                        }
        const bool pass = t.cases > 0 && t.exact == t.cases && t.mismatches == 0 && t.nonfinite == 0;
        std::printf("GATE n=%d nqa=%d cases=%ld exact=%ld kept_scores=%ld skipped_poison_kept=%ld scales=%ld "
                    "mismatches=%ld nonfinite=%ld pass=%d\n",
                    n, nqa, t.cases, t.exact, t.kept, t.poison_kept, t.scales, t.mismatches, t.nonfinite, int(pass));
        std::fflush(stdout);
        if (!pass) ++fails;
    };
    for (int n : {2304, 2560, 3072, 4096}) matrix(n, 56, masks, 9, ms, 10);
    matrix(2304, 53, masks, 9, ms, 10);   // a partial last group (5 rows)
    const uint32_t wide_masks[] = {0u, 0x8001u, 0xaaaau, 0x7ffeu};
    const int wide_ms[] = {1, 3, 8};
    matrix(2304, 128, wide_masks, 4, wide_ms, 3);   // 16 groups: indices up to 15 (shift 60)
    return fails ? 1 : 0;
}

// host refusals: no query group kept, more than 128 table queries (nothing is submitted)
int refusals(sycl::queue &q) {
    Bufs b(q, 2304, 56);
    int ok = 0;
    auto expect_throw = [&](const char *what, dm::MixArgs s) {
        try {
            dm::launch_mix(q, s, ::b70::prof_emit);
            std::printf("REFUSE-MISSING %s\n", what);
        } catch (const std::runtime_error &e) {
            ++ok;
            std::printf("REFUSED %s: %s\n", what, e.what());
        }
    };
    dm::MixArgs s{};
    s.ntok = 1; s.n = 2304; s.ns = 1; s.nq = 0; s.st[0] = b.state(0);
    s.T = 2; s.t0 = 0; s.tinv = b.tinv; s.tsc = b.tsc; s.NQA = 56; s.qall = b.qall; s.save_slot = 0;
    s.save_qg_mask = 0x80u;   // group 7 does not exist at NQA 56
    expect_throw("mask-without-groups", s);
    s.save_qg_mask = 0u; s.NQA = 129;
    expect_throw("nqa-129", s);
    q.wait_and_throw();
    std::printf("REFUSE ok=%d/2\n", ok);
    return ok == 2 ? 0 : 1;
}

// One decode step's six boundary saves (Inkling2WideGraph sources: embedding, boundary 0, 1, 3, 5, 6)
int bench(sycl::queue &q) {
    const int n = 2304, nqa = 56;
    Bufs b(q, n, nqa);
    const uint32_t sel[6] = {0x7fu, 0x7eu, 0x38u, 0x38u, 0x78u, 0x60u};
    const int reps = 200, rounds = 8;
    for (int M : {1, 2, 4, 8, 16, 32}) {
        auto step_set = [&](bool selective, b70::ProfAccum *acc) {
            b70::ScopedProfSink sink(acc, "save");
            for (int src = 0; src < 6; ++src) {
                dm::MixArgs s{};
                s.ntok = M; s.n = n; s.ns = 1; s.nq = 0; s.st[0] = b.state(src % NSLOT);
                s.T = MAXM; s.t0 = 0; s.tinv = b.tinv; s.tsc = b.tsc; s.NQA = nqa; s.qall = b.qall;
                s.save_slot = src % NSLOT; s.save_qg_mask = selective ? sel[src] : 0u;
                dm::launch_mix(q, s, ::b70::prof_emit);
            }
        };
        auto sample = [&](bool selective, double &wall_us, double &dev_us) {
            b70::ProfAccum acc("w23c", true);
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) step_set(selective, &acc);
            q.wait_and_throw();
            wall_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            double ns = 0.0;
            for (auto &e : acc.pending) {
                const auto st = e.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto en = e.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                ns += double(en - st);
            }
            dev_us = ns / 1e3 / reps;
        };
        for (int w = 0; w < 3; ++w) { double a, d; sample(false, a, d); sample(true, a, d); }   // JIT + warm
        std::vector<double> aw, ad, bw, bd;
        for (int r = 0; r < rounds; ++r)
            for (bool sel_arm : {false, true, true, false}) {
                double wall, dev;
                sample(sel_arm, wall, dev);
                (sel_arm ? bw : aw).push_back(wall);
                (sel_arm ? bd : ad).push_back(dev);
            }
        auto med = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        };
        const double a_w = med(aw), b_w = med(bw), a_d = med(ad), b_d = med(bd);
        std::printf("ABBA m=%d samples=%zu/%zu a_wall_us=%.2f b_wall_us=%.2f wall_speedup=%.3fx a_dev_us=%.2f "
                    "b_dev_us=%.2f dev_speedup=%.3fx dev_saved_us=%.2f groups_per_token=42->25\n",
                    M, aw.size(), bw.size(), a_w, b_w, a_w / b_w, a_d, b_d, a_d / b_d, a_d - b_d);
        std::fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    bool do_gate = true, do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "bench") do_bench = true;
        if (std::string(argv[i]) == "nogate") do_gate = false;
    }
    try {
        sycl::queue q{sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
        const auto dev = q.get_device();
        std::printf("DEVICE name=%s bdf=%s ZE_AFFINITY_MASK=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                    b70::l0_device_pci_bdf(dev).c_str(), std::getenv("ZE_AFFINITY_MASK") ? std::getenv("ZE_AFFINITY_MASK") : "");
        std::fflush(stdout);
        int rc = refusals(q);
        if (do_gate) rc |= gate(q);
        if (do_bench) rc |= bench(q);
        if (rc == 0) std::printf("GPU PASS w23c 232\n");
        return rc;
    } catch (const std::exception &e) {
        std::printf("GPU FAIL w23c 232: %s\n", e.what());
        return 2;
    }
}
