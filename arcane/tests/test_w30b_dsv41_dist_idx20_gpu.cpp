// Wave-30B (#637), Card 4 only: the source-20 selection of a prefill chunk split over ranks 3, 4 and 5. Six in-order queues
// on one card stand in for the six cards, so this checks bytes, guards and accounting; it says nothing about speed.
//
//   transport   scatter_source20_idx + allgather_source20_idx against host copies of every destination, guards included;
//               the streams, pre, norm-x, hit and gather regions of both phases on all ranks must keep their canary
//               (a pending combine reads the hit region while these two run)
//   reject      invalid arguments throw, submit nothing and leave a pending scatter usable
//   select      three real select_lightning_topk calls over the split == one call over the chunk, bit for bit, in the
//               Balanced (XMX scorer) and the Lossless arm; a changed key on one mirror must show up
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::printf("W30B_DIST_IDX20_SKIPPED (B70_XE_LPG or host-only)\n");
    return 0;
}
#else
#include "dsv41_ep.hpp"
#include "xe2_dsv41_attn.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
using dsv41_ep::Dsv41Ep6Comm;
using dsv41_ep::EpP2pMode;
using hf = sycl::half;

constexpr int MM = 512, KB = dsv41_attn::kCandTopKBlocks, KR = dsv41_attn::kTopK, MIRROR_ROWS = 1024, GUARD = 64;
constexpr int IQ = dsv41_attn::kIdxHeads * dsv41_attn::kIdxDim, IW = dsv41_attn::kIdxHeads, RH = dsv41_attn::kCompRowHalfs;
constexpr int MAX_ROWS = 32256 + MM;
constexpr size_t SEL = dsv41_attn::select_scratch_floats_needed(MM);

int fails = 0, cases = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok) { ++fails; std::printf("FAIL %s\n", what.c_str()); }
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(uint32_t i, uint32_t seed) {   // triangular in (-1, 1)
    const uint32_t r = mix(i * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}

struct Pool {
    std::vector<std::pair<sycl::queue*, void*>> v;
    template <class T> T* get(sycl::queue& q, size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.emplace_back(&q, p);
        return p;
    }
    ~Pool() {
        for (auto& [q, p] : v) try { q->wait(); } catch (...) {}
        for (auto& [q, p] : v) sycl::free(p, *q);
    }
};
template <class T> std::vector<T> rd(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
    return h;
}
template <class T> void up(sycl::queue& q, T* p, const std::vector<T>& h) { q.memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw(); }
template <class T> bool eq(const T* a, const T* b, size_t n) { return !std::memcmp(a, b, n * sizeof(T)); }
template <class T> bool all_ff(const T* a, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(a);
    return std::all_of(p, p + n * sizeof(T), [](uint8_t x) { return x == 0xff; });
}

struct Rank {
    sycl::queue* q = nullptr;
    hf* rows = nullptr;
    float *iq = nullptr, *iw = nullptr, *scores = nullptr;
    int32_t *cand = nullptr, *topk = nullptr, *ids = nullptr;
};
struct Split { int m1, m2; };
Split split(int M) { return {M / 3 + (M % 3 > 0), 2 * (M / 3) + std::min(M % 3, 2)}; }

struct Fix {
    std::array<sycl::queue*, 6> qs;
    Pool pool;
    std::array<Rank, 3> r;   // ranks 3, 4, 5
    Dsv41Ep6Comm comm;
    explicit Fix(const std::array<sycl::queue*, 6>& queues)
        : qs(queues), comm(queues, MM, MM * KB, MIRROR_ROWS, EpP2pMode::On, false) {
        for (int i = 0; i < 3; ++i) {
            auto& q = *qs[size_t(3 + i)];
            r[size_t(i)] = {&q, pool.get<hf>(q, size_t(MAX_ROWS) * RH + GUARD), pool.get<float>(q, size_t(MM) * IQ + GUARD),
                            pool.get<float>(q, size_t(MM) * IW + GUARD), pool.get<float>(q, SEL),
                            pool.get<int32_t>(q, size_t(MM) * KB + GUARD), pool.get<int32_t>(q, size_t(MM) * KR + GUARD),
                            pool.get<int32_t>(q, SEL)};
        }
    }
    void wait() { for (auto* q : qs) q->wait_and_throw(); }
    int scatter(int off, int rows, Split c, int M) {
        return comm.scatter_source20_idx(r[0].rows, r[1].rows, r[2].rows, off, rows, r[0].iq, r[1].iq, r[2].iq, IQ, r[0].iw,
                                         r[1].iw, r[2].iw, IW, c.m1, c.m2, M);
    }
    void gather(int ph, Split c, int M, int kb = KB, int kr = KR) {
        comm.allgather_source20_idx(ph, r[0].cand, r[1].cand, r[2].cand, kb, r[0].topk, r[1].topk, r[2].topk, kr, c.m1, c.m2, M);
    }
};

// ---- canary over [streams, rows) of both phases, all ranks ----------------------------------------------------------------
// direct_handoff_streams is the public view of a rank's exported streams slot. The regions behind it, up to the mirror rows,
// are streams, pre, norm x, hits and gather, each rounded to 256 bytes (Dsv41Ep6Comm::layout).
struct Canary {
    Fix& f;
    std::array<std::array<uint32_t*, 2>, 6> at{};
    size_t words = 0;
    explicit Canary(Fix& fix) : f(fix) {
        const auto al = [](size_t v) { return (v + 255) & ~size_t(255); };
        const size_t row = size_t(MM) * dsv41_ep::kEmbd * 4;
        words = (al(row * 4) + al(size_t(MM) * 16) + al(row) + 2 * al(row * 6)) / 4;
        for (int pass = 0; pass < 2; ++pass) {
            for (int s = 0; s < 6; ++s)
                at[size_t(s)][size_t(pass)] = reinterpret_cast<uint32_t*>(f.comm.direct_handoff_streams(s, (s + 1) % 6, MM));
            // One mirrored row moves the communicator to its other phase.
            f.comm.mirror_source20_rows(f.r[0].rows, f.r[1].rows, f.r[2].rows, 0, 1, nullptr, nullptr, nullptr, 0);
        }
        for (int s = 0; s < 6; ++s) {
            if (!at[size_t(s)][0] || !at[size_t(s)][1] || at[size_t(s)][0] == at[size_t(s)][1])
                throw std::runtime_error("canary: unavailable handoff stream regions (requires direct handoff)");
            for (auto* p : at[size_t(s)]) f.qs[size_t(s)]->memset(p, 0x5a, words * 4);
        }
        check(true, "canary: two phases");
        f.wait();
    }
    bool intact() {
        uint64_t bad = 0;
        for (int s = 0; s < 6; ++s)
            for (auto* p : at[size_t(s)]) {
                auto& q = *f.qs[size_t(s)];
                uint32_t* sum = sycl::malloc_device<uint32_t>(1, q);
                if (!sum) throw std::bad_alloc();
                q.memset(sum, 0, 4);
                q.parallel_for(sycl::range<1>(words), [=](sycl::id<1> i) {
                    if (p[i] != 0x5a5a5a5au)
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*sum).fetch_add(1u);
                });
                q.wait_and_throw();
                bad += rd(q, sum, 1)[0];
                sycl::free(sum, q);
            }
        return !bad;
    }
};

// ---- 1. transport and accounting --------------------------------------------------------------------------------------------
void transport(Fix& f) {
    Canary canary(f);
    uint32_t seed = 1;
    const auto pattern = [&seed](size_t n) {
        std::vector<int32_t> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = int32_t(mix(uint32_t(i) * 31u ^ seed) & 0x7fffffffu);
        ++seed;
        return h;
    };
    struct Case { int M, rows, off, kb, kr; };
    for (const Case c : {Case{288, 0, 100, KB, KR}, {512, 0, 0, KB, KR}, {288, 512, 77, KB, KR}, {512, 512, 1000, KB, KR},
                         {511, 511, 3, KB, KR}, {288, MIRROR_ROWS, 5, KB, KR}, {3, 1, 0, 1, 1}, {4, 2, 9, 7, 5}}) {
        const std::string tag = "transport M=" + std::to_string(c.M) + " rows=" + std::to_string(c.rows);
        const Split sp = split(c.M);
        const std::array<int, 4> cut{0, sp.m1, sp.m2, c.M};
        const size_t rw = size_t(3000) * RH / 2, qn = size_t(MM) * IQ + GUARD, wn = size_t(MM) * IW + GUARD;
        const size_t cn = size_t(MM) * KB + GUARD, kn = size_t(MM) * KR + GUARD;
        const auto src_rows = pattern(rw), src_iq = pattern(qn), src_iw = pattern(wn), cands = pattern(size_t(c.M) * c.kb),
                   topks = pattern(size_t(c.M) * c.kr);
        for (int i = 0; i < 3; ++i) {
            auto& r = f.r[size_t(i)];
            r.q->memset(r.rows, 0xff, rw * 4);
            r.q->memset(r.iq, 0xff, qn * 4);
            r.q->memset(r.iw, 0xff, wn * 4);
            r.q->memset(r.cand, 0xff, cn * 4);
            r.q->memset(r.topk, 0xff, kn * 4).wait_and_throw();
            // Each rank's own rows: candidates in place, top-k in place on rank 3 and from the start on ranks 4 and 5.
            // Wait each pageable upload individually (NEO 26.44 rule).
            const size_t a = size_t(cut[size_t(i)]), n = size_t(cut[size_t(i) + 1]) - a;
            r.q->memcpy(r.cand + a * c.kb, cands.data() + a * c.kb, n * c.kb * 4).wait_and_throw();
            r.q->memcpy(r.topk, topks.data() + a * c.kr, n * c.kr * 4).wait_and_throw();
        }
        up(*f.r[0].q, reinterpret_cast<int32_t*>(f.r[0].rows), src_rows);
        up(*f.r[0].q, reinterpret_cast<int32_t*>(f.r[0].iq), src_iq);
        up(*f.r[0].q, reinterpret_cast<int32_t*>(f.r[0].iw), src_iw);

        const auto before = f.comm.stats(Dsv41Ep6Comm::kMirror);
        const int ph = f.scatter(c.off, c.rows, sp, c.M);
        const auto mid = f.comm.stats(Dsv41Ep6Comm::kMirror);
        check((ph == 0 || ph == 1) && mid.calls == before.calls && mid.bytes == before.bytes, tag + ": scatter accounts nothing");
        for (int i = 1; i < 3; ++i) {
            auto& r = f.r[size_t(i)];
            r.q->wait_and_throw();  // drain scatter pulls before pageable D2H readback
            const size_t a = size_t(cut[size_t(i)]), n = size_t(cut[size_t(i) + 1]) - a;
            const auto g = rd(*r.q, reinterpret_cast<int32_t*>(r.rows), rw);
            const size_t lo = size_t(c.off) * RH / 2, nr = size_t(c.rows) * RH / 2;
            check(all_ff(g.data(), lo) && eq(g.data() + lo, src_rows.data() + lo, nr) && all_ff(g.data() + lo + nr, rw - lo - nr),
                  tag + ": mirror rows");
            const auto x = rd(*r.q, reinterpret_cast<int32_t*>(r.iq), qn), w = rd(*r.q, reinterpret_cast<int32_t*>(r.iw), wn);
            check(eq(x.data(), src_iq.data() + a * IQ, n * IQ) && all_ff(x.data() + n * IQ, qn - n * IQ), tag + ": iq");
            check(eq(w.data(), src_iw.data() + a * IW, n * IW) && all_ff(w.data() + n * IW, wn - n * IW), tag + ": iw");
        }
        f.gather(ph, sp, c.M, c.kb, c.kr);
        const auto after = f.comm.stats(Dsv41Ep6Comm::kMirror);
        const size_t tail = size_t(c.M - sp.m1);
        const size_t want = 2 * size_t(c.rows) * RH * 2 + tail * (IQ + IW) * 4 + 2 * size_t(c.M) * c.kb * 4 + tail * c.kr * 4;
        check(after.calls == before.calls + 1 && after.bytes == before.bytes + want, tag + ": kMirror accounting");
        for (int i = 0; i < 3; ++i) {
            const auto g = rd(*f.r[size_t(i)].q, f.r[size_t(i)].cand, cn);
            check(eq(g.data(), cands.data(), cands.size()) && all_ff(g.data() + cands.size(), cn - cands.size()), tag + ": cand");
        }
        const auto k = rd(*f.r[0].q, f.r[0].topk, kn);
        check(eq(k.data(), topks.data(), topks.size()) && all_ff(k.data() + topks.size(), kn - topks.size()), tag + ": topk");
    }
    check(canary.intact(), "canary: streams, pre, norm x, hits and gather of both phases untouched on all ranks");
    f.qs[4]->memset(canary.at[4][1] + canary.words - 1, 0, 1).wait_and_throw();
    check(!canary.intact(), "canary: control sees one changed byte");
}

// ---- 2. rejections ----------------------------------------------------------------------------------------------------------
void reject(Fix& f) {
    const auto throws = [&](const std::string& what, const std::function<void()>& fn) {
        bool ok = false;
        try { fn(); } catch (const std::invalid_argument&) { ok = true; } catch (...) {}
        check(ok, "reject " + what);
    };
    struct S {
        const hf* r3; hf *r4, *r5; int off, rows;
        const float* q3; float *q4, *q5; int iq;
        const float* w3; float *w4, *w5; int iw, m1, m2, M;
    };
    const S good{f.r[0].rows, f.r[1].rows, f.r[2].rows, 0, 16, f.r[0].iq, f.r[1].iq, f.r[2].iq, IQ,
                 f.r[0].iw, f.r[1].iw, f.r[2].iw, IW, 96, 192, 288};
    const auto run = [&](Dsv41Ep6Comm& c, const S& s) {
        return c.scatter_source20_idx(s.r3, s.r4, s.r5, s.off, s.rows, s.q3, s.q4, s.q5, s.iq, s.w3, s.w4, s.w5, s.iw, s.m1, s.m2, s.M);
    };
    const auto bad = [&](const std::string& what, const std::function<void(S&)>& edit) {
        S s = good;
        edit(s);
        throws("scatter " + what, [&] { (void)run(f.comm, s); });
    };
    const auto before = f.comm.stats(Dsv41Ep6Comm::kMirror);
    bad("M=2", [](S& s) { s.m1 = 1; s.m2 = 1; s.M = 2; });
    bad("M>max", [](S& s) { s.M = MM + 1; });
    bad("m1=0", [](S& s) { s.m1 = 0; });
    bad("m1=m2", [](S& s) { s.m1 = s.m2; });
    bad("m1>m2", [](S& s) { s.m1 = s.m2 + 1; });
    bad("m2=M", [](S& s) { s.m2 = s.M; });
    bad("row_offset<0", [](S& s) { s.off = -1; });
    bad("rows<0", [](S& s) { s.rows = -1; });
    bad("rows>mirror_rows", [](S& s) { s.rows = MIRROR_ROWS + 1; });
    bad("iq_dim=0", [](S& s) { s.iq = 0; });
    bad("iw_dim<0", [](S& s) { s.iw = -1; });
    bad("iq over the region", [](S& s) { s.iq = INT32_MAX; });
    bad("iq + iw over the region", [](S& s) { s.iq = 5120 * MM / 192; s.iw = 1; });
    bad("null rows", [](S& s) { s.r3 = nullptr; });
    bad("null rows4", [](S& s) { s.r4 = nullptr; });
    bad("null rows5", [](S& s) { s.r5 = nullptr; });
    bad("null iq3", [](S& s) { s.q3 = nullptr; });
    bad("null iq4", [](S& s) { s.q4 = nullptr; });
    bad("null iq5", [](S& s) { s.q5 = nullptr; });
    bad("null iw3", [](S& s) { s.w3 = nullptr; });
    bad("null iw4", [](S& s) { s.w4 = nullptr; });
    bad("null iw5", [](S& s) { s.w5 = nullptr; });
    bad("rows3 = rows4", [](S& s) { s.r4 = const_cast<hf*>(s.r3); });
    bad("rows3 = rows5", [](S& s) { s.r5 = const_cast<hf*>(s.r3) + 15 * RH; });
    bad("rows4 = rows5", [](S& s) { s.r5 = s.r4 + RH; });
    bad("iq3 = iq4", [](S& s) { s.q4 = const_cast<float*>(s.q3) + size_t(96) * IQ; });
    bad("iq3 base = iq4", [](S& s) { s.q4 = const_cast<float*>(s.q3); });
    bad("iq3 = iq5", [](S& s) { s.q5 = const_cast<float*>(s.q3) + size_t(288) * IQ - 1; });
    bad("iq4 = iq5", [](S& s) { s.q5 = s.q4 + 1; });
    bad("iw3 = iw4", [](S& s) { s.w4 = const_cast<float*>(s.w3) + size_t(96) * IW; });
    bad("iw3 base = iw4", [](S& s) { s.w4 = const_cast<float*>(s.w3); });
    bad("iw4 = iw5", [](S& s) { s.w5 = s.w4; });
    bad("iq4 = iw4", [](S& s) { s.w4 = s.q4 + 8; });

    struct G {
        int ph; int32_t *c3, *c4, *c5; int kb; int32_t* k3; const int32_t *k4, *k5; int kr, m1, m2, M;
    };
    const auto gather = [&](const G& g) {
        f.comm.allgather_source20_idx(g.ph, g.c3, g.c4, g.c5, g.kb, g.k3, g.k4, g.k5, g.kr, g.m1, g.m2, g.M);
    };
    G ok{0, f.r[0].cand, f.r[1].cand, f.r[2].cand, KB, f.r[0].topk, f.r[1].topk, f.r[2].topk, KR, 96, 192, 288};
    for (int ph : {0, 1}) throws("allgather without scatter", [&] { G g = ok; g.ph = ph; gather(g); });
    ok.ph = run(f.comm, good);
    const auto gbad = [&](const std::string& what, const std::function<void(G&)>& edit) {
        G g = ok;
        edit(g);
        throws("allgather " + what, [&] { gather(g); });
    };
    gbad("ph=-1", [](G& g) { g.ph = -1; });
    gbad("ph=2", [](G& g) { g.ph = 2; });
    gbad("other phase", [](G& g) { g.ph ^= 1; });
    gbad("split mismatch", [](G& g) { g.m1 = 95; });
    gbad("M=2", [](G& g) { g.m1 = 1; g.m2 = 1; g.M = 2; });
    gbad("M>max", [](G& g) { g.M = MM + 1; });
    gbad("m1=0", [](G& g) { g.m1 = 0; });
    gbad("m1>=m2", [](G& g) { g.m1 = g.m2; });
    gbad("m2=M", [](G& g) { g.m2 = g.M; });
    gbad("kb=0", [](G& g) { g.kb = 0; });
    gbad("kr<0", [](G& g) { g.kr = -1; });
    gbad("kb over the region", [](G& g) { g.kb = INT32_MAX; });
    gbad("kr over the region", [](G& g) { g.kr = INT32_MAX; });
    gbad("null cand3", [](G& g) { g.c3 = nullptr; });
    gbad("null cand4", [](G& g) { g.c4 = nullptr; });
    gbad("null cand5", [](G& g) { g.c5 = nullptr; });
    gbad("null topk3", [](G& g) { g.k3 = nullptr; });
    gbad("null topk4", [](G& g) { g.k4 = nullptr; });
    gbad("null topk5", [](G& g) { g.k5 = nullptr; });
    gbad("cand3 = cand4", [](G& g) { g.c4 = g.c3 + size_t(288) * KB - 1; });
    gbad("cand3 = cand5", [](G& g) { g.c5 = g.c3; });
    gbad("cand4 = cand5", [](G& g) { g.c5 = g.c4 + 1; });
    gbad("topk4 = topk3", [](G& g) { g.k4 = g.k3 + size_t(96) * KR; });
    gbad("topk5 = topk3", [](G& g) { g.k5 = g.k3 + size_t(287) * KR; });
    gbad("topk3 = cand3", [](G& g) { g.k3 = g.c3 + KB; });
    gbad("topk4 = cand4", [](G& g) { g.k4 = g.c4 + KB; });
    gbad("topk5 = cand5", [](G& g) { g.k5 = g.c5 + KB; });
    auto now = f.comm.stats(Dsv41Ep6Comm::kMirror);
    check(now.calls == before.calls && now.bytes == before.bytes, "reject: no rejected call was accounted");
    gather(ok);
    check(f.comm.stats(Dsv41Ep6Comm::kMirror).calls == before.calls + 1, "reject: the pending scatter survived the rejections");
    throws("allgather twice", [&] { gather(ok); });
    (void)run(f.comm, good);         // abandoned: its caller threw
    ok.ph = run(f.comm, good);
    gather(ok);
    check(f.comm.stats(Dsv41Ep6Comm::kMirror).calls == before.calls + 2, "an abandoned scatter does not block the next one");

    Dsv41Ep6Comm staged(f.qs, 16, 16 * 8, 16, EpP2pMode::Off, false);
    check(f.comm.can_dist_idx20() && !staged.can_dist_idx20(), "can_dist_idx20 needs the P2P edges");
    check(f.comm.max_M() == MM && f.comm.mirror_chunk_rows() == MIRROR_ROWS, "max_M / mirror_chunk_rows");
    throws("scatter on staged edges", [&] { S s = good; s.m1 = 1; s.m2 = 2; s.M = 3; s.rows = 0; (void)run(staged, s); });
}

// ---- 3. selection -----------------------------------------------------------------------------------------------------------
void select(Fix& f) {
    auto& q3 = *f.r[0].q;
    int32_t* mono_cand = f.pool.get<int32_t>(q3, size_t(MM) * KB + GUARD);
    int32_t* mono_topk = f.pool.get<int32_t>(q3, size_t(MM) * KR + GUARD);
    const auto pick = [](Rank& r, bool balanced, const float* iq, const float* iw, int pos0, int M, int32_t* cand, int32_t* topk,
                         int& kb, int& kr) {   // the graph's arguments
        dsv41_attn::select_lightning_topk(*r.q, r.rows, iq, iw, pos0, M, 1, true, nullptr, 0, cand, kb, topk, kr, r.scores, SEL,
                                          r.ids, SEL, KR, dsv41_attn::kCandBlockSize, KB, true, balanced, 7u, true, true);
    };
    size_t values = 0, diff_bits = 0;
    int64_t masked_rows = 0;
    for (const bool ties : {false, true}) {
        // Ties: only 61 distinct keys, so most scores of a query are equal and the smaller ID has to win on every rank.
        for (auto& r : f.r)
            r.q->parallel_for(sycl::range<1>(size_t(MAX_ROWS) * RH), [p = r.rows, ties](sycl::id<1> i) {
                const uint32_t row = uint32_t(i / RH), d = uint32_t(i % RH);
                p[i] = hf(uni((ties ? row % 61u : row) * RH + d, 5) * 1.7f);
            });
        q3.parallel_for(sycl::range<1>(size_t(MM) * IQ), [p = f.r[0].iq](sycl::id<1> i) { p[i] = uni(uint32_t(i), 2) * 1.7f; });
        q3.parallel_for(sycl::range<1>(size_t(MM) * IW), [p = f.r[0].iw](sycl::id<1> i) { p[i] = uni(uint32_t(i), 3) * .02f; });
        f.wait();
        for (const bool balanced : {true, false})
            for (int pos0 : {16300, 16384, 32256})
                for (int M : {288, 511, 512}) {
                    const std::string tag = std::string("select ") + (balanced ? "balanced" : "lossless") + (ties ? " ties" : "") +
                                            " pos0=" + std::to_string(pos0) + " M=" + std::to_string(M);
                    const Split sp = split(M);
                    const std::array<int, 4> cut{0, sp.m1, sp.m2, M};
                    const size_t cn = size_t(M) * KB, kn = size_t(M) * KR;
                    for (auto& r : f.r) {
                        r.q->memset(r.cand, 0xff, (size_t(MM) * KB + GUARD) * 4);
                        r.q->memset(r.topk, 0xff, (size_t(MM) * KR + GUARD) * 4);
                        // The mirrors hold rows [0, pos0); the chunk's own rows have to arrive with the scatter.
                        if (&r != &f.r[0]) r.q->memset(r.rows + size_t(pos0) * RH, 0xff, size_t(M) * RH * 2);
                    }
                    q3.memset(mono_cand, 0xff, (size_t(MM) * KB + GUARD) * 4);
                    q3.memset(mono_topk, 0xff, (size_t(MM) * KR + GUARD) * 4);
                    f.wait();
                    int kb = 0, kr = 0;
                    pick(f.r[0], balanced, f.r[0].iq, f.r[0].iw, pos0, M, mono_cand, mono_topk, kb, kr);
                    q3.wait_and_throw();
                    check(kb == KB && kr == KR, tag + ": widths");
                    const auto wc = rd(q3, mono_cand, cn + GUARD);
                    const auto wk = rd(q3, mono_topk, kn + GUARD);
                    for (int i = 0; i < KB; ++i) {
                        const int32_t id = wc[size_t(i)];
                        if (id >= 0 && id > pos0 / dsv41_attn::kCandBlockSize) ++masked_rows;
                    }
                    if (pos0 == 16300 && M == 512) {
                        // Independent check: query 0 sees blocks 0..2037 (16301 / 8 ceil = 2038), so masked tail is 2038..2047.
                        std::vector<int32_t> tail;
                        for (int i = 0; i < KB; ++i) {
                            const int32_t id = wc[size_t(i)];
                            if (id > pos0 / dsv41_attn::kCandBlockSize) tail.push_back(id);
                        }
                        std::sort(tail.begin(), tail.end());
                        const std::vector<int32_t> want_tail{2038, 2039, 2040, 2041, 2042, 2043, 2044, 2045, 2046, 2047};
                        check(tail == want_tail, tag + ": pos0=16300 row-0 masked tail == 2038..2047");
                    }

                    const auto dist = [&](const std::function<void()>& between) {
                        const int ph = f.scatter(pos0, M, sp, M);
                        between();
                        for (int i = 0; i < 3; ++i) {
                            auto& r = f.r[size_t(i)];
                            int b = 0, k = 0;
                            pick(r, balanced, r.iq, r.iw, pos0 + cut[size_t(i)], cut[size_t(i) + 1] - cut[size_t(i)],
                                 r.cand + size_t(cut[size_t(i)]) * KB, r.topk, b, k);
                            check(b == kb && k == kr, tag + ": split widths");
                        }
                        f.gather(ph, sp, M);
                    };
                    dist([] {});
                    const auto count = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
                        size_t n = 0;
                        for (size_t i = 0; i < a.size(); ++i)
                            n += size_t(__builtin_popcount(sycl::bit_cast<uint32_t>(a[i]) ^ sycl::bit_cast<uint32_t>(b[i])));
                        values += a.size();
                        return n;
                    };
                    size_t d = count(wk, rd(q3, f.r[0].topk, kn + GUARD));
                    for (auto& r : f.r) d += count(wc, rd(*r.q, r.cand, cn + GUARD));
                    diff_bits += d;
                    check(!d, tag + ": diff_bits=" + std::to_string(d));
                    check(!ties || std::all_of(wk.begin(), wk.begin() + std::ptrdiff_t(kn), [&](int32_t v) { return v >= 0 && v < pos0 + M; }),
                          tag + ": row IDs in range");
                    if (pos0 != 32256 || M != 512) continue;
                    // Control: zero every key on rank 4's mirror. Its third, and only its third, must change.
                    auto& r4 = f.r[1];
                    dist([&] { r4.q->memset(r4.rows, 0, size_t(pos0) * RH * 2); });
                    const auto gk = rd(q3, f.r[0].topk, kn);
                    const size_t a = size_t(sp.m1) * KR, b = size_t(sp.m2) * KR;
                    check(eq(gk.data(), wk.data(), a) && !eq(gk.data() + a, wk.data() + a, b - a) && eq(gk.data() + b, wk.data() + b, kn - b),
                          tag + ": control, rank 4 alone reads other keys");
                    r4.q->memcpy(r4.rows, f.r[0].rows, size_t(MAX_ROWS) * RH * 2).wait_and_throw();
                }
    }
    check(masked_rows > 0, "select: pos0=16300 kept blocks that its first row cannot see");
    std::printf("select: values=%zu diff_bits=%zu masked_blocks_kept=%lld\n", values, diff_bits, (long long)masked_rows);
}
}  // namespace

int main() {
    try {
        const std::vector<sycl::device> gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.empty()) throw std::runtime_error("no GPU device found");
        const sycl::device dev = gpus[0];
        const sycl::context ctx{dev};
        std::array<sycl::queue, 6> store{
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}},
            sycl::queue{ctx, dev, sycl::property::queue::in_order{}}};
        std::array<sycl::queue*, 6> qs{};
        for (size_t i = 0; i < 6; ++i) qs[i] = &store[i];
        std::printf("device=%s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(),
                    dsv41_ep::ep_device_pci_bdf(dev).c_str());
        Fix f(qs);
        const auto stage = [](const char* name, const std::function<void()>& fn) {
            const int c0 = cases, f0 = fails;
            fn();
            std::printf("%s: %d/%d\n", name, cases - c0 - (fails - f0), cases - c0);
            std::fflush(stdout);
        };
        stage("transport", [&] { transport(f); });
        stage("reject", [&] { reject(f); });
        stage("select", [&] { select(f); });
        f.wait();
    } catch (const std::exception& e) {
        ++fails;
        std::printf("FAIL exception: %s\n", e.what());
    }
    std::printf("%s %d/%d\n", fails ? "W30B_DIST_IDX20_FAIL" : "W30B_DIST_IDX20_PASS", cases - fails, cases);
    return fails != 0;
}
#endif
