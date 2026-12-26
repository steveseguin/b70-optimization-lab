// Wave-30D DICE (#586), Card 4 only: tp_head::launch with Args::dice on six ranks against markov_dice_cpu, bit for bit
// over {tok, conf, alt[4], alt_prob[4], child[2], child_conf[2]}, canary bytes included.
//
//   leaf     MarkovShard<WriteCol = false> gives the chunk winners of <true> and stores no column
//   dice     prepared base logits: random, cross-rank ties, NaN, +Inf, -Inf, fully masked, M = 1..5, dice on and off
//   timeout  a silent peer gives kTpHeadTimeout, and the next block is right again
//   tree     build_dspark_dice_tree on the host: fixed cases, then random ones against its contract
//   latency  the kernels one child adds, w2 cold in L2, from the device's own timestamps
//
// The host oracle takes exp() from the card: the host library rounds differently. Six queues on one card cannot wait for
// each other on the card, so the link drains the writers from the host: same kernels, but no statement about the cards'
// own waiting. The latency is therefore the sum of one rank's kernels, without a P2P hop.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::printf("W30D_DSV41_DICE_SKIPPED (B70_XE_LPG or host-only)\n");
    return 0;
}
#else
#include "deepseek41_dspark_core.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace dk = b70::dsv41_dspark;
namespace tp = dk::tp_head;
constexpr int V = dk::kVocab, K = dk::kHidden, MM = dk::kBlockSize, P = dk::kTpHeadPeers;
constexpr int PV = dk::kTpHeadPeerVocab, OV = dk::kTpHeadOwnerVocab, OB = dk::kTpHeadOwnerBase, R1 = dk::kMarkovRank;
constexpr float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();

int fails = 0, cases = 0;
uint64_t diff_bits = 0;
void check(bool ok, const std::string& what) {
    ++cases;
    if (!ok && ++fails <= 40) std::printf("FAIL %s\n", what.c_str());
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
float uni(uint32_t i, uint32_t seed) {   // triangular in (-1, 1)
    const uint32_t r = mix(i * 0x9E3779B9u ^ seed);
    return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
}
uint16_t bf16(float f) { return uint16_t(std::bit_cast<uint32_t>(f) >> 16); }
template <class T> void up(sycl::queue& q, T* p, const T* h, size_t n) { q.memcpy(p, h, n * sizeof(T)).wait_and_throw(); }
template <class T> std::vector<T> rd(sycl::queue& q, const T* p, size_t n) {
    q.wait_and_throw();
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
    return h;
}
template <class T> uint64_t bits(const T& u, const T& v) {
    uint64_t n = 0;
    const auto *a = reinterpret_cast<const uint8_t*>(&u), *b = reinterpret_cast<const uint8_t*>(&v);
    for (size_t i = 0; i < sizeof(T); ++i) n += uint64_t(std::popcount(unsigned(a[i] ^ b[i])));
    return n;
}

struct Out {
    int32_t tok[MM + 1];
    float conf[MM];
    int32_t alt[dk::kDiceAltDepths];
    float prob[dk::kDiceAltDepths];
    int32_t child[dk::kDiceChildren];
    float cconf[dk::kDiceChildren];
};
struct ExpKernel : tp::Properties {
    float* x;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) x[i] = sycl::exp(x[i]);
    }
};
struct ColdRead : tp::Properties {   // reads everything, writes nothing (no dirty lines to bill to the next kernel)
    const uint32_t* x;
    uint32_t* sink;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        uint32_t s = 0;
        for (size_t i = it.get_global_linear_id() * 16; i < n; i += it.get_global_range(0) * 16) s += x[i];
        if (s == 0xFFFFFFFFu) *sink = s;
    }
};
struct Data {
    std::vector<uint16_t> w1, w2;
    std::vector<float> hc, cp, base;
    // Tied rows have w2 = 0, so they keep their base logit after any previous token.
    std::vector<int> tie{7, PV - 1, PV, 2 * PV + 5, 3 * PV + 1023, 4 * PV + 1024, OB - 1, OB, OB + 3, V - 257, V - 1};
    Data() : w1(size_t(V) * R1), w2(size_t(V) * R1), hc(size_t(MM) * K), cp(size_t(K + R1)), base(size_t(MM) * V) {
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = bf16(uni(uint32_t(i), 1)), w2[i] = bf16(uni(uint32_t(i), 2) * 0.3f);
        for (size_t i = 0; i < hc.size(); ++i) hc[i] = uni(uint32_t(i), 4);
        for (size_t i = 0; i < cp.size(); ++i) cp[i] = uni(uint32_t(i), 5) * 0.05f;
        for (size_t i = 0; i < base.size(); ++i) base[i] = uni(uint32_t(i), 9) * 4.f;
        for (int r : tie) std::fill_n(w2.begin() + ptrdiff_t(size_t(r) * R1), R1, uint16_t(0));
    }
};

struct Bench {
    const Data& t;
    std::vector<sycl::queue> qs;
    std::vector<std::pair<int, void*>> mem;
    std::optional<tp::Link> link;
    tp::Args a;
    Out* out = nullptr;
    float *hc = nullptr, *cp = nullptr, *ex = nullptr;

    template <class T> T* get(int r, size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, qs[size_t(r)]);
        if (!p) throw std::bad_alloc();
        mem.emplace_back(r, p);
        return p;
    }
    Bench(const sycl::device& d, bool ipc, const Data& data) : t(data) {
        const sycl::context shared(d);
        for (int r = 0; r <= P; ++r)
            qs.emplace_back(ipc ? sycl::context(d) : shared, d, sycl::property::queue::in_order{});
        std::array<sycl::queue*, P + 1> qp{};
        for (int r = 0; r <= P; ++r) qp[size_t(r)] = &qs[size_t(r)];
        link.emplace(qp, true);
        check(link->ok() && link->host_sync() && link->ipc() == ipc, "link: " + link->why());
        if (!link->ok()) throw std::runtime_error("no link: " + link->why());
        auto& q = qs[P];
        auto *w1 = get<uint16_t>(P, t.w1.size()), *w2 = get<uint16_t>(P, size_t(OV) * R1);
        up(q, w1, t.w1.data(), t.w1.size());
        up(q, w2, &t.w2[size_t(OB) * R1], size_t(OV) * R1);
        up(q, hc = get<float>(P, t.hc.size()), t.hc.data(), t.hc.size());
        up(q, cp = get<float>(P, t.cp.size()), t.cp.data(), t.cp.size());
        out = get<Out>(P, 1);
        ex = get<float>(P, V);
        a.w1 = w1;
        a.w2 = w2;
        a.base = get<float>(P, size_t(MM) * OV);
        a.col = get<float>(P, size_t(MM) * OV);
        a.pv = get<float>(P, dk::kTpHeadOwnerChunks);
        a.ps = get<float>(P, dk::kTpHeadOwnerChunks);
        a.pi = get<int32_t>(P, dk::kTpHeadOwnerChunks);
        for (int r = 0; r < P; ++r) {
            auto& p = a.peer[size_t(r)];
            auto* pw = get<uint16_t>(r, size_t(PV) * R1);
            up(qs[size_t(r)], pw, &t.w2[size_t(r) * PV * R1], size_t(PV) * R1);
            p.w2 = pw;
            p.head_in = get<float>(r, size_t(MM) * K);
            p.base = get<float>(r, size_t(MM) * PV);
            p.col = get<float>(r, size_t(MM) * PV);
            p.pv = get<float>(r, dk::kTpHeadPeerChunks);
            p.ps = get<float>(r, dk::kTpHeadPeerChunks);
            p.pi = get<int32_t>(r, dk::kTpHeadPeerChunks);
            p.msg = get<tp::Msg>(r, size_t(tp::kMsgSlots));
        }
        q.fill(link->head_in(), 0.0f, size_t(MM) * K).wait_and_throw();
    }
    ~Bench() {
        link.reset();
        for (auto& [r, p] : mem) sycl::free(p, qs[size_t(r)]);
    }

    Out card(int M, int anchor, bool conf, bool dice, const std::vector<float>& base) {
        auto& q = qs[P];
        q.memset(out, 0xA5, sizeof(Out)).wait_and_throw();
        a.M = M;
        a.anchor = anchor;
        a.tok = out->tok;
        a.hc_out = conf ? hc : nullptr;
        a.conf_proj = conf ? cp : nullptr;
        a.conf = conf ? out->conf : nullptr;
        a.alt_tok = out->alt;
        a.alt_prob = out->prob;
        a.dice = dice;
        a.child_tok = dice ? out->child : nullptr;
        a.child_conf = dice && conf ? out->cconf : nullptr;
        tp::launch(*link, a, [&](int r, sycl::queue& qr, const float*, float* y, int rows) {
            for (int i = 0; i < M; ++i) up(qr, y + size_t(i) * rows, &base[size_t(i) * V + size_t(r) * PV], size_t(rows));
        });
        link->drain();
        return rd(q, out, 1)[0];
    }
    Out host(int M, int anchor, bool conf, bool dice, const std::vector<float>& base) {
        auto& q = qs[P];
        std::vector<float> col(size_t(M) * V);
        Out d;
        std::memset(&d, 0xA5, sizeof(d));
        dk::markov_dice_cpu(anchor, M, V, K, base.data(), conf ? t.hc.data() : nullptr, t.w1.data(), t.w2.data(),
                            conf ? t.cp.data() : nullptr, col.data(), d.conf, d.tok + 1, d.alt, d.prob, d.child, d.cconf,
                            [&](float* x, size_t n) {
                                up(q, ex, x, n);
                                q.parallel_for(sycl::nd_range<1>{(n + 127) / 128 * 128, 128}, ExpKernel{{}, ex, n}).wait_and_throw();
                                q.memcpy(x, ex, n * sizeof(float)).wait_and_throw();
                            });
        d.tok[0] = anchor;
        if (!dice) {   // Wave-30C: two siblings, nothing else touched
            Out e;
            std::memset(&e, 0xA5, sizeof(e));
            for (int i = dk::kTreeBranchDepths; i < dk::kDiceAltDepths; ++i) d.alt[i] = e.alt[i], d.prob[i] = e.prob[i];
            std::memcpy(d.child, e.child, sizeof(d.child));
            std::memcpy(d.cconf, e.cconf, sizeof(d.cconf));
        }
        return d;
    }
    Out same(const std::string& what, int M, int anchor, bool conf, bool dice, const std::vector<float>& base) {
        const Out h = host(M, anchor, conf, dice, base), c = card(M, anchor, conf, dice, base);
        const uint64_t n = bits(h, c);
        diff_bits += n;
        check(n == 0, what + " M=" + std::to_string(M) + " conf=" + std::to_string(conf) + " dice=" + std::to_string(dice) +
              " bits=" + std::to_string(n) + " alt0 " + std::to_string(h.alt[0]) + " / " + std::to_string(c.alt[0]) +
              " child0 " + std::to_string(h.child[0]) + " / " + std::to_string(c.child[0]));
        return c;
    }

    void dice() {
        for (int M = 1; M <= MM; ++M)
            for (bool conf : {true, false})
                for (bool on : {true, false}) {
                    const Out o = same("random", M, 977 * M + 3, conf, on, t.base);
                    if (!on) continue;
                    for (int d = 0; d < std::min(M, dk::kDiceAltDepths); ++d)
                        check(o.alt[d] >= 0 && o.alt[d] != o.tok[d + 1] && o.prob[d] > 0.f && o.prob[d] <= 0.5f, "live sibling");
                    for (int d = 0; d < std::min(M - 1, dk::kDiceChildren); ++d)
                        check(o.child[d] >= 0 && (!conf || (o.cconf[d] > 0.f && o.cconf[d] < 1.f)), "live child");
                }
        // The best tied over ranks lo..hi: highest row, then the next one down, in the chain and in the children.
        for (size_t lo = 0; lo + 1 < t.tie.size(); lo += 2)
            for (size_t hi : {lo + 1, t.tie.size() - 1}) {
                auto b = t.base;
                for (int i = 0; i < MM; ++i)
                    for (size_t j = lo; j <= hi; ++j) b[size_t(i) * V + size_t(t.tie[j])] = 60.f;
                const Out o = same("tie", MM, 5, true, true, b);
                for (int d = 0; d < dk::kDiceAltDepths; ++d) check(o.alt[d] == t.tie[hi - 1], "tied sibling");
                for (int d = 0; d < dk::kDiceChildren; ++d) check(o.child[d] == t.tie[hi], "tied child");
            }
        for (float bad : {kNan, kInf, -kInf})
            for (int row : {3, 2 * PV + 77, V - 1})
                for (int step : {0, 1, 2, 3}) {
                    auto b = t.base;
                    b[size_t(step) * V + size_t(row)] = bad;
                    const Out o = same("nonfinite step " + std::to_string(step), MM, 5, true, true, b);
                    if (bad == -kInf) continue;
                    check(o.tok[step + 1] < 0 && o.alt[step] < 0, "poison: no draft, no sibling");
                    for (int d = 0; d < dk::kDiceChildren; ++d)
                        check((o.child[d] < 0) == (step <= d + 1), "poison: child of row " + std::to_string(d));
                }
        // Row 1 masked down to one token: draft without a sibling, child still there. Then everything masked.
        auto b = t.base;
        std::fill_n(b.begin() + V, V, -kInf);
        b[size_t(V) + PV + 11] = 1.f;
        const Out o = same("one token", MM, 5, true, true, b);
        check(o.tok[2] == PV + 11 && o.alt[1] < 0 && o.prob[1] == 0.f && o.child[0] == PV + 11 && o.child[1] < 0, "one token");
        same("all masked", MM, 5, true, true, std::vector<float>(b.size(), -kInf));

        const uint32_t one = 1, zero = 0, keep = a.poll_limit;
        // Seed alt with >= kVocab (kVocab) before silent-peer timeout so AltReduce/ConfHead OOB bugs cannot hide behind 0xA5.
        const int32_t oob_alt[dk::kDiceAltDepths] = {V, V + 17, V + 99, 0x7F7F7F7F};
        up(qs[P], a.alt_tok, oob_alt, dk::kDiceAltDepths);
        up(qs[2], &link->own(2)->timeout, &one, 1);
        a.poll_limit = 1000;
        const Out dead = card(3, 5, true, true, t.base);
        check(dead.tok[1] == tp::kTpHeadTimeout && dead.tok[2] == tp::kTpHeadTimeout && dead.tok[3] == tp::kTpHeadTimeout &&
              dead.alt[0] == dk::kInvalidProposal && dead.prob[0] == 0.f,
              "a silent peer times out");
        a.poll_limit = keep;
        for (int r = 0; r <= P; ++r) up(qs[size_t(r)], &link->own(r)->timeout, &zero, 1);
        same("after a timeout", MM, 5, true, true, t.base);
    }

    template <bool Owner, bool WriteCol>
    static sycl::event shard(sycl::queue& q, const tp::Args& a, const tp::PeerBufs& p, const int32_t* tok, float* col, int step) {
        constexpr int rows = Owner ? OV : PV, chunks = Owner ? dk::kTpHeadOwnerChunks : dk::kTpHeadPeerChunks;
        return q.submit([&](sycl::handler& h) {
            constexpr size_t wg = dk::detail::MarkovColArgmaxPartial::wg;
            sycl::local_accessor<float, 1> w1p(R1, h), values(dk::kSubGroup, h);
            sycl::local_accessor<int32_t, 1> indices(dk::kSubGroup, h);
            h.parallel_for(sycl::nd_range<1>{size_t(chunks) * wg, wg},
                           tp::MarkovShard<Owner, WriteCol>{
                               {}, Owner ? a.base : p.base, a.w1, Owner ? a.w2 : p.w2, tok, p.msg, col, Owner ? a.pv : p.pv,
                               Owner ? a.pi : p.pi, rows, Owner ? OB : 0, step, 0, w1p, values, indices});
        });
    }
    // Rank 0's and the owner's rows once each way. Base row 1 with a token in slot 0, as child 0 has it.
    template <bool Owner> void leaf(const std::vector<float>& base, int32_t prev, const std::string& what) {
        const int r = Owner ? P : 0, rows = Owner ? OV : PV, chunks = Owner ? dk::kTpHeadOwnerChunks : dk::kTpHeadPeerChunks;
        auto& q = qs[size_t(r)];
        const tp::PeerBufs& p = a.peer[0];
        tp::Msg m{};
        m.prev = prev;
        if (prev >= 0) std::memcpy(m.w1, &t.w1[size_t(prev) * R1], sizeof(m.w1));
        if (Owner) up(q, out->tok, &prev, 1);
        else up(q, p.msg, &m, 1);
        up(q, (Owner ? a.base : p.base) + rows, &base[size_t(V) + (Owner ? size_t(OB) : 0)], size_t(rows));
        float* const col = Owner ? a.col : p.col;
        const std::vector<float> canary(size_t(rows) * 2, 1234.5f);
        std::array<std::vector<float>, 2> pv, cv;
        std::array<std::vector<int32_t>, 2> pi;
        for (int w : {0, 1}) {
            up(q, col, canary.data(), canary.size());
            if (w) shard<Owner, true>(q, a, p, out->tok, col, 1);
            else shard<Owner, false>(q, a, p, out->tok, nullptr, 1);
            pv[size_t(w)] = rd(q, Owner ? a.pv : p.pv, size_t(chunks));
            pi[size_t(w)] = rd(q, Owner ? a.pi : p.pi, size_t(chunks));
            cv[size_t(w)] = rd(q, col, canary.size());
        }
        uint64_t n = 0;
        for (size_t c = 0; c < size_t(chunks); ++c) n += bits(pv[0][c], pv[1][c]) + bits(pi[0][c], pi[1][c]);
        diff_bits += n;
        check(n == 0, "leaf " + what + (Owner ? " owner" : " peer"));
        check(cv[0] == canary, "leaf stores no column");
        check(!std::memcmp(cv[1].data(), canary.data(), size_t(rows) * 4) && cv[1][size_t(rows)] != 1234.5f, "the column is stored");
    }
    void leaves() {
        const auto both = [&](const std::vector<float>& b, int32_t prev, const std::string& what) {
            leaf<false>(b, prev, what);
            leaf<true>(b, prev, what);
        };
        for (int prev : {0, 4711, V - 1}) both(t.base, prev, "random");
        both(t.base, -1, "no token");
        for (float bad : {kNan, kInf, -kInf, 60.f}) {
            auto b = t.base;
            for (int r : {9, 700, OB + 9, OB + 700, V - 3}) b[size_t(V) + size_t(r)] = bad;
            both(b, 77, "value " + std::to_string(bad));
        }
    }
};

void latency(const sycl::device& d, const Data& t) {
    sycl::queue q(d, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    std::vector<void*> mem;
    const auto get = [&]<class T>(const T*, size_t n) {
        T* p = sycl::aligned_alloc_device<T>(4096, n, q);
        if (!p) throw std::bad_alloc();
        mem.push_back(p);
        return p;
    };
    const auto put = [&]<class T>(const T* h, size_t n) { T* p = get(h, n); up(q, p, h, n); return p; };
    const float* f = nullptr;
    const int32_t* i32 = nullptr;
    tp::Args a;
    tp::PeerBufs& p = a.peer[0];
    a.w1 = put(t.w1.data(), t.w1.size());
    a.w2 = put(&t.w2[size_t(OB) * R1], size_t(OV) * R1);
    p.w2 = put(t.w2.data(), size_t(PV) * R1);
    a.base = put(t.base.data(), size_t(2) * OV);
    p.base = put(t.base.data(), size_t(2) * PV);
    a.pv = get(f, 32), a.pi = get(i32, 32), p.pv = get(f, 32), p.pi = get(i32, 32);
    const float *hc = put(t.hc.data(), t.hc.size()), *cp = put(t.cp.data(), t.cp.size());
    const int32_t prev = 4711;
    int32_t *alt = put(&prev, 1), *tok = get(i32, MM + 1), *child = get(i32, dk::kDiceChildren);
    float* cconf = get(f, dk::kDiceChildren);
    auto* own = reinterpret_cast<tp::Region*>(get(static_cast<const std::byte*>(nullptr), tp::kRegionBytes));
    p.msg = get(static_cast<const tp::Msg*>(nullptr), size_t(tp::kMsgSlots));
    q.memset(own, 0, tp::kRegionBytes).wait_and_throw();
    constexpr size_t cold = size_t(96) << 20;   // read before every sample: well past the L2
    auto* big = get(static_cast<const uint32_t*>(nullptr), cold / 4);
    auto* sink = get(static_cast<const uint32_t*>(nullptr), 1);
    q.memset(big, 1, cold).wait_and_throw();
    const sycl::nd_range<1> one{16, 16};
    const tp::PeerRegions peers{own, own, own, own, own};
    std::vector<double> peer_us, owner_us[2], conf_us[2];   // [1]: everything cold, [0]: only w2 and base
    const auto us = [](const sycl::event& b, const sycl::event& e) {
        return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                      b.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
    };
    const auto flush = [&] {
        q.parallel_for(sycl::nd_range<1>{65536, 128}, ColdRead{{}, big, sink, cold / 4}).wait_and_throw();
    };
    for (uint32_t it = 1; it <= 100; ++it) {
        const size_t all_cold = it % 2;
        flush();
        q.parallel_for(one, tp::Start{{}, peers, a.w1, tok, prev, it}).wait_and_throw();   // message 0 stands in for the child's
        const sycl::event b0 = q.parallel_for(one, tp::WaitMsg{{}, own, p.msg, 0, it, 1000});
        Bench::shard<false, false>(q, a, p, nullptr, nullptr, 1);
        const sycl::event e0 = q.parallel_for(one, tp::SendReply<false>{{}, own, own, p.pv, p.pi, nullptr, 0, tp::kChildReply, it});
        q.wait_and_throw();
        for (int r = 1; r < P; ++r) q.fill(&own->reply[tp::kChildReply][r].seq, it, 1);
        q.wait_and_throw();
        flush();
        // The chain's own ConfHead has just read conf_proj and hc_out when a child runs.
        const dk::detail::ConfHead conf{{}, hc + K, a.w1, cp, alt, cconf, K, 0};
        if (!all_cold) q.parallel_for(one, conf).wait_and_throw();
        const sycl::event b1 = Bench::shard<true, false>(q, a, p, alt, nullptr, 1);
        const sycl::event c1 = q.parallel_for(one, conf);
        const sycl::event e1 = q.parallel_for(one, tp::ChildReduce{{}, own, a.pv, a.pi, tok, child, 0, it, 1000});
        q.wait_and_throw();
        if (it <= 20) continue;   // clocks and first-touch
        peer_us.push_back(us(b0, e0));
        owner_us[all_cold].push_back(us(b1, e1));
        conf_us[all_cold].push_back(us(c1, c1));
    }
    const auto med = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double pm = med(peer_us), warm = med(owner_us[0]), cold_us = med(owner_us[1]);
    check(rd(q, &own->timeout, 1)[0] == 0u && rd(q, child, 1)[0] >= 0, "latency run");
    std::printf("LATENCY w2 cold: peer %.1f us/child, owner %.1f us/child (ConfHead %.1f); ranks run side by side: %.1f us/child\n"
                "LATENCY conf_proj and hc_out cold too: owner %.1f us/child (ConfHead %.1f)\n", pm, warm, med(conf_us[0]),
                std::max(pm, warm), cold_us, med(conf_us[1]));
    q.wait_and_throw();
    for (void* m : mem) sycl::free(m, q);
}

void tree() {
    using T = dk::DsparkTreeProposal;
    const auto is = [](const T& t, int spine, std::vector<int32_t> tok, std::vector<int> par, const std::string& what) {
        bool ok = t.n_spine == spine && t.M == int(tok.size());
        for (int m = 0; ok && m < t.M; ++m) ok = t.tok[m] == tok[size_t(m)] && t.parent_idx[m] == par[size_t(m)];
        check(ok, "tree " + what + " M=" + std::to_string(t.M) + " spine=" + std::to_string(t.n_spine));
    };
    const int32_t chain[] = {10, 11, 12, 13, 14}, alt[] = {20, 21, 22, 23}, child[] = {30, 31};
    const float weak[] = {.5f, .6f, .5f, .4f, .3f}, ap[] = {.4f, .3f, .3f, .3f}, cc[] = {.9f, .8f};
    const auto build = [&](int n, const float* conf, const float* prob, const float* cconf, int cap, float gain = .05f) {
        return dk::build_dspark_dice_tree(1, chain, n, conf, alt, prob, 4, child, cconf, 2, cap, gain);
    };
    // P: chain .5 .3 .15 .06 .018, alt .4 .15 .09 .045, child .36 .12. Two spare nodes, then alt 1 and child 1 replace drafts 5 and 4.
    is(build(5, weak, ap, cc, 7), 3, {1, 10, 20, 30, 11, 21, 31, 12}, {-1, 0, 0, 2, 1, 1, 5, 4}, "weak tail");
    is(build(1, weak, ap, cc, 7), 1, {1, 10, 20, 30}, {-1, 0, 0, 2}, "short spine");
    is(build(0, weak, ap, cc, 7), 0, {1}, {-1}, "empty draft");
    is(build(5, weak, ap, cc, 0), 0, {1}, {-1}, "cap 0");
    is(build(5, weak, ap, cc, 1), 1, {1, 10}, {-1, 0}, "cap 1 keeps draft 1");
    is(build(5, weak, ap, cc, 7, 1.f), 5, {1, 10, 11, 12, 13, 14}, {-1, 0, 1, 2, 3, 4}, "gain 1 is the chain");
    is(build(5, nullptr, ap, cc, 7), 5, {1, 10, 11, 12, 13, 14}, {-1, 0, 1, 2, 3, 4}, "no conf is the chain");
    is(build(5, weak, ap, cc, 7, kNan), 5, {1, 10, 11, 12, 13, 14}, {-1, 0, 1, 2, 3, 4}, "NaN gain is the chain");
    const float sure[] = {.99f, .99f, .99f, .99f, .99f};
    is(build(5, sure, ap, cc, 7), 5, {1, 10, 11, 12, 13, 14}, {-1, 0, 1, 2, 3, 4}, "a sure chain has no room for siblings");

    std::mt19937 rng(30);
    const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const float odd[] = {kNan, kInf, -kInf, 0.f, -.5f, 1.5f, 1.f};
    const auto prob = [&] { return pick(0, 5) ? float(pick(0, 1000)) / 1000.f : odd[pick(0, 6)]; };
    int bad = 0, wins = 0, displaced = 0, deep = 0;
    for (int it = 0; it < 200000; ++it) {
        constexpr int voc = 9;
        const int n = pick(0, 5), cap = pick(0, 9);
        int32_t c[5], al[4], ch[2];
        float cf[5], pr[4], cp[2];
        for (auto& x : c) x = pick(0, voc - 1);
        for (auto& x : al) x = pick(-2, voc);
        for (auto& x : ch) x = pick(-2, voc);
        for (auto& x : cf) x = prob();
        for (auto& x : pr) x = prob();
        for (auto& x : cp) x = prob();
        const T u = dk::build_dspark_dice_tree(1, c, n, cf, al, pr, 4, ch, cp, 2, cap, .05f, voc);
        const auto mask = u.mask();
        bool ok = u.M >= 1 && u.M <= std::min(8, cap + 1) && u.n_spine <= n && u.tok[0] == 1 &&
                  u.n_spine >= std::min({n, cap, 1}) && (u.M == std::min(8, cap + 1) || u.n_spine == std::min(n, std::min(7, cap)));
        int on_spine = 0;
        for (int m = 1, s = 0; m < u.M; ++m) {
            const int p = u.parent_idx[m];
            ok = ok && p >= 0 && p < m && u.tok[m] >= 0 && u.tok[m] < voc && mask.depth[m] <= cap;
            for (int o = 1; o < m; ++o) ok = ok && !(u.parent_idx[o] == p && u.tok[o] == u.tok[m]);
            if (p == s && on_spine < u.n_spine && u.tok[m] == c[on_spine]) s = m, ++on_spine;
            // Every stop on the way has a finite probability in (0, 1].
            if (u.below_sibling(m)) {
                const int d = mask.depth[m] - 2;
                ok = ok && d >= 0 && d < 2 && u.tok[p] == al[d] && u.tok[m] == ch[d] && cp[d] > 0.f && cp[d] <= 1.f;
                ++wins;
            }
            if (mask.depth[m] > 2 && u.tok[m] != c[mask.depth[m] - 1]) ++deep;
        }
        ok = ok && on_spine == u.n_spine;
        displaced += u.n_spine < std::min(n, std::min(7, cap));
        // The walk accepts the whole path to any node when the target agrees with it.
        for (int m = 0; m < u.M; ++m) {
            int path[8], nodes[8];
            int32_t got[8];
            const int len = b70::dsv41_attn::tree_path(mask, m, path);
            const int acc = dk::walk_dspark_tree(u, [&](int x) {
                for (int k = 0; k + 1 < len; ++k) if (path[k] == x) return u.tok[path[k + 1]];
                return int32_t(-9);
            }, [](int32_t) { return false; }, nodes, got);
            ok = ok && acc == len && nodes[acc - 1] == m;
        }
        bad += !ok;
    }
    check(bad == 0, "random trees: " + std::to_string(bad) + " bad");
    check(wins > 1000 && displaced > 1000 && deep > 1000, "random trees cover children, displaced drafts and deep siblings");
}
}  // namespace

int main() try {
    static_assert(dk::kTreeBranchDepths == 2 && dk::kDiceAltDepths == 4 && dk::kDiceChildren == 2);
    const sycl::device d{sycl::gpu_selector_v};
    std::printf("device %s pci %s | region %zu B (%zu exported), msg %zu B\n", d.get_info<sycl::info::device::name>().c_str(),
                d.get_info<sycl::ext::intel::info::device::pci_address>().c_str(), sizeof(tp::Region), tp::kRegionBytes,
                sizeof(tp::Msg) * size_t(tp::kMsgSlots));
    tree();
    const Data t;
    for (bool ipc : {false, true}) {
        Bench b(d, ipc, t);
        b.leaves();
        b.dice();
        std::printf("ipc=%d cases=%d fails=%d diff_bits=%llu\n", int(ipc), cases, fails, static_cast<unsigned long long>(diff_bits));
        std::fflush(stdout);
    }
    latency(d, t);
    std::printf("W30D_DSV41_DICE_%s cases=%d fails=%d diff_bits=%llu\n", fails ? "FAIL" : "PASS", cases, fails,
                static_cast<unsigned long long>(diff_bits));
    return fails ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("W30D_DSV41_DICE_FAIL exception: %s\n", e.what());
    return 2;
}
#endif
