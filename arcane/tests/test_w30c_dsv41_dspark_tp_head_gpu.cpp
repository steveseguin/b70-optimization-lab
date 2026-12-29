// Wave-30C, Card 4 only: the DSpark head on six ranks (dsv41_dspark::tp_head) against the one-card path (full head,
// launch_markov_head), bit for bit over the whole {tok, conf, alt_tok, alt_prob} block, canary bytes included.
//
//   chain    prepared base logits: random, cross-rank ties for the best and the second-best token, NaN, +Inf, -Inf
//   head     random Q6_K output.weight, Balanced (XMX) and Lossless kernels, along Lossless -> Balanced -> Lossless;
//            every peer slice must stay byte-equal to its rows of the full tensor
//   tamper   a changed row in rank 2's slice must change the draft
//   timeout  a silent peer gives kTpHeadTimeout after poll_limit loads, and the next block is right again
// All of it once with one shared context and once with six contexts (real Level Zero IPC mappings).
//
// Six queues on one card cannot wait for each other on the card: the link drains the writers from the host instead. The
// kernels are the same, but this says nothing about the cards' own waiting, nor about speed.
//
// -DW30C_GEMV (JIT, -fsycl-targets=spir64) runs only the Lossless M <= 4 path, launch_gemm, on slices of the head. It
// is separate because an AOT build of xe2_gemv.hpp takes an hour.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::printf("W30C_DSPARK_TP_HEAD_SKIPPED (B70_XE_LPG or host-only)\n");
    return 0;
}
#else
#ifdef W30C_GEMV
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
#endif
#include "deepseek41_dspark_core.hpp"
#include "kernel_plan_config.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace dk = dsv41_dspark;
namespace tp = dsv41_dspark::tp_head;
constexpr int V = dk::kVocab, K = dk::kHidden, MM = dk::kBlockSize, P = dk::kTpHeadPeers;
constexpr int PV = dk::kTpHeadPeerVocab, OV = dk::kTpHeadOwnerVocab;
[[maybe_unused]] constexpr int R1 = dk::kMarkovRank, OB = dk::kTpHeadOwnerBase;
constexpr size_t RB = size_t(K) / 256 * 210;   // Q6_K row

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

template <class T> T* dev(sycl::queue& q, size_t n) {
    T* p = sycl::aligned_alloc_device<T>(64, n, q);
    if (!p) throw std::bad_alloc();
    return p;
}
template <class T> void up(sycl::queue& q, T* p, const T* h, size_t n) { q.memcpy(p, h, n * sizeof(T)).wait_and_throw(); }
template <class T> std::vector<T> rd(sycl::queue& q, const T* p, size_t n) {
    q.wait_and_throw();
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
    return h;
}

std::vector<uint8_t> make_head() {   // random codes and scales; the largest logits land anywhere in the vocabulary
    std::vector<uint8_t> w(size_t(V) * RB);
    for (size_t i = 0; i + 4 <= w.size(); i += 4) {
        const uint32_t r = mix(uint32_t(i / 4) * 0x9E3779B9u ^ 0x30Cu);
        std::memcpy(&w[i], &r, 4);
    }
    for (size_t b = 0; b < w.size() / 210; ++b) {
        const uint16_t d = uint16_t(0x0C00u + (mix(uint32_t(b)) & 0x1ffu));   // about 2.5e-4
        std::memcpy(&w[b * 210 + 208], &d, 2);
    }
    return w;
}

#ifndef W30C_GEMV
struct Out {   // DeepSeek41DsparkDrafter::TokConf
    int32_t tok[MM + 1];
    float conf[MM];
    int32_t alt[dk::kTreeBranchDepths];
    float prob[dk::kTreeBranchDepths];
};
struct Data {
    std::vector<uint8_t> head = make_head();
    std::vector<uint16_t> w1, w2;
    std::vector<float> x, hc, cp;
    Data() : w1(size_t(V) * R1), w2(size_t(V) * R1), x(size_t(MM) * K), hc(size_t(MM) * K), cp(size_t(K + R1)) {
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = bf16(uni(uint32_t(i), 1)), w2[i] = bf16(uni(uint32_t(i), 2) * 0.3f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = uni(uint32_t(i), 3) * 0.05f, hc[i] = uni(uint32_t(i), 4);
        for (size_t i = 0; i < cp.size(); ++i) cp[i] = uni(uint32_t(i), 5) * 0.05f;
    }
};
enum class Mode { Lossless, Balanced };

void head_rows(sycl::queue& q, Mode mode, uint8_t* w, int N, const float* x, float* y, int M) {
    const bool ok = mode == Mode::Balanced
        ? dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(q, GGML_Q6_K, w, x, y, N, K, M, nullptr, false, nullptr, V,
                                                        ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit)
        : dsv41_lossless_q6k::try_launch_dsv41_lossless_multirow_q6k(q, w, x, y, M, N, K, M < 5 ? 2 : 0);
    if (!ok) throw std::runtime_error("head kernel declined");
}

struct Bench {
    std::vector<sycl::queue> qs;
    std::vector<std::pair<int, void*>> mem;
    std::optional<tp::Link> link;
    tp::Args a;
    uint8_t* head = nullptr;
    std::array<uint8_t*, P> slice{};
    uint16_t *w1 = nullptr, *w2 = nullptr;
    std::array<uint16_t*, P> w2p{};
    float *x = nullptr, *hc = nullptr, *cp = nullptr, *base = nullptr, *col = nullptr, *pv = nullptr, *ps = nullptr;
    int32_t* pi = nullptr;
    Out *one = nullptr, *six = nullptr;

    template <class T> T* get(int r, size_t n) {
        T* p = dev<T>(qs[size_t(r)], n);
        mem.emplace_back(r, p);
        return p;
    }
    Bench(const sycl::device& d, bool ipc, const Data& t) {
        const sycl::context shared(d);
        for (int r = 0; r <= P; ++r)
            qs.emplace_back(ipc ? sycl::context(d) : shared, d, sycl::property::queue::in_order{});
        std::array<sycl::queue*, P + 1> qp{};
        for (int r = 0; r <= P; ++r) qp[size_t(r)] = &qs[size_t(r)];
        link.emplace(qp, true);
        check(link->ok() && link->host_sync() && link->ipc() == ipc, "link: " + link->why());
        if (!link->ok()) throw std::runtime_error("no link: " + link->why());
        auto& q = qs[P];
        head = get<uint8_t>(P, t.head.size());
        w1 = get<uint16_t>(P, t.w1.size());
        w2 = get<uint16_t>(P, t.w2.size());
        x = get<float>(P, t.x.size());
        hc = get<float>(P, t.hc.size());
        cp = get<float>(P, t.cp.size());
        base = get<float>(P, size_t(MM) * V);
        col = get<float>(P, size_t(MM) * V);
        pv = get<float>(P, dk::kTpHeadTotalChunks);
        ps = get<float>(P, dk::kTpHeadTotalChunks);
        pi = get<int32_t>(P, dk::kTpHeadTotalChunks);
        one = get<Out>(P, 1);
        six = get<Out>(P, 1);
        up(q, head, t.head.data(), t.head.size());
        up(q, w1, t.w1.data(), t.w1.size());
        up(q, x, t.x.data(), t.x.size());
        up(q, hc, t.hc.data(), t.hc.size());
        up(q, cp, t.cp.data(), t.cp.size());
        for (int r = 0; r < P; ++r) {
            auto& p = a.peer[size_t(r)];
            slice[size_t(r)] = get<uint8_t>(r, size_t(PV) * RB);
            up(qs[size_t(r)], slice[size_t(r)], &t.head[size_t(r) * PV * RB], size_t(PV) * RB);
            p.w2 = w2p[size_t(r)] = get<uint16_t>(r, size_t(PV) * R1);
            p.head_in = get<float>(r, size_t(MM) * K);
            p.base = get<float>(r, size_t(MM) * PV);
            p.col = get<float>(r, size_t(MM) * PV);
            p.pv = get<float>(r, dk::kTpHeadPeerChunks);
            p.ps = get<float>(r, dk::kTpHeadPeerChunks);
            p.pi = get<int32_t>(r, dk::kTpHeadPeerChunks);
            p.msg = get<tp::Msg>(r, MM + 1);
        }
        set_w2(t.w2);
        a.w1 = w1;
        a.w2 = w2 + size_t(OB) * R1;
        a.base = get<float>(P, size_t(MM) * OV);
        a.col = get<float>(P, size_t(MM) * OV);
        a.pv = get<float>(P, dk::kTpHeadOwnerChunks);
        a.pi = get<int32_t>(P, dk::kTpHeadOwnerChunks);
    }
    ~Bench() {
        link.reset();
        for (auto& [r, p] : mem) sycl::free(p, qs[size_t(r)]);
    }
    void set_w2(const std::vector<uint16_t>& h) {
        up(qs[P], w2, h.data(), h.size());
        for (int r = 0; r < P; ++r) up(qs[size_t(r)], w2p[size_t(r)], &h[size_t(r) * PV * R1], size_t(PV) * R1);
    }

    // One block both ways. h_base: prepared logits [MM, V] instead of the head.
    std::pair<Out, Out> run(int M, int anchor, bool conf, int alt, Mode mode, const std::vector<float>* h_base) {
        auto& q = qs[P];
        for (Out* o : {one, six}) q.memset(o, 0xA5, sizeof(Out));
        q.wait_and_throw();
        dk::MarkovDeviceArgs m;
        m.anchor = anchor;
        m.M = M;
        m.base = base;
        m.w1 = w1;
        m.w2 = w2;
        m.col = col;
        m.part_val = pv;
        m.part_idx = pi;
        const auto outs = [&](Out* o, auto& to) {
            to.tok = o->tok;
            to.hc_out = conf ? hc : nullptr;
            to.conf_proj = conf ? cp : nullptr;
            to.conf = conf ? o->conf : nullptr;
            to.alt_tok = alt ? o->alt : nullptr;
            to.alt_prob = alt == 2 ? o->prob : nullptr;
        };
        outs(one, m);
        m.part_sum = alt == 2 ? ps : nullptr;
        if (h_base) up(q, base, h_base->data(), size_t(M) * V);
        else head_rows(q, mode, head, V, x, base, M);
        dk::launch_markov_head(q, m, true);

        outs(six, a);
        a.anchor = anchor;
        a.M = M;
        a.ps = alt == 2 ? ps : nullptr;
        q.memcpy(link->head_in(), x, size_t(M) * K * sizeof(float));
        tp::launch(*link, a, [&](int r, sycl::queue& qr, const float* xr, float* y, int rows) {
            if (!h_base) return head_rows(qr, mode, r == P ? head + size_t(OB) * RB : slice[size_t(r)], rows, xr, y, M);
            for (int i = 0; i < M; ++i) up(qr, y + size_t(i) * rows, h_base->data() + size_t(i) * V + size_t(r) * PV, size_t(rows));
        });
        link->drain();
        return {rd(q, one, 1)[0], rd(q, six, 1)[0]};
    }
    static uint64_t bits(const Out& u, const Out& v) {
        uint64_t n = 0;
        const auto *p = reinterpret_cast<const uint8_t*>(&u), *s = reinterpret_cast<const uint8_t*>(&v);
        for (size_t i = 0; i < sizeof(Out); ++i) n += uint64_t(std::popcount(unsigned(p[i] ^ s[i])));
        return n;
    }
    Out same(const std::string& what, int M, int anchor, bool conf, int alt, Mode mode, const std::vector<float>* h_base) {
        const auto [u, v] = run(M, anchor, conf, alt, mode, h_base);
        const uint64_t n = bits(u, v);
        diff_bits += n;
        check(n == 0, what + " M=" + std::to_string(M) + " conf=" + std::to_string(conf) + " alt=" + std::to_string(alt) +
              " tok1 " + std::to_string(u.tok[1]) + " / " + std::to_string(v.tok[1]));
        return u;
    }
    template <class F> void all(F&& f) {
        for (int M = 1; M <= MM; ++M)
            for (int alt = 0; alt < 3; ++alt)
                for (bool conf : {true, false}) f(M, conf, alt);
    }

    void chain(const Data& t) {
        // Rows whose w2 is zero keep their base logit, so planted values tie exactly in every step.
        const std::vector<int> tie{7, PV - 1, PV, 2 * PV + 5, 3 * PV + 1023, 4 * PV + 1024, OB - 1, OB, OB + 3, V - 257, V - 1};
        auto z = t.w2;
        for (int r : tie) std::fill_n(z.begin() + ptrdiff_t(size_t(r) * R1), R1, uint16_t(0));
        set_w2(z);
        std::vector<float> rnd(size_t(MM) * V);
        for (size_t i = 0; i < rnd.size(); ++i) rnd[i] = uni(uint32_t(i), 9) * 4.f;
        const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
        all([&](int M, bool conf, int alt) { same("chain random", M, 11 * M + alt, conf, alt, Mode::Lossless, &rnd); });
        // Best tied over a set of ranks; the winner must be the highest row, the sibling the next one down.
        for (size_t lo = 0; lo + 1 < tie.size(); ++lo)
            for (size_t hi : {lo + 1, tie.size() - 1}) {
                auto b = rnd;
                for (int i = 0; i < MM; ++i)
                    for (size_t j = lo; j <= hi; ++j) b[size_t(i) * V + size_t(tie[j])] = 60.f;
                const Out o = same("chain tie", MM, 5, true, 2, Mode::Lossless, &b);
                check(o.tok[1] == tie[hi] && o.alt[0] == tie[hi - 1] && o.alt[1] == tie[hi - 1], "tie winner and sibling");
            }
        // One best, second place tied over all ranks.
        for (int top : {tie[2], tie.back()}) {
            auto b = rnd;
            for (int i = 0; i < MM; ++i) {
                for (int r : tie) b[size_t(i) * V + size_t(r)] = 60.f;
                b[size_t(i) * V + size_t(top)] = 61.f;
            }
            const Out o = same("chain second tie", MM, 5, true, 2, Mode::Lossless, &b);
            check(o.tok[1] == top && o.alt[0] == (top == V - 1 ? V - 257 : V - 1) && o.prob[0] > 0.f, "second place");
        }
        // The winner and its sibling in every chunk once, whatever lane reduces it.
        auto every = rnd;
        for (int c = 0; c < dk::kTpHeadTotalChunks; ++c) {
            const int hi = c * 1024 + 200, lo = (c * 37 + 5) % dk::kTpHeadTotalChunks * 1024 + 100;
            const float keep_hi = every[size_t(hi)], keep_lo = every[size_t(lo)];
            every[size_t(hi)] = 1000.f;
            every[size_t(lo)] = 900.f;
            const Out o = same("chain chunk " + std::to_string(c), 1, 5, false, 2, Mode::Lossless, &every);
            check(o.tok[1] == hi && o.alt[0] == lo, "winner in chunk " + std::to_string(c));
            every[size_t(hi)] = keep_hi;
            every[size_t(lo)] = keep_lo;
        }
        for (float bad : {nan, inf, -inf})
            for (int row : {3, 2 * PV + 77, OB + 9, V - 1})
                for (int step : {0, 1, 3}) {
                    auto b = rnd;
                    b[size_t(step) * V + size_t(row)] = bad;
                    for (int alt = 0; alt < 3; ++alt) same("chain nonfinite", MM, 5, true, alt, Mode::Lossless, &b);
                    if (bad == inf || bad != bad)
                        check(run(MM, 5, true, 2, Mode::Lossless, &b).second.tok[step + 1] < 0, "poison ends the chain");
                }
        const std::vector<float> none(rnd.size(), -inf);
        for (int alt = 0; alt < 3; ++alt) same("chain all -Inf", MM, 5, true, alt, Mode::Lossless, &none);
        set_w2(t.w2);

        // A peer that saw a timeout stays silent.
        const uint32_t one_u = 1, zero = 0, keep = a.poll_limit;
        up(qs[2], &link->own(2)->timeout, &one_u, 1);
        a.poll_limit = 1000;
        const Out dead = run(3, 5, true, 2, Mode::Lossless, &rnd).second;
        check(dead.tok[1] == tp::kTpHeadTimeout && dead.tok[2] == tp::kTpHeadTimeout && dead.tok[3] == tp::kTpHeadTimeout,
              "a silent peer times out");
        a.poll_limit = keep;
        for (int r = 0; r <= P; ++r) up(qs[size_t(r)], &link->own(r)->timeout, &zero, 1);
        same("chain after a timeout", MM, 5, true, 2, Mode::Lossless, &rnd);
    }

    void slices(const std::string& what, const std::vector<uint8_t>* want = nullptr) {
        const auto full = rd(qs[P], head, size_t(V) * RB);
        if (want) check(full == *want, what + ": the round trip restores the head");
        for (int r = 0; r < P; ++r) {
            const auto s = rd(qs[size_t(r)], slice[size_t(r)], size_t(PV) * RB);
            check(!std::memcmp(s.data(), &full[size_t(r) * PV * RB], s.size()), what + ": slice " + std::to_string(r));
        }
    }
    void repack(bool pack) {
        const auto f = pack ? dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace
                            : dense_kquant_iq4xs_dpas::unrepack_dense_from_xmx_gpu_inplace;
        bool ok = f(qs[P], GGML_Q6_K, head, V, K);
        for (int r = 0; r < P; ++r) ok &= f(qs[size_t(r)], GGML_Q6_K, slice[size_t(r)], PV, K);
        check(ok, "repack");
    }
    void heads(Mode mode, const char* name) {
        for (bool verify : {false, true}) {
            VerifyScope scope(verify);
            all([&](int M, bool conf, int alt) {
                for (int anchor : {0, 4711 * M, V - 1}) {
                    const Out o = same(std::string(name) + (verify ? " verify" : ""), M, anchor, conf, alt, mode, nullptr);
                    // Logits spread too far would hide lost chunk sums behind the winner's own exp(0).
                    if (alt == 2) check(o.prob[0] > 0.f && o.prob[0] < 0.2f, std::string(name) + ": the softmax has a tail");
                }
            });
        }
    }
    void tamper(const Data& t) {   // raw layout: rank 2's rows 40 and 41 get large logits of opposite sign
        auto& q = qs[2];
        std::vector<uint8_t> rows(&t.head[size_t(2 * PV + 40) * RB], &t.head[size_t(2 * PV + 41) * RB]);
        rows.resize(2 * RB);
        for (size_t i = 0; i < RB; ++i) rows[RB + i] = rows[i];
        for (size_t b = 0; b < rows.size() / 210; ++b) rows[b * 210 + 209] = uint8_t(b < RB / 210 ? 0x34 : 0xB4);
        up(q, slice[2] + 40 * RB, rows.data(), rows.size());
        const auto [u, v] = run(MM, 5, true, 2, Mode::Lossless, nullptr);
        check(bits(u, v) != 0 && (v.tok[1] == 2 * PV + 40 || v.tok[1] == 2 * PV + 41), "a changed slice row shows up");
        up(q, slice[2] + 40 * RB, &t.head[size_t(2 * PV + 40) * RB], 2 * RB);
        same("after the tamper", MM, 5, true, 2, Mode::Lossless, nullptr);
    }
};
#else
// launch_gemm picks its kernel from N as well: a slice must get the full head's.
void gemv(const sycl::device& d) {
    sycl::queue q(d, sycl::property::queue::in_order{});
    const auto h = make_head();
    std::vector<float> hx(size_t(MM) * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = uni(uint32_t(i), 3) * 2.f;
    uint8_t *w = dev<uint8_t>(q, h.size()), *s = dev<uint8_t>(q, size_t(OV) * RB);
    float *x = dev<float>(q, hx.size()), *y = dev<float>(q, size_t(MM) * V), *ys = dev<float>(q, size_t(MM) * OV);
    up(q, w, h.data(), h.size());
    up(q, x, hx.data(), hx.size());
    for (bool verify : {false, true})
        for (int M = 1; M <= MM; ++M) {
            VerifyScope scope(verify);
            const auto run = [&](const uint8_t* wp, float* yp, int N) {   // project_rows
                for (int off = 0; off < M;) {
                    const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
                    launch_gemm(q, GGML_Q6_K, wp, x + size_t(off) * K, yp + size_t(off) * N, N, K, n, nullptr, false, false, false, false,
                                kernel_plan::gemv_runtime_plan());
                    off += n;
                }
            };
            run(w, y, V);
            const auto want = rd(q, y, size_t(M) * V);
            for (int r = 0; r <= P; ++r) {
                const int N = r == P ? OV : PV;
                up(q, s, &h[size_t(r) * PV * RB], size_t(N) * RB);
                run(s, ys, N);
                const auto got = rd(q, ys, size_t(M) * N);
                uint64_t n = 0;
                for (int i = 0; i < M; ++i)
                    for (int c = 0; c < N; ++c)
                        n += uint64_t(std::popcount(std::bit_cast<uint32_t>(got[size_t(i) * N + size_t(c)]) ^
                                                    std::bit_cast<uint32_t>(want[size_t(i) * V + size_t(r) * PV + size_t(c)])));
                diff_bits += n;
                check(n == 0, "gemv M=" + std::to_string(M) + " verify=" + std::to_string(verify) + " rank " + std::to_string(r));
            }
        }
    for (void* p : {static_cast<void*>(w), static_cast<void*>(s), static_cast<void*>(x), static_cast<void*>(y), static_cast<void*>(ys)})
        sycl::free(p, q);
}
#endif
}  // namespace

int main() try {
    const sycl::device d{sycl::gpu_selector_v};
    std::printf("device %s pci %s\n", d.get_info<sycl::info::device::name>().c_str(),
                d.get_info<sycl::ext::intel::info::device::pci_address>().c_str());
#ifdef W30C_GEMV
    gemv(d);
    const char* name = "W30C_DSPARK_TP_HEAD_GEMV";
#else
    const Data t;
    for (bool ipc : {false, true}) {
        Bench b(d, ipc, t);
        b.chain(t);
        b.heads(Mode::Lossless, "lossless");
        b.tamper(t);
        b.repack(true);
        b.slices("packed");
        b.heads(Mode::Balanced, "balanced");
        b.repack(false);
        b.slices("raw again", &t.head);
        b.heads(Mode::Lossless, "lossless again");
        std::printf("ipc=%d cases=%d fails=%d diff_bits=%llu\n", int(ipc), cases, fails, static_cast<unsigned long long>(diff_bits));
        std::fflush(stdout);
    }
    const char* name = "W30C_DSPARK_TP_HEAD";
#endif
    std::printf("%s_%s cases=%d fails=%d diff_bits=%llu\n", name, fails ? "FAIL" : "PASS", cases, fails,
                static_cast<unsigned long long>(diff_bits));
    return fails ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("W30C_DSPARK_TP_HEAD_FAIL exception: %s\n", e.what());
    return 2;
}
#endif
