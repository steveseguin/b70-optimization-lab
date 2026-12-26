// Wave-30E (Card 4): select_lightning_topk with B70_DSV41_TOPK_FAST_MERGE (selection instead of sorting) and
// B70_DSV41_TOPK_RESTRICTED_FAST (batched, bitmap-masked restricted scorer) against the unchanged path.
// Modes: gate (memcmp of both outputs) | abba [rounds] (cold, whole call) | stages [rounds] (cold, masks 1 / 2 / 4 / 7)
//        | ties [rounds] (abba on tie-heavy data and on scores that rise with the row, the selection's worst case)
// With -DW30E_CONF the program is instead the DSpark check: ConfHeadBlock against one ConfHead per row, bits and time.
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED test_w30e_dsv41_topk_gpu"); return 0; }
#else
#ifdef W30E_CONF
#include "deepseek41_dspark_core.hpp"
#else
#include "xe2_dsv41_attn.hpp"
#endif
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#ifdef W30E_CONF
int main(int ac, char** av) try {
    namespace dk = b70::dsv41_dspark;
    using namespace dk::detail;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::ext::intel::info::device::pci_address>().find("a3:00") == std::string::npos)
        throw std::runtime_error("Card 4 only");
    const int rounds = ac > 1 ? std::max(1, std::atoi(av[1])) : 30;
    constexpr int H = dk::kHidden, R = dk::kMarkovRank, M = dk::kBlockSize, C = 2, V = dk::kVocab;
    std::vector<void*> mem;
    const auto get = [&]<class T>(T, size_t n) { mem.push_back(sycl::aligned_alloc_device<T>(64, n, q)); return static_cast<T*>(mem.back()); };
    float *hc = get(0.f, M * H), *cp = get(0.f, H + R), *out[2] = {get(0.f, M + C + 4), get(0.f, M + C + 4)};
    uint16_t* w1 = get(uint16_t{}, size_t(V) * R);
    int32_t *tok = get(0, M + 1), *alt = get(0, C);
    const auto u = [](size_t i, uint32_t seed) {
        uint32_t x = uint32_t(i) * 0x9E3779B9u ^ seed;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
        return float(x >> 8) / 8388608.f - 1.f;
    };
    q.parallel_for(sycl::range<1>(M * H), [=](sycl::id<1> i) { hc[i] = u(i, 1); });
    q.parallel_for(sycl::range<1>(H + R), [=](sycl::id<1> i) { cp[i] = .05f * u(i, 2); });
    q.parallel_for(sycl::range<1>(size_t(V) * R), [=](sycl::id<1> i) { w1[i] = uint16_t(sycl::bit_cast<uint32_t>(u(i, 3)) >> 16); });
    const sycl::nd_range<1> one{16, 16};
    size_t bits = 0;
    std::vector<double> t[2];
    for (int r = 0; r < rounds; ++r) for (int m = 1; m <= M; ++m) for (int c : {0, std::min(m - 1, C)}) {
        int32_t ht[M + 1], ha[C];
        for (int i = 0; i <= M; ++i) ht[i] = r % 5 == 4 && i == r % M ? (r % 2 ? -3 : V) : int((r * 7919u + i * 104729u) % V);
        for (int i = 0; i < C; ++i) ha[i] = r % 7 == 6 ? -1 : int((r * 15485863u + i * 32452843u) % V);
        q.memcpy(tok, ht, sizeof ht).wait();
        q.memcpy(alt, ha, sizeof ha).wait();
        for (int arm : {0, 1}) {
            q.fill(out[arm], -7.f, M + C + 4).wait();
            const auto a = std::chrono::steady_clock::now();
            if (arm) {
                q.parallel_for(sycl::nd_range<1>{size_t(m + c) * 16, 16}, ConfHeadBlock{{}, hc, w1, cp, tok, out[1], alt, out[1] + M, H, m});
            } else {
                for (int i = 0; i < m; ++i) q.parallel_for(one, ConfHead{{}, hc, w1, cp, tok, out[0], H, i});
                for (int d = 0; d < c; ++d) q.parallel_for(one, ConfHead{{}, hc + H, w1, cp, alt, out[0] + M, H, d});
            }
            q.wait_and_throw();
            if (m == M && c == C) t[arm].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        }
        uint32_t x[2][M + C + 4];
        for (int arm : {0, 1}) q.memcpy(x[arm], out[arm], sizeof x[0]).wait();
        for (int i = 0; i < M + C + 4; ++i) bits += std::popcount(x[0][i] ^ x[1][i]);
    }
    for (auto& v : t) std::sort(v.begin(), v.end());
    std::printf("%s conf diff_bits=%zu | 5 rows + 2 children: %.1f us in 7 launches, %.1f us in one\n", bits ? "FAIL" : "PASS", bits,
                t[0][t[0].size() / 2], t[1][t[1].size() / 2]);
    for (void* p : mem) sycl::free(p, q);
    return bits != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC %s\n", e.what());
    return 2;
}
#else
using namespace b70::dsv41_attn;
using hf = sycl::half;
namespace {
constexpr int B = kCandTopKBlocks, S = detail::kTile + kTopK + B, IQ = kIdxHeads * kIdxDim, GUARD = 64;
constexpr int CAP = 65536 + 8, MM = 512;
enum Kind { plain, pick, restricted };
const char* kind_name[] = {"PLAIN", "PICK", "RESTRICTED"};
enum Lists { from_pick, spread, dirty };   // the pick pass's own lists | random blocks | duplicates, holes, bad IDs
const char* list_name[] = {"from_pick", "spread", "dirty"};

uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Bench {
    sycl::queue& q;
    std::vector<void*> mem;
    hf* comp;
    float *iq, *iw;
    int32_t* cand;
    struct Out { float* scores; int32_t *ids, *top, *cand; } o[2];
    uint32_t *evict, *sink;
    static constexpr size_t evict_words = (96u << 20) / 4;
    template<class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        mem.push_back(p);
        return p;
    }
    explicit Bench(sycl::queue& queue) : q(queue) {
        comp = get<hf>(size_t(CAP) * kCompRowHalfs);
        iq = get<float>(size_t(MM) * IQ);
        iw = get<float>(size_t(MM) * kIdxHeads);
        cand = get<int32_t>(size_t(MM) * B);
        for (auto& x : o) x = {get<float>(256 * S), get<int32_t>(256 * S), get<int32_t>(MM * kTopK + GUARD),
                               get<int32_t>(size_t(MM) * B + GUARD)};
        evict = get<uint32_t>(evict_words);
        sink = get<uint32_t>(16);
        q.memset(evict, 0, evict_words * 4).wait();
        data(0);
    }
    ~Bench() { q.wait(); for (void* p : mem) sycl::free(p, q); }

    // kind 0: random keys plus a component shared by neighbouring rows and queries, so that lists overlap as they do in
    // text. 1: few distinct rows (exact ties everywhere), a zero query, denormal and non-finite values.
    void data(int kind) {
        const auto u = [](size_t i, uint32_t seed) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
            return (float(r & 0xffff) + float(r >> 16)) / 65536.f - 1.f;
        };
        q.parallel_for(sycl::range<2>(CAP, kCompRowHalfs), [=, c = comp](sycl::id<2> i) {
            const size_t row = kind ? mix(uint32_t(i[0])) % 97u : i[0], d = i[1];
            c[i[0] * kCompRowHalfs + d] = hf(u(row * kCompRowHalfs + d, 1) + .7f * u(row / 64 * kCompRowHalfs + d, 5));
        });
        q.parallel_for(sycl::range<2>(MM, IQ), [=, p = iq](sycl::id<2> i) {
            p[i[0] * IQ + i[1]] = u(i[0] * IQ + i[1], 2) + .7f * u(i[0] / 32 * IQ + i[1], 6);
        });
        q.parallel_for(sycl::range<1>(size_t(MM) * kIdxHeads), [=, p = iw](sycl::id<1> i) {
            p[i] = (u(i, 3) + (i % 5 ? .4f : -.1f)) * .02f;
        });
        q.wait();
        if (kind == 2) {   // every key a multiple of the first one, growing with the row; queries and weights positive
            q.parallel_for(sycl::range<2>(CAP, kCompRowHalfs), [=, c = comp](sycl::id<2> i) {
                c[i[0] * kCompRowHalfs + i[1]] = hf(float(i[0] / 64 + 1) / 1024.f);
            });
            q.parallel_for(sycl::range<1>(size_t(MM) * IQ), [p = iq](sycl::id<1> i) { p[i] = sycl::fabs(p[i]) + .1f; });
            q.parallel_for(sycl::range<1>(size_t(MM) * kIdxHeads), [p = iw](sycl::id<1> i) { p[i] = sycl::fabs(p[i]); });
            q.wait();
        }
        if (kind != 1) return;
        const float bad[4] = {NAN, INFINITY, -INFINITY, 1e-41f};
        const hf hbad[3] = {hf(NAN), hf(INFINITY), hf(-INFINITY)};
        q.memset(iq + 2 * IQ, 0, IQ * 4).wait();
        q.memcpy(iw + 7 * kIdxHeads + 3, bad, 16).wait();
        q.parallel_for(sycl::range<1>(kIdxHeads), [p = iw + 11 * kIdxHeads](sycl::id<1> i) { p[i] *= 1e-39f; }).wait();
        q.parallel_for(sycl::range<1>(kIdxHeads), [p = iw + 13 * kIdxHeads](sycl::id<1> i) { p[i] = -0.0f; }).wait();
        q.memcpy(comp + size_t(40) * kCompRowHalfs + kHeadDim + 7, hbad, 6).wait();
    }
    std::pair<int, int> run(int M, int pos0, int ratio, Kind k, int kb, int arm, bool merge, bool fast_r,
                            unsigned stages = 7u, bool dpas = true) {
        int kbo = 0, ks = 0;
        select_lightning_topk(q, comp, iq, iw, pos0, M, ratio, k == pick, k == restricted ? cand : nullptr,
                              k == restricted ? kb : 0, k == pick ? o[arm].cand : nullptr, kbo, o[arm].top, ks,
                              o[arm].scores, 256 * S, o[arm].ids, 256 * S, kTopK, kCandBlockSize, B, true, dpas, stages,
                              true, true, merge, fast_r);
        return {kbo, ks};
    }
    // Fills cand for the restricted runs of (M, pos0) and returns the width.
    int lists(int M, int pos0, int ratio, Lists l) {
        const int nb = detail::ceil_div((pos0 + M) / ratio, kCandBlockSize);
        if (l == from_pick) {
            const int kb = run(M, pos0, ratio, pick, 0, 0, false, false).first;
            q.memcpy(cand, o[0].cand, size_t(M) * kb * 4).wait_and_throw();
            return kb;
        }
        const int kb = l == dirty ? std::clamp(nb / 2, 6, B) : std::min(nb, B);
        std::vector<int32_t> v(size_t(M) * kb);
        for (int m = 0; m < M; ++m)
            for (int j = 0; j < kb; ++j) {
                int32_t& x = v[size_t(m) * kb + j];
                x = l == spread ? int((uint64_t(j) * nb + mix(m * 4099 + j) % unsigned(nb)) / kb) : int(mix(m * 4099 + j) % unsigned(nb));
                if (l == dirty && j % 6 == 1) x = -1;
                if (l == dirty && j % 6 == 2) x = nb + j % 3;
                if (l == dirty && j % 6 == 4) x = v[size_t(m) * kb + j - 1];
            }
        if (l == dirty) for (int j = 0; j < kb; ++j) v[j] = j % 2 ? -7 : INT32_MAX;   // query 0 has no candidate
        if (l == dirty) v[kb - 1 + (M > 1 ? kb : 0)] = nb - 1;                          // the partial last block
        q.memcpy(cand, v.data(), v.size() * 4).wait();
        return kb;
    }
    std::vector<uint32_t> host[2];
    size_t diff(const void* a, const void* b, size_t n) {
        q.wait_and_throw();
        for (auto& h : host) h.resize(n);
        q.memcpy(host[0].data(), a, n * 4).wait();
        q.memcpy(host[1].data(), b, n * 4).wait();
        size_t bits = 0;
        for (size_t i = 0; i < n; ++i) bits += std::popcount(host[0][i] ^ host[1][i]);
        return bits;
    }
    size_t compare(int M, int pos0, int ratio, Kind k, int kb, bool merge, bool fast_r, bool dpas = true) {
        for (auto& x : o) {
            q.memset(x.scores, 0xff, 256 * S * 4);
            q.memset(x.ids, 0x5a, 256 * S * 4);   // a stale but plausible carry
            q.memset(x.top, 0xff, (MM * kTopK + GUARD) * 4);
            q.memset(x.cand, 0xff, (size_t(MM) * B + GUARD) * 4);
        }
        const auto a = run(M, pos0, ratio, k, kb, 0, false, false, 7u, dpas);
        const auto b = run(M, pos0, ratio, k, kb, 1, merge, fast_r, 7u, dpas);
        return size_t(a != b) + diff(o[0].top, o[1].top, MM * kTopK + GUARD) +
               diff(o[0].cand, o[1].cand, size_t(MM) * B + GUARD);
    }
    template<class F> double cold(F&& f) {   // read-only eviction, so no write-back is billed to the timed call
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
    template<class F, class G> std::pair<double, double> abba(int rounds, F&& f, G&& g) {
        std::vector<double> x, y;
        cold(f), cold(g);
        for (int r = 0; r < rounds; ++r) {
            x.push_back(cold(f)); y.push_back(cold(g));
            y.push_back(cold(g)); x.push_back(cold(f));
        }
        return {med(x), med(y)};
    }
};

int gate(Bench& b) {
    size_t cases = 0, bad = 0, bits = 0;
    const auto check = [&](size_t d, const std::string& what) {
        ++cases;
        bits += d;
        if (d && bad++ < 12) std::printf("  DIFF %s: %zu bits\n", what.c_str(), d);
    };
    for (int kind : {0, 1, 2}) {
        b.data(kind);
        for (int M : {1, 7, 32, 96, 256, 300, 352, 512}) for (int nc : {1, 9, 300, 512, 2047, 2049, 4096, 10001, 16384, 33000, 65535})
            for (int ratio : {1, 2}) {
                if (nc > 40000 && (ratio == 2 || M == 300)) continue;
                const int pos0 = std::max(0, nc * ratio + (ratio == 2 && M % 2) - M);
                if ((pos0 + M) / ratio > CAP) continue;
                const auto name = [&](const char* s) {
                    return std::string(s) + " data=" + std::to_string(kind) + " M=" + std::to_string(M) + " n=" +
                           std::to_string(nc) + " ratio=" + std::to_string(ratio);
                };
                check(b.compare(M, pos0, ratio, plain, 0, true, true), name("plain"));
                check(b.compare(M, pos0, ratio, pick, 0, true, true), name("pick"));
                if ((pos0 + M) / ratio == 0) continue;
                for (Lists l : {from_pick, spread, dirty}) {
                    const int kb = b.lists(M, pos0, ratio, l);
                    check(b.compare(M, pos0, ratio, restricted, kb, true, true), name("restricted A1+A2 ") + " " + list_name[l]);
                    check(b.compare(M, pos0, ratio, restricted, kb, true, false), name("restricted A1 ") + " " + list_name[l]);
                    check(b.compare(M, pos0, ratio, restricted, kb, false, true), name("restricted A2 ") + " " + list_name[l]);
                }
                if (M == 32 && nc < 5000) check(b.compare(M, pos0, ratio, pick, 0, true, true, false), name("pick, Lossless scorer"));
            }
    }
    // The comparison itself must be able to fail.
    b.data(0);
    b.run(256, 8192 - 256, 1, plain, 0, 0, false, false);
    b.q.memset(b.iq + 9 * IQ, 0, 4000).wait();
    b.run(256, 8192 - 256, 1, plain, 0, 1, true, true);
    const bool caught = b.diff(b.o[0].top, b.o[1].top, 256 * kTopK) != 0;
    std::printf("%s gate %zu/%zu cases, diff_bits=%zu, negative control %s\n", bad || !caught ? "FAIL" : "PASS",
                cases - bad, cases, bits, caught ? "caught" : "MISSED");
    return bad || !caught;
}

void bench(Bench& b, int rounds) {
    std::printf("%-10s %-9s %5s %3s | %8s -> %8s  A1      | A2 -> %8s        | A1+A2 %8s\n", "kind", "lists", "n", "M",
                "base us", "A1", "us", "us");
    for (int nc : {2048, 8192, 16384, 32768, 65536}) for (Kind k : {plain, pick, restricted})
        for (Lists l : {from_pick, spread}) for (int M : {1, 8, 32, 256}) {
            if (k != restricted && l != from_pick) continue;
            const int pos0 = nc - M, kb = k == restricted ? b.lists(M, pos0, 1, l) : 0;
            const auto call = [&](bool m, bool r) { return [&, m, r] { b.run(M, pos0, 1, k, kb, m || r, m, r); }; };
            const auto x = b.abba(rounds, call(false, false), call(true, false));
            std::printf("%-10s %-9s %5d %3d | %8.1f -> %8.1f  %.3fx", kind_name[k], k == restricted ? list_name[l] : "-", nc, M,
                        x.first, x.second, x.first / x.second);
            if (k == restricted && M >= detail::kTopkBatchMin) {
                const auto y = b.abba(rounds, call(false, false), call(false, true));
                const auto z = b.abba(rounds, call(false, false), call(true, true));
                std::printf(" | %8.1f  %.3fx | %8.1f  %.3fx", y.second, y.first / y.second, z.second, z.first / z.second);
            }
            std::puts("");
            std::fflush(stdout);
        }
}

// Masks are timed apart, each cold: 1 dedup, 2 score, 4 merge (over the scores the run before left), 7 everything.
void stage_table(Bench& b, int rounds) {
    std::printf("%-10s %5s %-8s %-9s | %8s %8s %8s %8s us\n", "kind", "n", "scorer", "arm", "dedup", "score", "merge", "all");
    for (int nc : {8192, 16384, 32768, 65536}) for (Kind k : {plain, pick, restricted}) for (bool dpas : {true, false}) {
        const int M = 256, pos0 = nc - M, kb = k == restricted ? b.lists(M, pos0, 1, from_pick) : 0;
        for (int arm : {0, 1}) {
            double t[4];
            int i = 0;
            for (unsigned st : {1u, 2u, 4u, 7u}) {
                std::vector<double> v;
                b.run(M, pos0, 1, k, kb, arm, arm, arm, 7u, dpas);
                for (int r = 0; r < rounds; ++r) v.push_back(b.cold([&] { b.run(M, pos0, 1, k, kb, arm, arm, arm, st, dpas); }));
                t[i++] = med(v);
            }
            std::printf("%-10s %5d %-8s %-9s | %8.1f %8.1f %8.1f %8.1f\n", kind_name[k], nc, dpas ? "dpas" : "fp32",
                        arm ? "wave30e" : "baseline", k == restricted ? t[0] : 0.0, t[1], t[2], t[3]);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main(int ac, char** av) try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::ext::intel::info::device::pci_address>().find("a3:00") == std::string::npos)
        throw std::runtime_error("Card 4 only");
    const std::string mode = ac > 1 ? av[1] : "gate";
    const int rounds = ac > 2 ? std::atoi(av[2]) : 8;
    if (rounds <= 0) throw std::invalid_argument("rounds must be positive");
    Bench b(q);
    if (mode == "gate") return gate(b);
    if (mode == "abba") return bench(b, rounds), 0;
    if (mode == "ties") {
        for (int kind : {1, 2}) {
            b.data(kind);
            for (int nc : {8192, 65536}) for (Kind k : {plain, pick}) {
                const auto x = b.abba(rounds, [&] { b.run(256, nc - 256, 1, k, 0, 0, false, false); },
                                      [&] { b.run(256, nc - 256, 1, k, 0, 1, true, true); });
                std::printf("%-6s %-6s n=%5d M=256 %8.1f -> %8.1f us  %.3fx\n", kind == 1 ? "ties" : "rising", kind_name[k], nc,
                            x.first, x.second, x.first / x.second);
            }
        }
        return 0;
    }
    if (mode == "stages") return stage_table(b, rounds), 0;
    throw std::invalid_argument("unknown mode " + mode);
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC %s\n", e.what());
    return 2;
}
#endif   // W30E_CONF
#endif
