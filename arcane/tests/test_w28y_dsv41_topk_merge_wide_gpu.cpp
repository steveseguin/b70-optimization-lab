// Wave-28Y (Card 4): the top-k merge of launches with at most 64 groups on 512 / 1024 lanes against 256 lanes.
// Modes: gate (memcmp of every output and all scratch) | abba [rounds] (cold, whole call and merge alone).
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED test_w28y_dsv41_topk_merge_wide_gpu"); return 0; }
#else
#include "xe2_dsv41_wide_attn.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
using hf = sycl::half;
namespace {
constexpr int W = 16, R = 72, B = kCandTopKBlocks, S = detail::kTile + kTopK + B, IQ = kIdxHeads * kIdxDim, GUARD = 64;
constexpr int CAP = 8200;   // compressed rows
enum Kind { plain, pick, restricted };
const char* kind_name[] = {"PLAIN", "PICK", "RESTRICTED"};

uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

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
    template<class T> void fill(T* p, size_t n, uint32_t seed, float s) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
            p[i] = T((float(r & 0xffff) + float(r >> 16)) / 65536.f * s - s);
        }).wait();
    }
    explicit Bench(sycl::queue& queue) : q(queue) {
        comp = get<hf>(size_t(CAP) * kCompRowHalfs);   // one cache for every slot; slots start at different rows
        iq = get<float>(R * IQ);
        iw = get<float>(R * kIdxHeads);
        cand = get<int32_t>(size_t(R) * B);
        for (auto& x : o) x = {get<float>(R * S + GUARD), get<int32_t>(R * S + GUARD), get<int32_t>(R * kTopK + GUARD),
                               get<int32_t>(R * B + GUARD)};
        evict = get<uint32_t>(evict_words);
        sink = get<uint32_t>(16);
        q.memset(evict, 0, evict_words * 4).wait();
        fill(comp, size_t(CAP) * kCompRowHalfs, 1, 1.7f);
        fill(iq, R * IQ, 2, 1.7f);
        fill(iw, R * kIdxHeads, 3, .02f);
        // Exact ties: rows 32..63 repeat rows 0..31. A zero query scores every row the same.
        q.memcpy(comp + 32 * kCompRowHalfs, comp, 32 * kCompRowHalfs * sizeof(hf)).wait();
        q.memset(iq + 2 * IQ, 0, IQ * 4).wait();
    }
    ~Bench() { q.wait(); for (void* p : mem) sycl::free(p, q); }

    // A ragged list holds a duplicate, an empty entry and an out-of-range block.
    int lists(int rows, int nb, bool ragged) {
        const int kb = std::clamp(nb, 5, B);
        std::vector<int32_t> v(size_t(rows) * B, -1);
        for (int m = 0; m < rows; ++m) {
            for (int j = 0; j < kb; ++j) v[size_t(m) * kb + j] = ragged ? int((j * 37u + m) % unsigned(nb)) : (j < nb ? j : -1);
            if (ragged) v[size_t(m) * kb + 1] = -1, v[size_t(m) * kb + 2] = nb + 3, v[size_t(m) * kb + 4] = v[size_t(m) * kb];
        }
        q.memcpy(cand, v.data(), v.size() * 4).wait();
        return kb;
    }
    WideTopkSlots slots(int M, int nc, int ratio, Kind k, bool ragged, int arm, int kb) {
        WideTopkSlots s{};
        for (int m = 0; m < M; ++m) {
            const int n = ragged ? std::max(ratio == 1 ? 1 : 0, nc - 7 * m * (m % 3)) : nc;
            s.comp_rows_f16[m] = n ? comp + size_t(std::min(m, CAP - n)) * kCompRowHalfs : nullptr;
            s.n_comp[m] = n;
            s.pos[m] = ratio == 2 ? std::max(0, 2 * n - 1 + (n ? m % 2 : 0)) : n - 1;
            const bool list = k == restricted && n;
            s.k_blk_in[m] = list ? kb : 0;
            s.cand_in[m] = list ? cand + size_t(m) * kb : nullptr;
            s.topk_out[m] = n ? o[arm].top + m * kTopK : nullptr;
            s.cand_out[m] = k == pick && n ? o[arm].cand + m * B : nullptr;
        }
        return s;
    }
    void wide(WideTopkSlots& s, int M, int ratio, Kind k, int arm, bool dpas = true) {
        if (!select_lightning_topk_wide(q, s, iq, iw, M, ratio, k == pick, o[arm].scores, size_t(M) * S, o[arm].ids,
                                        size_t(M) * S, kTopK, kCandBlockSize, B, true, dpas, true, arm == 1))
            throw std::runtime_error("wide declined");
    }
    // slots = 1: M consecutive rows, the last of which sees nc compressed rows.
    std::pair<int, int> single(int M, int nc, int ratio, Kind k, int arm, int kb, unsigned stages = 7u) {
        int kbo = 0, ks = 0;
        select_lightning_topk(q, comp, iq, iw, nc * ratio - M, M, ratio, k == pick, k == restricted ? cand : nullptr,
                              k == restricted ? kb : 0, k == pick ? o[arm].cand : nullptr, kbo, o[arm].top, ks,
                              o[arm].scores, R * S, o[arm].ids, R * S, kTopK, kCandBlockSize, B, true, true, stages,
                              true, arm == 1);
        return {kbo, ks};
    }
    void clear() {
        for (auto& x : o) {
            q.memset(x.scores, 0xff, (R * S + GUARD) * 4);
            q.memset(x.ids, 0xff, (R * S + GUARD) * 4);
            q.memset(x.top, 0xff, (R * kTopK + GUARD) * 4);
            q.memset(x.cand, 0xff, (R * B + GUARD) * 4);
        }
        q.wait();
    }
    std::vector<uint32_t> host[2];
    bool eq(const void* a, const void* b, size_t n) {
        q.wait();
        host[0].resize(n); host[1].resize(n);
        q.memcpy(host[0].data(), a, n * 4).wait();
        q.memcpy(host[1].data(), b, n * 4).wait();
        return !std::memcmp(host[0].data(), host[1].data(), n * 4);
    }
    bool same() {
        q.wait_and_throw();
        return eq(o[0].top, o[1].top, R * kTopK + GUARD) && eq(o[0].cand, o[1].cand, R * B + GUARD) &&
               eq(o[0].scores, o[1].scores, R * S + GUARD) && eq(o[0].ids, o[1].ids, R * S + GUARD);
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
template<class F> void abba(Bench& b, int rounds, const char* tag, Kind k, int nc, int M, F&& f) {
    std::vector<double> x, y;
    for (int i = 0; i < 2; ++i) b.cold([&] { f(0); }), b.cold([&] { f(1); });
    for (int r = 0; r < rounds; ++r) {
        x.push_back(b.cold([&] { f(0); })); y.push_back(b.cold([&] { f(1); }));
        y.push_back(b.cold([&] { f(1); })); x.push_back(b.cold([&] { f(0); }));
    }
    std::printf("%-12s %-10s n=%d M=%-2d  256: %6.1f  wide: %6.1f us  %.3fx\n", tag, kind_name[k], nc, M, med(x), med(y),
                med(x) / med(y));
    std::fflush(stdout);
}
} // namespace

int main(int ac, char** av) try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (q.get_device().get_info<sycl::ext::intel::info::device::pci_address>().find("a3:00") == std::string::npos)
        throw std::runtime_error("Card 4 only");
    const std::string mode = ac > 1 ? av[1] : "gate";
    const int rounds = ac > 2 ? std::atoi(av[2]) : 10;
    if (rounds <= 0) throw std::invalid_argument("rounds must be positive");
    Bench b(q);
    if (mode == "gate") {
        int cases = 0, bad = 0;
        const auto check = [&](bool ok, const char* what, int M, int nc, int ratio, Kind k) {
            ++cases;
            if (!ok && bad++ < 10) std::printf("  DIFF %s M=%d n=%d ratio=%d %s\n", what, M, nc, ratio, kind_name[k]);
        };
        // 5000 and 8192 rows take two tiles, so the first merge writes the carry that the second one reads.
        for (int nc : {1, 256, 1550, 2048, 4096, 5000, 8192}) for (int ratio : {1, 2}) for (Kind k : {plain, pick, restricted}) {
            for (int M = 1; M <= W; ++M) for (bool ragged : {false, true}) {
                const int kb = b.lists(R, (nc + 7) / 8, ragged);
                b.clear();
                WideTopkSlots s[2] = {b.slots(M, nc, ratio, k, ragged, 0, kb), b.slots(M, nc, ratio, k, ragged, 1, kb)};
                b.wide(s[0], M, ratio, k, 0); b.wide(s[1], M, ratio, k, 1);
                check(b.same() && !std::memcmp(s[0].k_sel_out, s[1].k_sel_out, sizeof s[0].k_sel_out) &&
                      !std::memcmp(s[0].k_blk_out, s[1].k_blk_out, sizeof s[0].k_blk_out), ragged ? "wide ragged" : "wide", M, nc, ratio, k);
            }
            // slots = 1. 32 rows with PICK and 64 without are the last widened launches; 33 / 65 stay at 256 lanes.
            for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 33, 64, 65}) {
                if (nc * ratio < M) continue;
                const int kb = b.lists(R, (nc + 7) / 8, M % 2);
                b.clear();
                const auto x = b.single(M, nc, ratio, k, 0, kb), y = b.single(M, nc, ratio, k, 1, kb);
                check(b.same() && x == y, "single", M, nc, ratio, k);
            }
        }
        // The comparison itself must be able to fail.
        b.clear();
        b.single(4, 1550, 1, plain, 0, 0);
        q.memset(b.iq + 100, 0, 4000).wait();
        b.single(4, 1550, 1, plain, 1, 0);
        const bool caught = !b.same();
        std::printf("%s gate memcmp %d/%d, negative control %s\n", bad || !caught ? "FAIL" : "PASS", cases - bad, cases,
                    caught ? "caught" : "MISSED");
        return bad || !caught;
    }
    for (Kind k : {plain, pick, restricted}) for (int nc : {256, 1550, 2048, 4096}) {
        const int kb = b.lists(R, (nc + 7) / 8, false);
        for (int M : {2, 4, 8, 16}) {
            WideTopkSlots s[2] = {b.slots(M, nc, 1, k, false, 0, kb), b.slots(M, nc, 1, k, false, 1, kb)};
            abba(b, rounds, "wide", k, nc, M, [&](int arm) { b.wide(s[arm], M, 1, k, arm); });
        }
        for (int M : {1, 6, 32, 64}) {
            abba(b, rounds, "single", k, nc, M, [&](int arm) { b.single(M, nc, 1, k, arm, kb); });
            abba(b, rounds, "single-merge", k, nc, M, [&](int arm) { b.single(M, nc, 1, k, arm, kb, 4u); });
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC %s\n", e.what());
    return 2;
}
#endif
