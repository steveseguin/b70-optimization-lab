// Wave-35 (Card 4 only, PCI a3:00): wide steps of 65..128 slots (3 or 4 slices of at most 32), and 64 as the reference width.
//   (no argument)  gate, then abba
//   top-k      select_lightning_topk_wide, the shipped route           FP16 / FP4, plain / pick / mixed candidate lists
//   commit     try_commit_wide, four tokens in a row, ratio 2          FP16 / FP4
//   mirror     plan / pack / scatter of the source-20 rows             FP16 / FP4, against rows moved by the host
//   attention  try_attend_wide_woa_int8 -> INT8 codes and scales       FP16 / FP4, ratio 0 / 1 / 2:
//              one woa_rows(attn, M) against calls of 32 slots, and byte for byte against the blocks of
//              B70_DSV41_WIDE64_WOA_ONCE=0, on a poisoned buffer; the 2..4 blocks of =0 are checked for their own layout
//   wo_a+wo_b  Q8_0_P and Q6_K: the one pass bit for bit against the SAME kernels run on each slice. The =0 path uses other
//              kernels (try_wo_ab_prequant), so its bits can not be equal; both are measured against an FP32 product.
//   abba       cold DRAM, A/B/B/A, wo_a + wo_b: one pass per slice against one pass. Reported, not a gate.
// The oracles of the first and the fourth item never cut a batch where the launcher under test does (windows(), below).
//
// 29 kernels are launched, but the headers hold many more: build for JIT with one image per kernel. No deepseek41_graph.hpp.
// From the repository root:
//   icpx -std=c++20 -O2 -fsycl -fsycl-device-code-split=per_kernel -fp-model=precise -ffp-contract=off
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Iarcane/include -Iarcane/include/runtime
//     -Iarcane/include/loaders -Iarcane/include/kernels/attention -Iarcane/include/kernels/quant -Iarcane/include/kernels/dpas
//     -Iarcane/include/kernels/moe -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc
//     -Iarcane/include/kernels/sampling -Iarcane/src/models
//     arcane/tests/test_w35_dsv41_s128_gpu.cpp -o /tmp/test_w35_dsv41_s128_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 /tmp/test_w35_dsv41_s128_gpu
#include <cstdio>
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::puts("SKIPPED: W35_S128_GPU needs an Xe2 (BMG) SYCL GPU build");
    return 0;
}
#else
#include <sycl/sycl.hpp>
#include "xe2_dsv41_kv_fp4.hpp"
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_commit_fast.hpp"
#include "deepseek41_mla_int8_fast.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
#include "deepseek41_q8p_int8_fast.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace at = b70::dsv41_attn;
namespace cf = b70::dsv41_commit_fast;
namespace kv4 = b70::dsv41_kv_fp4;
namespace mf = b70::dsv41_mla_fast;
namespace i8 = b70::dsv41_q8p_int8;
namespace k8 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;

namespace {
constexpr int S = at::kMaxWideSlots, NC = 1088, L = 4;   // L: weight copies, so that the abba reads each one cold
static_assert(S == 128 && at::kWide32Slots == 32 && cf::kSlots == S && cf::kKernelSlots == 32 && mf::kWideKernelSlots == 32);
constexpr int kWidths[] = {64, 65, 96, 127, 128};
constexpr size_t Rw = size_t(at::kHeads) * at::kHeadDim, RING = size_t(at::kSwa) * at::kHeadDim;
constexpr size_t GUARD = 4096;                           // bytes behind every output buffer
constexpr uint32_t kPoison[] = {0xdeadbeefu, 0x7fc0dead};   // the second one is a NaN
static_assert(Rw == size_t(i8::kQDim) && Rw % 4 == 0);

size_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}
template <class F>
bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

using Words = std::vector<uint32_t>;
size_t diff_words(const Words& a, const Words& b) {
    if (a.size() != b.size()) return a.size() + b.size();
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}
size_t diff_words(const uint32_t* a, const uint32_t* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
    return d;
}
void same(size_t diff, const std::string& what) { check(diff == 0, what + " diff_words=" + std::to_string(diff)); }

// The rows of the slices that attention and wo_a must agree on, written out here and not taken from wide32_even_slice.
std::vector<int> parts(int M) {
    switch (M) {
    case 64: return {32, 32};
    case 65: return {22, 22, 21};
    case 96: return {32, 32, 32};
    case 127: return {32, 32, 32, 31};
    case 128: return {32, 32, 32, 32};
    }
    throw std::logic_error("no slices written down for M=" + std::to_string(M));
}
// Oracle calls of 32 slots that cover [0, M), none but the first and the last starting where a slice may start. Row m is
// taken from the last window that starts at or before it.
std::vector<int> windows(int M) {
    std::vector<int> w{0};
    for (int s = 20; w.back() + 32 < M; s += 32) w.push_back(std::min(s, M - 32));
    return w;
}
int window_of(const std::vector<int>& w, int m) {
    int j = 0;
    while (j + 1 < int(w.size()) && w[size_t(j) + 1] <= m) ++j;
    return j;
}

struct Pool {
    sycl::queue& q;
    std::vector<void*> v;
    explicit Pool(sycl::queue& queue) : q(queue) {}
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() {
        try { q.wait(); } catch (...) {}
        for (void* p : v) sycl::free(p, q);
    }
    template <class T> T* get(size_t n) {
        v.reserve(v.size() + 1);
        T* p = sycl::aligned_alloc_device<T>(256, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    template <class T> void wr(T* p, const std::vector<T>& h) { q.memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw(); }
    template <class T> void fill(T* p, size_t n, uint32_t seed, float scale, float add = 0.f) {   // host values, no kernel
        std::vector<T> h(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
            h[i] = T((float(r & 0xffff) + float(r >> 16)) / 65536.f * scale - scale + add);
        }
        wr(p, h);
    }
    void poison(void* p, size_t bytes, uint32_t word) { q.wait_and_throw(); wr(static_cast<uint32_t*>(p), Words(bytes / 4, word)); }
    Words rd(const void* p, size_t bytes) {
        q.wait_and_throw();
        Words h(bytes / 4);
        q.memcpy(h.data(), p, h.size() * 4).wait_and_throw();
        return h;
    }
};

// Position of slot m: empty and short windows, a wrap of the ring, long histories.
int position(int m, int ratio) {
    const int base[8] = {0, 3, 126, 127, 128, 255, 890 + m, 1023};
    const int p = base[(m * 3 + m / 8) % 8];
    return ratio == 2 ? 2 * p + m % 2 : p;
}

// Compressed rows, FP16 and FP4 (not the same values). They are only read, so the slots share 37 banks: 37 and 32 have no
// common factor, so slots of the same row in two slices never share one.
struct Rows {
    static constexpr int BANKS = 37;
    kv4::Fp4SlabLayout l{size_t(NC)};
    size_t step = (l.total_bytes + 255) / 256 * 256;
    hf* f16;
    uint8_t* fp4;
    explicit Rows(Pool& p) {
        f16 = p.get<hf>(size_t(BANKS) * NC * at::kCompRowHalfs);
        p.fill(f16, size_t(BANKS) * NC * at::kCompRowHalfs, 11, 1.3f);
        std::vector<uint8_t> h(size_t(BANKS) * step, 0);   // random codes, scales for values of about one
        for (size_t b = 0; b < size_t(BANKS); ++b) {
            uint8_t* s = h.data() + b * step;
            const auto plane = [&](size_t at0, size_t bytes, auto&& f) {
                for (size_t i = 0; i < bytes; ++i) s[at0 + i] = uint8_t(f(mix(uint32_t((b * step + at0 + i) * 0x9E3779B9u) ^ 77u) >> 7));
            };
            const auto any = [](uint32_t r) { return r & 255u; };
            plane(l.comp_data_offset, size_t(NC) * kv4::kCompDataBytes, any);
            plane(l.comp_scale_offset, size_t(NC) * kv4::kCompScaleBytes, [](uint32_t r) { return 30u + r % 10u; });
            plane(l.idx_data_offset, size_t(NC) * kv4::kIdxDataBytes, any);
            plane(l.idx_scale_offset, size_t(NC) * kv4::kIdxScaleBytes, [](uint32_t r) { return 124u + r % 3u; });
        }
        fp4 = p.get<uint8_t>(h.size());
        p.wr(fp4, h);
    }
    hf* row(int m) const { return f16 + size_t(m % BANKS) * NC * at::kCompRowHalfs; }
    uint8_t* slab(int m) const { return fp4 + size_t(m % BANKS) * step; }
};

struct RefProduct {   // y[m, n] = sum_k W[n, k] x[m, (n / N) K + k]
    const float *W, *x;
    float* y;
    size_t N, K, G;
    void operator()(sycl::id<2> i) const {
        const float *w = W + i[1] * K, *r = x + (i[0] * G + i[1] / N) * K;
        float s = 0.f;
        for (size_t k = 0; k < K; ++k) s += w[k] * r[k];
        y[i[0] * G * N + i[1]] = s;
    }
};

// ------------------------------------------------------------------------------------------------------ top-k
struct Topk {
    enum Kind { plain, pick, mixed };
    static constexpr const char* kKind[] = {"plain", "pick", "mixed"};
    static constexpr int B = at::kCandTopKBlocks, SR = at::detail::kTile + at::kTopK + B, IQ = at::kIdxHeads * at::kIdxDim;
    static constexpr size_t TOP = size_t(S) * at::kTopK * 4 + GUARD, CAND = size_t(S) * B * 4 + GUARD;
    Pool p;
    const Rows& rows;
    float *iq, *iw;
    int32_t* lists;
    struct Out { float* scores; int32_t *ids, *top, *cand; } o[2];

    Topk(sycl::queue& q, const Rows& r) : p(q), rows(r) {
        iq = p.get<float>(size_t(S) * IQ);
        iw = p.get<float>(size_t(S) * at::kIdxHeads);
        lists = p.get<int32_t>(size_t(S) * B);
        p.fill(iq, size_t(S) * IQ, 21, 1.7f);
        p.fill(iw, size_t(S) * at::kIdxHeads, 22, .02f, .01f);
        for (auto& x : o) x = {p.get<float>(size_t(S) * SR), p.get<int32_t>(size_t(S) * SR), p.get<int32_t>(TOP / 4), p.get<int32_t>(CAND / 4)};
    }
    int blocks(int m, int ratio, Kind k) const {   // odd slots of a mixed batch bring a candidate list
        const int nc = (position(m, ratio) + 1) / ratio;
        return nc && k == mixed && m % 2 ? std::clamp((nc + 7) / 8 - m % 7, 5, B) : 0;
    }
    void set_lists(int ratio, Kind k) {
        std::vector<int32_t> h(size_t(S) * B, -1);
        for (int m = 0; m < S; ++m) {
            const int nb = ((position(m, ratio) + 1) / ratio + 7) / 8, kb = blocks(m, ratio, k);
            int32_t* l = h.data() + size_t(m) * B;
            for (int j = 0; j < kb; ++j) l[j] = int((uint32_t(j) * 37u + uint32_t(m)) % uint32_t(nb));
            if (kb) { l[1] = -1; l[2] = nb + 3; l[kb - 1] = l[0]; }   // an empty entry, one out of range, a duplicate
        }
        p.wr(lists, h);
    }
    // Rows [first, first + n) as one call; the host outputs land in `all`. dup: this row writes where row 3 does.
    void run(int first, int n, int ratio, Kind k, bool fp4, int arm, at::WideTopkSlots& all, int dup = -1) {
        at::WideTopkSlots s{};
        for (int i = 0; i < n; ++i) {
            const int m = first + i, pos = position(m, ratio), kb = blocks(m, ratio, k);
            if (fp4) s.fp4.slab[i] = rows.slab(m);
            else s.comp_rows_f16[i] = rows.row(m);
            s.pos[i] = pos;
            s.n_comp[i] = (pos + 1) / ratio;
            s.k_blk_in[i] = kb;
            s.cand_in[i] = kb ? lists + size_t(m) * B : nullptr;
            s.topk_out[i] = o[arm].top + size_t(m == dup ? 3 : m) * at::kTopK;
            s.cand_out[i] = k == pick ? o[arm].cand + size_t(m) * B : nullptr;
        }
        if (fp4) s.fp4.rows = NC;
        const size_t f = size_t(first), cap = size_t(n) * SR;
        if (!at::select_lightning_topk_wide(p.q, s, iq + f * IQ, iw + f * at::kIdxHeads, n, ratio, k == pick, o[arm].scores + f * SR, cap,
                                            o[arm].ids + f * SR, cap, at::kTopK, at::kCandBlockSize, B, true, true, true))
            throw std::runtime_error("top-k declined");
        for (int i = 0; i < n; ++i) {
            all.k_sel_out[first + i] = s.k_sel_out[i];
            all.k_blk_out[first + i] = s.k_blk_out[i];
            all.k_blk_in[first + i] = s.k_blk_in[i];
        }
    }
    void clear() {
        for (auto& x : o) { p.q.memset(x.top, 0xff, TOP); p.q.memset(x.cand, 0xff, CAND); }
    }
    void gate() {
        for (bool fp4 : {false, true})
            for (int ratio : {1, 2})
                for (Kind k : {plain, pick, mixed}) {
                    set_lists(ratio, k);
                    for (int M : kWidths) {
                        clear();
                        at::WideTopkSlots h[2]{};
                        for (int w : windows(M)) run(w, 32, ratio, k, fp4, 0, h[0]);
                        run(0, M, ratio, k, fp4, 1, h[1]);
                        const std::string id = std::string("topk ") + (fp4 ? "fp4 " : "f16 ") + kKind[k] + " ratio=" + std::to_string(ratio) +
                                               " M=" + std::to_string(M);
                        const Words top = p.rd(o[1].top, TOP);
                        same(diff_words(p.rd(o[0].top, TOP), top), id + " ids");
                        same(diff_words(p.rd(o[0].cand, CAND), p.rd(o[1].cand, CAND)), id + " blocks");
                        size_t d = 0, empty = 0;
                        for (int m = 0; m < S; ++m) {
                            d += h[0].k_sel_out[m] != h[1].k_sel_out[m] || h[0].k_blk_out[m] != h[1].k_blk_out[m] || h[0].k_blk_in[m] != h[1].k_blk_in[m];
                            if (m < M && blocks(m, ratio, k) == 0)   // the first k_sel ids of a slot are rows of its history
                                for (int j = 0; j < h[1].k_sel_out[m]; ++j)
                                    empty += top[size_t(m) * at::kTopK + size_t(j)] >= uint32_t((position(m, ratio) + 1) / ratio);
                        }
                        check(!d, id + " host lengths");
                        check(!empty, id + " every selected id is a row");
                    }
                }
        // One output in two slices is refused before the first launch.
        set_lists(1, plain);
        clear();
        at::WideTopkSlots h{};
        const Words before = p.rd(o[1].top, TOP);
        check(throws([&] { run(0, S, 1, plain, true, 1, h, 100); }) && diff_words(before, p.rd(o[1].top, TOP)) == 0,
              "topk refuses an output shared by slices 0 and 3");
        // The comparison can fail: another query for a slot of the last slice with more than kTopK rows.
        int m = S - 1;
        while (position(m, 1) < 890) --m;
        check(m >= 96, "topk negative control slot");
        run(0, S, 1, plain, true, 1, h);
        const auto row = [&] { return p.rd(o[1].top + size_t(m) * at::kTopK, size_t(at::kTopK) * 4); };
        const Words a = row();
        p.fill(iq + size_t(m) * IQ, size_t(IQ), 99, 1.7f);
        run(0, S, 1, plain, true, 1, h);
        check(diff_words(a, row()) != 0, "topk negative control");
    }
};

// ------------------------------------------------------------------------------------------------------ commit
struct Commit {
    static constexpr int D = at::kHeadDim, IK = at::kIdxDim, CTX = 96, CUT = 24;   // the oracle cuts every 24 rows
    using Caches = std::array<at::CompressedSourceCache, S>;
    Pool p;
    const bool fp4;
    Caches c[2];
    float *kv, *gate_, *cn, *kn, *wk, *sc, *sk;

    Commit(sycl::queue& q, bool f) : p(q), fp4(f) {
        kv = p.get<float>(size_t(S) * D); gate_ = p.get<float>(size_t(S) * D);
        cn = p.get<float>(size_t(D)); kn = p.get<float>(size_t(IK)); wk = p.get<float>(size_t(IK) * D);
        sc = p.get<float>(size_t(S) * D); sk = p.get<float>(size_t(S) * IK);
        p.fill(cn, size_t(D), 3, .5f, 1.f); p.fill(kn, size_t(IK), 4, .5f, 1.f); p.fill(wk, size_t(IK) * D, 5, .05f);
        for (auto& a : c) for (auto& x : a) x.init(q, 2, CTX, fp4);
    }
    ~Commit() {
        try { p.q.wait(); } catch (...) {}
        for (auto& a : c) for (auto& x : a) x.free(p.q);
    }
    void clear() {
        for (auto& a : c) for (auto& x : a) x.reset(p.q);
        p.q.wait_and_throw();
    }
    void state(uint32_t seed) {
        p.fill(kv, size_t(S) * D, seed * 2 + 100, 3.f);
        p.fill(gate_, size_t(S) * D, seed * 2 + 101, 4.f);
    }
    // Rows [first, first + n); slot[m] is the cache of row m.
    bool run(int first, int n, const std::array<int32_t, S>& pos, const std::array<int, S>& slot, int arm) {
        std::array<const at::CompressedSourceCache*, S> cc{};
        std::array<int32_t, S> pp{};
        for (int i = 0; i < std::min(n, S); ++i) {
            cc[size_t(i)] = &c[arm][size_t(slot[size_t(first + i)])];
            pp[size_t(i)] = pos[size_t(first + i)];
        }
        const size_t f = size_t(first);
        int most = 0;
        const auto idx_k = [&](const float* x, float* y, int rows) {
            most = std::max(most, rows);
            p.q.parallel_for(sycl::range<2>(size_t(rows), size_t(IK)), RefProduct{wk, x, y, size_t(IK), size_t(D), 1});
        };
        const bool ok = cf::try_commit_wide(p.q, cc, pp, n, kv + f * D, gate_ + f * D, cn, kn, 1e-6f, sc + f * D, sk + f * IK, idx_k);
        check(most <= cf::kKernelSlots, "commit idx_k sees at most 32 rows");
        return ok;
    }
    size_t diff() {
        size_t d = 0;
        for (size_t s = 0; s < size_t(S); ++s) {
            const auto &a = c[0][s], &b = c[1][s];
            const size_t n = at::CompressedSourceCache::row_store_bytes(a.max_rows, fp4);
            const auto store = [&](const at::CompressedSourceCache& x) { return p.rd(fp4 ? static_cast<const void*>(x.fp4_slab) : x.rows_f16, n); };
            d += diff_words(store(a), store(b)) + diff_words(p.rd(a.pending_kv, size_t(D) * 8), p.rd(b.pending_kv, size_t(D) * 8));
        }
        return d;
    }
    void gate() {
        const std::string id = std::string("commit ") + (fp4 ? "fp4" : "f16") + " ratio=2";
        std::array<int, S> perm{};
        for (int m = 0; m < S; ++m) perm[size_t(m)] = (m * 13 + 5) % S;
        for (int M : kWidths)
            for (int pat = 0; pat < 4; ++pat) {   // positions: mixed; all odd; all even; only the last slot odd
                std::array<int32_t, S> pos{};
                for (int m = 0; m < M; ++m)
                    pos[size_t(m)] = pat == 0 ? int(mix(uint32_t(m * 7 + M)) % (CTX - 8)) : 2 * (m % 40) + (pat == 1 || (pat == 3 && m == M - 1));
                clear();
                bool ok = true;
                for (int step = 0; step < 4; ++step) {   // a pending row of one step is read by the next
                    state(uint32_t(step + pat * 4 + M * 64));
                    for (int first = 0; first < M; first += CUT) ok &= run(first, std::min(CUT, M - first), pos, perm, 0);
                    ok &= run(0, M, pos, perm, 1);
                    for (int m = 0; m < M; ++m) ++pos[size_t(m)];
                }
                const std::string at_ = id + " M=" + std::to_string(M) + " pattern " + std::to_string(pat);
                check(ok, at_ + " accepted");
                same(diff(), at_);
            }
        // One cache in slices 0 and 3, and a batch that is too wide: refused before anything is written.
        clear();
        auto dup = perm;
        dup[100] = perm[3];
        std::array<int32_t, S> pos{};
        for (int m = 0; m < S; ++m) pos[size_t(m)] = m % 80;
        state(7);
        check(!run(0, S, pos, dup, 1) && diff() == 0, id + " refuses a slot shared by slices 0 and 3");
        check(!run(0, S + 1, pos, perm, 1) && diff() == 0, id + " refuses 129 rows");
        check(run(0, S, pos, perm, 1) && diff() != 0, id + " negative control");
    }
};

// ------------------------------------------------------------------------------------------------------ source-20 mirror
void mirror_gate(sycl::queue& q) {
    constexpr int CTX = 96, ROW = cf::kRow;
    constexpr size_t W4 = at::detail::kFp4RowWords, cache = size_t(CTX) * ROW, F16 = S * cache * 2, PK = size_t(S) * ROW * 2, PK4 = size_t(S) * W4 * 4;
    Pool p(q);
    const kv4::Fp4SlabLayout l{size_t(CTX)};
    const size_t step = (l.total_bytes + 255) / 256 * 256;
    hf *src = p.get<hf>(F16 / 2), *dst = p.get<hf>(F16 / 2), *pk[2] = {p.get<hf>(PK / 2), p.get<hf>(PK / 2)};
    uint8_t *src4 = p.get<uint8_t>(S * step), *dst4 = p.get<uint8_t>(S * step);
    uint32_t* pk4[2] = {p.get<uint32_t>(PK4 / 4), p.get<uint32_t>(PK4 / 4)};
    Words h16(F16 / 4), h4(S * step / 4);
    for (size_t i = 0; i < h16.size(); ++i) h16[i] = mix(uint32_t(i) + 31);
    for (size_t i = 0; i < h4.size(); ++i) h4[i] = mix(uint32_t(i) + 32);
    p.wr(reinterpret_cast<uint32_t*>(src), h16);
    p.wr(reinterpret_cast<uint32_t*>(src4), h4);
    const auto behind = [](const Words& w, size_t from) { return std::all_of(w.begin() + std::ptrdiff_t(from), w.end(), [](uint32_t x) { return x == 0x5a5a5a5au; }); };

    for (int M : kWidths)
        for (int pat = 0; pat < 3; ++pat) {   // every slot has a new row; two of three; only the last slot
            std::array<hf*, S> b{}, d{};
            std::array<uint8_t*, S> b4{}, d4{};
            std::array<at::CommitRange, S> r{};
            int n = 0;
            Words want(h16.size(), 0x33333333u), want4(h4.size(), 0x33333333u);
            for (int m = 0; m < M; ++m) {
                const size_t s = size_t((m * 13 + 5) % S), i = size_t(m), row = mix(uint32_t(m + M)) % CTX;
                b[i] = src + s * cache; d[i] = dst + s * cache;
                b4[i] = src4 + s * step; d4[i] = dst4 + s * step;
                const bool on = pat == 0 || (pat == 1 ? m % 3 != 1 : m == M - 1);
                r[i] = {int(row), int(on)};
                n += on;
                if (!on) continue;
                const auto copy = [](Words& to, const Words& from, size_t byte, size_t bytes) {
                    std::copy_n(from.begin() + std::ptrdiff_t(byte / 4), bytes / 4, to.begin() + std::ptrdiff_t(byte / 4));
                };
                copy(want, h16, (s * cache + row * ROW) * 2, size_t(ROW) * 2);
                copy(want4, h4, s * step + l.comp_data_offset + row * kv4::kCompDataBytes, kv4::kCompDataBytes);
                copy(want4, h4, s * step + l.comp_scale_offset + row * kv4::kCompScaleBytes, kv4::kCompScaleBytes);
                copy(want4, h4, s * step + l.idx_data_offset + row * kv4::kIdxDataBytes, kv4::kIdxDataBytes);
                copy(want4, h4, s * step + l.idx_scale_offset + row * kv4::kIdxScaleBytes, kv4::kIdxScaleBytes);
            }
            const std::string id = " M=" + std::to_string(M) + " pattern " + std::to_string(pat);
            {
                q.memset(dst, 0x33, F16); q.memset(pk[0], 0x5a, PK);
                cf::Source20Plan a, z;
                const bool ok = cf::plan_source20_wide(q, b, CTX, r, M, pk[0], PK, a) && cf::plan_source20_wide(q, d, CTX, r, M, pk[1], PK, z);
                check(ok && a.n == n && z.n == n, "mirror f16 plan" + id);
                if (!ok) continue;
                cf::launch_source20_rows<cf::PackSource20WideKernel>(q, a, pk[0]);
                q.memcpy(pk[1], pk[0], PK);
                cf::launch_source20_rows<cf::ScatterSource20WideKernel>(q, z, pk[1]);
                same(diff_words(p.rd(dst, F16), want), "mirror f16" + id);
                check(behind(p.rd(pk[0], PK), size_t(n) * ROW / 2), "mirror f16 staging bound" + id);
            }
            {
                q.memset(dst4, 0x33, S * step); q.memset(pk4[0], 0x5a, PK4);
                cf::Source20Fp4Plan a, z;
                const bool ok = cf::plan_source20_wide_fp4(q, b4, CTX, r, M, pk4[0], PK4, a) && cf::plan_source20_wide_fp4(q, d4, CTX, r, M, pk4[1], PK4, z);
                check(ok && a.n == n && z.n == n, "mirror fp4 plan" + id);
                if (!ok) continue;
                cf::launch_source20_rows_fp4<cf::PackSource20Fp4Kernel>(q, a, pk4[0]);
                q.memcpy(pk4[1], pk4[0], PK4);
                cf::launch_source20_rows_fp4<cf::ScatterSource20Fp4Kernel>(q, z, pk4[1]);
                same(diff_words(p.rd(dst4, S * step), want4), "mirror fp4" + id);
                check(behind(p.rd(pk4[0], PK4), size_t(n) * W4), "mirror fp4 staging bound" + id);
            }
        }
}

// ------------------------------------------------------------------------------------------------------ wo_a / wo_b
enum Fmt { Q8P, Q6K };
const char* const kFmt[] = {"Q8_0_P", "Q6_K"};

// Random weights in the device layout. wo_a is eight groups of N = 1024, K = 4096, wo_b one of N = 5120, K = 8192.
struct Matrix {
    Fmt f;
    int N, K, G;   // N columns per group
    size_t group_bytes() const { return f == Q8P ? size_t(N) * K / 32 * 34 : size_t(N / 16) * (K / 256) * k8::Q6::WORDS * 4; }
    static hf scale(uint32_t i) { return hf((1.f + 3.f * float(mix(i) & 0xffff) / 65536.f) / 8192.f); }
    std::vector<uint8_t> bytes(uint32_t seed) const {
        std::vector<uint8_t> w(group_bytes() * size_t(G));
        for (size_t i = 0; i < w.size() / 4; ++i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
            std::memcpy(w.data() + i * 4, &r, 4);
        }
        const auto put = [&](size_t off, size_t i) {
            const hf d = scale(uint32_t(i) + seed);
            std::memcpy(w.data() + off + i * 2, &d, 2);
        };
        for (int g = 0; g < G; ++g) {
            const size_t b = size_t(g) * group_bytes();
            if (f == Q8P) for (size_t i = 0; i < size_t(N) * K / 32; ++i) put(b + size_t(N) * K, i);
            else for (size_t t = 0; t < group_bytes() / 3360; ++t)
                for (size_t c = 0; c < 16; ++c) put(b + t * 3360 + 832 * 4, c);
        }
        return w;
    }
    // [G N, K] FP32, written out from the format descriptions, not with the kernel code.
    std::vector<float> decode(const std::vector<uint8_t>& w) const {
        std::vector<float> o(size_t(G) * N * K);
        const auto half_at = [&](size_t off) { hf h; std::memcpy(&h, w.data() + off, 2); return float(h); };
        for (int g = 0; g < G; ++g) {
            const size_t base = size_t(g) * group_bytes(), row0 = size_t(g) * N;
            if (f == Q8P) {
                for (int n = 0; n < N; ++n)
                    for (int kb = 0; kb < K / 32; ++kb) {
                        const float d = half_at(base + size_t(N) * K + (size_t(n) * (K / 32) + kb) * 2);
                        for (int j = 0; j < 32; ++j)
                            o[(row0 + n) * K + kb * 32 + j] = float(int8_t(w[base + size_t(n) * K + kb * 32 + j])) * d;
                    }
                continue;
            }
            for (int tn = 0; tn < N / 16; ++tn)
                for (int tk = 0; tk < K / 256; ++tk) {
                    const size_t t = base + (size_t(tn) * (K / 256) + tk) * 3360;
                    for (int c = 0; c < 16; ++c) {
                        const float d = half_at(t + 832 * 4 + c * 2);
                        for (int k = 0; k < 256; ++k) {
                            const int H = k / 128, p = k / 32 % 4, dw = (k % 32 / 4) * 16 + c, byte = k % 4;
                            const uint8_t lo = w[t + (H * 256 + (p & 1) * 128 + dw) * 4 + byte];
                            const uint8_t hi = w[t + (512 + H * 128 + dw) * 4 + byte];
                            const int code = (lo >> (p / 2 * 4) & 15) | (hi >> (p * 2) & 3) << 4;
                            const int s = int8_t(w[t + (768 + (2 * H + p / 2) * 16 + c) * 4 + (p & 1) * 2 + k % 32 / 16]);
                            o[(row0 + tn * 16 + c) * K + tk * 256 + k] = float((code - 32) * s) * d;
                        }
                    }
                }
        }
        return o;
    }
};

struct Proj {
    Pool p;
    std::array<std::array<uint8_t*, L>, 2> wa{}, wb{};
    float *cat, *out;   // [S, 8192] and [S, 5120] FP32 plus a guard, as rk.cat and rk.attn_out
    hf* q5k;            // [S, 8192] FP16 plus a guard, as rk.q5k_hf
    static constexpr size_t kCat = S * size_t(i8::kOCat) * 4 + GUARD, kOut = S * size_t(i8::kEmbd) * 4 + GUARD,
                            kQ5 = S * size_t(i8::kOCat) * 2 + GUARD;
    static Matrix wo_a(Fmt f) { return {f, i8::kOLora, i8::kOIn, i8::kOGroups}; }
    static Matrix wo_b(Fmt f) { return {f, i8::kEmbd, i8::kOCat, 1}; }

    explicit Proj(sycl::queue& q) : p(q) {
        for (Fmt f : {Q8P, Q6K}) {
            const auto a = wo_a(f).bytes(uint32_t(f) * 2 + 1), b = wo_b(f).bytes(uint32_t(f) * 2 + 2);
            for (int l = 0; l < L; ++l) {
                p.wr(wa[f][size_t(l)] = p.get<uint8_t>(a.size()), a);
                p.wr(wb[f][size_t(l)] = p.get<uint8_t>(b.size()), b);
            }
        }
        cat = p.get<float>(kCat / 4);
        out = p.get<float>(kOut / 4);
        q5k = p.get<hf>(kQ5 / 2);
    }

    // DeepSeek41Graph::project_woa_int8 with every option at its default. The layout follows woa_once_enabled().
    void graph(Fmt f, int l, float* attn, int M) const {
        const uint8_t *a = wa[f][size_t(l)], *b = wb[f][size_t(l)];
        const bool once = M > mf::kWideKernelSlots && mf::woa_once_enabled();
        for (int i = 0; i < (once ? 1 : at::wide32_slice_count(M)); ++i) {
            const at::WideSlice x = once ? at::WideSlice{0, M} : at::wide32_even_slice(M, i);
            const size_t first = size_t(x.first);
            const auto rows = once ? mf::woa_rows(attn, M) : mf::woa_wide_rows(attn, M, i);
            float *c = cat + first * i8::kOCat, *y = out + first * i8::kEmbd;
            if (f == Q6K ? k8::try_wo_ab_prequant(p.q, a, b, rows, c, y, x.count) : i8::try_wo_ab_prequant(p.q, a, b, rows, c, y, x.count))
                continue;
            auto* c_hf = reinterpret_cast<hf*>(c);
            hf* h = q5k + first * i8::kOCat;
            const bool ok = f == Q6K
                ? k8::try_wo_a_prequant(p.q, a, rows, h, x.count) && k8::try_wo_b(p.q, b, h, c, y, x.count)
                : i8::try_wo_a_prequant(p.q, a, rows, c_hf, x.count) &&
                      i8::try_wo_b(p.q, b, c_hf, c_hf + size_t(x.count) * i8::kOCat, y, x.count);
            if (!ok) throw std::runtime_error("projection declined M=" + std::to_string(M));
        }
    }
    // The kernels of the one pass over M rows, on each of the blocks of woa_wide_rows.
    void oracle(Fmt f, float* attn, int M) const {
        const uint8_t *wA = wa[f][0], *wB = wb[f][0];
        size_t first = 0;
        int i = 0;
        for (const int n : parts(M)) {
            const auto r = mf::woa_wide_rows(attn, M, i++);
            float* const y = out + first * i8::kEmbd;
            hf* const c = f == Q6K ? q5k + first * i8::kOCat : reinterpret_cast<hf*>(cat + first * i8::kOCat);
            void* const scratch = f == Q6K ? static_cast<void*>(cat + first * i8::kOCat) : static_cast<void*>(c + size_t(n) * i8::kOCat);
            const i8::Args<hf> a{wA, nullptr, r.x, r.scale, c, nullptr, nullptr, i8::kOLora, 0, i8::kOIn, n, i8::kOGroups, 0u};
            if (f == Q6K && M <= 64) i8::submit<k8::SplitKernel<k8::Q6, 2, 2, hf>>(p.q, a);
            else if (f == Q6K) k8::submit_team<k8::Q6, 4, 2, hf>(p.q, a);
            else if (i8::team_pipe()) i8::submit<i8::WideTileKernel<i8::Q8Tiles, 4, 2, 128, hf>>(p.q, a);
            else i8::submit<i8::TeamKernel<8, 2, hf>>(p.q, a);
            const auto s = i8::rows_at(scratch, n, i8::kOCat);
            i8::launch_quant(p.q, i8::FromRows<hf>{c}, s, n, i8::kOCat);
            const i8::Args<float> b{wB, nullptr, s.x, s.scale, y, nullptr, nullptr, i8::kEmbd, 0, i8::kOCat, n, 1, 0u};
            if (f == Q6K && M <= 64) i8::submit<k8::SplitKernel<k8::Q6, 3, 1, float>>(p.q, b);
            else if (f == Q6K) k8::submit_team<k8::Q6, 4, 2, float>(p.q, b);
            else i8::submit<i8::TeamKernel<4, 2, float, false>>(p.q, b);
            first += size_t(n);
        }
    }

    struct Got { Words out, cat, q5k; };
    template <class F> Got run(uint32_t word, F&& f) {
        p.poison(out, kOut, word); p.poison(cat, kCat, word); p.poison(q5k, kQ5, word);
        f();
        return {p.rd(out, kOut), p.rd(cat, kCat), p.rd(q5k, kQ5)};
    }
    static bool tail_is(const Words& w, size_t from_bytes, uint32_t word) {
        return std::all_of(w.begin() + std::ptrdiff_t(from_bytes / 4), w.end(), [&](uint32_t x) { return x == word; });
    }
    // sliced: written with woa_once off, whole: with it on.
    void gate(float* sliced, float* whole, int M, uint32_t word, const std::string& id, std::array<Got, 2>* per_slice = nullptr,
              std::array<Got, 2>* one_pass = nullptr) {
        const size_t m = size_t(M), row = size_t(i8::kOCat) / 2;   // words of an FP16 row between wo_a and wo_b
        for (Fmt f : {Q8P, Q6K}) {
            const std::string n = id + " " + kFmt[f];
            mf::woa_once_enabled() = true;
            const Got a = run(word, [&] { graph(f, 0, whole, M); }), b = run(word, [&] { oracle(f, sliced, M); });
            same(diff_words(a.out, b.out), n + " wo_a + wo_b, one pass against its kernels per slice");
            size_t d = 0, first = 0;
            for (const int c : parts(M)) {
                const size_t at0 = first * row;
                d += f == Q6K ? diff_words(a.q5k.data() + at0, b.q5k.data() + at0, size_t(c) * row)
                              : diff_words(a.cat.data() + at0, b.cat.data() + 2 * at0, size_t(c) * row);
                first += size_t(c);
            }
            same(d, n + " wo_a");
            check(tail_is(a.out, m * i8::kEmbd * 4, word) && tail_is(a.cat, m * i8::kOCat * 4, word) &&
                      tail_is(a.q5k, f == Q6K ? m * i8::kOCat * 2 : 0, word), n + " nothing is written behind row M");
            mf::woa_once_enabled() = false;   // the rollback runs too, and stays inside its rows
            const Got w = run(word, [&] { graph(f, 0, sliced, M); });
            mf::woa_once_enabled() = true;
            check(tail_is(w.out, m * i8::kEmbd * 4, word) && tail_is(w.cat, m * i8::kOCat * 4, word) && tail_is(w.q5k, 0, word),
                  n + " per slice: nothing is written behind row M");
            if (per_slice) (*per_slice)[f] = w;
            if (one_pass) (*one_pass)[f] = a;
        }
    }

    // relL2 of both paths against the FP32 product of the dequantized rows x [M, 32768].
    void quality(const std::vector<float>& x, int M, const std::array<Got, 2>& per_slice, const std::array<Got, 2>& one_pass) {
        const size_t m = size_t(M);
        for (Fmt f : {Q8P, Q6K}) {
            Words ref;
            {
                Pool t(p.q);
                auto* X = t.get<float>(m * Rw);
                auto* C = t.get<float>(m * i8::kOCat);
                auto* Y = t.get<float>(m * i8::kEmbd);
                t.wr(X, x);
                const auto mul = [&](const Matrix& w, uint32_t seed, const float* in, float* y) {
                    const auto h = w.decode(w.bytes(seed));
                    auto* W = t.get<float>(h.size());
                    t.wr(W, h);
                    p.q.parallel_for(sycl::range<2>(m, size_t(w.G) * w.N), RefProduct{W, in, y, size_t(w.N), size_t(w.K), size_t(w.G)});
                    p.q.wait_and_throw();
                };
                mul(wo_a(f), uint32_t(f) * 2 + 1, X, C);
                mul(wo_b(f), uint32_t(f) * 2 + 2, C, Y);
                ref = t.rd(Y, m * i8::kEmbd * 4);
            }
            const auto rel = [&](const Words& a, const Words& b) {
                double e = 0, s = 0;
                for (size_t i = 0; i < m * i8::kEmbd; ++i) {
                    float u, v;
                    std::memcpy(&u, &a[i], 4);
                    std::memcpy(&v, &b[i], 4);
                    e += double(u - v) * double(u - v);
                    s += double(v) * double(v);
                }
                return std::sqrt(e / s);
            };
            const double r_slice = rel(per_slice[f].out, ref), r_once = rel(one_pass[f].out, ref);
            std::printf("[w35] %-6s M=%d relL2 against FP32: per slice %.3e, one pass %.3e; between them %.3e\n", kFmt[f], M, r_slice, r_once,
                        rel(one_pass[f].out, per_slice[f].out));
            std::fflush(stdout);
            check(r_slice < 0.03 && r_once < 0.03, std::string(kFmt[f]) + " relL2 below 3%");
        }
    }
};

// ------------------------------------------------------------------------------------------------------ attention
struct Mla {
    static constexpr size_t kAttn = S * Rw * 4 + GUARD, kRing = S * RING * sizeof(hf);
    Pool p;
    const Rows& rows;
    float *Q, *kv, *sinks;
    hf *ring0, *ring, *win;
    int32_t* top;
    std::array<int, S> sel{};
    int ratio = 0;
    bool slab = false;

    Mla(sycl::queue& q, const Rows& r) : p(q), rows(r) {
        Q = p.get<float>(S * Rw); kv = p.get<float>(size_t(S) * at::kHeadDim);
        sinks = p.get<float>(size_t(at::kHeads)); top = p.get<int32_t>(size_t(S) * at::kTopK);
        ring0 = p.get<hf>(S * RING); ring = p.get<hf>(S * RING); win = p.get<hf>(S * RING);
        p.fill(Q, S * Rw, 41, 1.5f); p.fill(kv, size_t(S) * at::kHeadDim, 42, 1.f);
        p.fill(sinks, size_t(at::kHeads), 43, 1.f, -1.f); p.fill(ring0, S * RING, 44, 1.f);
    }

    static size_t ring_of(int m) { return size_t(m * 5 % S) * RING; }
    void select(int r, bool f) {
        ratio = r;
        slab = f;
        std::vector<int32_t> t(size_t(S) * at::kTopK, -1);
        for (int m = 0; m < S; ++m) {
            const int nc = ratio ? (position(m, ratio) + 1) / ratio : 0;
            const int k = std::min({nc, at::kTopK, m % 4 == 3 ? (m * 37) % (at::kTopK + 1) : at::kTopK});
            sel[size_t(m)] = k;
            std::mt19937 g{uint32_t(m)};   // k distinct rows in order
            for (int j = 0, n = 0; j < nc && n < k; ++j)
                if (int(g() % uint32_t(nc - j)) < k - n) t[size_t(m) * at::kTopK + size_t(n++)] = j;
        }
        p.wr(top, t);
    }
    at::WideAttnSlots slots(int first, int n) const {
        at::WideAttnSlots s{};
        for (int i = 0; i < n; ++i) {
            const int m = first + i, pos = position(m, ratio);
            s.ring_f16[i] = ring + ring_of(m);
            if (ratio && slab) s.fp4.slab[i] = rows.slab(m);
            else if (ratio) s.comp_rows_f16[i] = rows.row(m);
            s.pos[i] = pos;
            s.prev[i] = std::min(pos, at::kSwa - 1);
            s.k_sel[i] = sel[size_t(m)];
            s.n_comp[i] = ratio ? (pos + 1) / ratio : 0;
        }
        if (ratio && slab) s.fp4.rows = NC;
        return s;
    }
    bool launch(const at::WideAttnSlots& s, int first, int n, float* attn) {   // as the graph does at its defaults
        const size_t f = size_t(first);
        return mf::try_attend_wide_woa_int8(p.q, s, Q + f * Rw, kv + f * at::kHeadDim, sinks, ratio ? top + f * at::kTopK : nullptr, n, ratio,
                                            win, attn, true, true, true, true, true);
    }

    struct Got { Words attn, ring; };
    Got read(const float* attn) { return {p.rd(attn, kAttn), p.rd(ring, kRing)}; }
    Got run(int first, int n, bool once, uint32_t word, float* attn) {
        p.q.memcpy(ring, ring0, kRing);
        p.poison(attn, kAttn, word);
        mf::woa_once_enabled() = once;
        const bool ok = launch(slots(first, n), first, n, attn);
        mf::woa_once_enabled() = true;
        if (!ok) throw std::runtime_error("MLA declined M=" + std::to_string(n));
        return read(attn);
    }

    // The words of a block of n INT8 rows at word `base`: codes [n, 32768], then FP32 scales [8 groups, n rounded up to 32].
    static constexpr size_t CW = Rw / 4;
    static size_t pad(size_t n) { return (n + 31) / 32 * 32; }
    static size_t scale_at(size_t base, size_t n, size_t g, size_t m) { return base + n * CW + g * pad(n) + m; }

    // What the one layout must hold, byte for byte, from the blocks of the other one. The offsets are written out here, not
    // taken from the launchers: block i starts where FP32 row `first` would.
    static Words expect(const Words& two, int M, uint32_t word) {
        Words e(two.size(), word);
        const size_t m = size_t(M);
        std::fill_n(e.begin() + std::ptrdiff_t(scale_at(0, m, 0, 0)), 8 * pad(m), 0u);
        size_t first = 0;
        for (const int c : parts(M)) {
            const size_t n = size_t(c), base = first * Rw;
            std::copy_n(two.begin() + std::ptrdiff_t(base), n * CW, e.begin() + std::ptrdiff_t(first * CW));
            for (size_t g = 0; g < 8; ++g)
                std::copy_n(two.begin() + std::ptrdiff_t(scale_at(base, n, g, 0)), n, e.begin() + std::ptrdiff_t(scale_at(0, m, g, first)));
            first += n;
        }
        return e;
    }
    // The blocks of woa_once = 0: their addresses, zeroed scales of absent rows, nothing written outside them.
    static void layout(const Words& w, float* attn, int M, uint32_t word, const std::string& id) {
        std::vector<uint8_t> used(w.size(), 0);
        bool ptr = true, zero = true, disjoint = true;
        size_t first = 0;
        int i = 0;
        for (const int c : parts(M)) {
            const size_t n = size_t(c), base = first * Rw, end = scale_at(base, n, 8, 0);
            const auto y = mf::woa_wide_rows(attn, M, i++);
            ptr &= static_cast<const void*>(y.x) == attn + base && static_cast<const void*>(y.scale) == attn + scale_at(base, n, 0, 0);
            for (size_t j = base; j < end; ++j) disjoint &= !used[j], used[j] = 1;
            for (size_t g = 0; g < 8; ++g)
                for (size_t m = n; m < pad(n); ++m) zero &= w[scale_at(base, n, g, m)] == 0u;
            first += n;
        }
        size_t stray = 0;
        for (size_t j = 0; j < w.size(); ++j) stray += !used[j] && w[j] != word;
        check(ptr && disjoint && first == size_t(M) && i == at::wide32_slice_count(M), id + " per slice: block addresses");
        check(zero, id + " per slice: scales of absent rows are zero");
        same(stray, id + " per slice: words outside the blocks");
    }
    // Rows of one call over M slots against the same slots in calls of 32 that are cut elsewhere.
    void against_windows(const Got& got, int M, float* attn, const std::string& id) {
        const auto w = windows(M);
        size_t codes = 0, scales = 0, rings = 0;
        for (int j = 0; j < int(w.size()); ++j) {
            const int first = w[size_t(j)];
            const Got want = run(first, 32, true, kPoison[0], attn);
            for (int m = first; m < M && window_of(w, m) == j; ++m) {
                const size_t i = size_t(m - first), r = ring_of(m) / 2;
                codes += diff_words(got.attn.data() + size_t(m) * CW, want.attn.data() + i * CW, CW);
                for (size_t g = 0; g < 8; ++g) scales += got.attn[scale_at(0, size_t(M), g, size_t(m))] != want.attn[scale_at(0, 32, g, i)];
                rings += diff_words(got.ring.data() + r, want.ring.data() + r, RING / 2);
            }
        }
        same(codes, id + " codes against calls of 32 slots");
        same(scales, id + " scales against calls of 32 slots");
        same(rings, id + " rings against calls of 32 slots");
    }
    // The FP32 rows that the codes stand for. Odd blocks of 32 K are stored negated.
    static std::vector<float> dequant(const Words& w, int M) {
        const size_t m = size_t(M);
        std::vector<int8_t> c(m * Rw);
        std::memcpy(c.data(), w.data(), c.size());
        std::vector<float> x(m * Rw);
        for (size_t i = 0; i < x.size(); ++i) {
            float s;
            std::memcpy(&s, &w[scale_at(0, m, i % Rw / 4096, i / Rw)], 4);
            x[i] = (i / 32 % 2 ? -s : s) * float(c[i]);
        }
        return x;
    }
};

void geometry() {
    bool ok = true;
    for (int M = 33; M <= S; ++M) {
        int next = 0;
        for (int i = 0; i < at::wide32_slice_count(M); ++i) {
            const auto s = at::wide32_even_slice(M, i);
            ok &= s.first == next && s.count >= (M == 33 ? 16 : 17) && s.count <= 32;
            next += s.count;
        }
        ok &= next == M && at::wide32_slice_count(M) == (M <= 64 ? 2 : M <= 96 ? 3 : 4);
    }
    check(ok, "even slices of 33..128 rows");
    for (int M : kWidths) {
        const auto p = parts(M);
        bool same_ = at::wide32_slice_count(M) == int(p.size());
        for (int i = 0; same_ && i < int(p.size()); ++i) same_ = at::wide32_even_slice(M, i).count == p[size_t(i)];
        check(same_, "the slices written down for M=" + std::to_string(M));
    }
}

void mla_gate(sycl::queue& q, const Rows& rows, Proj& proj) {
    Mla mla(q, rows);
    auto* two = mla.p.get<float>(Mla::kAttn / 4);
    auto* one = mla.p.get<float>(Mla::kAttn / 4);
    const auto run = [&](int M, const std::string& id, bool project, bool finite) {
        Mla::Got b;
        for (uint32_t word : kPoison) {
            const auto a = mla.run(0, M, false, word, two);
            b = mla.run(0, M, true, word, one);
            same(diff_words(b.attn, Mla::expect(a.attn, M, word)), id + " codes, scales, zeroed tail, untouched rest");
            same(diff_words(b.ring, a.ring), id + " rings");
            Mla::layout(a.attn, two, M, word, id);
        }
        if (project) {
            const bool rate = finite && !mla.slab && (M == 96 || M == 128);
            std::array<Proj::Got, 2> per_slice, one_pass;
            proj.gate(two, one, M, kPoison[0], id, rate ? &per_slice : nullptr, rate ? &one_pass : nullptr);
            if (rate) proj.quality(Mla::dequant(b.attn, M), M, per_slice, one_pass);
        }
        mla.against_windows(b, M, two, id);
    };
    for (bool slab : {false, true})
        for (int ratio : {0, 1, 2}) {
            if (slab && !ratio) continue;   // no compressed rows, no slab
            mla.select(ratio, slab);
            for (int M : kWidths)
                run(M, std::string("mla") + (slab ? " fp4" : " f16") + " ratio=" + std::to_string(ratio) + " M=" + std::to_string(M), ratio == 2, true);
        }
    // Refusals come before the first launch: one ring in slices 0 and 3, and more than 128 slots.
    mla.select(1, false);
    const auto* qh = reinterpret_cast<const hf*>(mla.Q);   // only its address is looked at
    check(mf::q_hf_wide_ok(q, mla.slots(0, S), qh, mla.kv, S, 1, true, true, true, true, true), "q_hf_wide_ok accepts 128 slots");
    const auto before = mla.run(0, 32, true, kPoison[0], one);
    auto s = mla.slots(0, S);
    s.ring_f16[100] = s.ring_f16[3];
    check(!mf::q_hf_wide_ok(q, s, qh, mla.kv, S, 1, true, true, true, true, true), "q_hf_wide_ok sees a ring shared by slices 0 and 3");
    const bool shared = throws([&] { (void)mla.launch(s, 0, S, one); }), wide = throws([&] { (void)mla.launch(mla.slots(0, S), 0, S + 1, one); });
    const auto after = mla.read(one);
    check(shared, "mla refuses a ring shared by slices 0 and 3");
    check(wide, "mla refuses 129 slots");
    same(diff_words(before.attn, after.attn) + diff_words(before.ring, after.ring), "refused calls write nothing");
    // NaN in slice 1 and in the last row of the last slice: the padding behind a NaN scale is still zero.
    mla.select(2, false);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (size_t m : {size_t(40), size_t(126)}) q.memcpy(mla.Q + m * Rw + 9000, &nan, 4).wait_and_throw();
    run(127, "NaN query M=127", true, false);
    // The comparison can fail: one query value of the last slot.
    const auto x = mla.run(0, S, true, kPoison[0], one);
    const float big = 9.f;
    q.memcpy(mla.Q + size_t(S - 1) * Rw + 1000, &big, 4).wait_and_throw();
    check(diff_words(x.attn, mla.run(0, S, true, kPoison[0], one).attn) != 0, "mla negative control");

    // Limits of wo_a, before anything is submitted.
    const auto y = mf::woa_rows(one, S);
    for (Fmt f : {Q8P, Q6K}) {
        const auto call = [&](sycl::queue& to, int M) {
            return f == Q6K ? k8::try_wo_a_prequant(to, proj.wa[f][0], y, proj.q5k, M) : i8::try_wo_a_prequant(to, proj.wa[f][0], y, proj.q5k, M);
        };
        check(!call(q, 16) && !call(q, 129), std::string(kFmt[f]) + " wo_a declines 16 and 129 rows");
        sycl::queue any(q.get_context(), q.get_device());
        check(!any.is_in_order() && !call(any, 128), std::string(kFmt[f]) + " wo_a declines an out-of-order queue");
    }
    q.wait_and_throw();
}

void abba(sycl::queue& q, Proj& proj) {
    Pool p(q);
    constexpr size_t EN = 4096, EK = 6144;   // 96 MiB that nothing else reads, to empty the L2
    auto* ev = p.get<float>(EN * EK);
    auto* sink = p.get<float>(EN);
    q.memset(ev, 0, EN * EK * 4);
    auto* two = p.get<float>(S * Rw);
    auto* one = p.get<float>(S * Rw);
    std::vector<int8_t> codes(S * Rw);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = int8_t(int(mix(uint32_t(i) + 5) % 255) - 127);
    const std::vector<float> scales(8 * S, 1.f / 127.f);
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int M : {96, 128}) {
        const auto put = [&](const i8::Rows& r, int n) {
            q.memcpy(r.x, codes.data(), size_t(n) * Rw).wait_and_throw();
            q.memcpy(r.scale, scales.data(), i8::pad32(n) * 8 * 4).wait_and_throw();
        };
        const auto cuts = parts(M);
        put(mf::woa_rows(one, M), M);
        for (int i = 0; i < int(cuts.size()); ++i) put(mf::woa_wide_rows(two, M, i), cuts[size_t(i)]);
        for (Fmt f : {Q8P, Q6K}) {
            const auto ms = [&](bool once) {   // per layer
                mf::woa_once_enabled() = once;
                // One FP32 row product over 96 MiB. It dirties 16 KiB, so next to nothing is written back later.
                q.parallel_for(sycl::range<2>(1, EN), RefProduct{ev, ev, sink, EN, EK, 1}).wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < L; ++l) proj.graph(f, l, once ? one : two, M);
                q.wait_and_throw();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / L;
            };
            for (int k = 0; k < 3; ++k) { ms(false); ms(true); }   // JIT, clocks
            std::vector<double> a, b;
            for (int k = 0; k < 11; ++k) { a.push_back(ms(false)); b.push_back(ms(true)); b.push_back(ms(true)); a.push_back(ms(false)); }
            std::printf("[w35] ABBA %-6s M=%d wo_a + wo_b: %zu slices %.4f ms, one pass %.4f ms, %.3fx\n", kFmt[f], M, cuts.size(),
                        med(a), med(b), med(a) / med(b));
            std::fflush(stdout);
        }
    }
    mf::woa_once_enabled() = true;
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode != "all" && mode != "gate" && mode != "abba") {
        std::printf("unknown mode %s (gate | abba)\n", mode.c_str());
        return 2;
    }
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    if (pci.find("a3:00") == std::string::npos) throw std::runtime_error("Card 4 (PCI a3:00) only, got PCI " + pci);
    if (q.get_device().get_info<sycl::info::device::local_mem_size>() < mf::RaggedH64Kernel<true>::SLM)
        throw std::runtime_error("not enough SLM for the H64 kernels");
    std::printf("W35_S128_GPU device: %s PCI %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), pci.c_str());
    const auto done = [](const char* what) {
        std::printf("[w35] %s checks=%zu failures=%zu\n", what, checks, failures);
        std::fflush(stdout);
    };
    if (mode != "abba") {
        geometry();
        for (bool fp4 : {false, true}) { Commit c(q, fp4); c.gate(); }
        done("commit");
        mirror_gate(q);
        done("mirror");
    }
    {
        Proj proj(q);
        if (mode != "abba") {
            Pool pool(q);
            const Rows rows(pool);
            { Topk t(q, rows); t.gate(); }
            done("topk");
            mla_gate(q, rows, proj);
            done("mla and wo_a + wo_b");
        }
        if (mode != "gate") abba(q, proj);
    }
    std::printf("W35_S128_GPU %s checks=%zu failures=%zu\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("W35_S128_GPU FAIL exception: %s (checks=%zu failures=%zu)\n", e.what(), checks, failures + 1);
    return 1;
}
#endif
