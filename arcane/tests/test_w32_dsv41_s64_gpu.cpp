// Wave-32 (Card 4 only, PCI a3:00): wide steps of 33..64 slots against calls of at most 32 slots, bit for bit.
//   top-k            select_lightning_topk_wide                      FP16 / FP4, all three scorer routes
//   commit           try_commit_wide, four tokens in a row           FP16 / FP4, ratio 1 / 2
//   source-20 mirror plan / pack / scatter                           FP16 / FP4
//   attention        try_attend_wide(_woa_int8), FP32 / FP16 queries FP16 / FP4, INT8 rows and FP16 rows + block sums
//                    attend_and_update_window_dpas_wide / _tiled_wide
// The oracle never cuts a batch where the launcher under test does (top-k and commit: halves; attention: the overlapping
// windows [0, 32) and [M - 32, M)), except where 64 rows leave no choice.
//
// No deepseek41_graph.hpp. Build from the repository root:
//   icpx -std=c++20 -O2 -fsycl -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//     -Wno-overriding-option -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//     -Iarcane/include/kernels/attention -Iarcane/include/kernels/quant -Iarcane/include/kernels/dpas
//     -Iarcane/include/kernels/moe -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc
//     -Iarcane/include/kernels/sampling -Iarcane/src/models
//     arcane/tests/test_w32_dsv41_s64_gpu.cpp -o /tmp/test_w32_dsv41_s64_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 /tmp/test_w32_dsv41_s64_gpu
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::puts("SKIPPED: W32_S64_GPU needs an Xe2 (BMG) SYCL GPU build");
    return 0;
}
#else
#include "xe2_dsv41_kv_fp4.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_mla_dpas.hpp"
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_commit_fast.hpp"
#include "deepseek41_mla_int8_fast.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace at = b70::dsv41_attn;
namespace cf = b70::dsv41_commit_fast;
namespace kv4 = b70::dsv41_kv_fp4;
namespace mf = b70::dsv41_mla_fast;
using hf = sycl::half;

namespace {
constexpr int S = 64;
static_assert(S == 64 && at::kMaxWideSlots == 128 && at::kMaxWideSlots >= S && at::kWide32Slots == 32 &&
              cf::kSlots == at::kMaxWideSlots && cf::kKernelSlots == 32 && mf::kWideKernelSlots == 32);
constexpr int kWidths[] = {33, 34, 48, 63, 64};
constexpr size_t Rw = size_t(at::kHeads) * at::kHeadDim, RING = size_t(at::kSwa) * at::kHeadDim;

size_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

template <class T>
size_t diff_bits(const T* a, const T* b, size_t n) {   // elements whose bits differ
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return d;
}
template <class T>
size_t diff_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() ? diff_bits(a.data(), b.data(), a.size()) : a.size() + b.size();
}
void same(size_t diff, const std::string& what) { check(diff == 0, what + " diff_bits=" + std::to_string(diff)); }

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
        T* p = sycl::aligned_alloc_device<T>(256, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    template <class T> void fill(T* p, size_t n, uint32_t seed, float scale, float add = 0.f) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed);
            p[i] = T((float(r & 0xffff) + float(r >> 16)) / 65536.f * scale - scale + add);
        });
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait_and_throw();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
        return h;
    }
    template <class T> void wr(T* p, const std::vector<T>& h) { q.memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw(); }
};

// Compressed rows of every slot, FP16 and the same rows as FP4 slabs.
struct Rows {
    static constexpr int NC = 1088;
    kv4::Fp4SlabLayout l{size_t(NC)};
    size_t slab_step = (l.total_bytes + 255) / 256 * 256;
    hf* f16;
    uint8_t* fp4;
    explicit Rows(Pool& p) {
        f16 = p.get<hf>(size_t(S) * NC * at::kCompRowHalfs);
        fp4 = p.get<uint8_t>(size_t(S) * slab_step);
        p.fill(f16, size_t(S) * NC * at::kCompRowHalfs, 11, 1.3f);
        p.q.memset(fp4, 0, size_t(S) * slab_step);
        for (int m = 0; m < S; ++m) kv4::quant_row(p.q, row(m), slab(m), l);
        p.q.wait_and_throw();
    }
    hf* row(int m) const { return f16 + size_t(m) * NC * at::kCompRowHalfs; }
    uint8_t* slab(int m) const { return fp4 + size_t(m) * slab_step; }
};

// Position of slot m: empty and short windows, a wrap of the ring, long histories.
int position(int m, int ratio) {
    const int base[8] = {0, 3, 126, 127, 128, 255, 900 + m, 1023};
    const int p = base[(m * 3 + m / 8) % 8];
    return ratio == 2 ? 2 * p + m % 2 : p;
}

// ------------------------------------------------------------------------------------------------------ top-k
enum Kind { plain, pick, restricted, mixed };
const char* const kKind[] = {"plain", "pick", "restricted", "mixed"};
struct Route { const char* name; bool fast, dpas, wide32; };
constexpr Route kRoutes[] = {{"dpas32", true, true, true}, {"dpas16", true, true, false}, {"lossless", true, false, true}};

struct Topk {
    static constexpr int B = at::kCandTopKBlocks, SR = at::detail::kTile + at::kTopK + B, IQ = at::kIdxHeads * at::kIdxDim;
    static constexpr size_t GUARD = 64;
    Pool p;
    const Rows& rows;
    float *iq, *iw;
    int32_t* lists;
    std::vector<int32_t> host_lists;
    struct Out { float* scores; int32_t *ids, *top, *cand; } o[2];

    Topk(sycl::queue& q, const Rows& r) : p(q), rows(r) {
        iq = p.get<float>(size_t(S) * IQ);
        iw = p.get<float>(size_t(S) * at::kIdxHeads);
        lists = p.get<int32_t>(size_t(S) * B);
        p.fill(iq, size_t(S) * IQ, 21, 1.7f);
        p.fill(iw, size_t(S) * at::kIdxHeads, 22, .02f, .01f);
        for (auto& x : o) x = {p.get<float>(size_t(S) * SR), p.get<int32_t>(size_t(S) * SR),
                               p.get<int32_t>(size_t(S) * at::kTopK + GUARD), p.get<int32_t>(size_t(S) * B + GUARD)};
        q.wait_and_throw();
    }
    int blocks(int m, int ratio, Kind k) const {
        const int nc = (position(m, ratio) + 1) / ratio;
        const bool list = nc && (k == restricted || (k == mixed && m % 2));
        return list ? std::clamp((nc + 7) / 8 - m % 7, 5, B) : 0;
    }
    void set_lists(int ratio, Kind k) {
        host_lists.assign(size_t(S) * B, -1);
        for (int m = 0; m < S; ++m) {
            const int nb = ((position(m, ratio) + 1) / ratio + 7) / 8, kb = blocks(m, ratio, k);
            int32_t* l = host_lists.data() + size_t(m) * B;
            for (int j = 0; j < kb; ++j) l[j] = int((uint32_t(j) * 37u + uint32_t(m)) % uint32_t(nb));
            if (kb) { l[1] = -1; l[2] = nb + 3; l[kb - 1] = l[0]; }   // an empty entry, one out of range, a duplicate
        }
        p.wr(lists, host_lists);
    }
    // Rows [first, first + n) as one call; the host outputs land in `all`.
    void run(int first, int n, int ratio, Kind k, bool fp4, const Route& r, int arm, at::WideTopkSlots& all) {
        at::WideTopkSlots s{};
        for (int i = 0; i < n; ++i) {
            const int m = first + i, pos = position(m, ratio), kb = blocks(m, ratio, k);
            if (fp4) s.fp4.slab[i] = rows.slab(m);
            else s.comp_rows_f16[i] = rows.row(m);
            s.pos[i] = pos;
            s.n_comp[i] = (pos + 1) / ratio;
            s.k_blk_in[i] = kb;
            s.cand_in[i] = kb ? lists + size_t(m) * B : nullptr;
            s.topk_out[i] = o[arm].top + size_t(m) * at::kTopK;
            s.cand_out[i] = k == pick ? o[arm].cand + size_t(m) * B : nullptr;
        }
        if (fp4) s.fp4.rows = Rows::NC;
        const size_t f = size_t(first), cap = size_t(n) * SR;
        const bool ok = at::select_lightning_topk_wide(p.q, s, iq + f * IQ, iw + f * at::kIdxHeads, n, ratio, k == pick,
                                                       o[arm].scores + f * SR, cap, o[arm].ids + f * SR, cap, at::kTopK,
                                                       at::kCandBlockSize, B, r.fast, r.dpas, r.wide32);
        if (!ok) throw std::runtime_error("top-k declined");
        for (int i = 0; i < n; ++i) {
            all.k_sel_out[first + i] = s.k_sel_out[i];
            all.k_blk_out[first + i] = s.k_blk_out[i];
            all.k_blk_in[first + i] = s.k_blk_in[i];
        }
    }
    void gate() {
        for (bool fp4 : {false, true})
            for (int ratio : {1, 2})
                for (Kind k : {plain, pick, restricted, mixed}) {
                    set_lists(ratio, k);
                    for (const Route& r : kRoutes)
                        for (int M : kWidths) {
                            for (auto& x : o) {
                                p.q.memset(x.top, 0xff, (size_t(S) * at::kTopK + GUARD) * 4);
                                p.q.memset(x.cand, 0xff, (size_t(S) * B + GUARD) * 4);
                            }
                            at::WideTopkSlots h[2]{};
                            run(0, M / 2, ratio, k, fp4, r, 0, h[0]);
                            run(M / 2, M - M / 2, ratio, k, fp4, r, 0, h[0]);
                            run(0, M, ratio, k, fp4, r, 1, h[1]);
                            const std::string id = std::string("topk ") + (fp4 ? "fp4 " : "f16 ") + r.name + " " + kKind[k] +
                                                   " ratio=" + std::to_string(ratio) + " M=" + std::to_string(M);
                            same(diff_bits(p.rd(o[0].top, size_t(S) * at::kTopK + GUARD), p.rd(o[1].top, size_t(S) * at::kTopK + GUARD)),
                                 id + " ids");
                            same(diff_bits(p.rd(o[0].cand, size_t(S) * B + GUARD), p.rd(o[1].cand, size_t(S) * B + GUARD)),
                                 id + " blocks");
                            same(diff_bits(h[0].k_sel_out, h[1].k_sel_out, size_t(S)) + diff_bits(h[0].k_blk_out, h[1].k_blk_out, size_t(S)) +
                                     diff_bits(h[0].k_blk_in, h[1].k_blk_in, size_t(S)),
                                 id + " host lengths");
                        }
                }
        // The comparison can fail: another query for a slot of the second slice with more than kTopK rows.
        int m = S - 1;
        while (position(m, 1) < 900) --m;
        check(m >= 32, "topk negative control slot");
        at::WideTopkSlots h{};
        set_lists(1, plain);
        run(0, S, 1, plain, true, kRoutes[0], 1, h);
        const auto before = p.rd(o[1].top + size_t(m) * at::kTopK, size_t(at::kTopK));
        p.fill(iq + size_t(m) * IQ, size_t(IQ), 99, 1.7f);
        run(0, S, 1, plain, true, kRoutes[0], 1, h);
        check(diff_bits(before, p.rd(o[1].top + size_t(m) * at::kTopK, size_t(at::kTopK))) != 0, "topk negative control");
    }
};

// ------------------------------------------------------------------------------------------------------ commit
struct Commit {
    static constexpr int D = at::kHeadDim, IK = at::kIdxDim, CTX = 96;
    using Caches = std::array<at::CompressedSourceCache, S>;
    Pool p;
    const int ratio;
    const bool fp4;
    Caches c[2];
    float *kv, *gate_, *cn, *kn, *wk, *sc, *sk;

    Commit(sycl::queue& q, int r, bool f) : p(q), ratio(r), fp4(f) {
        kv = p.get<float>(size_t(S) * D); gate_ = p.get<float>(size_t(S) * D);
        cn = p.get<float>(size_t(D)); kn = p.get<float>(size_t(IK)); wk = p.get<float>(size_t(IK) * D);
        sc = p.get<float>(size_t(S) * D); sk = p.get<float>(size_t(S) * IK);
        p.fill(cn, size_t(D), 3, .5f, 1.f); p.fill(kn, size_t(IK), 4, .5f, 1.f); p.fill(wk, size_t(IK) * D, 5, .05f);
        for (auto& a : c) for (auto& x : a) x.init(q, ratio, CTX, fp4);
        clear();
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
    bool run(int first, int n, const std::array<int32_t, S>& pos, const std::array<int, S>& slot, int arm, bool dpas) {
        std::array<const at::CompressedSourceCache*, cf::kSlots> cc{};
        std::array<int32_t, cf::kSlots> pp{};
        for (int i = 0; i < n; ++i) {
            cc[size_t(i)] = &c[arm][size_t(slot[size_t(first + i)])];
            pp[size_t(i)] = pos[size_t(first + i)];
        }
        const size_t f = size_t(first);
        int most = 0;
        const auto idx_k = [&](const float* x, float* y, int rows) {
            most = std::max(most, rows);
            at::matmul_f32_f32acc(p.q, wk, x, y, rows, IK, D, nullptr, true, true, dpas, true);
        };
        const bool ok = cf::try_commit_wide(p.q, cc, pp, n, kv + f * D, ratio == 2 ? gate_ + f * D : nullptr, cn, kn, 1e-6f,
                                            sc + f * D, sk + f * IK, idx_k);
        check(most <= cf::kKernelSlots, "commit idx_k sees at most 32 rows");
        return ok;
    }
    size_t diff() {
        size_t d = 0;
        for (int s = 0; s < S; ++s) {
            const auto &a = c[0][size_t(s)], &b = c[1][size_t(s)];
            if (fp4) d += diff_bits(p.rd(a.fp4_slab, a.fp4_layout.total_bytes), p.rd(b.fp4_slab, b.fp4_layout.total_bytes));
            else {
                const size_t n = size_t(a.max_rows) * at::kCompRowHalfs * 2;
                d += diff_bits(p.rd(reinterpret_cast<const uint8_t*>(a.rows_f16), n), p.rd(reinterpret_cast<const uint8_t*>(b.rows_f16), n));
            }
            if (ratio == 2) d += diff_bits(p.rd(a.pending_kv, 2 * size_t(D)), p.rd(b.pending_kv, 2 * size_t(D)));
        }
        return d;
    }
    void gate() {
        const std::string id = std::string("commit ") + (fp4 ? "fp4" : "f16") + " ratio=" + std::to_string(ratio);
        std::array<int, S> perm{};
        for (int m = 0; m < S; ++m) perm[size_t(m)] = (m * 13 + 5) % S;
        for (bool dpas : {false, true})
            for (int M : kWidths)
                for (int pat = 0; pat < 4; ++pat) {   // positions: mixed; all odd; all even; only the last slot odd
                    std::array<int32_t, S> pos{};
                    for (int m = 0; m < M; ++m)
                        pos[size_t(m)] = pat == 0 ? int(mix(uint32_t(m * 7 + M)) % (CTX - 8)) : 2 * (m % 40) + (pat == 1 || (pat == 3 && m == M - 1));
                    clear();
                    bool ok = true;
                    for (int step = 0; step < 4; ++step) {   // a pending row of one step is read by the next
                        state(uint32_t(step + pat * 4 + M * 64));
                        ok &= run(0, M / 2, pos, perm, 0, dpas);
                        ok &= run(M / 2, M - M / 2, pos, perm, 0, dpas);
                        ok &= run(0, M, pos, perm, 1, dpas);
                        for (int m = 0; m < M; ++m) ++pos[size_t(m)];
                    }
                    p.q.wait_and_throw();
                    const std::string at_ = id + (dpas ? " balanced" : " lossless") + " M=" + std::to_string(M) + " pattern " + std::to_string(pat);
                    check(ok, at_ + " accepted");
                    same(diff(), at_);
                }
        // One cache in both slices: refused before anything is written.
        clear();
        auto dup = perm;
        dup[40] = perm[3];
        std::array<int32_t, S> pos{};
        for (int m = 0; m < S; ++m) pos[size_t(m)] = m;
        state(7);
        check(!run(0, S, pos, dup, 1, false) && diff() == 0, id + " refuses a slot shared by two slices");
        check(run(0, S, pos, perm, 1, false) && diff() != 0, id + " negative control");
    }
};

// ------------------------------------------------------------------------------------------------------ source-20 mirror
void mirror_gate(sycl::queue& q) {
    constexpr int CTX = 96, ROW = cf::kRow;
    constexpr size_t W4 = at::detail::kFp4RowWords;
    Pool p(q);
    const kv4::Fp4SlabLayout l{size_t(CTX)};
    const size_t step = (l.total_bytes + 255) / 256 * 256, cache = size_t(CTX) * ROW;
    hf *src = p.get<hf>(S * cache), *dst = p.get<hf>(S * cache), *pk[2] = {p.get<hf>(size_t(S) * ROW), p.get<hf>(size_t(S) * ROW)};
    uint8_t *src4 = p.get<uint8_t>(S * step), *dst4 = p.get<uint8_t>(S * step);
    uint32_t* pk4[2] = {p.get<uint32_t>(size_t(S) * W4), p.get<uint32_t>(size_t(S) * W4)};
    p.fill(src, S * cache, 31, 2.f);
    q.parallel_for(sycl::range<1>(S * step), [=](sycl::id<1> i) { src4[i] = uint8_t(mix(uint32_t(i)) >> 9); });
    const auto h16 = p.rd(reinterpret_cast<const uint16_t*>(src), S * cache);
    const auto h4 = p.rd(src4, S * step);

    for (int M : kWidths)
        for (int pat = 0; pat < 3; ++pat) {   // every slot has a new row; two of three; only the last slot
            std::array<hf*, cf::kSlots> b{}, d{};
            std::array<uint8_t*, cf::kSlots> b4{}, d4{};
            std::array<at::CommitRange, cf::kSlots> r{};
            int n = 0;
            for (int m = 0; m < M; ++m) {
                const size_t s = size_t((m * 13 + 5) % S);
                b[size_t(m)] = src + s * cache; d[size_t(m)] = dst + s * cache;
                b4[size_t(m)] = src4 + s * step; d4[size_t(m)] = dst4 + s * step;
                const bool on = pat == 0 || (pat == 1 ? m % 3 != 1 : m == M - 1);
                r[size_t(m)] = {int(mix(uint32_t(m + M)) % CTX), int(on)};
                n += on;
            }
            const std::string id = " M=" + std::to_string(M) + " pattern " + std::to_string(pat);
            // The rows the mirror must hold: those of the source, and nothing else.
            {
                q.memset(dst, 0x33, S * cache * 2); q.memset(pk[0], 0x5a, size_t(S) * ROW * 2);
                std::vector<uint16_t> want(S * cache, 0x3333);
                for (int m = 0; m < M; ++m) if (r[size_t(m)].num_rows) {
                    const size_t o = size_t(b[size_t(m)] - src) + size_t(r[size_t(m)].first_row) * ROW;
                    std::copy_n(h16.begin() + std::ptrdiff_t(o), ROW, want.begin() + std::ptrdiff_t(o));
                }
                cf::Source20Plan a, z;
                const bool ok = cf::plan_source20_wide(q, b, CTX, r, M, pk[0], size_t(S) * ROW * 2, a) &&
                                cf::plan_source20_wide(q, d, CTX, r, M, pk[1], size_t(S) * ROW * 2, z);
                check(ok && a.n == n && z.n == n, "mirror f16 plan" + id);
                if (!ok) continue;
                cf::launch_source20_rows<cf::PackSource20WideKernel>(q, a, pk[0]);
                q.memcpy(pk[1], pk[0], size_t(S) * ROW * 2);
                cf::launch_source20_rows<cf::ScatterSource20WideKernel>(q, z, pk[1]);
                same(diff_bits(p.rd(reinterpret_cast<const uint16_t*>(dst), S * cache), want), "mirror f16" + id);
                const auto tail = p.rd(reinterpret_cast<const uint16_t*>(pk[0]), size_t(S) * ROW);
                check(std::all_of(tail.begin() + std::ptrdiff_t(n) * ROW, tail.end(), [](uint16_t x) { return x == 0x5a5a; }),
                      "mirror f16 staging bound" + id);
            }
            {
                q.memset(dst4, 0x33, S * step); q.memset(pk4[0], 0x5a, size_t(S) * W4 * 4);
                std::vector<uint8_t> want(S * step, 0x33);
                auto from = h4;
                for (int m = 0; m < M; ++m) if (r[size_t(m)].num_rows) {
                    const size_t o = size_t(b4[size_t(m)] - src4), row = size_t(r[size_t(m)].first_row);
                    uint8_t *x = want.data() + o, *y = from.data() + o;
                    std::memcpy(kv4::comp_data(x, l, row), kv4::comp_data(y, l, row), kv4::kCompDataBytes);
                    std::memcpy(static_cast<void*>(kv4::comp_scales(x, l, row)), kv4::comp_scales(y, l, row), kv4::kCompScaleBytes);
                    std::memcpy(kv4::idx_data(x, l, row), kv4::idx_data(y, l, row), kv4::kIdxDataBytes);
                    std::memcpy(static_cast<void*>(kv4::idx_scales(x, l, row)), kv4::idx_scales(y, l, row), kv4::kIdxScaleBytes);
                }
                cf::Source20Fp4Plan a, z;
                const bool ok = cf::plan_source20_wide_fp4(q, b4, CTX, r, M, pk4[0], size_t(S) * W4 * 4, a) &&
                                cf::plan_source20_wide_fp4(q, d4, CTX, r, M, pk4[1], size_t(S) * W4 * 4, z);
                check(ok && a.n == n && z.n == n, "mirror fp4 plan" + id);
                if (!ok) continue;
                cf::launch_source20_rows_fp4<cf::PackSource20Fp4Kernel>(q, a, pk4[0]);
                q.memcpy(pk4[1], pk4[0], size_t(S) * W4 * 4);
                cf::launch_source20_rows_fp4<cf::ScatterSource20Fp4Kernel>(q, z, pk4[1]);
                same(diff_bits(p.rd(dst4, S * step), want), "mirror fp4" + id);
                const auto tail = p.rd(pk4[0], size_t(S) * W4);
                check(std::all_of(tail.begin() + std::ptrdiff_t(size_t(n) * W4), tail.end(), [](uint32_t x) { return x == 0x5a5a5a5au; }),
                      "mirror fp4 staging bound" + id);
            }
        }
}

// ------------------------------------------------------------------------------------------------------ attention
struct Mla {
    Pool p;
    const Rows& rows;
    at::MlaSplitKScratch ws;
    float *Q, *kv, *sinks, *attn;   // attn [S, 32768] FP32 plus a guard
    hf *Qh, *ring0, *ring, *win;
    int32_t* top;
    std::array<int, S> sel{};
    int ratio = 0;
    bool fp4 = false;
    static constexpr size_t GUARD = 256;

    Mla(sycl::queue& q, const Rows& r) : p(q), rows(r) {
        ws.allocate(q);
        Q = p.get<float>(S * Rw); Qh = p.get<hf>(S * Rw); kv = p.get<float>(size_t(S) * at::kHeadDim);
        sinks = p.get<float>(size_t(at::kHeads)); attn = p.get<float>(S * Rw + GUARD);
        ring0 = p.get<hf>(S * RING); ring = p.get<hf>(S * RING); win = p.get<hf>(S * RING);
        top = p.get<int32_t>(size_t(S) * at::kTopK);
        p.fill(Q, S * Rw, 41, 1.5f); p.fill(kv, size_t(S) * at::kHeadDim, 42, 1.f);
        p.fill(sinks, size_t(at::kHeads), 43, 1.f, -1.f); p.fill(ring0, S * RING, 44, 1.f);
        q.parallel_for(sycl::range<1>(S * Rw), [a = Q, b = Qh](sycl::id<1> i) { b[i] = hf(a[i]); });
        q.wait_and_throw();
    }
    ~Mla() { ws.free(p.q); }

    hf* ring_of(int m) const { return ring + size_t(m * 5 % S) * RING; }
    void select(int r, bool f) {
        ratio = r;
        fp4 = f;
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
            s.ring_f16[i] = ring_of(m);
            if (ratio && fp4) s.fp4.slab[i] = rows.slab(m);
            else if (ratio) s.comp_rows_f16[i] = rows.row(m);
            s.pos[i] = pos;
            s.prev[i] = std::min(pos, at::kSwa - 1);
            s.k_sel[i] = sel[size_t(m)];
            s.n_comp[i] = ratio ? (pos + 1) / ratio : 0;
        }
        if (ratio && fp4) s.fp4.rows = Rows::NC;
        return s;
    }

    enum Mode { woa, woa_qhf, woa_hf_buffer, packed_direct, packed_staged, dpas32, dpas_pack, dpas_splitk, tiled };
    static constexpr const char* kMode[] = {"woa_int8", "woa_int8 q_hf", "woa_int8 out_hf", "out_hf/out_sx direct", "out_hf/out_sx staged",
                                            "dpas_wide", "dpas_wide pack", "dpas_wide split-K", "tiled_wide (lossless)"};
    static bool int8(Mode x) { return x == woa || x == woa_qhf || x == woa_hf_buffer; }
    static bool fp16_out(Mode x) { return x == packed_direct || x == packed_staged || x == dpas_pack; }

    // Rows [first, first + n) as one call, output at the front of attn.
    void run(Mode x, int first, int n) {
        p.q.memcpy(ring, ring0, S * RING * sizeof(hf));
        p.q.memset(attn, 0x5a, (S * Rw + GUARD) * 4);
        const auto s = slots(first, n);
        const size_t f = size_t(first);
        const float *qr = Q + f * Rw, *k = kv + f * at::kHeadDim;
        const int32_t* t = ratio ? top + f * at::kTopK : nullptr;
        auto* hfo = reinterpret_cast<hf*>(attn);
        float* sx = attn + size_t(n) * (Rw / 2);
        bool ok = false;
        switch (x) {
        case woa: ok = mf::try_attend_wide_woa_int8(p.q, s, qr, k, sinks, t, n, ratio, win, attn, true, true, true, true, true); break;
        case woa_qhf:
            ok = mf::q_hf_wide_ok(p.q, s, Qh + f * Rw, k, n, ratio, true, true, true, true, true) &&
                 mf::try_attend_wide_woa_int8(p.q, s, nullptr, k, sinks, t, n, ratio, win, attn, true, true, true, true, true, Qh + f * Rw);
            break;
        case woa_hf_buffer:
            ok = mf::try_attend_wide(p.q, s, qr, k, sinks, t, n, ratio, win, hfo, sx, mf::kWideWholeMinM, true, true, true, true, true, true);
            break;
        case packed_direct:
        case packed_staged:
            ok = mf::try_attend_wide(p.q, s, qr, k, sinks, t, n, ratio, win, hfo, sx, mf::kWideWholeMinM, false, x == packed_direct);
            break;
        case dpas32:
        case dpas_splitk:
            ok = at::attend_and_update_window_dpas_wide(p.q, s, qr, k, sinks, t, n, ratio, win, attn, at::MlaDpasVariant::H32_SPLIT_SLM,
                                                        nullptr, nullptr, &ws, x == dpas_splitk);
            break;
        case dpas_pack:
            ok = at::attend_and_update_window_dpas_wide(p.q, s, qr, k, sinks, t, n, ratio, win, nullptr,
                                                        at::MlaDpasVariant::H32_SPLIT_SLM, hfo, sx, &ws, false);
            break;
        case tiled: ok = at::attend_and_update_window_tiled_wide(p.q, s, qr, k, sinks, t, n, ratio, win, attn, true, true, true); break;
        }
        if (!ok) throw std::runtime_error(std::string("declined: ") + kMode[x] + " M=" + std::to_string(n));
    }

    struct Raw { std::vector<uint8_t> out; std::vector<uint16_t> ring; };
    Raw read() { return {p.rd(reinterpret_cast<const uint8_t*>(attn), (S * Rw + GUARD) * 4), p.rd(reinterpret_cast<const uint16_t*>(ring), S * RING)}; }

    // Bytes from the front of attn of row i of a call over n rows: its values, then its scales / block sums.
    static std::vector<uint8_t> row_of(Mode x, const Raw& r, int i, int n) {
        std::vector<uint8_t> v;
        const auto add = [&](size_t off, size_t bytes) { v.insert(v.end(), r.out.begin() + std::ptrdiff_t(off), r.out.begin() + std::ptrdiff_t(off + bytes)); };
        if (int8(x)) {
            // Written out here, not taken from the launcher: a block of c rows is int8 [c, 32768], then FP32 scales
            // [8 groups, c rounded up to 32]. Above 32 rows there are two of them, where row 0 of each slice would be.
            const int half = (n + 1) / 2, base = n > 32 && i >= half ? half : 0, c = n <= 32 ? n : base ? n - half : half;
            const size_t block = size_t(base) * Rw * (x == woa_hf_buffer ? sizeof(hf) : sizeof(float)), mp = size_t(c + 31) / 32 * 32;
            add(block + size_t(i - base) * Rw, Rw);
            for (size_t g = 0; g < 8; ++g) add(block + size_t(c) * Rw + (g * mp + size_t(i - base)) * 4, 4);
        } else if (fp16_out(x)) {
            add(size_t(i) * Rw * 2, Rw * 2);
            add(size_t(n) * Rw * 2 + size_t(i) * (Rw / 32) * 4, Rw / 32 * 4);
        } else {
            add(size_t(i) * Rw * 4, Rw * 4);
        }
        return v;
    }
    size_t ring_diff(const Raw& a, const Raw& b, int m) const {
        const size_t o = size_t(ring_of(m) - ring);
        return diff_bits(a.ring.data() + o, b.ring.data() + o, RING);
    }
    // The two INT8 blocks of an M-row call: addresses, zeroed scales of absent rows, nothing written outside them.
    void layout(const Raw& r, int M, const std::string& id) {
        std::vector<uint8_t> used(r.out.size(), 0);
        bool ptr = true, zero = true;
        int covered = 0;
        for (int i = 0; i < 2; ++i) {
            const at::WideSlice x = at::wide32_even_slice(M, i);
            const auto y = mf::woa_wide_rows(attn, M, i);
            const size_t base = size_t(x.first) * Rw * 4, mp = size_t(x.count + 31) / 32 * 32;
            ptr &= x.first == covered && x.count >= 16 && x.count <= 32 &&
                   reinterpret_cast<uint8_t*>(y.x) == reinterpret_cast<uint8_t*>(attn) + base &&
                   reinterpret_cast<uint8_t*>(y.scale) == reinterpret_cast<uint8_t*>(y.x) + size_t(x.count) * Rw;
            covered += x.count;
            const size_t sc = base + size_t(x.count) * Rw, end = sc + 8 * mp * 4;
            std::fill(used.begin() + std::ptrdiff_t(base), used.begin() + std::ptrdiff_t(end), uint8_t(1));
            for (size_t g = 0; g < 8; ++g)
                for (size_t m = size_t(x.count); m < mp; ++m) {
                    float v;
                    std::memcpy(&v, r.out.data() + sc + (g * mp + m) * 4, 4);
                    zero &= v == 0.0f;
                }
        }
        size_t stray = 0;
        for (size_t i = 0; i < used.size(); ++i) stray += !used[i] && r.out[i] != 0x5a;
        check(ptr && covered == M, id + " block addresses");
        check(zero, id + " scales of absent rows are zero");
        same(stray, id + " bytes outside the two blocks");
    }

    void gate() {
        for (bool f : {false, true})
            for (int r : {0, 1, 2}) {
                if (f && !r) continue;   // no compressed rows, no slab
                select(r, f);
                for (int xi = woa; xi <= tiled; ++xi) {
                    const Mode x = Mode(xi);
                    if (f && (x == packed_direct || x == packed_staged)) continue;   // FP4 exists with INT8 rows only
                    for (int M : kWidths) {
                        const std::string id = std::string("mla ") + kMode[x] + (f ? " fp4" : " f16") + " ratio=" + std::to_string(r) +
                                               " M=" + std::to_string(M);
                        run(x, 0, M);
                        const Raw got = read();
                        run(x, 0, 32);
                        const Raw lo = read();
                        run(x, M - 32, 32);
                        const Raw hi = read();
                        size_t values = 0, rings = 0, lost = 0;
                        for (int m = 0; m < M; ++m) {
                            const bool in_lo = m < 32;
                            const Raw& want = in_lo ? lo : hi;
                            const auto a = row_of(x, got, m, M), b = row_of(x, want, in_lo ? m : m - (M - 32), 32);
                            values += diff_bits(a, b);
                            rings += ring_diff(got, want, m);
                            lost += std::all_of(a.begin(), a.end(), [](uint8_t v) { return v == 0x5a; });
                        }
                        same(values, id + " output");
                        same(rings, id + " rings");
                        check(!lost, id + " every row is written");
                        if (x == woa) layout(got, M, id);
                    }
                }
            }
        std::printf("[w32] mla parity done\n");
        std::fflush(stdout);
        // Refusals happen before the first launch: one ring in both slices, and more than 64 slots.
        select(1, false);
        for (int qhf = 0; qhf < 2; ++qhf) {
            run(woa, 0, 32);
            const Raw before = read();
            auto s = slots(0, S);
            s.ring_f16[40] = s.ring_f16[3];
            bool threw = false;
            try {
                (void)mf::try_attend_wide_woa_int8(p.q, s, qhf ? nullptr : Q, kv, sinks, top, S, 1, win, attn, true, true, true, true, true,
                                                   qhf ? Qh : nullptr);
            } catch (const std::exception&) { threw = true; }
            const Raw after = read();
            check(threw && diff_bits(before.out, after.out) + diff_bits(before.ring, after.ring) == 0,
                  std::string("mla refuses a ring shared by two slices") + (qhf ? " (q_hf)" : ""));
            if (qhf) check(!mf::q_hf_wide_ok(p.q, s, Qh, kv, S, 1, true, true, true, true, true), "q_hf_wide_ok sees the shared ring");
        }
        bool threw = false;
        try { (void)mf::try_attend_wide_woa_int8(p.q, slots(0, S), Q, kv, sinks, top, at::kMaxWideSlots + 1, 1, win, attn, true, true, true, true, true); }
        catch (const std::exception&) { threw = true; }
        check(threw, "mla refuses >kMaxWideSlots slots");
        // The comparison can fail: one query value of the last slot.
        run(woa, 0, S);
        const auto a = row_of(woa, read(), S - 1, S);
        const float big = 9.0f;
        p.q.memcpy(Q + size_t(S - 1) * Rw + 1000, &big, 4).wait_and_throw();
        run(woa, 0, S);
        check(diff_bits(a, row_of(woa, read(), S - 1, S)) != 0, "mla negative control");
    }
};
} // namespace

int main() try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    if (pci.find("a3:00") == std::string::npos) throw std::runtime_error("Card 4 (PCI a3:00) only, got PCI " + pci);
    std::printf("W32_S64_GPU device: %s PCI %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), pci.c_str());
    if (q.get_device().get_info<sycl::info::device::local_mem_size>() < mf::RaggedH64Kernel<true>::SLM)
        throw std::runtime_error("not enough SLM for the H64 kernels");
    {
        Pool pool(q);
        const Rows rows(pool);
        { Topk t(q, rows); t.gate(); }
        std::printf("[w32] topk checks=%zu failures=%zu\n", checks, failures);
        std::fflush(stdout);
        for (bool fp4 : {false, true})
            for (int ratio : {1, 2}) { Commit c(q, ratio, fp4); c.gate(); }
        std::printf("[w32] commit checks=%zu failures=%zu\n", checks, failures);
        std::fflush(stdout);
        mirror_gate(q);
        std::printf("[w32] mirror checks=%zu failures=%zu\n", checks, failures);
        std::fflush(stdout);
        { Mla m(q, rows); m.gate(); }
    }
    std::printf("W32_S64_GPU %s checks=%zu failures=%zu\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("W32_S64_GPU FAIL exception: %s (checks=%zu failures=%zu)\n", e.what(), checks, failures);
    return 1;
}
#endif
