// Wave-25E Track A. Operator parity and cold ABBA vs the Wave-25D row loop.
// Run with ZE_AFFINITY_MASK=5. Use precise FP32, contraction off, BMG AOT.
#include "xe2_dsv41_wide_attn.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <type_traits>

using namespace b70::dsv41_attn;
static_assert(kMaxWideSlots == 128 && kWide32Slots == 32 && kKernelMaxSlots == 16 &&
              std::is_trivially_copyable_v<WideAttnSlots> && std::is_trivially_copyable_v<WideTopkSlots>);

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() { return 0; }
#else
#include "xe2_dsv41_lossless_mla_fast.hpp"
#include <array>
#include <chrono>
#include <string>
#include <vector>

namespace {
using Half = sycl::half;
constexpr int N = 64, C = 8193, D = kHeads * kHeadDim, I = kIdxHeads * kIdxDim;
static_assert(kMaxWideSlots >= N);
constexpr int R = kSwa * kHeadDim, B = kCandTopKBlocks;
constexpr size_t S = select_scratch_floats_needed(1);
constexpr auto variant = MlaDpasVariant::H32_SPLIT_SLM;
constexpr int positions[] = {0, 1, 64, 128, 512, 2048, 8192, 256, 384};
enum class Mode { plain, pick, restricted, mixed };
enum class Op { dpas, tiled, scalar, fast, xmx };

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class F> void rejects(F fn, const char* msg) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(msg);
}

struct Arena {
    sycl::queue& q;
    std::vector<void*> allocs;
    ~Arena() {
        q.wait();
        for (auto p : allocs) sycl::free(p, q);
    }
    template<class T> T* get(size_t n) {
        auto p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        allocs.push_back(p);
        return p;
    }
    // Signed, reproducible, independent values including non-half-exact queries.
    template<class T> void fill(T* p, size_t n, uint32_t seed, float scale = 1.f) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
            uint32_t x = uint32_t(id[0]) + seed * 0x9e3779b9u;
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            p[id[0]] = T(float(int(x >> 8) - 8388608) * (scale / 8388608.f));
        });
    }
};

struct Result {
    Half *ring, *win, *hf;
    float *out, *sx, *scores;
    int32_t *idx, *top, *cand;
    WideTopkSlots t{};
    WideAttnSlots a{};
    explicit Result(Arena& pool)
        : ring(pool.get<Half>(N * R)), win(pool.get<Half>(N * (R + kHeadDim))), hf(pool.get<Half>(N * D)),
          out(pool.get<float>(N * D)), sx(pool.get<float>(N * D / 32)), scores(pool.get<float>(N * S)),
          idx(pool.get<int32_t>(N * S)), top(pool.get<int32_t>(N * kTopK)), cand(pool.get<int32_t>(N * B)) {}
};

struct Test {
    sycl::queue& q;
    Arena pool{q, {}};
    Result ref{pool}, wide{pool};
    MlaSplitKScratch split{};
    Half *comp = pool.get<Half>(N * C * kCompRowHalfs), *initial = pool.get<Half>(N * R);
    float *query = pool.get<float>(N * D), *kv = pool.get<float>(N * kHeadDim), *sinks = pool.get<float>(kHeads);
    float *iq = pool.get<float>(N * I), *iw = pool.get<float>(N * kIdxHeads);
    int32_t *cand = pool.get<int32_t>(N * B);
    static constexpr size_t eviction_words = (128ull << 20) / sizeof(uint32_t);
    uint32_t *evict = pool.get<uint32_t>(eviction_words);
    int M = 0, ratio = 0;
    bool pick = false;
    unsigned cases = 0;

    explicit Test(sycl::queue& queue) : q(queue) {
        pool.fill(comp, N * C * kCompRowHalfs, 1, 2.f);
        pool.fill(initial, N * R, 2);
        pool.fill(kv, N * kHeadDim, 3);
        pool.fill(sinks, kHeads, 4, 2.f);
        pool.fill(iw, N * kIdxHeads, 5, 1.f / 64);
        inputs(6);
        q.memset(evict, 0, eviction_words * sizeof(uint32_t));
        split.allocate(q);
    }
    ~Test() { split.free(q); }

    void inputs(uint32_t seed) {
        pool.fill(query, N * D, seed);
        pool.fill(iq, N * I, seed + 1);
    }

    void setup(int width, int r, Mode mode, int offset, int fixed = -1) {
        M = width;
        ratio = r;
        pick = mode == Mode::pick;
        std::vector<int32_t> lists(M * B, -1);
        for (int m = 0; m < M; ++m) {
            const int p = fixed >= 0 ? fixed : positions[(offset + m) % std::size(positions)];
            const int n = r ? (p + 1) / r : 0;
            const bool restricted = n && (mode == Mode::restricted || (mode == Mode::mixed && m % 2));
            const int blocks = (n + kCandBlockSize - 1) / kCandBlockSize;
            const int count = restricted ? std::max(5, blocks - m) : 0;
            for (int j = 0; j < count; ++j)
                lists[m * B + j] = j == 1 ? -1 : j == 2 ? blocks + 3 : (j * 37 + m) % blocks;
            if (count) lists[m * B + count - 1] = lists[m * B]; // duplicate across tiles
            for (auto* b : {&ref, &wide}) {
                auto& a = b->a;
                auto& t = b->t;
                a.ring_f16[m] = b->ring + m * R;
                a.comp_rows_f16[m] = t.comp_rows_f16[m] = n ? comp + m * C * kCompRowHalfs : nullptr;
                a.pos[m] = t.pos[m] = p;
                a.n_comp[m] = t.n_comp[m] = n;
                a.prev[m] = std::min(kSwa - 1, p);
                a.k_sel[m] = std::min(n, kTopK);
                t.k_blk_in[m] = count;
                t.cand_in[m] = count ? cand + m * B : nullptr;
                t.cand_out[m] = pick && n ? b->cand + m * B : nullptr;
                t.topk_out[m] = n ? b->top + m * kTopK : nullptr;
            }
        }
        q.memcpy(cand, lists.data(), lists.size() * sizeof(int32_t)).wait_and_throw();
    }

    void reset(Result& b, Op op) {
        if (op <= Op::tiled) {
            q.memcpy(b.ring, initial, M * R * sizeof(Half));
            q.memset(b.out, 0xff, M * D * sizeof(float));
            q.memset(b.hf, 0xff, M * D * sizeof(Half));
            q.memset(b.sx, 0xff, M * D / 32 * sizeof(float));
        } else {
            q.memset(b.cand, 0xff, M * B * sizeof(int32_t));
            q.memset(b.top, 0xff, M * kTopK * sizeof(int32_t));
            q.memset(b.scores, 0xff, M * S * sizeof(float));
            q.memset(b.idx, 0xff, M * S * sizeof(int32_t));
            for (int m = 0; m < M; ++m) b.t.k_sel_out[m] = b.t.k_blk_out[m] = -1;
        }
    }

    void run(Result& b, Op op, int flags) {
        auto& t = b.t;
        auto& a = b.a;
        const bool pack = op == Op::dpas && (flags & 1), use_split = flags & 2;
        const bool group = flags & 1, fast_rope = flags & 2, fuse = flags & 4;
        const bool fast = op != Op::scalar, xmx = op == Op::xmx;
        if (&b == &wide) {
            const auto* ids = ratio ? b.top : nullptr;
            bool ok;
            if (op == Op::dpas)
                ok = attend_and_update_window_dpas_wide(q, a, query, kv, sinks, ids, M, ratio, b.win,
                     pack ? nullptr : b.out, variant, pack ? b.hf : nullptr, pack ? b.sx : nullptr, &split, use_split);
            else if (op == Op::tiled)
                ok = attend_and_update_window_tiled_wide(q, a, query, kv, sinks, ids, M, ratio, b.win, b.out,
                                                        group, fast_rope, fuse);
            else
                ok = select_lightning_topk_wide(q, t, iq, iw, M, ratio, pick, b.scores, M*S, b.idx, M*S,
                                                kTopK, kCandBlockSize, B, fast, xmx);
            check(ok, "wide dispatch declined");
            return;
        }
        for (int m = 0; m < M; ++m) {
            RawWindowCache cache{a.ring_f16[m], R * sizeof(Half)};
            const auto* ids = a.k_sel[m] ? b.top + m * kTopK : nullptr;
            if (op == Op::dpas)
                attend_and_update_window_dpas(q, cache, query + m*D, kv + m*kHeadDim, sinks, a.comp_rows_f16[m],
                    ids, a.k_sel[m], a.pos[m], 1, ratio, b.win, pack ? nullptr : b.out + m*D, variant,
                    pack ? b.hf + m*D : nullptr, pack ? b.sx + m*D/32 : nullptr, &split, use_split);
            else if (op == Op::tiled)
                attend_and_update_window_tiled(q, cache, query + m*D, kv + m*kHeadDim, sinks, a.comp_rows_f16[m],
                    ids, a.k_sel[m], a.pos[m], 1, ratio, b.win, b.out + m*D, group, fast_rope, fuse);
            else if (ratio)
                select_lightning_topk(q, t.comp_rows_f16[m], iq + m*I, iw + m*kIdxHeads, t.pos[m], 1, ratio,
                    pick, t.cand_in[m], t.k_blk_in[m], t.cand_out[m], t.k_blk_out[m], t.topk_out[m], t.k_sel_out[m],
                    b.scores + m*S, S, b.idx + m*S, S, kTopK, kCandBlockSize, B, fast, xmx);
            else t.k_blk_out[m] = t.k_sel_out[m] = 0;
        }
    }

    template<class T> void same(const char* field, const T* a, const T* b, size_t n) {
        std::vector<T> x(n), y(n);
        q.memcpy(x.data(), a, n * sizeof(T));
        q.memcpy(y.data(), b, n * sizeof(T)).wait_and_throw();
        if (!std::memcmp(x.data(), y.data(), n * sizeof(T))) return;
        size_t i = 0;
        while (!std::memcmp(&x[i], &y[i], sizeof(T))) ++i;
        std::fprintf(stderr, "%s[%zu] ref=%g wide=%g\n", field, i, double(x[i]), double(y[i]));
        throw std::runtime_error("memcmp mismatch");
    }

    void compare(Op op, int flags) {
        try {
            q.wait_and_throw();
            if (op <= Op::tiled) {
                same("ring", ref.ring, wide.ring, M * R);
                if (op == Op::dpas && (flags & 1)) {
                    same("hf", ref.hf, wide.hf, M * D);
                    same("sx", ref.sx, wide.sx, M * D / 32);
                } else same("out", ref.out, wide.out, M * D);
            } else {
                for (int m = 0; m < M; ++m) {
                    check(ref.t.k_sel_out[m] == wide.t.k_sel_out[m], "k_sel_out mismatch");
                    check(ref.t.k_blk_out[m] == wide.t.k_blk_out[m], "k_blk_out mismatch");
                }
                same("topk", ref.top, wide.top, M * kTopK);
                same("cand", ref.cand, wide.cand, M * B);
                // Includes the final scored tile, carry, dedup and untouched padding.
                same("scores", ref.scores, wide.scores, M * S);
                same("idx", ref.idx, wide.idx, M * S);
            }
            ++cases;
        } catch (...) {
            std::fprintf(stderr, "M=%d p0=%d ratio=%d pick=%d op=%d flags=%d\n",
                         M, ref.a.pos[0], ratio, pick, int(op), flags);
            throw;
        }
    }

    void parity(Op op, int flags = 0) {
        for (auto* b : {&ref, &wide}) {
            reset(*b, op);
            run(*b, op, flags);
        }
        compare(op, flags);
    }

    void matrix() {
        for (int m : {1, 4, 8, 16}) {
            for (int start = 0; start < int(std::size(positions)); start += m) {
                for (int r : {0, 1, 2}) {
                    for (auto mode : {Mode::plain, Mode::pick, Mode::restricted, Mode::mixed}) {
                        if (!r && mode != Mode::plain) continue;
                        setup(m, r, mode, start);
                        for (Op op : {Op::scalar, Op::fast, Op::xmx}) parity(op);
                        // Consume the actual selections, including masked holes in restricted lists.
                        for (int f = 0; f < 4; ++f) parity(Op::dpas, f);
                        for (int f = 0; f < 8; ++f) parity(Op::tiled, f);
                    }
                }
            }
            std::printf("0-ULP PASS M=%d cumulative_cases=%u\n", m, cases);
        }
        // Force the full M=16, 8 splits each case in both output modes.
        setup(16, 1, Mode::plain, 0, 8192);
        parity(Op::xmx);
        parity(Op::dpas, 2);
        parity(Op::dpas, 3);
    }

    void invalid() {
        setup(4, 1, Mode::restricted, 0);
        auto a = wide.a;
        auto t = wide.t;
        auto tiled = [&] { run(wide, Op::tiled, 7); };
        auto dpas = [&] { run(wide, Op::dpas, 3); };
        auto topk = [&] { run(wide, Op::xmx, 0); };
        wide.a.ring_f16[2] = wide.a.ring_f16[3];
        rejects(tiled, "overlapping rings");
        wide.a = a;
        ++wide.a.prev[0];
        rejects(dpas, "wrong prev");
        wide.a = a;
        ++wide.a.ring_f16[2];
        rejects(dpas, "misaligned ring");
        wide.a = a;
        wide.t.cand_in[2] = nullptr;
        rejects(topk, "missing restricted list");
        wide.t = t;
        wide.t.topk_out[1] = wide.idx;
        rejects(topk, "topk aliases scratch");
        wide.t = t;
        rejects([&] { select_lightning_topk_wide(q, wide.t, iq, iw, M, ratio, false,
                                                  wide.scores, M*S - 1, wide.idx, M*S); }, "short scores");
        M = 0;
        rejects(tiled, "empty M");
        M = kMaxWideSlots + 1;
        rejects(topk, "oversize M");
        M = 4;
        std::puts("NEGATIVE_IO PASS");
    }

    double cold(Result& b, Op op, int flags) {
        reset(b, op);
        auto* p = evict;
        q.parallel_for(sycl::range<1>(eviction_words), [=](sycl::id<1> i) { p[i[0]] += 1; });
        q.wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        run(b, op, flags);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }

    void abba(Op op, const char* name, int flags = 0) {
        constexpr int rounds = 5;
        std::array<double, rounds> a{}, b{};
        for (int j = 0; j < rounds; ++j) {
            // New Q and IQ for each matched pair. All inputs, including the initial ring,
            // are identical for both arms. Only the operator and synchronization are timed.
            inputs(100 + 4 * j);
            a[j] = cold(ref, op, flags);
            b[j] = cold(wide, op, flags);
            compare(op, flags);
            inputs(102 + 4 * j);
            b[j] = (b[j] + cold(wide, op, flags)) / 2;
            a[j] = (a[j] + cold(ref, op, flags)) / 2;
            compare(op, flags);
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        const double loop = a[rounds / 2], batch = b[rounds / 2];
        std::printf("ABBA M=%d P=%d %-16s loop_us=%.4f wide_us=%.4f speedup=%.4fx\n",
                    M, wide.a.pos[0], name, loop, batch, loop / batch);
    }

    void bench() {
        std::puts("Cold ABBA median of 5 round means, 128 MiB eviction, ratio=1, unrestricted, "
                  "H32 split-K FP32, tiled hgroup/fast_rope/fuse_derope enabled");
        for (int width : {8, 16}) for (int p : {128, 2048, 8192}) {
            setup(width, 1, Mode::plain, 0, p);
            abba(Op::scalar, "topk_wide_scalar");
            abba(Op::fast, "topk_wide_fast");
            abba(Op::xmx, "topk_wide_dpas");
            abba(Op::dpas, "dpas_wide", 2);
            abba(Op::tiled, "tiled_wide", 7);
        }
    }
};
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    check(mask && !std::strcmp(mask, "5"), "requires ZE_AFFINITY_MASK=5");
    check(!setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:0", 1), "cannot set Level Zero selector");
    sycl::queue q{sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (auto& e : errors) std::rethrow_exception(e);
    }, sycl::property::queue::in_order{}};
    const auto dev = q.get_device();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("ZE_AFFINITY_MASK=5 device=%s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
    check(pci == "0000:e3:00.0", "expected Card 5");
    Test t(q);
    t.invalid();
    t.matrix();
    t.bench();
    std::printf("W25E_WIDE_ATTN_PASS cases=%u max_ulps=0\n", t.cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W25E_WIDE_ATTN_FAIL %s\n", e.what());
    return 1;
}
#endif
