// Wave-34 (Card 4 only, PCI a3:00): INT8 wo_a / wo_b of a 34..64-slot step in one pass (B70_DSV41_WIDE64_WOA_ONCE) against
// one pass per slice of at most 32 slots.
//   (no argument)  gate, then abba
//   gate   MLA: one woa_rows(attn, M) must hold the bits of the two blocks of woa_wide_rows, moved by the host, with zeros behind
//          the last scale and every other byte of the poisoned buffer untouched; rings equal. FP16 / FP4 slabs, FP32 / FP16
//          queries, and the two rollback kernels on FP16 slabs.
//          wo_a + wo_b, Q8_0_P and Q6_K: the one pass bit for bit against the SAME kernels run on each slice.
//          The Wave-32 path (=0) uses other kernels on its slices (try_wo_ab_prequant: a scale per 32 K of cat, another K split),
//          so its output can not have equal bits. Both are measured against an FP32 product instead.
//   abba   cold DRAM, A/B/B/A, wo_a + wo_b of the Wave-32 path and of the one pass. Reported, not a gate.
//
// 23 kernels are launched, but the headers hold many more: build for JIT with one image per kernel. From the repository root:
//   icpx -std=c++20 -O2 -fsycl -fsycl-device-code-split=per_kernel -fp-model=precise -ffp-contract=off
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Iarcane/include -Iarcane/include/runtime
//     -Iarcane/include/loaders -Iarcane/include/kernels/attention -Iarcane/include/kernels/quant -Iarcane/include/kernels/dpas
//     -Iarcane/include/kernels/moe -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc
//     -Iarcane/include/kernels/sampling -Iarcane/src/models
//     arcane/tests/test_w34_dsv41_s64_woa_once_gpu.cpp -o /tmp/test_w34_dsv41_s64_woa_once_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 /tmp/test_w34_dsv41_s64_woa_once_gpu
#include <cstdio>
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::puts("SKIPPED: W34_WOA_ONCE_GPU needs an Xe2 (BMG) SYCL GPU build");
    return 0;
}
#else
#include <sycl/sycl.hpp>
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
namespace kv4 = b70::dsv41_kv_fp4;
namespace mf = b70::dsv41_mla_fast;
namespace i8 = b70::dsv41_q8p_int8;
namespace k8 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;

namespace {
constexpr int S = 64, NC = 1088, L = 4;   // L: weight copies, so that the abba reads each one cold
static_assert(S == 64 && at::kMaxWideSlots == 128 && at::kMaxWideSlots >= S && mf::kWideKernelSlots == 32);
constexpr int kWidths[] = {32, 34, 48, 63, 64};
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
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

using Words = std::vector<uint32_t>;
size_t diff_words(const Words& a, const Words& b) {
    if (a.size() != b.size()) return a.size() + b.size();
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}
void same(size_t diff, const std::string& what) { check(diff == 0, what + " diff_words=" + std::to_string(diff)); }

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

struct Evict {
    static constexpr size_t N = (96u << 20) / 4;
    const uint32_t* ev;
    uint32_t* sink;
    void operator()(sycl::id<1> i) const {
        uint32_t t = 0;
        for (size_t j = i[0]; j < N / 16; j += 4096) t += ev[j * 16];
        if (t == 0x12345678u) *sink = t;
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
    // The kernels of the one pass on each of the two blocks of woa_wide_rows.
    void oracle(Fmt f, float* attn, int M) const {
        const uint8_t *wA = wa[f][0], *wB = wb[f][0];
        for (int i = 0; i < 2; ++i) {
            const at::WideSlice x = at::wide32_even_slice(M, i);
            const size_t first = size_t(x.first);
            const int n = x.count;
            const auto r = mf::woa_wide_rows(attn, M, i);
            float* const y = out + first * i8::kEmbd;
            hf* const c = f == Q6K ? q5k + first * i8::kOCat : reinterpret_cast<hf*>(cat + first * i8::kOCat);
            void* const scratch = f == Q6K ? static_cast<void*>(cat + first * i8::kOCat) : static_cast<void*>(c + size_t(n) * i8::kOCat);
            const i8::Args<hf> a{wA, nullptr, r.x, r.scale, c, nullptr, nullptr, i8::kOLora, 0, i8::kOIn, n, i8::kOGroups, 0u};
            if (f == Q6K) i8::submit<k8::SplitKernel<k8::Q6, 2, 2, hf>>(p.q, a);
            else if (i8::team_pipe()) i8::submit<i8::WideTileKernel<i8::Q8Tiles, 4, 2, 128, hf>>(p.q, a);
            else i8::submit<i8::TeamKernel<8, 2, hf>>(p.q, a);
            const auto s = i8::rows_at(scratch, n, i8::kOCat);
            i8::launch_quant(p.q, i8::FromRows<hf>{c}, s, n, i8::kOCat);
            const i8::Args<float> b{wB, nullptr, s.x, s.scale, y, nullptr, nullptr, i8::kEmbd, 0, i8::kOCat, n, 1, 0u};
            if (f == Q6K) i8::submit<k8::SplitKernel<k8::Q6, 3, 1, float>>(p.q, b);
            else i8::submit<i8::TeamKernel<4, 2, float, false>>(p.q, b);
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
    // sliced: written with woa_once off, whole: with it on. relL2 (when wanted): x is the FP32 attention that the codes stand for.
    void gate(float* sliced, float* whole, int M, uint32_t word, const std::string& id, std::array<Got, 2>* wave32 = nullptr,
              std::array<Got, 2>* wave34 = nullptr) {
        const size_t m = size_t(M);
        for (Fmt f : {Q8P, Q6K}) {
            const std::string n = id + " " + kFmt[f];
            mf::woa_once_enabled() = true;
            const Got a = run(word, [&] { graph(f, 0, whole, M); });
            const Got b = run(word, [&] {
                if (M > 32) return oracle(f, sliced, M);
                mf::woa_once_enabled() = false;   // up to 32 slots the switch changes nothing
                graph(f, 0, sliced, M);
            });
            mf::woa_once_enabled() = true;
            same(diff_words(a.out, b.out), n + (M > 32 ? " wo_a + wo_b, one pass against its kernels per slice" : " wo_a + wo_b, switch on / off"));
            if (M > 32) {   // the FP16 rows between wo_a and wo_b
                size_t d = 0;
                const size_t row = size_t(i8::kOCat) / 2;
                for (int i = 0; i < 2; ++i) {
                    const at::WideSlice x = at::wide32_even_slice(M, i);
                    for (size_t j = 0; j < size_t(x.count) * row; ++j) {
                        const size_t g = size_t(x.first) * row + j;
                        d += f == Q6K ? a.q5k[g] != b.q5k[g] : a.cat[g] != b.cat[size_t(x.first) * row * 2 + j];
                    }
                }
                same(d, n + " wo_a");
            }
            check(tail_is(a.out, m * i8::kEmbd * 4, word) && tail_is(a.cat, m * i8::kOCat * 4, word) &&
                      tail_is(a.q5k, f == Q6K && M > 32 ? m * i8::kOCat * 2 : 0, word), n + " nothing is written behind row M");
            if (!wave32 || !wave34) continue;
            (*wave34)[f] = a;
            mf::woa_once_enabled() = false;
            (*wave32)[f] = run(word, [&] { graph(f, 0, sliced, M); });
            mf::woa_once_enabled() = true;
        }
    }

    // relL2 of both paths against the FP32 product of the dequantized rows x [M, 32768].
    void quality(const std::vector<float>& x, int M, const std::array<Got, 2>& wave32, const std::array<Got, 2>& wave34) {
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
            const double r32 = rel(wave32[f].out, ref), r34 = rel(wave34[f].out, ref);
            std::printf("[w34] %-6s M=%d relL2 against FP32: per slice %.3e, one pass %.3e; between them %.3e\n", kFmt[f], M, r32, r34,
                        rel(wave34[f].out, wave32[f].out));
            std::fflush(stdout);
            check(r32 < 0.03 && r34 < 0.03, std::string(kFmt[f]) + " relL2 below 3%");
        }
    }
};

// ------------------------------------------------------------------------------------------------------ attention
int position(int m, int ratio) {   // empty and short windows, a wrap of the ring, long histories
    const int base[8] = {0, 3, 126, 127, 128, 255, 900 + m, 1023};
    const int p = base[(m * 3 + m / 8) % 8];
    return ratio == 2 ? 2 * p + m % 2 : p;
}

struct Mla {
    enum Mode { h64, h64_qhf, direct32, staged };
    static constexpr const char* kMode[] = {"h64", "h64 q_hf", "direct32", "staged"};
    static constexpr size_t kAttn = S * Rw * 4 + GUARD;
    Pool p;
    float *Q, *kv, *sinks;
    hf *Qh, *ring0, *ring, *win, *f16;
    uint8_t* fp4;
    int32_t* top;
    kv4::Fp4SlabLayout lay{size_t(NC)};
    size_t slab_step = (lay.total_bytes + 255) / 256 * 256;
    std::array<int, S> sel{};
    int ratio = 0;
    bool slab = false;

    explicit Mla(sycl::queue& q) : p(q) {
        Q = p.get<float>(S * Rw); Qh = p.get<hf>(S * Rw); kv = p.get<float>(size_t(S) * at::kHeadDim);
        sinks = p.get<float>(size_t(at::kHeads)); top = p.get<int32_t>(size_t(S) * at::kTopK);
        ring0 = p.get<hf>(S * RING); ring = p.get<hf>(S * RING); win = p.get<hf>(S * RING);
        f16 = p.get<hf>(size_t(S) * NC * at::kCompRowHalfs);
        fp4 = p.get<uint8_t>(size_t(S) * slab_step);
        p.fill(Q, S * Rw, 41, 1.5f); p.fill(Qh, S * Rw, 41, 1.5f); p.fill(kv, size_t(S) * at::kHeadDim, 42, 1.f);
        p.fill(sinks, size_t(at::kHeads), 43, 1.f, -1.f); p.fill(ring0, S * RING, 44, 1.f);
        p.fill(f16, size_t(S) * NC * at::kCompRowHalfs, 11, 1.3f);
        q.memset(fp4, 0, size_t(S) * slab_step);
        for (int m = 0; m < S; ++m) kv4::quant_row(q, f16 + size_t(m) * NC * at::kCompRowHalfs, fp4 + size_t(m) * slab_step, lay);
        q.wait_and_throw();
    }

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
    at::WideAttnSlots slots(int M) const {
        at::WideAttnSlots s{};
        for (int m = 0; m < M; ++m) {
            const int pos = position(m, ratio);
            s.ring_f16[m] = ring + size_t(m * 5 % S) * RING;
            if (ratio && slab) s.fp4.slab[m] = fp4 + size_t(m) * slab_step;
            else if (ratio) s.comp_rows_f16[m] = f16 + size_t(m) * NC * at::kCompRowHalfs;
            s.pos[m] = pos;
            s.prev[m] = std::min(pos, at::kSwa - 1);
            s.k_sel[m] = sel[size_t(m)];
            s.n_comp[m] = ratio ? (pos + 1) / ratio : 0;
        }
        if (ratio && slab) s.fp4.rows = NC;
        return s;
    }

    struct Got { Words attn, ring; };
    Got run(Mode x, int M, bool once, uint32_t word, float* attn) {
        p.q.memcpy(ring, ring0, S * RING * sizeof(hf));
        p.poison(attn, kAttn, word);
        mf::woa_once_enabled() = once;
        const bool fast = x == h64 || x == h64_qhf, qhf = x == h64_qhf;
        const bool ok = mf::try_attend_wide_woa_int8(p.q, slots(M), qhf ? nullptr : Q, kv, sinks, ratio ? top : nullptr, M, ratio, win,
                                                     attn, x != staged, fast, fast, fast, fast, qhf ? Qh : nullptr);
        if (!ok) throw std::runtime_error(std::string("MLA declined: ") + kMode[x] + " M=" + std::to_string(M));
        return {p.rd(attn, kAttn), p.rd(ring, S * RING * sizeof(hf))};
    }

    // What the one layout must hold, byte for byte, from the blocks of the other one. The offsets are written out here, not
    // taken from the launchers: codes [M, 32768], then scales [8, mp]; block i starts where FP32 row `first` would.
    static Words expect(const Words& two, int M, uint32_t word) {
        Words e(two.size(), word);
        const size_t cw = Rw / 4, m = size_t(M), mp = (m + 31) / 32 * 32;
        const size_t half = M > 32 ? (m + 1) / 2 : m;
        std::fill_n(e.begin() + std::ptrdiff_t(m * cw), 8 * mp, 0u);
        for (size_t first = 0; first < m; first += half) {
            const size_t n = std::min(half, m - first), np = (n + 31) / 32 * 32, base = first * Rw;
            std::copy_n(two.begin() + std::ptrdiff_t(base), n * cw, e.begin() + std::ptrdiff_t(first * cw));
            for (size_t g = 0; g < 8; ++g)
                std::copy_n(two.begin() + std::ptrdiff_t(base + n * cw + g * np), n, e.begin() + std::ptrdiff_t(m * cw + g * mp + first));
        }
        return e;
    }
    // The FP32 rows that the codes stand for. Odd blocks of 32 K are stored negated.
    static std::vector<float> dequant(const Words& w, int M) {
        const size_t m = size_t(M), mp = (m + 31) / 32 * 32;
        std::vector<int8_t> c(m * Rw);
        std::memcpy(c.data(), w.data(), c.size());
        std::vector<float> x(m * Rw);
        for (size_t i = 0; i < x.size(); ++i) {
            float s;
            std::memcpy(&s, &w[m * Rw / 4 + (i % Rw / 4096) * mp + i / Rw], 4);
            x[i] = (i / 32 % 2 ? -s : s) * float(c[i]);
        }
        return x;
    }
};

void gate(sycl::queue& q, Proj& proj) {
    Mla mla(q);
    auto* two = mla.p.get<float>(Mla::kAttn / 4);
    auto* one = mla.p.get<float>(Mla::kAttn / 4);
    const auto run = [&](Mla::Mode x, int M, const std::string& id, bool project, bool finite) {
        std::array<Proj::Got, 2> w32, w34;
        Mla::Got b;
        for (uint32_t word : kPoison) {
            const auto a = mla.run(x, M, false, word, two);
            b = mla.run(x, M, true, word, one);
            same(diff_words(b.attn, Mla::expect(a.attn, M, word)), id + " codes, scales, zeroed tail, untouched rest");
            same(diff_words(b.ring, a.ring), id + " rings");
        }
        mf::woa_once_enabled() = true;
        if (!project) return;
        const bool rate = finite && x == Mla::h64 && !mla.slab && M > 32;
        proj.gate(two, one, M, kPoison[0], id, rate ? &w32 : nullptr, rate ? &w34 : nullptr);
        if (rate && (M == 48 || M == 64)) proj.quality(Mla::dequant(b.attn, M), M, w32, w34);
    };
    for (bool slab : {false, true})
        for (int ratio : {0, 1, 2}) {
            if (slab && !ratio) continue;   // no compressed rows, no slab
            mla.select(ratio, slab);
            for (int x = Mla::h64; x <= Mla::staged; ++x) {
                if (x >= Mla::direct32 && (slab || ratio != 2)) continue;   // the rollback kernels read FP16 slabs only
                for (int M : kWidths)
                    run(Mla::Mode(x), M, std::string(Mla::kMode[x]) + (slab ? " fp4" : " fp16") + " ratio=" + std::to_string(ratio) +
                                             " M=" + std::to_string(M), ratio == 2 && x <= Mla::h64_qhf, true);
            }
        }
    // The rollback of the wo_a kernel (B70_DSV41_TEAM_PIPE_FAST=0).
    mla.select(2, false);
    const bool pipe = i8::team_pipe();
    i8::team_pipe() = !pipe;
    for (int M : {48, 63}) run(Mla::h64, M, "other team pipe M=" + std::to_string(M), true, false);
    i8::team_pipe() = pipe;
    // NaN in the last row of either slice: the padding behind a NaN scale is still zero and no other row changes.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (size_t m : {size_t(31), size_t(62)}) q.memcpy(mla.Q + m * Rw + 9000, &nan, 4).wait_and_throw();
    run(Mla::h64, 63, "NaN query M=63", true, false);
    // The comparison can fail: one query value of the last slot.
    const auto before = mla.run(Mla::h64, 64, true, kPoison[0], one);
    const float big = 9.f;
    q.memcpy(mla.Q + 63 * Rw + 1000, &big, 4).wait_and_throw();
    check(diff_words(before.attn, mla.run(Mla::h64, 64, true, kPoison[0], one).attn) != 0, "negative control");

    // Limits, before anything is submitted.
    const auto y = mf::woa_rows(one, 64);
    for (Fmt f : {Q8P, Q6K}) {
        const auto call = [&](sycl::queue& to, int M) {
            return f == Q6K ? k8::try_wo_a_prequant(to, proj.wa[f][0], y, proj.q5k, M) : i8::try_wo_a_prequant(to, proj.wa[f][0], y, proj.q5k, M);
        };
        check(!call(q, 16) && !call(q, at::kMaxWideSlots + 1), std::string(kFmt[f]) + " wo_a declines 16 and >kMaxWideSlots rows");
        sycl::queue any(q.get_context(), q.get_device());
        check(!any.is_in_order() && !call(any, 64), std::string(kFmt[f]) + " wo_a declines an out-of-order queue");
    }
    q.wait_and_throw();
}

void abba(sycl::queue& q, Proj& proj) {
    Pool p(q);
    auto* ev = p.get<uint32_t>(Evict::N);
    auto* sink = p.get<uint32_t>(16);
    q.memset(ev, 0, Evict::N * 4);
    auto* two = p.get<float>(S * Rw);
    auto* one = p.get<float>(S * Rw);
    std::vector<int8_t> codes(S * Rw);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = int8_t(int(mix(uint32_t(i) + 5) % 255) - 127);
    const std::vector<float> scales(8 * S, 1.f / 127.f);
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int M : {48, 64}) {
        const auto put = [&](const i8::Rows& r, int n) {
            q.memcpy(r.x, codes.data(), size_t(n) * Rw).wait_and_throw();
            q.memcpy(r.scale, scales.data(), i8::pad32(n) * 8 * 4).wait_and_throw();
        };
        put(mf::woa_rows(one, M), M);
        for (int i = 0; i < 2; ++i) put(mf::woa_wide_rows(two, M, i), at::wide32_even_slice(M, i).count);
        for (Fmt f : {Q8P, Q6K}) {
            const auto ms = [&](bool once) {   // per layer
                mf::woa_once_enabled() = once;
                q.parallel_for(sycl::range<1>(4096), Evict{ev, sink}).wait_and_throw();   // read-only: nothing to write back later
                const auto t0 = std::chrono::steady_clock::now();
                for (int l = 0; l < L; ++l) proj.graph(f, l, once ? one : two, M);
                q.wait_and_throw();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / L;
            };
            for (int k = 0; k < 3; ++k) { ms(false); ms(true); }   // JIT, clocks
            std::vector<double> a, b;
            for (int k = 0; k < 11; ++k) { a.push_back(ms(false)); b.push_back(ms(true)); b.push_back(ms(true)); a.push_back(ms(false)); }
            const double x = med(a) / med(b);
            std::printf("[w34] ABBA %-6s M=%d wo_a + wo_b: per slice %.4f ms, one pass %.4f ms, %.3fx (expected >= 1.5x: %s)\n", kFmt[f], M,
                        med(a), med(b), x, x >= 1.5 ? "yes" : "NO");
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
    const char* env = std::getenv("B70_DSV41_WIDE64_WOA_ONCE");
    check(mf::woa_once_enabled() == !(env && std::strcmp(env, "0") == 0), "B70_DSV41_WIDE64_WOA_ONCE: only \"0\" turns it off");
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
    const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    if (pci.find("a3:00") == std::string::npos) throw std::runtime_error("Card 4 (PCI a3:00) only, got PCI " + pci);
    if (!q.is_in_order()) throw std::runtime_error("the queue must be in order");
    if (q.get_device().get_info<sycl::info::device::local_mem_size>() < mf::RaggedH64Kernel<true>::SLM)
        throw std::runtime_error("not enough SLM for the H64 kernels");
    std::printf("W34_WOA_ONCE_GPU device: %s PCI %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), pci.c_str());
    {
        Proj proj(q);
        if (mode != "abba") gate(q, proj);
        std::printf("[w34] gate checks=%zu failures=%zu\n", checks, failures);
        std::fflush(stdout);
        if (mode != "gate") abba(q, proj);
    }
    std::printf("W34_WOA_ONCE_GPU %s checks=%zu failures=%zu\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) {
    std::printf("W34_WOA_ONCE_GPU FAIL exception: %s (checks=%zu failures=%zu)\n", e.what(), checks, failures + 1);
    return 1;
}
#endif
