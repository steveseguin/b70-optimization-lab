// Wave-20J standalone gate. The FP32 oracle accumulates in K order using the
// original float inputs and unrounded dequantized weights. Wave-20I is a
// separate bitwise oracle for FP16 DPAS and its narrowed output.
#include "deepseek41_prefill_fast.hpp"
#ifdef TEST_GPU_MODE
#include "xe2_dsv41_moe.hpp"
#endif
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace b70;
using namespace b70::dsv41_fast;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

struct Shape {
    int N, K, groups;
    size_t group_bytes() const { return size_t(N) * K / 32 * 34; }
};

// Use normal binary16 scales in [2^-8, 2^-7). The low 10 bits
// exercise independent scales for even/odd blocks and every output.
Bytes weights(Shape s, std::mt19937& rng) {
    Bytes w(s.groups * s.group_bytes());
    const size_t plane = size_t(s.N) * s.K;
    for (int g = 0; g < s.groups; ++g) {
        auto* p = w.data() + g * s.group_bytes();
        for (size_t i = 0; i < plane; ++i) p[i] = uint8_t(rng());
        for (size_t i = 0; i < plane / 32; ++i) {
            uint16_t d = (7 << 10) | (rng() & 1023);
            std::memcpy(p + plane + 2 * i, &d, 2);
        }
    }
    return w;
}

Floats reference(Shape s, int M, const Bytes& w, const Floats& x) {
    const int K = s.K, N = s.N;
    Floats y(size_t(M) * N * s.groups), xt(size_t(M) * K), sums(M);
    for (int g = 0; g < s.groups; ++g) {
        const auto* codes = w.data() + g * s.group_bytes();
        const auto* scales = codes + size_t(N) * K;
        for (int k = 0; k < K; ++k)
            for (int m = 0; m < M; ++m)
                xt[k * M + m] = x[(m * s.groups + g) * K + k];
        for (int n = 0; n < N; ++n) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            for (int b = 0; b < K / 32; ++b) {
                uint16_t bits;
                std::memcpy(&bits, scales + (n * (K / 32) + b) * 2, 2);
                const float d = (1024 + (bits & 1023)) * 0x1p-18f;
                for (int i = 0; i < 32; ++i) {
                    const int k = b * 32 + i;
                    const float a = d * std::bit_cast<int8_t>(codes[n * K + k]);
                    for (int m = 0; m < M; ++m) sums[m] += xt[k * M + m] * a;
                }
            }
            for (int m = 0; m < M; ++m) y[(m * s.groups + g) * N + n] = sums[m];
        }
    }
    return y;
}

double worst_rmse = 0, worst_cos = 1;
template<class T>
void compare(const std::vector<T>& out, const Floats& ref, int cols) {
    double err = 0, norm = 0, min_cos = 1;
    for (size_t off = 0; off < out.size(); off += cols) {
        double dot = 0, yy = 0, rr = 0;
        for (int n = 0; n < cols; ++n) {
            const double y = float(out[off + n]), r = ref[off + n];
            err += (y - r) * (y - r);
            yy += y * y;
            rr += r * r;
            dot += r * y;
        }
        const double cos = dot / std::sqrt(yy * rr);
        if (!(cos >= 0.999999)) throw std::runtime_error("min cosine below 0.999999");
        min_cos = std::min(min_cos, cos);
        norm += rr;
    }
    const double rmse = std::sqrt(err / norm);
    check(rmse <= 1e-3, "relative RMSE above 1e-3");
    worst_rmse = std::max(worst_rmse, rmse);
    worst_cos = std::min(worst_cos, min_cos);
}

void cpu_tests() {
    alignas(64) float a[512]{}, b[512]{};
    alignas(64) uint8_t w[4352]{};
    check(valid_half_pack(a, b, 511), "pack tail");
    check(!valid_half_pack(a, a, 32), "in-place narrowing");
    check(!valid_half_pack(a, a + 8, 32), "partial overlap");
    check(!valid_half_pack(a + 8, a, 32), "reverse overlap");
    check(!valid_half_pack(reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(a) + 2), b, 32),
          "misaligned pack src");
    check(!valid_half_pack(a, reinterpret_cast<uint8_t*>(b) + 1, 32), "misaligned pack dst");
    check(!valid_half_pack(nullptr, b, 32) && !valid_half_pack(a, nullptr, 32), "null pack");
    check(!valid_half_pack(a, b, SIZE_MAX), "byte overflow");
    check(!valid_half_pack(a, b, 0), "empty pack");
    check(valid_q8p_gemm(w, a, b, 16, 256, 1, 256, 16, false), "short N");
    check(!valid_q8p_gemm(w + 1, a, b, 16, 256, 1, 256, 16, false), "weight alignment");
    check(!valid_q8p_gemm(w, a + 1, b, 16, 256, 1, 256, 16, false), "input alignment");
    check(!valid_q8p_gemm(w, a, b + 1, 16, 256, 1, 256, 16, false), "output alignment");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 224, 16, false), "short P pitch");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 256, 15, false), "short Y pitch");
    check(!valid_q8p_gemm(w, a, b, 16, 288, 1, 288, 16, false), "incomplete scale strip");
    check(!valid_q8p_gemm(w, a, a, 16, 256, 1, 256, 16, false), "P/Y overlap");
    check(!valid_q8p_gemm(w, a, w, 16, 256, 1, 256, 16, false), "W/Y overlap");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 256, 16, false, 0) &&
              !valid_q8p_gemm(w, a, b, 16, 256, 1, 256, 16, false, 2),
          "bad groups");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 256, 16, true), "half_out Y pitch % 32");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 8 * 256, 8 * 16, true, 8), "grouped half_out odd 64B");
    check(!valid_q8p_gemm(w, a, b, 24, 256, 1, 256, 32, false), "bad N % 16");
    check(!valid_q8p_gemm(w, a, b, 0, 256, 1, 256, 32, false), "N == 0");
    check(!valid_q8p_gemm(w, a, b, 16, 128, 1, 256, 32, false), "K < 256");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 0, 256, 32, false), "M < 1");
    check(!valid_q8p_gemm(w, a, b, 16, 256, 1, 260, 32, false), "P pitch % 32");
    check(!valid_q8p_gemm(w, a, b, 16, (1 << 24) + 256, 1, (1 << 24) + 256, 32, false), "24-bit K");
    Shape s{16, 256, 8};
    std::mt19937 rng(20);
    auto bytes = weights(s, rng);
    Floats x(3 * 8 * 256);
    for (int m = 0; m < 3; ++m)
        for (int g = 0; g < 8; ++g) {
            const int k = 32 * g + m;
            x[(m * 8 + g) * 256 + k] = 1;
            bytes[g * s.group_bytes() + k] = uint8_t(-1 - g);
            uint16_t d = 7 << 10;
            std::memcpy(bytes.data() + g * s.group_bytes() + 4096 + 2 * g, &d, 2);
        }
    const auto ref = reference(s, 3, bytes, x);
    for (int i = 0; i < 24; ++i) check(ref[16 * i] == float(-1 - i % 8) / 256, "group stride");
    compare(ref, ref, 16);
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
using hf = sycl::half;
template<class T> struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t n) : q(queue), p(sycl::aligned_alloc_device<T>(64, n, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { sycl::free(p, q); }
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        q.wait_and_throw();
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

template<class F>
double bench(sycl::queue& q, F fn) {
    using Clock = std::chrono::steady_clock;
    fn();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < 8; ++i) fn();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 8;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

Floats inputs(size_t count, std::mt19937& rng) {
    Floats v(count);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& a : v) a = dist(rng);
    return v;
}

void conversions(sycl::queue& q, std::mt19937& rng) {
    constexpr size_t n = 8195;
    auto gate = inputs(n, rng), up = inputs(n, rng);
    for (size_t i = 0; i < n; ++i) { gate[i] *= 24; up[i] *= 24; }
    gate[0] = 90000; gate[1] = -90000; up[0] = 90000;
    gate[2] = 90000; up[2] = -90000;
    Buffer<float> g(q, gate), u(q, up), f(q, n + 29);
    q.memset(f.p, 0, (n + 29) * sizeof(float)).wait_and_throw();
    Buffer<hf> h(q, n + 29);
    q.fill(h.p, hf(123), n + 1);
    launch_dsv41_pack_f32_to_fp16(q, g.p, h.p, n);
    auto packed = h.read(n + 1);
    check(packed.back() == hf(123), "pack tail canary");
    packed.pop_back();
    auto rounded = [](float v) { return hf(std::clamp(v, -65504.0f, 65504.0f)); };
    Floats ref(n);
    for (size_t i = 0; i < n; ++i) ref[i] = std::clamp(gate[i], -65504.0f, 65504.0f);
    check(std::equal(packed.begin(), packed.end(), ref.begin(),
                     [&](hf a, float b) { return a == rounded(b); }), "pack rounding");
    compare(packed, ref, int(n));
    for (size_t cnt : {size_t(1), size_t(3), size_t(4096), size_t(8195)}) {
        const size_t off = (cnt == 3) ? 1u : 0u;
        q.fill(h.p, hf(123), off + cnt + 1);
        launch_dsv41_pack_f32_to_fp16(q, g.p + off, h.p + off, cnt);
        auto psub = h.read(off + cnt + 1);
        check(psub.back() == hf(123), "pack sub tail canary");
        for (size_t i = 0; i < cnt; ++i)
            check(psub[off + i] == rounded(gate[off + i]), "pack scalar/small exact");
    }
    Buffer<hf> old_h(q, n + 29);
    for (float limit : {10.0f, 500.0f}) {
        dsv41::launch_dsv41_swiglu_clamp(q, g.p, u.p, f.p, n, limit);
        launch_xmx_split_x<1>(q, f.p, reinterpret_cast<sycl::ext::oneapi::bfloat16*>(old_h.p), nullptr, 1, 1,
                              int(n + 29));
        q.fill(h.p, hf(123), n + 1);
        launch_dsv41_swiglu_clamp_f16(q, g.p, u.p, h.p, n, limit);
        auto got = h.read(n + 1);
        check(got.back() == hf(123), "SwiGLU canary");
        got.pop_back();
        const auto old_hf = old_h.read(n);
        for (size_t i = 0; i < n; ++i) {
            const float a = std::fmin(gate[i], limit);
            const float b = std::fmax(-limit, std::fmin(up[i], limit));
            ref[i] = std::clamp((a / (1 + std::exp(-a))) * b, -65504.0f, 65504.0f);
            if (got[i] != old_hf[i]) {
                std::fprintf(stderr, "SwiGLU mismatch limit=%g i=%zu gate=%g up=%g wave20i_hf=%.9g got=%.9g\n",
                             limit, i, gate[i], up[i], float(old_hf[i]), float(got[i]));
                throw std::runtime_error("SwiGLU vs Wave-20I");
            }
        }
        compare(got, ref, int(n));
    }
}

// Match launch_gemm_normed_xmx (5120 % 2048 != 0, so wkv is unsplit).
template<int MT, int WG, bool Split = false>
void legacy(sycl::queue& q, const uint8_t* w, const hf* p, float* y, int N, int K, int M) {
    constexpr int ks = Split ? 4 : 1;
    const size_t gn = (N + WG * 16 - 1) / (WG * 16), gm = (M + MT * 8 - 1) / (MT * 8);
    q.parallel_for(sycl::nd_range<2>({gn * ks * WG, gm}, {WG, 1}),
                   EsimdXmxQ8PFp16Kernel<MT, WG, Split>{w, p, y, nullptr, N, K, M, ks, false});
}

void split(sycl::queue& q, const float* x, hf* p, int M, int K, int tile) {
    launch_xmx_split_x<1>(q, x, reinterpret_cast<sycl::ext::oneapi::bfloat16*>(p),
                          nullptr, M, (M + tile - 1) / tile * tile, K);
}

void projections(sycl::queue& q, Shape s, std::mt19937& rng) {
    const auto [N, K, groups] = s;
    constexpr int rows = 256;
    const int cols = N * groups, width = K * groups;
    const auto w = weights(s, rng);
    const auto x = inputs(rows * width, rng);
    const auto ref = reference(s, rows, w, x);
    Buffer<uint8_t> W(q, w);
    Buffer<float> X(q, x), Y(q, (rows + 1) * cols), old(q, rows * cols);
    Buffer<hf> P(q, rows * width), scratch(q, rows * K);
    const bool grouped = groups == 8;
    Buffer<float> gin(q, grouped ? rows * width : 1), gout(q, grouped ? rows * cols : 1);
    Buffer<hf> cat(q, grouped ? (rows + 1) * cols : 1);
    Buffer<float> ks(q, N == 512 ? 4 * rows * N : 1);
    Buffer<uint8_t> wb(q, grouped ? weights({5120, 8192, 1}, rng) : Bytes(1));
    Buffer<float> final(q, grouped ? rows * 5120 : 1);
    Buffer<hf> old_cat(q, grouped ? rows * cols : 1);
    for (int M : {33, 47, 64, 128, 256}) {
        const size_t count = size_t(M) * cols;
        const auto wave_i = [&] {
            if (grouped) launch_dsv41_deinterleave_wo_a_in(q, X.p, gin.p, M);
            for (int g = 0; g < groups; ++g) {
                const auto* wg = W.p + g * s.group_bytes();
                const auto* in = grouped ? gin.p + g * M * K : X.p;
                auto* out = grouped ? gout.p + g * M * N : old.p;
                split(q, in, scratch.p, M, K, N == 512 ? 16 : 32);
                if (N == 512) legacy<2, 4>(q, wg, scratch.p, out, N, K, M);
                else legacy<4, 8>(q, wg, scratch.p, out, N, K, M);
            }
            if (grouped) launch_dsv41_interleave_wo_a_out(q, gout.p, old.p, M);
        };
        const auto pack = [&] { launch_dsv41_pack_f32_to_fp16(q, X.p, P.p, size_t(M) * width); };
        wave_i();
        auto expected = old.read(count);
        compare(expected, ref, N);
        pack();
        std::printf("J1 M=%d N=%d K=%d groups=%d us", M, N, K, groups);
        if (!grouped) {
            q.fill(Y.p, -90001.0f, count + cols);
            check(launch_dsv41_q8p_fp16_prepacked(q, W.p, P.p, Y.p, N, K, M), "prepacked launch");
            auto got = Y.read(count + cols);
            check(std::all_of(got.begin() + count, got.end(), [](float v) { return v == -90001; }), "GEMM M tail");
            got.resize(count);
            compare(got, ref, N);
            check(!std::memcmp(got.data(), expected.data(), count * sizeof(float)), "prepacked vs Wave-20I");
            const double baseline = bench(q, wave_i);
            const double pack_us = bench(q, pack);
            const double pre_us = bench(q, [&] { launch_dsv41_q8p_fp16_prepacked(q, W.p, P.p, Y.p, N, K, M); });
            std::printf(" wave20i=%.2f pack=%.2f prepack=%.2f", baseline, pack_us, pre_us);
            if (N == 512) {
                auto ksplit = [&] {
                    legacy<2, 4, true>(q, W.p, P.p, ks.p, N, K, M);
                    launch_xmx_split_x<1>(q, ks.p, reinterpret_cast<sycl::ext::oneapi::bfloat16*>(scratch.p),
                                          nullptr, 1, 1, 1); // no-op guard unused
                };
                (void)ksplit;
                auto ks_run = [&] {
                    legacy<2, 4, true>(q, W.p, P.p, ks.p, N, K, M);
                    launch_xmx_ksplit_reduce(q, ks.p, Y.p, M, N, 4);
                };
                const double k = bench(q, ks_run);
                const auto reduced = Y.read(count);
                compare(reduced, ref, N);
                std::printf(" ks4=%.2f ks4_exact=%d", k, int(reduced == expected));
            }
        } else {
            const auto baseline = bench(q, wave_i);
            const double pack_us = bench(q, pack);
            const auto fused = [&] { launch_dsv41_q8p_fp16_grouped_wo_a(q, W.p, P.p, cat.p, M); };
            split(q, old.p, old_cat.p, M, cols, 32);
            const auto narrowed = old_cat.read(count);
            q.fill(cat.p, hf(12345), count + cols);
            fused();
            auto got = cat.read(count + cols);
            check(std::all_of(got.begin() + count, got.end(), [](hf v) { return v == hf(12345); }), "cat tail");
            got.resize(count);
            compare(got, ref, N);
            check(!std::memcmp(got.data(), narrowed.data(), count * sizeof(hf)), "cat vs Wave-20I");
            const double one = bench(q, fused);
            const double old_us = bench(q, [&] {
                wave_i();
                split(q, old.p, old_cat.p, M, cols, 32);
                legacy<4, 8>(q, wb.p, old_cat.p, final.p, 5120, cols, M);
            });
            const auto old_out = final.read(M * 5120);
            const double new_us = bench(q, [&] {
                pack();
                fused();
                launch_dsv41_q8p_fp16_prepacked(q, wb.p, cat.p, final.p, 5120, cols, M);
            });
            const auto new_out = final.read(M * 5120);
            check(!std::memcmp(new_out.data(), old_out.data(), M * 5120 * sizeof(float)), "wo_a + wo_b");
            std::printf(" wave20i=%.2f pack=%.2f grouped=%.2f wo19=%.2f wo3=%.2f ratio=%.3f",
                        baseline, pack_us, one, old_us, new_us, old_us / new_us);
        }
        std::puts("");
        std::fflush(stdout);
    }
}

// Check partial M/N tails, grouped saturation/canary, and alignment guards.
void pitched_tail(sycl::queue& q) {
    constexpr int N = 16, K = 256, M = 33;
    Bytes w(N * K / 32 * 34);
    for (int n = 0; n < N; ++n)
        std::fill_n(w.data() + n * K, K, n % 2 ? 128 : 127);
    for (size_t i = N * K; i < w.size(); i += 2) w[i + 1] = 0x3c;  // FP16 1
    std::vector<hf> p(M * K, hf(-99));
    for (int m = 0; m < M; ++m) std::fill_n(p.data() + m * K, K, hf(m % 2 ? 1 : 4));
    Buffer<uint8_t> W(q, w);
    Buffer<hf> P(q, p);
    Buffer<float> Y(q, (M + 1) * N);
    q.fill(Y.p, -777.0f, (M + 1) * N);
    check(launch_dsv41_q8p_fp16_prepacked(q, W.p, P.p, Y.p, N, K, M), "prepacked small N tail");
    const auto y = Y.read((M + 1) * N);
    for (int m = 0; m <= M; ++m) {
        for (int n = 0; n < N; ++n) {
            const int dot = K * (n % 2 ? -128 : 127) * (m % 2 ? 1 : 4);
            const float expected = m == M ? -777.0f : float(dot);
            if (y[m * N + n] != expected) throw std::runtime_error("prepacked tail mismatch");
        }
    }
    ++checks;
    // Multi-WG partial N tail (N = 144 -> 2nd WG spans 128..255 with N_rem = 16).
    {
        constexpr int Nm = 144, Km = 256, Mm = 33;
        Bytes wm(Nm * Km / 32 * 34);
        for (int n = 0; n < Nm; ++n)
            std::fill_n(wm.data() + n * Km, Km, (n % 3) - 1);
        for (size_t i = Nm * Km; i < wm.size(); i += 2) wm[i + 1] = 0x3c;
        std::vector<hf> pm(Mm * Km, hf(-5));
        for (int m = 0; m < Mm; ++m) std::fill_n(pm.data() + m * Km, Km, hf((m % 3) + 1));
        Buffer<uint8_t> Wm(q, wm);
        Buffer<hf> Pm(q, pm);
        Buffer<float> Ym(q, (Mm + 1) * Nm);
        q.fill(Ym.p, -777.0f, (Mm + 1) * Nm);
        check(launch_dsv41_q8p_fp16_prepacked(q, Wm.p, Pm.p, Ym.p, Nm, Km, Mm), "prepacked multi-WG tail");
        const auto ym = Ym.read((Mm + 1) * Nm);
        for (int m = 0; m <= Mm; ++m) {
            for (int n = 0; n < Nm; ++n) {
                const float want = m == Mm ? -777.0f : float(Km * ((n % 3) - 1) * ((m % 3) + 1));
                if (ym[m * Nm + n] != want) throw std::runtime_error("multi-WG partial N float tail mismatch");
            }
        }
        ++checks;
    }
    // Grouped wo_a saturation (FP16 +-65504) and partial row tail at M=33.
    {
        constexpr int Ng = 1024, Kg = 4096, G = 8, Mg = 33;
        Bytes wg(size_t(G) * Ng * (Kg / 32 * 34));
        for (int g = 0; g < G; ++g) {
            uint8_t* wptr = wg.data() + size_t(g) * Ng * (Kg / 32 * 34);
            for (int n = 0; n < Ng; ++n) std::fill_n(wptr + size_t(n) * Kg, Kg, n % 2 ? 128 : 127);
            for (size_t i = size_t(Ng) * Kg; i < size_t(Ng) * (Kg / 32 * 34); i += 2) wptr[i + 1] = 0x3c; // 1.0
        }
        std::vector<hf> pg(size_t(Mg) * G * Kg);
        for (int m = 0; m < Mg; ++m) std::fill_n(pg.data() + size_t(m) * G * Kg, G * Kg, hf(m == 32 ? 1.0f : 0.25f));
        Buffer<uint8_t> Wg(q, wg);
        Buffer<hf> Pg(q, pg), Yg(q, size_t(Mg + 1) * G * Ng);
        q.fill(Yg.p, hf(123), size_t(Mg + 1) * G * Ng);
        launch_dsv41_q8p_fp16_grouped_wo_a(q, Wg.p, Pg.p, Yg.p, Mg);
        const auto yg = Yg.read(size_t(Mg + 1) * G * Ng);
        for (int m = 0; m <= Mg; ++m) {
            for (int c = 0; c < G * Ng; ++c) {
                const int n = c % Ng;
                const float val = float(Kg) * float(n % 2 ? -128 : 127) * (m == 32 ? 1.0f : 0.25f);
                const hf want = m == Mg ? hf(123) : hf(std::clamp(val, -65504.0f, 65504.0f));
                if (yg[size_t(m) * G * Ng + c] != want) throw std::runtime_error("grouped wo_a saturation/tail");
            }
        }
        ++checks;
    }
}

void negative_guards(sycl::queue& q) {
    sycl::queue ooo(q.get_context(), q.get_device());
    Buffer<float> f(q, 512 * 32);
    Buffer<hf> h(q, 512 * 32);
    Buffer<uint8_t> w(q, 16 * 256 / 32 * 34);
    auto must_throw = [&](auto fn, const char* what) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, what);
    };
    must_throw([&] { launch_dsv41_pack_f32_to_fp16(ooo, f.p, h.p, 64); }, "pack ooo queue");
    must_throw([&] { launch_dsv41_pack_f32_to_fp16(q, f.p, reinterpret_cast<hf*>(f.p), 64); }, "pack overlap");
    must_throw([&] {
        launch_dsv41_pack_f32_to_fp16(
            q, reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(f.p) + 2), h.p, 64);
    }, "pack misaligned");
    must_throw([&] { launch_dsv41_swiglu_clamp_f16(ooo, f.p, f.p + 64, h.p, 64, 10.0f); }, "swiglu ooo queue");
    must_throw([&] { launch_dsv41_swiglu_clamp_f16(q, f.p, f.p + 64, h.p, 64, 0.0f); }, "swiglu limit 0");
    must_throw([&] { launch_dsv41_swiglu_clamp_f16(q, f.p, f.p + 64, h.p, 64, NAN); }, "swiglu limit NaN");
    must_throw([&] { launch_dsv41_swiglu_clamp_f16(q, f.p, f.p + 64, h.p, 64, INFINITY); }, "swiglu limit Inf");
    must_throw([&] { launch_dsv41_swiglu_clamp_f16(q, f.p, f.p + 64, reinterpret_cast<hf*>(f.p), 64, 10.0f); },
               "swiglu overlap");
    check(!launch_dsv41_q8p_fp16_prepacked(ooo, w.p, h.p, f.p, 16, 256, 1), "prepacked ooo queue");
    check(!launch_dsv41_q8p_fp16_prepacked(q, w.p, h.p, reinterpret_cast<float*>(h.p), 16, 256, 1),
          "prepacked P/Y overlap");
    check(!launch_dsv41_q8p_fp16_prepacked(q, w.p + 1, h.p, f.p, 16, 256, 1), "prepacked misaligned W");
    check(!launch_dsv41_q8p_fp16_prepacked(q, w.p, h.p, f.p, 24, 256, 1), "prepacked bad N");
    check(!launch_dsv41_q8p_fp16_prepacked(q, w.p, h.p, f.p, 16, 128, 1), "prepacked bad K");
    must_throw([&] { launch_dsv41_q8p_fp16_grouped_wo_a(ooo, w.p, h.p, h.p + 4096, 33); }, "grouped ooo queue");
    must_throw([&] { launch_dsv41_q8p_fp16_grouped_wo_a(q, w.p, h.p, h.p, 33); }, "grouped overlap");
}

struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string old;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) {
            had = true;
            old = v;
        }
    }
    ~ScopedEnv() {
        if (had) setenv(name, old.c_str(), 1);
        else unsetenv(name);
    }
};

// Six in-order queues on the selected card exercise order, P2P/staged modes, and x_hf payload fidelity.
void ep_order(sycl::queue& q) {
    using namespace dsv41_ep;
    ScopedEnv g_pf("B70_DSV41_EP_PEER_FIRST"), g_ov("B70_DSV41_EP_OVERLAP");
    std::array<sycl::queue*, kEpRanks> qs{};
    std::vector<sycl::queue> queues;
    queues.reserve(kEpRanks);
    for (auto& queue : qs)
        queue = &queues.emplace_back(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    constexpr int maxM = 33;
    Buffer<float> x(q, Floats(size_t(maxM) * kEmbd, 1.25f)), sh(q, size_t(maxM) * kEmbd), y(q, size_t(maxM) * kEmbd);
    Buffer<hf> view(q, size_t(maxM) * kEmbd);
    for (int M : {1, 33}) {
        std::vector<int32_t> ids(size_t(M) * kTopK);
        std::vector<float> wt(size_t(M) * kTopK, 1.0f);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < kTopK; ++k) ids[size_t(m) * kTopK + k] = k * 64;
        for (EpP2pMode p2p : {EpP2pMode::On, EpP2pMode::Off}) {
            for (int ov : {0, 1}) {
                for (bool first : {false, true}) {
                    setenv("B70_DSV41_EP_PEER_FIRST", first ? "1" : "0", 1);
                    setenv("B70_DSV41_EP_OVERLAP", ov ? "1" : "0", 1);
                    Dsv41Ep6Comm comm(qs, maxM, maxM, 1, p2p, false);
                    for (int test = 0; test < 3; ++test) {
                        const bool half = test != 0;
                        int peers = 0, ready = 0;
                        auto run = [&](int r, const EpRankHit*, int n, const float*, float* out, const hf* p) {
                            check(n == M && bool(p) == half && !comm.active_owner_x_hf(), "local callback inputs");
                            if (ov) check(ready == int(!first || r == 0), "peer order");
                            if (half) {
                                std::vector<hf> peer_got(size_t(M) * kEmbd);
                                qs[r]->wait_and_throw();
                                qs[r]->memcpy(peer_got.data(), p, peer_got.size() * sizeof(hf)).wait_and_throw();
                                check(peer_got == std::vector<hf>(size_t(M) * kEmbd, hf(1.25f)), "peer x_hf content");
                            }
                            peers += r != 0;
                            qs[r]->memset(out, 0, size_t(M) * sizeof(float) * kEmbd);
                        };
                        auto shared = [&] {
                            if (ov) check(peers == (first ? 5 : 0) && !ready++, "owner order");
                            else check(!ready++, "sync owner once");
                            const hf* p = comm.active_owner_x_hf();
                            check(bool(p) == half, "owner view");
                            if (test == 2) throw std::logic_error("callback test");
                            if (p) qs[0]->memcpy(view.p, p, size_t(M) * sizeof(hf) * kEmbd);
                            qs[0]->memcpy(sh.p, x.p, size_t(M) * sizeof(float) * kEmbd);
                        };
                        bool threw = false;
                        try {
                            comm.exchange_moe_ep6_prepared(0, M, x.p, ids.data(), wt.data(), run, sh.p, y.p, shared,
                                                           [](int, const EpRankHit*, int) {}, nullptr, half);
                            comm.wait_pending_combines();
                        } catch (const std::logic_error& e) {
                            if (std::string(e.what()) != "callback test") throw;
                            threw = true;
                        }
                        check(!comm.active_owner_x_hf() && threw == (test == 2), "owner view lifetime");
                        if (!threw) {
                            check(peers == 5 && ready == 1 &&
                                      y.read(size_t(M) * kEmbd) == Floats(size_t(M) * kEmbd, 1.25f),
                                  "ordered combine");
                            if (half)
                                check(view.read(size_t(M) * kEmbd) == std::vector<hf>(size_t(M) * kEmbd, hf(1.25f)),
                                      "owner pack contents");
                        }
                    }
                }
            }
        }
    }
}

void gpu_tests() {
    checks = 0;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("GPU %s BDF %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                dsv41_ep::ep_device_pci_bdf(q.get_device()).c_str());
    std::mt19937 rng(0x20a5);
    conversions(q, rng);
    negative_guards(q);
    pitched_tail(q);
    ep_order(q);
    for (Shape s : {Shape{512, 5120, 1}, {1280, 5120, 1}, {2304, 5120, 1}, {5120, 2304, 1},
                    {32768, 1280, 1}, {5120, 8192, 1}, {1024, 4096, 8}})
        projections(q, s, rng);
    std::printf("GPU checks=%d failures=0 max_rel_rmse=%.10g min_cos=%.12f\n", checks, worst_rmse, worst_cos);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        cpu_tests();
        if (argc == 2 && std::string(argv[1]) == "--gpu") {
#ifdef TEST_GPU_MODE
            gpu_tests();
#else
            throw std::runtime_error("GPU support required");
#endif
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-20J FAIL: %s\n", e.what());
        return 1;
    }
}
