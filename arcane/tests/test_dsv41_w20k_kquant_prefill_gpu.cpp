// Wave-20K / Z133. Scope the alternate K split to Balanced prefill.
// The FP32 oracle always reads raw GGUF rows, independent of XMX repacking.
#include "deepseek41_prefill_fast.hpp"

#include <array>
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

Bytes weights(uint32_t type, int N, int K, std::mt19937& rng) {
    const size_t block = ggml_block_bytes(type);
    Bytes w(size_t(N) * ggml_row_bytes(type, K));
    for (auto& v : w) v = uint8_t(rng());
    // Normal, nonuniform FP16 scales. Exercise the Q5 min term at the
    // same order of magnitude as the dot term, with random high bits.
    for (size_t i = 0; i < w.size(); i += block) {
        const uint16_t d = (4u << 10) | (rng() & 1023u);
        if (type == GGML_Q5_K) {
            const uint16_t dm = (8u << 10) | (rng() & 1023u);
            std::memcpy(w.data() + i, &d, 2);
            std::memcpy(w.data() + i + 2, &dm, 2);
        } else {
            std::memcpy(w.data() + i + 208, &d, 2);
        }
    }
    return w;
}

void guards(uint32_t type, bool grouped) {
    const int N = grouped ? 1024 : 48, K = grouped ? 4096 : 1024, G = grouped ? 8 : 1;
    const int xs = G * K, ys = G * N, M = 17;
    // Synthetic addresses are never dereferenced. Test exact adjacency
    // and a one-alignment-unit overlap at the end of the last group.
    const size_t wb = size_t(ys) * ggml_row_bytes(type, K);
    const size_t xb = size_t(M) * xs * sizeof(float);
    if (grouped) check(wb == 8 * (type == GGML_Q5_K ? 2883584u : 3440640u), "packed group size");
    const auto W = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000000));
    const auto X = reinterpret_cast<const float*>(uintptr_t(W) + wb);
    const auto Y = reinterpret_cast<float*>(uintptr_t(X) + xb);
    auto valid = [&](const uint8_t* w, const float* x, float* y, int m = 17) {
        return kquant::valid(type, w, x, y, N, K, m, xs, ys, G);
    };
    check(valid(W, X, Y), "adjacent buffers");
    check(valid(reinterpret_cast<const uint8_t*>(uintptr_t(W) - 16), X,
                reinterpret_cast<float*>(uintptr_t(Y) + 16)), "16-byte W/Y alignment");
    check(!valid(nullptr, X, Y) && !valid(W, nullptr, Y) && !valid(W, X, nullptr), "null buffer");
    check(!valid(reinterpret_cast<const uint8_t*>(uintptr_t(W) - 1), X, Y), "misaligned W");
    check(!valid(W, reinterpret_cast<const float*>(uintptr_t(X) + 16), reinterpret_cast<float*>(uintptr_t(Y) + 64)),
          "misaligned X");
    check(!valid(W, X, reinterpret_cast<float*>(uintptr_t(Y) + 4)), "misaligned Y");
    check(!valid(W, reinterpret_cast<const float*>(uintptr_t(X) - 64), Y), "W/X overlap");
    check(!valid(W, reinterpret_cast<const float*>(uintptr_t(Y)), reinterpret_cast<float*>(uintptr_t(X) - 16)),
          "W/Y overlap");
    check(!valid(W, X, reinterpret_cast<float*>(uintptr_t(Y) - 16)), "X/Y overlap");
    check(!valid(W, X, reinterpret_cast<float*>(uintptr_t(X))), "in-place X/Y");
    check(!valid(reinterpret_cast<const uint8_t*>(UINTPTR_MAX - 15), X, Y), "W wrap");
    check(!valid(W, reinterpret_cast<const float*>(UINTPTR_MAX - 63), Y), "X wrap");
    check(!valid(W, X, reinterpret_cast<float*>(UINTPTR_MAX - 15)), "Y wrap");
    check(!valid(W, X, Y, 15) && !valid(W, X, Y, 0) && !valid(W, X, Y, -1), "short M");
    check(!kquant::valid(GGML_Q4_K, W, X, Y, N, K, M, xs, ys, G), "unsupported K-quant");
    check(!kquant::valid(GGML_Q8_0, W, X, Y, N, K, M, xs, ys, G), "unsupported Q8");
    check(!kquant::valid(type, W, X, Y, N, K, M, xs, ys, 2), "bad groups");
    check(!kquant::valid(type, W, X, Y, N, K, M, xs - 16, ys, G), "short input pitch");
    check(!kquant::valid(type, W, X, Y, N, K, M, xs, ys - 16, G), "short output pitch");
    check(!kquant::valid(type, W, X, Y, N, K, M, xs + 16, ys, G), "long input pitch");
    check(!kquant::valid(type, W, X, Y, N, K, M, xs, ys + 16, G), "long output pitch");
    {
        VerifyScope verify;
        check(verify_mode_on() && !valid(W, X, Y), "verify must reject prefill");
    }
    check(!verify_mode_on() && valid(W, X, Y), "leave verify");
    if (grouped) {
        check(!kquant::valid(type, W, X, Y, N - 16, K, M, xs, ys, G), "bad grouped N");
        check(!kquant::valid(type, W, X, Y, N, K - 256, M, xs, ys, G), "bad grouped K");
    } else {
        check(kquant::valid(type, W, X, Y, 16, K, M, K, 16), "single N tile");
        for (int n : {-16, 0, 8, 24, 31})
            check(!kquant::valid(type, W, X, Y, n, K, M, K, n), "bad N");
        for (int k : {-256, 0, 128, 288, (1 << 22) + 256})
            check(!kquant::valid(type, W, X, Y, N, k, M, k, N), "bad K");
    }
}

// Recreate a single packed band from the raw field order. Check all lanes
// and subgroup byte addresses used by the pitched kernel against dequant_row.
void packed_tile(uint32_t type) {
    std::mt19937 rng(133);
    const auto raw = weights(type, 16, 256, rng);
    const size_t block = ggml_block_bytes(type);
    Bytes tile(raw.size());
    for (int n = 0; n < 16; ++n) {
        const uint8_t* p = raw.data() + n * block;
        for (size_t i = 0; i < block / 4; ++i)
            std::memcpy(tile.data() + i * 64 + n * 4, p + i * 4, 4);
        if (type == GGML_Q6_K) std::memcpy(tile.data() + 3328 + n * 2, p + 208, 2);
    }
    for (int n = 0; n < 16; ++n) {
        float ref[256];
        dequant_row(type, raw.data() + n * block, ref, 256);
        uint8_t hdr[16];
        for (int i = 0; i < 4; ++i) std::memcpy(hdr + i * 4, tile.data() + i * 64 + n * 4, 4);
        for (int k = 0; k < 256; ++k) {
            const int s = k / 32, j = k / 16 % 2, off = (k / 4 % 4) * 64 + 4 * n + k % 4;
            const kquant::Subgroup sg{s};
            float value;
            if (type == GGML_Q5_K) {
                const int lo = tile.at(sg.q5_low(j) + off) >> (4 * (s & 1));
                const int hi = tile.at(sg.q5_high(j) + off) >> s;
                uint8_t sc, mn;
                get_scale_min_k4(s, hdr + 4, sc, mn);
                value = f16_bits_to_f32(rd_u16(hdr)) * sc * ((lo & 15) + 16 * (hi & 1))
                      - f16_bits_to_f32(rd_u16(hdr + 2)) * mn;
            } else {
                const int lo = tile.at(sg.q6_low(j) + off) >> (4 * (s / 2 % 2));
                const int hi = tile.at(sg.q6_high(j) + off) >> (2 * (s % 4));
                const int sc = std::bit_cast<int8_t>(tile.at(sg.q6_scales() + 4 * n + 2 * (s & 1) + j));
                value = f16_bits_to_f32(rd_u16(tile.data() + 3328 + n * 2)) * sc *
                        ((lo & 15) + 16 * (hi & 3) - 32);
            }
            check(value == ref[k], "packed tile mismatch");
        }
    }
}

constexpr int max_m = 256;
struct Shape {
    int N, K, groups;
    const char* label;
};

// Compute all 256 rows once per shape. The transposed input lets the CPU
// vectorize over independent tokens while preserving K-order FP32 addition.
Floats reference(uint32_t type, Shape shape, const Bytes& w, const Floats& x) {
    const auto [N, K, G, label] = shape;
    (void)label;
    const size_t row_bytes = ggml_row_bytes(type, K);
    Floats xt(size_t(K) * max_m), weight(K), ref(size_t(max_m) * G * N);
    for (int g = 0; g < G; ++g) {
        for (int k = 0; k < K; ++k)
            for (int m = 0; m < max_m; ++m)
                xt[k * max_m + m] = x[(m * G + g) * K + k];
        for (int n = 0; n < N; ++n) {
            dequant_row(type, w.data() + (g * N + n) * row_bytes, weight.data(), K);
            std::array<float, max_m> sum{};
            for (int k = 0; k < K; ++k)
                for (int m = 0; m < max_m; ++m)
                    sum[m] += xt[k * max_m + m] * weight[k];
            for (int m = 0; m < max_m; ++m) ref[(m * G + g) * N + n] = sum[m];
        }
    }
    return ref;
}

struct Error {
    double rel_rmse = 0, cos = 1;
};

// Bound each row of each group independently, including the very last one.
Error compare(const Floats& y, const Floats& ref, int N, bool fp32) {
    Error worst;
    check(y.size() <= ref.size() && y.size() % N == 0, "reference extent");
    for (size_t row = 0; row < y.size(); row += N) {
        double err = 0, yy = 0, rr = 0, dot = 0;
        for (int n = 0; n < N; ++n) {
            const double a = y[row + n], b = ref[row + n];
            err += (a - b) * (a - b);
            yy += a * a;
            rr += b * b;
            dot += a * b;
        }
        const double rmse = std::sqrt(err / rr), cos = dot / std::sqrt(rr * yy);
        if (!(rmse <= (fp32 ? 1e-3 : 3e-6) && cos >= (fp32 ? 0.999999 : 0.99999999998))) {
            std::fprintf(stderr, "vs %s row=%zu rel_rmse=%.9g cos=%.12f\n", fp32 ? "FP32" : "M8", row / N, rmse, cos);
            throw std::runtime_error("projection parity");
        }
        worst.rel_rmse = std::max(worst.rel_rmse, rmse);
        worst.cos = std::min(worst.cos, cos);
    }
    ++checks;
    return worst;
}

void reference_test(uint32_t type) {
    // A different one-hot K index per group and row checks both pitches.
    constexpr int G = 8, N = 16, K = 256;
    std::mt19937 rng(133);
    const auto raw = weights(type, G * N, K, rng);
    Floats x(max_m * G * K);
    for (int m = 0; m < max_m; ++m)
        for (int g = 0; g < G; ++g)
            x[(m * G + g) * K + (m + 31 * g) % K] = 1.0f;
    const auto ref = reference(type, Shape{N, K, G, "one-hot"}, raw, x);
    Floats expected(ref.size());
    for (int n = 0; n < G * N; ++n) {
        float row[K];
        dequant_row(type, raw.data() + n * ggml_row_bytes(type, K), row, K);
        for (int m = 0; m < max_m; ++m)
            expected[m * G * N + n] = row[(m + 31 * (n / N)) % K];
    }
    check(ref == expected, "grouped FP32 reference indexing");
    check(compare(ref, expected, N, true).rel_rmse == 0, "FP32 reference error");
}

void cpu_tests() {
    for (uint32_t type : {GGML_Q5_K, GGML_Q6_K}) {
        guards(type, false);
        guards(type, true);
        packed_tile(type);
        reference_test(type);
    }
    for (int M = 16; M <= 256; ++M) {
        int next = 0;
        const int tail = kquant::panels(M, [&]<int MT, bool bounded>(int first, int count) {
            check(first == next && count <= M - first, "panel coverage");
            check(bounded ? MT == 3 && count >= 17 && count <= 23
                          : MT == 4 ? count == M / 32 * 32 : count == MT * 8, "panel bounds");
            next += count;
        });
        const int rem = M % 32;
        check(next == tail && M - tail == (rem < 16 ? rem : rem >= 24 ? rem - 24 : 0), "tail extent");
    }
    check(!kquant::mt_wins(GGML_Q5_K, 32768, 1280, 256), "skip Q5_K attn_q_b regression");
    check(kquant::mt_wins(GGML_Q5_K, 5120, 2304, 16) && !kquant::mt_wins(GGML_Q5_K, 5120, 2304, 15),
          "Q5_K ffn_down_shexp win");
    check(!kquant::mt_wins(GGML_Q5_K, 5120, 8192, 256) && !kquant::mt_wins(GGML_Q5_K, 2304, 5120, 256),
          "skip Q5_K shapes already MT4 or narrow");
    check(!kquant::mt_wins(GGML_Q6_K, 32768, 1280, 63) && kquant::mt_wins(GGML_Q6_K, 32768, 1280, 64),
          "Q6_K attn_q_b M>=64 win");
    check(!kquant::mt_wins(GGML_Q6_K, 5120, 2304, 256) && !kquant::mt_wins(GGML_Q6_K, 5120, 8192, 256) &&
              !kquant::mt_wins(GGML_Q6_K, 2304, 5120, 256),
          "skip Q6_K shapes where M8 uses MT4");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
namespace dp = b70::dense_kquant_iq4xs_dpas;

template<class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& v) : Buffer(queue, v.size()) {
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    std::vector<T> read(size_t count) const {
        std::vector<T> v(count);
        q.wait_and_throw();
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

template<class Launch>
double bench(sycl::queue& q, Launch launch) {
    using Clock = std::chrono::steady_clock;
    launch();
    q.wait_and_throw();
    std::array<double, 5> us{};
    for (double& t : us) {
        const auto start = Clock::now();
        for (int i = 0; i < 8; ++i) launch();
        q.wait_and_throw();
        t = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 8;
    }
    std::sort(us.begin(), us.end());
    return us[2];
}

void runtime_guards(sycl::queue& q, uint32_t type, const uint8_t* W, float* X, float* Y, bool grouped) {
    sycl::queue ooo(q.get_context(), q.get_device());
    auto launch = [&](sycl::queue& queue, uint32_t wt, const uint8_t* w, const float* x, float* y, int m = 16) {
        return grouped ? launch_dsv41_kquant_grouped_wo_a(queue, wt, w, x, y, m)
                       : launch_dsv41_kquant_prefill_mt(queue, wt, w, x, y, 1024, 4096, m);
    };
    check(!ooo.is_in_order() && !launch(ooo, type, W, X, Y), "out-of-order queue");
    check(!launch(q, type, W, X, Y, 15), "M < 16");
    check(!launch(q, GGML_Q4_K, W, X, Y), "unsupported weight");
    check(!launch(q, type, nullptr, X, Y) && !launch(q, type, W, nullptr, Y) &&
          !launch(q, type, W, X, nullptr), "null pointer");
    check(!launch(q, type, W + 1, X, Y), "W alignment");
    check(!launch(q, type, W, X + 4, Y), "X alignment");
    check(!launch(q, type, W, X, Y + 1), "Y alignment");
    check(!launch(q, type, W, X, X + 4), "X/Y partial overlap");
    check(!launch(q, type, reinterpret_cast<uint8_t*>(X), X, Y), "W/X overlap");
    check(!launch(q, type, reinterpret_cast<uint8_t*>(Y), X, Y), "W/Y overlap");
    if (!grouped) {
        // A single tile and a partial final pair must both mask tile 2.
        for (int n : {16, 48}) {
            constexpr int m = 17;
            const int count = m * n;
            q.fill(Y, -777.0f, 2 * count + 32);
            check(launch_dsv41_kquant_prefill_mt(q, type, W, X, Y, n, 4096, m), "odd tile count");
            for (int first = 0; first < m; first += 8)
                dp::launch_dense_dpas_slice<8, 1, 1, 4>(q, type, W, X + first * 4096,
                    Y + count + 32 + first * n, n, 4096, std::min(8, m - first), nullptr, false);
            Floats got(2 * count + 32);
            q.wait_and_throw();
            q.memcpy(got.data(), Y, got.size() * sizeof(float)).wait_and_throw();
            check(std::memcmp(got.data(), got.data() + count + 32, count * sizeof(float)) == 0,
                  "odd tile vs one-tile DPAS");
            check(std::all_of(got.begin() + count, got.begin() + count + 32,
                              [](float v) { return v == -777.0f; }), "odd tile canary");
        }
        check(!launch_dsv41_kquant_prefill_mt(q, type, W, X, Y, 1016, 4096, 16), "N alignment");
        check(!launch_dsv41_kquant_prefill_mt(q, type, W, X, Y, 1024, 4080, 16), "K alignment");
    }
    VerifyScope verify;
    check(!launch(q, type, W, X, Y), "verify gate");
}

void projections(sycl::queue& q, uint32_t type, Shape shape, std::mt19937& rng) {
    const auto [N, K, G, label] = shape;
    const int cols = G * N;
    const size_t group_bytes = size_t(N) * ggml_row_bytes(type, K);
    check(group_bytes == dp::xmx_tile_bytes(type) * (N / 16) * (K / 256), "packed stride");
    const auto raw = weights(type, cols, K, rng);
    Floats input(size_t(max_m) * G * K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : input) v = dist(rng);
    const auto ref = reference(type, shape, raw, input);
    Buffer<uint8_t> w(q, raw);
    Buffer<float> x(q, input), y(q, size_t(max_m + 32) * cols);
    Buffer<float> gx(q, G == 8 ? input.size() : 1), gy(q, G == 8 ? size_t(max_m + 32) * cols : 1);
    for (int g = 0; g < G; ++g)
        check(dp::repack_dense_to_xmx_gpu_inplace(q, type, w.p + g * group_bytes, N, K), "repack");
    if (G == 8) {
        runtime_guards(q, type, w.p, x.p, y.p, false);
        runtime_guards(q, type, w.p, x.p, y.p, true);
    }
    for (int M : {16, 17, 23, 24, 31, 32, 33, 47, 64, 128, 256}) {
        std::printf("%s %s N=%d K=%d M=%d ", ggml_type_name(type), label, N, K, M);
        const size_t count = size_t(M) * cols, guard = size_t(32) * cols;
        auto split = [&](bool mt) {
            if (G == 8) launch_dsv41_deinterleave_wo_a_in(q, x.p, gx.p, M);
            for (int g = 0; g < G; ++g) {
                const uint8_t* wg = w.p + g * group_bytes;
                const float* xg = G == 8 ? gx.p + size_t(g) * M * K : x.p;
                float* yg = G == 8 ? gy.p + size_t(g) * M * N : y.p;
                const bool ok = mt ? launch_dsv41_kquant_prefill_mt(q, type, wg, xg, yg, N, K, M)
                                   : dp::launch_dense_dpas_m8(q, type, wg, xg, yg, N, K, M, nullptr, false, nullptr, N,
                                                              ::b70::kernel_plan::dense_dpas_plan(M), ::b70::prof_emit);
                if (!ok) throw std::runtime_error("dense projection rejected");
            }
            if (G == 8) launch_dsv41_interleave_wo_a_out(q, gy.p, y.p, M);
        };
        auto m8 = [&] { split(false); };
        auto mt = [&] { split(true); };
        auto grouped = [&] {
            if (!launch_dsv41_kquant_grouped_wo_a(q, type, w.p, x.p, y.p, M))
                throw std::runtime_error("grouped projection rejected");
        };
        auto run = [&](auto launch, bool scratch) {
            q.fill(y.p, -777.0f, count + guard);
            if (scratch) q.fill(gy.p, -777.0f, count + guard);
            launch();
            auto out = y.read(count + guard);
            auto intact = [](float a) { return a == -777.0f; };
            check(std::all_of(out.begin() + count, out.end(), intact), "output tail canary");
            if (scratch) {
                Floats tail(guard);
                q.memcpy(tail.data(), gy.p + count, guard * sizeof(float)).wait_and_throw();
                check(std::all_of(tail.begin(), tail.end(), intact), "temporary tail canary");
            }
            out.resize(count);
            return out;
        };
        const auto old = run(m8, G == 8), fast = run(mt, G == 8);
        compare(old, ref, N, true);
        const Error ef = compare(fast, ref, N, true), eb = compare(fast, old, N, false);
        // The default M8 path uses 2 or 16 K workers for some shapes.
        // Require exact parity wherever it uses the same four-way split.
        const bool exact = std::memcmp(fast.data(), old.data(), count * sizeof(float)) == 0;
        check(exact || dp::select_cfg(type, N, K, M, verify_mode_on()).wg_k != 4, "same-split dense bit mismatch");
        std::printf("mt_exact=%d mt_vs_m8=%.3g/%.12f mt_vs_fp32=%.3g/%.12f ",
                    int(exact), eb.rel_rmse, eb.cos, ef.rel_rmse, ef.cos);
        if (G == 8) {
            const auto direct = run(grouped, false);
            const Error gf = compare(direct, ref, N, true), gb = compare(direct, old, N, false);
            // Only MT's M8 tail uses a different reduction from the grouped kernel.
            const int prefix = kquant::panels(M, []<int, bool>(int, int) {});
            check(std::memcmp(direct.data(), fast.data(), size_t(prefix) * cols * sizeof(float)) == 0,
                  "grouped vs MT panel bit mismatch");
            std::printf("group_vs_m8=%.3g/%.12f group_vs_fp32=%.3g/%.12f ",
                        gb.rel_rmse, gb.cos, gf.rel_rmse, gf.cos);
        }
        const double old_us = bench(q, m8), mt_us = bench(q, mt);
        if (G == 8)
            std::printf("wo_m8=%.2f us wo_mt=%.2f us wo_grouped=%.2f us\n", old_us, mt_us, bench(q, grouped));
        else
            std::printf("m8=%.2f us mt=%.2f us\n", old_us, mt_us);
    }
}

void embeddings(sycl::queue& q, std::mt19937& rng) {
    constexpr int K = 5120, vocab = 41;
    require_embed_lookup_supported("token_embd.weight", GGML_Q5_K);
    const auto raw = weights(GGML_Q5_K, vocab, K, rng);
    Buffer<uint8_t> w(q, raw);
    for (int M : {1, 8, 33}) {
        std::vector<int32_t> ids(M);
        Floats ref(size_t(M) * K);
        for (int m = 0; m < M; ++m) {
            ids[m] = (vocab - 1 + m * 13) % vocab;
            dequant_row(GGML_Q5_K, raw.data() + size_t(ids[m]) * ggml_row_bytes(GGML_Q5_K, K),
                        ref.data() + m * K, K);
        }
        InlineTokens8 in{};
        if (M <= 8) std::copy_n(ids.data(), M, in.ids);
        Buffer<int32_t> tokens(q, ids);
        Buffer<float> y(q, ref.size() + K);
        q.fill(y.p, -777.0f, ref.size() + K);
        launch_embed_lookup(q, GGML_Q5_K, w.p, M <= 8 ? nullptr : tokens.p, y.p, M, K, 1.0f, in);
        const auto out = y.read(ref.size() + K);
        check(std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float)) == 0, "Q5_K embedding bits");
        check(std::all_of(out.begin() + ref.size(), out.end(), [](float v) { return v == -777.0f; }),
              "embedding tail canary");
        std::printf("Q5_K embedding K=%d M=%d 0-ULP\n", K, M);
    }
}

void gpu_tests() {
    checks = 0;
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(selector && std::string(selector) == "level_zero:5", "Wave-20K requires level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("GPU %s BDF %s, errors are worst rel_rmse/min_cos\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(),
                dsv41_ep::ep_device_pci_bdf(q.get_device()).c_str());
    std::mt19937 rng(0x20b5);
    embeddings(q, rng);
    for (uint32_t type : {GGML_Q5_K, GGML_Q6_K}) {
        for (Shape s : {Shape{32768, 1280, 1, "attn_q_b"}, {5120, 2304, 1, "ffn_down_shexp"},
                        {5120, 8192, 1, "wo_b"}, {2304, 5120, 1, "sh_gate"}, {1024, 4096, 8, "wo_a"}})
            projections(q, type, s, rng);
    }
    std::printf("GPU checks=%d failures=0\n", checks);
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
        std::fprintf(stderr, "Wave-20K FAIL: %s\n", e.what());
        return 1;
    }
}
