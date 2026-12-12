// Wave-17K standalone parity and latency test. Use the engine's precise FP flags.
#include "../src/models/deepseek41_moe_hits.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
using dsv41_graph_detail::ScaleWeights32;
using dsv41_graph_detail::launch_dsv41_scale_rows_f32;

static_assert(!dsv41_hits_iquant_supported(GGML_Q2_K) && !dsv41_hits_iquant_supported(GGML_IQ3_S));

void negative_tests(DeviceContext& dev) {
    auto& q = dev.q;
    sycl::queue unordered(dev.ctx, dev.dev);
    constexpr size_t stride = 256 * iquant_detail::block_bytes(GGML_IQ2_XS);
    auto* g = dev.alloc_dev<uint8_t>(2 * stride);
    auto* u = dev.alloc_dev<uint8_t>(2 * stride);
    auto* x = dev.alloc_dev<float>(512);
    auto* y = dev.alloc_dev<float>(512);
    auto* misaligned = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(x) + 1);

    struct Args {
        sycl::queue* queue;
        const uint8_t *w, *up;
        float *input, *output;
        size_t bytes = stride, up_bytes = stride;
        uint32_t type = GGML_IQ2_XS;
        int n = 2, m = 2, experts = 2, rows = 256, cols = 256;
        float limit = 7.0f;
        Dsv41HitPack36 pack{};
    };
    const auto reject = [&](const char* name, auto change, bool gate_only = false) {
        Args a{&q, g, u, x, y};
        change(a);
        for (bool gate : {true, false}) {
            if (!gate && gate_only) break;
            try {
                if (gate)
                    launch_dsv41_routed_hits_gate_up_clamp(*a.queue, a.type, a.w, a.bytes, a.up, a.up_bytes,
                        a.input, a.output, a.pack, a.n, a.m, a.experts, a.rows, a.cols, a.limit);
                else
                    launch_dsv41_routed_hits_down_scale(*a.queue, a.type, a.w, a.bytes, a.input, a.output,
                        a.pack, a.n, a.experts, a.rows, a.cols);
            } catch (const std::invalid_argument&) {
                continue;
            }
            a.queue->wait_and_throw();
            throw std::runtime_error(std::string(gate ? "gate accepted " : "down accepted ") + name);
        }
    };
    reject("unordered queue", [&](Args& a) { a.queue = &unordered; });
    reject("Q2_K", [](Args& a) { a.type = GGML_Q2_K; });
    reject("null bank", [](Args& a) { a.w = nullptr; });
    reject("null up", [](Args& a) { a.up = nullptr; }, true);
    reject("null input", [](Args& a) { a.input = nullptr; });
    reject("null output", [](Args& a) { a.output = nullptr; });
    reject("misaligned input", [&](Args& a) { a.input = misaligned; });
    reject("misaligned output", [&](Args& a) { a.output = misaligned; a.input = y; });
    reject("zero hits", [](Args& a) { a.n = 0; });
    reject("37 hits", [](Args& a) { a.n = 37; });
    reject("zero M", [](Args& a) { a.m = 0; }, true);
    reject("zero experts", [](Args& a) { a.experts = 0; });
    reject("zero rows", [](Args& a) { a.rows = 0; });
    reject("partial block", [](Args& a) { --a.cols; });
    reject("short bank", [](Args& a) { --a.bytes; });
    reject("short up", [](Args& a) { --a.up_bytes; }, true);
    reject("bank overflow", [](Args& a) { a.bytes = SIZE_MAX / 2 + 1; });
    reject("address wrap", [](Args& a) { a.bytes = SIZE_MAX; a.experts = 1; });
    reject("token", [](Args& a) { a.pack.token_idx[1] = a.m; }, true);
    reject("expert", [](Args& a) { a.pack.local_expert[1] = a.experts; });
    reject("weight", [](Args& a) { a.pack.weight[1] = std::numeric_limits<float>::quiet_NaN(); });
    reject("zero clamp", [](Args& a) { a.limit = 0.0f; }, true);
    reject("infinite clamp", [](Args& a) { a.limit = std::numeric_limits<float>::infinity(); }, true);
    reject("input overlap", [&](Args& a) { a.output = x + 511; });
    reject("bank overlap", [&](Args& a) { a.output = reinterpret_cast<float*>(g + 2 * stride - 4); });
    reject("up overlap", [&](Args& a) { a.output = reinterpret_cast<float*>(u + stride); }, true);
    std::puts("PASS invalid arguments");
}

// Integer codes, scales and signs may use every bit. Set the leading FP16
// scale separately in each block, with enough range to exercise both clamps.
struct Bank {
    const size_t stride;
    uint8_t* data;

    Bank(DeviceContext& dev, std::mt19937& rng, uint32_t type, int experts, int rows, int cols, int pad)
        : stride(ggml_row_bytes(type, cols) * rows + pad), data(dev.alloc_dev<uint8_t>(experts * stride)) {
        const size_t block = ggml_block_bytes(type);
        std::vector<uint8_t> bytes(stride);
        for (int e = 0; e < experts; ++e) {
            for (auto& v : bytes) v = uint8_t(rng());
            for (size_t off = 0; off < stride - pad; off += block) {
                const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
                bytes[off] = uint8_t(scale);
                bytes[off + 1] = uint8_t(scale >> 8);
            }
            dev.q.memcpy(data + e * stride, bytes.data(), stride);
            dev.q.wait_and_throw();
        }
    }

    const uint8_t* operator[](int e) const { return data + e * stride; }
};

void exact(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n), b(n + 1);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, (n + 1) * sizeof(float));
    q.wait_and_throw();
    if (std::bit_cast<uint32_t>(b[n]) != UINT32_MAX)
        throw std::runtime_error(std::string(label) + " wrote past the last row");
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&a[i], &b[i], sizeof(float)) == 0) continue;
            std::fprintf(stderr, "%s[%zu] reference=%a fused=%a\n", label, i, a[i], b[i]);
            throw std::runtime_error("0-ULP comparison failed");
        }
    }
    for (float v : a)
        if (!std::isfinite(v)) throw std::runtime_error(std::string(label) + " nonfinite reference");
}

template<class Serial, class Fused>
void latency(sycl::queue& q, Serial serial, Fused fused) {
    // Parity has already executed both paths. Measure submission through
    // completion, excluding fixture setup, readback and comparisons.
    const auto measure = [&](auto run) {
        using Clock = std::chrono::steady_clock;
        const auto begin = Clock::now();
        run();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    };
    std::array<double, 40> a, b;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i % 2 == 0) a[i] = measure(serial);
        b[i] = measure(fused);
        if (i % 2 != 0) a[i] = measure(serial);
    }
    const auto median = [](auto values) {
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2;
        return (values[mid - 1] + values[mid]) / 2;
    };
    const double old_us = median(a), new_us = median(b);
    std::printf("Card 5 IQ2_S K=5120 FF=2304 E=5120 M=6 hits=9 median serial %.2f us fused %.2f us (%.3fx)\n",
                old_us, new_us, old_us / new_us);
}

template<int E>
void exercise(DeviceContext& dev, uint32_t type, int K, int FF, bool benchmark = false) {
    auto& q = dev.q;
    constexpr int M = 6;
    const int experts = 8;
    const int capacity = benchmark ? 9 : kDsv41HitPackMax;
    std::mt19937 rng(0x17b70u + type);
    Bank gate(dev, rng, type, experts, FF, K, benchmark ? 0 : 4);
    Bank up(dev, rng, type, experts, FF, K, benchmark ? 0 : 12);
    Bank down(dev, rng, type, experts, E, FF, benchmark ? 0 : 8);
    Dsv41HitPack36 pack{};
    ScaleWeights32 small{};
    for (int h = 0; h < capacity; ++h) {
        pack.token_idx[h] = uint16_t((1 + h - h / 3) % M);
        pack.local_expert[h] = uint16_t((1 + h) % experts);
        pack.weight[h] = float(1 + h) / 37.0f;
        if (h < 32) small.w[h] = pack.weight[h];
    }
    // The first pair shares a token, and the first and last hits share an expert.
    pack.token_idx[0] = pack.token_idx[1];
    pack.local_expert[capacity - 1] = pack.local_expert[0];

    std::vector<float> host(M * K);
    for (float& v : host) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    auto* x = dev.alloc_dev<float>(host.size());
    auto* weights = dev.alloc_dev<float>(capacity);
    auto* g = dev.alloc_dev<float>(FF);
    auto* u = dev.alloc_dev<float>(FF);
    auto* act_ref = dev.alloc_dev<float>(capacity * FF);
    auto* out_ref = dev.alloc_dev<float>(capacity * E);
    auto* act = dev.alloc_dev<float>(capacity * FF + 1);
    auto* out = dev.alloc_dev<float>(capacity * E + 1);
    q.memcpy(x, host.data(), host.size() * sizeof(float));
    q.memcpy(weights, pack.weight, capacity * sizeof(float));
    q.wait_and_throw();

    const auto gemm = [&](const uint8_t* w, const float* input, float* dst, int rows, int cols) {
        if (!try_launch_iquant_gemm(q, type, w, input, dst, rows, cols, 1))
            throw std::runtime_error("M=1 reference GEMM rejected");
    };
    const auto check = [&](int n, int ff, float limit, int tokens) {
        // An odd gate output tests the R=2 tail independently. Down always
        // consumes complete 256-element blocks, with an odd E in the sweep.
        const bool full = ff == FF;
        const auto serial = [&] {
            for (int h = 0; h < n; ++h) {
                const int le = pack.local_expert[h];
                const float* token = x + size_t(pack.token_idx[h]) * K;
                float* a = act_ref + size_t(h) * ff;
                gemm(gate[le], token, g, ff, K);
                gemm(up[le], token, u, ff, K);
                dsv41::launch_dsv41_swiglu_clamp(q, g, u, a, ff, limit);
                if (full) gemm(down[le], a, out_ref + size_t(h) * E, E, FF);
            }
            if (full) launch_dsv41_scale_rows_f32<E>(q, out_ref, n, small, n > 32 ? weights : nullptr);
        };
        const auto fused = [&] {
            launch_dsv41_routed_hits_gate_up_clamp(q, type, gate.data, gate.stride, up.data, up.stride,
                x, act, pack, n, tokens, experts, ff, K, limit);
            if (full)
                launch_dsv41_routed_hits_down_scale(q, type, down.data, down.stride, act, out, pack, n, experts, E, FF);
        };
        std::printf("%s M=%d hits=%d K=%d ff=%d E=%d clamp=%.0f\n", ggml_type_name(type), tokens, n, K, ff, E, limit);
        q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
        q.memset(out, 0xff, (n * E + 1) * sizeof(float));
        serial();
        fused();
        exact(q, "gate/up/clamp", act_ref, act, size_t(n) * ff);
        if (full) exact(q, "down/scale", out_ref, out, size_t(n) * E);
        if (benchmark) latency(q, serial, fused);
    };
    if (benchmark) {
        check(9, FF, 10.0f, M);
    } else {
        for (int n : {1, 2, 6, 9, 36}) {
            for (float limit : {7.0f, 10.0f}) {
                check(n, FF, limit, M);
                check(n, FF - 3, limit, M);
            }
        }
        // Decode with all six experts local to the same rank.
        std::fill_n(pack.token_idx, 6, uint16_t{0});
        check(6, FF, 10.0f, 1);
    }
}

void exercise_split_packs(DeviceContext& dev) {
    auto& q = dev.q;
    constexpr int M = 64, K = 512, FF = 512, E = 37, experts = 8, capacity = 73;
    constexpr uint32_t type = GGML_IQ2_S;
    constexpr float limit = 10.0f;
    std::mt19937 rng(0x365u);
    Bank gate(dev, rng, type, experts, FF, K, 4), up(dev, rng, type, experts, FF, K, 12),
         down(dev, rng, type, experts, E, FF, 8);
    struct Hit { int token_idx, local_expert; float weight; };
    std::array<Hit, capacity> hits{};
    for (int j = 0; j < capacity; ++j)
        hits[j] = {(j / 2) % M, j % experts, float(1 + j) / 79.0f};
    hits[36] = hits[35];
    hits[72] = hits[71];

    std::vector<float> host(M * K);
    for (float& v : host) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    auto* x = dev.alloc_dev<float>(host.size());
    auto* scratch = dev.alloc_dev<float>(kDsv41HitPackMax * FF);
    auto* ref = dev.alloc_dev<float>(capacity * E);
    auto* got = dev.alloc_dev<float>(capacity * E + 1);
    q.memcpy(x, host.data(), host.size() * sizeof(float));
    q.wait_and_throw();

    const auto submit = [&](float* out, int first, int n, const Dsv41HitPack36& pack) {
        launch_dsv41_routed_hits_gate_up_clamp(q, type, gate.data, gate.stride, up.data, up.stride,
            x, scratch, pack, n, M, experts, FF, K, limit);
        launch_dsv41_routed_hits_down_scale(q, type, down.data, down.stride, scratch,
            out + size_t(first) * E, pack, n, experts, E, FF);
    };
    for (int n : {35, 36, 37, 64, 72, 73, 37}) {
        q.memset(got, 0xff, (size_t(n) * E + 1) * sizeof(float));
        for (int i = 0; i < n; ++i) {
            Dsv41HitPack36 pack{};
            pack.token_idx[0] = uint16_t(hits[i].token_idx);
            pack.local_expert[0] = uint16_t(hits[i].local_expert);
            pack.weight[0] = hits[i].weight;
            submit(ref, i, 1, pack);
        }
        // No waits between pack submissions. The last output cell is a canary.
        visit_dsv41_hit_packs(hits.data(), n, [&](int first, int count, const Dsv41HitPack36& pack) {
            submit(got, first, count, pack);
        });
        exact(q, "split packs vs one-hit fused calls", ref, got, size_t(n) * E);
    }
}

} // namespace

int main() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (!selector || std::strcmp(selector, "level_zero:5") != 0) {
        std::fprintf(stderr, "Refusing GPU test without ONEAPI_DEVICE_SELECTOR=level_zero:5\n");
        return 2;
    }
    try {
        for (uint32_t i = 0; i < 128; ++i)
            if (iquant_detail::ksign_calc(i) != iquant_detail::ksigns_iq2xs[i])
                throw std::runtime_error("I-quant sign lookup mismatch");
        DeviceContext dev(sycl::device{sycl::gpu_selector_v}, 5);
        negative_tests(dev);
        for (auto type : {GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS})
            exercise<37>(dev, type, 512, 512);
        exercise_split_packs(dev);
        exercise<5120>(dev, GGML_IQ2_S, 5120, 2304, true);
        std::puts("ALL PASS: Card 5 routed hits, 0-ULP");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
