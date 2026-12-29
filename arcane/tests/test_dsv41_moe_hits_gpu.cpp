// Routed-hit parity and latency test. Use the engine's precise FP flags.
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

static_assert(dsv41_hits_iquant_supported(GGML_Q2_K) && dsv41_hits_iquant_supported(GGML_Q3_K) &&
              dsv41_hits_iquant_supported(GGML_IQ1_M) && !dsv41_hits_iquant_supported(GGML_IQ3_S));

// Exercise the host layout even in a syntax-only build. Expert 7 needs a
// second group, and the repeated token in its first group has distinct weights.
static_assert([] {
    constexpr Dsv41HitPack36 pack{{1, 2, 1, 3, 4, 5, 0, 2, 3}, {7, 3, 7, 7, 3, 7, 8, 7, 3},
                                 {0.5f, -0.0f, 0.25f, 1, 2, 3, 4, 5, 6}};
    constexpr int slots[] = {0, 2, 3, 5, 1, 4, 8, 6, 7};
    constexpr int lengths[] = {4, 3, 1, 1};
    for (bool group : {false, true}) {
        const auto p = make_grouped_hit_pack(pack, 9, group);
        if (p.n_groups != (group ? 4 : 9)) return false;
        int i = 0;
        for (int g = 0; g < p.n_groups; ++g) {
            if (p.group_start[g] != i || p.group_len[g] != (group ? lengths[g] : 1)) return false;
            const int end = i + p.group_len[g];
            for (; i < end; ++i) {
                const int j = group ? slots[i] : i;
                if (p.hit_slot[i] != j || p.local_expert[g] != pack.local_expert[j] ||
                    p.token_idx[i] != pack.token_idx[j] ||
                    std::bit_cast<uint32_t>(p.weight[i]) != std::bit_cast<uint32_t>(pack.weight[j])) return false;
            }
        }
    }
    return true;
}());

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
    reject("IQ3_S", [](Args& a) { a.type = GGML_IQ3_S; });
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
    {
        auto* d_plan = dev.alloc_dev<dsv41_ep::Dsv41Ep6GpuRankPlan36>(1);
        const auto reject_gpu_plan = [&](const char* name, auto setup, bool gate_only = false) {
            const dsv41_ep::Dsv41Ep6GpuRankPlan36* dp = d_plan;
            int mg = 2;
            float lim = 7.0f;
            setup(dp, mg, lim);
            for (bool gate : {true, false}) {
                if (!gate && gate_only) break;
                try {
                    if (gate)
                        launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                            q, GGML_IQ2_XS, g, stride, u, stride, x, y, dp, mg, 2, 2, 256, 256, lim);
                    else
                        launch_dsv41_routed_hits_down_scale_gpu_plan(
                            q, GGML_IQ2_XS, g, stride, y, x, dp, mg, 2, 256, 256);
                } catch (const std::invalid_argument&) {
                    continue;
                }
                q.wait_and_throw();
                throw std::runtime_error(std::string("gpu-plan accepted ") + name);
            }
        };
        reject_gpu_plan("null plan", [](const dsv41_ep::Dsv41Ep6GpuRankPlan36*& dp, int&, float&) { dp = nullptr; });
        reject_gpu_plan("zero max_groups", [](const dsv41_ep::Dsv41Ep6GpuRankPlan36*&, int& mg, float&) { mg = 0; });
        reject_gpu_plan("37 max_groups", [](const dsv41_ep::Dsv41Ep6GpuRankPlan36*&, int& mg, float&) { mg = 37; });
        reject_gpu_plan("zero clamp", [](const dsv41_ep::Dsv41Ep6GpuRankPlan36*&, int&, float& lim) { lim = 0.0f; }, true);
    }
    std::puts("PASS invalid arguments");
}

// Integer codes, scales and signs may use every bit. Set the leading FP16
// scale separately in each block, with enough range to exercise both clamps.
struct Bank {
    const size_t stride;
    uint8_t* data;

    Bank(DeviceContext& dev, std::mt19937& rng, uint32_t type, int experts, int rows, int cols, int pad)
        : stride(dsv41_hits_detail::hits_row_bytes(type, cols) * rows + pad),
          data(dev.alloc_dev<uint8_t>(experts * stride)) {
        const size_t block = dsv41_hits_detail::hits_block_bytes(type);
        std::vector<uint8_t> bytes(stride);
        for (int e = 0; e < experts; ++e) {
            for (auto& v : bytes) v = uint8_t(rng());
            for (size_t off = 0; off < stride - pad; off += block) {
                if (type == GGML_Q2_K) {
                    const uint16_t d = uint16_t(0x1800 + (rng() & 0x7ff));
                    const uint16_t dmin = uint16_t(0x1400 + (rng() & 0x7ff));
                    bytes[off + 80] = uint8_t(d);
                    bytes[off + 81] = uint8_t(d >> 8);
                    bytes[off + 82] = uint8_t(dmin);
                    bytes[off + 83] = uint8_t(dmin >> 8);
                } else if (type == GGML_Q3_K) {
                    const uint16_t d = uint16_t(0x1800 + (rng() & 0x7ff));
                    bytes[off + 108] = uint8_t(d);
                    bytes[off + 109] = uint8_t(d >> 8);
                } else if (type == GGML_IQ1_M) {
                    const uint16_t scale = uint16_t(0x2800 + (rng() & 0x7ff));
                    for (int s = 0; s < 4; ++s) {
                        const size_t p = off + 48 + size_t(s) * 2;
                        uint16_t v = uint16_t(bytes[p]) | (uint16_t(bytes[p + 1]) << 8);
                        v = uint16_t((v & 0x0FFFu) | (((scale >> (s * 4)) & 0xFu) << 12));
                        bytes[p] = uint8_t(v);
                        bytes[p + 1] = uint8_t(v >> 8);
                    }
                } else {
                    const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
                    bytes[off] = uint8_t(scale);
                    bytes[off + 1] = uint8_t(scale >> 8);
                }
            }
            dev.q.memcpy(data + e * stride, bytes.data(), stride);
            dev.q.wait_and_throw();
        }
    }

    const uint8_t* operator[](int e) const { return data + e * stride; }
};

// Matches xe2_gemv.hpp visit_k23_lane M=1 reference accumulation order bit-for-bit.
template<uint32_t WType>
struct K23RefGemvKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    size_t rb;
    int N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int row = int(it.get_group(0)) * 8 + int(sg.get_group_linear_id());
        if (row >= N) return;
        const int lane = int(sg.get_local_linear_id());
        const uint8_t* w = W + size_t(row) * rb;
        float acc = 0.0f;
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w + size_t(b) * dsv41_hits_detail::hits_block_bytes(WType);
            for (int i = lane; i < 256; i += 16)
                acc = mac(acc, dequant_k23_value<WType>(blk, i), X[b * 256 + i]);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) Y[row] = sum;
    }
};

inline void launch_k23_ref_gemm(sycl::queue& q, uint32_t type, const uint8_t* W, const float* x, float* y, int N, int K) {
    const size_t rb = dsv41_hits_detail::hits_row_bytes(type, K);
    const size_t groups = (size_t(N) + 7) / 8;
    const sycl::nd_range<1> r{sycl::range<1>{groups * 128}, sycl::range<1>{128}};
    if (type == GGML_Q2_K) q.parallel_for(r, K23RefGemvKernel<GGML_Q2_K>{W, x, y, rb, N, K});
    else q.parallel_for(r, K23RefGemvKernel<GGML_Q3_K>{W, x, y, rb, N, K});
}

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

template<class A, class B>
void latency(sycl::queue& q, const char* type_name, int K, int ff, int e, const char* tag, A run_a, B run_b,
             int hits, int unique_experts, const char* pat) {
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
        if (i % 2 == 0) a[i] = measure(run_a);
        b[i] = measure(run_b);
        if (i % 2 != 0) a[i] = measure(run_a);
    }
    const auto median = [](auto values) {
        std::sort(values.begin(), values.end());
        const size_t mid = values.size() / 2;
        return (values[mid - 1] + values[mid]) / 2;
    };
    const double base_us = median(a), new_us = median(b);
    std::printf("Card 5 %s K=%d FF=%d E=%d hits=%d unique=%d (%s) %s: "
                "uniform0=%.2f us uniform1=%.2f us (%.3fx)\n",
                type_name, K, ff, e, hits, unique_experts, pat, tag, base_us, new_us, base_us / new_us);
}

template<int E>
void exercise(DeviceContext& dev, uint32_t type, int K, int FF, bool benchmark = false) {
    auto& q = dev.q;
    constexpr int M = 36;
    const int M_tok = benchmark ? 36 : 6;
    const int experts = benchmark ? 36 : 8;
    const int capacity = kDsv41HitPackMax;
    std::mt19937 rng(0x17b70u + type);
    Bank gate(dev, rng, type, experts, FF, K, benchmark ? 0 : 4);
    Bank up(dev, rng, type, experts, FF, K, benchmark ? 0 : 12);
    Bank down(dev, rng, type, experts, E, FF, benchmark ? 0 : 8);
    Dsv41HitPack36 pack{};
    ScaleWeights32 small{};
    for (int h = 0; h < capacity; ++h) {
        pack.token_idx[h] = uint16_t((1 + h - h / 3) % M_tok);
        pack.local_expert[h] = uint16_t((1 + h) % experts);
        pack.weight[h] = float(1 + h) / 37.0f;
        if (h < 32) small.w[h] = pack.weight[h];
    }
    // The first pair shares a token. Interleave experts to exercise slot scatter.
    pack.token_idx[0] = pack.token_idx[1];
    if (!benchmark) pack.local_expert[capacity - 1] = pack.local_expert[0];

    std::vector<float> host(M * K);
    for (float& v : host) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
    auto* x = dev.alloc_dev<float>(host.size());
    auto* weights = dev.alloc_dev<float>(capacity);
    auto* g = dev.alloc_dev<float>(FF);
    auto* u = dev.alloc_dev<float>(FF);
    auto* act_ref = dev.alloc_dev<float>(capacity * FF);
    auto* out_ref = dev.alloc_dev<float>(capacity * E);
    auto* act = dev.alloc_dev<float>(capacity * FF + 1);
    auto* act0 = dev.alloc_dev<float>(capacity * FF + 1);
    auto* out = dev.alloc_dev<float>(capacity * E + 1);
    auto* out0 = dev.alloc_dev<float>(capacity * E + 1);
    auto* d_plan = dev.alloc_dev<dsv41_ep::Dsv41Ep6GpuRankPlan36>(1);
    q.memcpy(x, host.data(), host.size() * sizeof(float));
    q.memcpy(weights, pack.weight, capacity * sizeof(float));
    q.wait_and_throw();

    const auto gemm = [&](const uint8_t* w, const float* input, float* dst, int rows, int cols) {
        if (dsv41_hits_k23_type(type)) {
            launch_k23_ref_gemm(q, type, w, input, dst, rows, cols);
            return;
        }
        if (!try_launch_iquant_gemm(q, iquant_detail::device_lut(q), type, w, input, dst, rows, cols, 1))
            throw std::runtime_error("M=1 reference GEMM rejected");
    };
    const auto check = [&](int n, int ff, float limit, int tokens, const char* bench_tag = nullptr) {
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
        std::vector<int> counts(experts);
        for (int h = 0; h < n; ++h) ++counts[pack.local_expert[h]];
        int unique = 0, groups = 0;
        for (int count : counts) {
            unique += count > 0;
            groups += (count + 3) / 4;
        }
        if (!benchmark) serial();
        const auto run_fused = [&](bool group_hits, bool uniform_cnt, float* act_buf, float* out_buf) {
            launch_dsv41_routed_hits_gate_up_clamp(q, type, gate.data, gate.stride, up.data, up.stride,
                x, act_buf, pack, n, tokens, experts, ff, K, limit, group_hits, uniform_cnt);
            if (full)
                launch_dsv41_routed_hits_down_scale(q, type, down.data, down.stride, act_buf, out_buf, pack, n,
                    experts, E, FF, group_hits, uniform_cnt);
        };
        if (benchmark) {
            q.memset(act0, 0xff, (n * ff + 1) * sizeof(float));
            q.memset(out0, 0xff, (n * E + 1) * sizeof(float));
            run_fused(true, false, act0, out0);
            q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
            q.memset(out, 0xff, (n * E + 1) * sizeof(float));
            run_fused(true, true, act, out);
            exact(q, "bench gate/up uniform1 vs uniform0", act0, act, size_t(n) * ff);
            exact(q, "bench down uniform1 vs uniform0", out0, out, size_t(n) * E);
            latency(q, ggml_type_name(type), K, FF, E, "group1 uniform_cnt 0 vs 1",
                [&] { run_fused(true, false, act0, out0); },
                [&] { run_fused(true, true, act, out); }, n, unique, bench_tag ? bench_tag : "case");
            return;
        }
        for (bool group_hits : {false, true}) {
            const auto gp = make_grouped_hit_pack(pack, n, group_hits);
            if (gp.n_groups != (group_hits ? groups : n))
                throw std::runtime_error("incorrect routed group count");
            dsv41_ep::Dsv41Ep6GpuRankPlan36 hp{};
            hp.n_hits = n;
            hp.n_groups = gp.n_groups;
            hp.max_group_len = gp.max_group_len;
            hp.M = tokens;
            for (int g_idx = 0; g_idx < gp.n_groups; ++g_idx) {
                hp.group_expert[g_idx] = gp.local_expert[g_idx];
                hp.group_start[g_idx] = gp.group_start[g_idx];
                hp.group_len[g_idx] = gp.group_len[g_idx];
            }
            for (int i = 0; i < n; ++i) {
                hp.group_tok[i] = gp.token_idx[i];
                hp.group_slot[i] = gp.hit_slot[i];
                hp.group_weight[i] = gp.weight[i];
            }
            for (bool uniform_cnt : {false, true}) {
                std::printf("%s M=%d hits=%d unique_experts=%d group_hits=%d uniform=%d K=%d ff=%d E=%d clamp=%.0f\n",
                            ggml_type_name(type), tokens, n, unique, int(group_hits), int(uniform_cnt), K, ff, E, limit);
                q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
                q.memset(out, 0xff, (n * E + 1) * sizeof(float));
                run_fused(group_hits, uniform_cnt, act, out);
                exact(q, "gate/up/clamp", act_ref, act, size_t(n) * ff);
                if (full) exact(q, "down/scale", out_ref, out, size_t(n) * E);

                q.memcpy(d_plan, &hp, sizeof(hp));
                q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
                q.memset(out, 0xff, (n * E + 1) * sizeof(float));
                launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                    q, type, gate.data, gate.stride, up.data, up.stride,
                    x, act, d_plan, n, tokens, experts, ff, K, limit, uniform_cnt);
                if (full) {
                    launch_dsv41_routed_hits_down_scale_gpu_plan(
                        q, type, down.data, down.stride, act, out, d_plan, n,
                        experts, E, FF, uniform_cnt);
                }
                exact(q, "gpu-plan gate/up/clamp", act_ref, act, size_t(n) * ff);
                if (full) exact(q, "gpu-plan down/scale", out_ref, out, size_t(n) * E);
                if (gp.n_groups > 2) {
                    q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
                    q.memset(out, 0xff, (n * E + 1) * sizeof(float));
                    launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                        q, type, gate.data, gate.stride, up.data, up.stride,
                        x, act, d_plan, n, tokens, experts, ff, K, limit, uniform_cnt, 2);
                    if (full) {
                        launch_dsv41_routed_hits_down_scale_gpu_plan(
                            q, type, down.data, down.stride, act, out, d_plan, n,
                            experts, E, FF, uniform_cnt, 2);
                    }
                    exact(q, "gpu-plan persist2 gate/up/clamp", act_ref, act, size_t(n) * ff);
                    if (full) exact(q, "gpu-plan persist2 down/scale", out_ref, out, size_t(n) * E);
                }
            }
        }
        // Verify empty-rank GPU plan (n_groups=0) writes zero bytes.
        {
            dsv41_ep::Dsv41Ep6GpuRankPlan36 empty_hp{};
            empty_hp.n_hits = 0;
            empty_hp.n_groups = 0;
            empty_hp.M = tokens;
            q.memcpy(d_plan, &empty_hp, sizeof(empty_hp));
            q.memset(act, 0xff, (n * ff + 1) * sizeof(float));
            q.memset(out, 0xff, (n * E + 1) * sizeof(float));
            launch_dsv41_routed_hits_gate_up_clamp_gpu_plan(
                q, type, gate.data, gate.stride, up.data, up.stride,
                x, act, d_plan, n, tokens, experts, ff, K, limit, true);
            if (full) {
                launch_dsv41_routed_hits_down_scale_gpu_plan(
                    q, type, down.data, down.stride, act, out, d_plan, n, experts, E, FF, true);
            }
            q.wait_and_throw();
            std::vector<uint32_t> sentinel(size_t(n) * std::max(ff, E) + 1);
            q.memcpy(sentinel.data(), act, size_t(n * ff + 1) * sizeof(uint32_t)).wait_and_throw();
            for (int i = 0; i < n * ff + 1; ++i)
                if (sentinel[size_t(i)] != UINT32_MAX) throw std::runtime_error("empty gpu-plan modified act");
            if (full) {
                q.memcpy(sentinel.data(), out, size_t(n * E + 1) * sizeof(uint32_t)).wait_and_throw();
                for (int i = 0; i < n * E + 1; ++i)
                    if (sentinel[size_t(i)] != UINT32_MAX) throw std::runtime_error("empty gpu-plan modified out");
            }
        }
    };
    // Benchmark Block-0-shaped Q2_K down: M=1 serial GEMV + scale vs grouped uniform_cnt=1 HitSlm down.
    if (E == 5120 && type == GGML_Q2_K) {
        std::vector<float> h_act(size_t(capacity) * FF);
        for (size_t i = 0; i < h_act.size(); ++i)
            h_act[i] = float(rng() >> 8) * 0x1p-23f - 1.0f;
        q.memcpy(act_ref, h_act.data(), h_act.size() * sizeof(float));
        q.wait_and_throw();
        for (int n : {9, 36}) {
            Dsv41HitPack36 qp{};
            ScaleWeights32 qp_small{};
            for (int h = 0; h < n; ++h) {
                qp.token_idx[h] = uint16_t(h);
                qp.local_expert[h] = uint16_t(h < 4 ? 0 : (1 + (h - 4) % (experts - 1)));
                qp.weight[h] = float(1 + (h % 13)) / 17.0f;
                if (h < 32) qp_small.w[h] = qp.weight[h];
            }
            if (n > 32) {
                q.memcpy(weights, qp.weight, size_t(n) * sizeof(float));
                q.wait_and_throw();
            }
            const auto run_ref_down = [&] {
                for (int h = 0; h < n; ++h)
                    launch_k23_ref_gemm(q, GGML_Q2_K, down[qp.local_expert[h]], act_ref + size_t(h) * FF,
                                        out_ref + size_t(h) * E, E, FF);
                launch_dsv41_scale_rows_f32<E>(q, out_ref, n, qp_small, n > 32 ? weights : nullptr);
            };
            const auto run_fused_down = [&] {
                launch_dsv41_routed_hits_down_scale(q, GGML_Q2_K, down.data, down.stride, act_ref, out, qp, n,
                                                    experts, E, FF, true, true);
            };
            q.memset(out_ref, 0xff, size_t(n) * E * sizeof(float));
            q.memset(out, 0xff, (size_t(n) * E + 1) * sizeof(float));
            run_ref_down();
            run_fused_down();
            exact(q, "Q2_K down parity", out_ref, out, size_t(n) * E);
            const auto measure = [&](auto fn) {
                using Clock = std::chrono::steady_clock;
                const auto begin = Clock::now();
                fn();
                q.wait_and_throw();
                return std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            };
            std::array<double, 40> a, b;
            for (size_t i = 0; i < a.size(); ++i) {
                if (i % 2 == 0) a[i] = measure(run_ref_down);
                b[i] = measure(run_fused_down);
                if (i % 2 != 0) a[i] = measure(run_ref_down);
            }
            auto med = [](auto v) {
                std::sort(v.begin(), v.end());
                return (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2.0;
            };
            const double ref_us = med(a), fused_us = med(b);
            std::printf("Card 5 Q2_K down FF=%d E=%d hits=%d: serial=%.2f us fused=%.2f us (%.3fx)\n",
                        FF, E, n, ref_us, fused_us, ref_us / fused_us);
        }
        return;
    }
    if (benchmark) {
        // 1. All-distinct control (hits=9, unique=9: 9x1).
        for (int h = 0; h < 9; ++h) { pack.token_idx[h] = uint16_t(h % 6); pack.local_expert[h] = uint16_t(h); }
        check(9, FF, 10.0f, 6, "all-distinct 9x1");
        // 2. Dense-repeat controls (12: 4+4+4; 9: 2+2+2+2+1).
        for (int h = 0; h < 12; ++h) { pack.token_idx[h] = uint16_t(h); pack.local_expert[h] = uint16_t(h % 3); }
        check(12, FF, 10.0f, 12, "dense-repeat 4+4+4");
        for (int h = 0; h < 9; ++h) { pack.token_idx[h] = uint16_t(h % 6); pack.local_expert[h] = uint16_t(h % 5); }
        check(9, FF, 10.0f, 6, "dense-repeat 4x2+1");
        // 3. Mixed verify 1+4 (hits=9: 4 + 5x1).
        for (int h = 0; h < 9; ++h) {
            pack.token_idx[h] = uint16_t(h % 6);
            pack.local_expert[h] = uint16_t(h < 4 ? 0 : (h - 3));
        }
        check(9, FF, 10.0f, 6, "mixed verify 4+5x1");
        // 4. Mixed prefill 1+4 (hits=36: 4 + 32x1) & 1+2+4 (hits=36: 4 + 2+2+2 + 26x1).
        for (int h = 0; h < 36; ++h) {
            pack.token_idx[h] = uint16_t(h);
            pack.local_expert[h] = uint16_t(h < 4 ? 0 : (h - 3));
        }
        check(36, FF, 10.0f, 36, "mixed prefill 4+32x1");
        for (int h = 0; h < 36; ++h) {
            pack.token_idx[h] = uint16_t(h);
            if (h < 4) pack.local_expert[h] = 0;
            else if (h < 10) pack.local_expert[h] = uint16_t(1 + (h - 4) / 2);
            else pack.local_expert[h] = uint16_t(4 + (h - 10));
        }
        check(36, FF, 10.0f, 36, "mixed prefill 4+3x2+26x1");
    } else {
        for (int n : {1, 2, 6, 9, 36}) {
            for (float limit : {7.0f, 10.0f}) {
                check(n, FF, limit, 6);
                check(n, FF - 3, limit, 6);
            }
        }
        // Mixed-size packs: 1+2 (5: 2 + 1+1+1), 1+4 (9: 4 + 5x1), 1+2+3+4 (10: 4+3+2+1), with full & tail FF.
        auto set_pattern = [&](std::initializer_list<int> exps) {
            int i = 0;
            for (int e : exps) {
                pack.token_idx[i] = uint16_t((i * 3) % 6);
                pack.local_expert[i] = uint16_t(e % experts);
                ++i;
            }
            check(i, FF, 10.0f, 6);
            check(i, FF - 3, 10.0f, 6);
        };
        set_pattern({3, 0, 3, 1, 2});                    // 1+2 (2 + 1+1+1)
        set_pattern({5, 1, 5, 2, 5, 4, 5, 6, 7});        // 1+4 (4 + 5x1)
        set_pattern({0, 1, 2, 3, 0, 1, 2, 0, 1, 0});     // 1+2+3+4 (4+3+2+1)

        // Decode with all six experts local to the same rank.
        std::fill_n(pack.token_idx, 6, uint16_t{0});
        for (int h = 0; h < 6; ++h) pack.local_expert[h] = uint16_t((1 + h) % experts);
        check(6, FF, 10.0f, 1);
        // Repeated tokens and distinct weights within a group, including 4+4+1.
        for (int h = 0; h < 9; ++h) pack.token_idx[h] = uint16_t(h % 6);
        pack.token_idx[2] = pack.token_idx[0];
        std::fill_n(pack.local_expert, 9, uint16_t{3});
        for (int n : {2, 3, 4, 5, 9}) check(n, FF, 10.0f, 6);
        // Multi-slice boundary canaries at n_hits = {35, 36, 37, 72, 73} including non-fused down (block-0 gate/up path).
        if (E == 37) {
            constexpr int M_wide = 14, N_max = 73;
            Bank gate_w(dev, rng, type, experts, FF, K, 4);
            Bank up_w(dev, rng, type, experts, FF, K, 12);
            Bank down_w(dev, rng, type, experts, E, FF, 8);
            std::vector<float> hw(M_wide * K);
            for (float& v : hw) v = float(rng() >> 8) * 0x1p-23f - 1.0f;
            auto* xw = dev.alloc_dev<float>(hw.size());
            auto* act_ref_w = dev.alloc_dev<float>(N_max * FF);
            auto* act_w = dev.alloc_dev<float>(kDsv41HitPackMax * FF + 1);
            auto* act_slice_w = dev.alloc_dev<float>(N_max * FF + 1);
            auto* out_ref_w = dev.alloc_dev<float>(N_max * E);
            auto* out_w = dev.alloc_dev<float>(N_max * E + 1);
            auto* w_dev = dev.alloc_dev<float>(N_max);
            q.memcpy(xw, hw.data(), hw.size() * sizeof(float));
            for (int n_slice : {35, 36, 37, 72, 73}) {
                std::vector<int> tok_arr(n_slice), exp_arr(n_slice);
                std::vector<float> wt_arr(n_slice);
                for (int h = 0; h < n_slice; ++h) {
                    tok_arr[h] = (h * 3 + 1) % M_wide;
                    // Force a 1+4 mix inside each slice (expert 0 gets 4 in first 10, rest spread across 1..7)
                    exp_arr[h] = ((h % kDsv41HitPackMax) < 4) ? 0 : (1 + (h % (experts - 1)));
                    wt_arr[h] = (h % 7 == 0) ? -0.0f : float(1 + (h % 23)) / 29.0f;
                }
                q.memcpy(w_dev, wt_arr.data(), size_t(n_slice) * sizeof(float));
                q.wait_and_throw();
                for (int h = 0; h < n_slice; ++h) {
                    const float* tx = xw + size_t(tok_arr[h]) * K;
                    gemm(gate_w[exp_arr[h]], tx, g, FF, K);
                    gemm(up_w[exp_arr[h]], tx, u, FF, K);
                    dsv41::launch_dsv41_swiglu_clamp(q, g, u, act_ref_w + size_t(h) * FF, FF, 10.0f);
                    gemm(down_w[exp_arr[h]], act_ref_w + size_t(h) * FF, out_ref_w + size_t(h) * E, E, FF);
                }
                launch_dsv41_scale_rows_f32<E>(q, out_ref_w, n_slice, small, n_slice > 32 ? w_dev : nullptr);
                for (bool gh : {false, true}) {
                    for (bool uc : {false, true}) {
                        if (!gh && !uc) continue;
                        q.memset(out_w, 0xff, (size_t(n_slice) * E + 1) * sizeof(float));
                        q.memset(act_slice_w, 0xff, (size_t(n_slice) * FF + 1) * sizeof(float));
                        for (int base = 0; base < n_slice; base += kDsv41HitPackMax) {
                            const int slice = std::min(n_slice - base, kDsv41HitPackMax);
                            Dsv41HitPack36 sp{};
                            for (int s = 0; s < slice; ++s) {
                                sp.token_idx[s] = uint16_t(tok_arr[base + s]);
                                sp.local_expert[s] = uint16_t(exp_arr[base + s]);
                                sp.weight[s] = wt_arr[base + s];
                            }
                            // Fused gate+up+clamp -> fused down+scale path:
                            launch_dsv41_routed_hits_gate_up_clamp(q, type, gate_w.data, gate_w.stride, up_w.data,
                                up_w.stride, xw, act_w, sp, slice, M_wide, experts, FF, K, 10.0f, gh, uc);
                            launch_dsv41_routed_hits_down_scale(q, type, down_w.data, down_w.stride, act_w,
                                out_w + size_t(base) * E, sp, slice, experts, E, FF, gh, uc);
                            // Block-0-style gate+up+clamp written to slice-offset activation buffer:
                            launch_dsv41_routed_hits_gate_up_clamp(q, type, gate_w.data, gate_w.stride, up_w.data,
                                up_w.stride, xw, act_slice_w + size_t(base) * FF, sp, slice, M_wide, experts, FF, K,
                                10.0f, gh, uc);
                        }
                        exact(q, "multi-slice canary out", out_ref_w, out_w, size_t(n_slice) * E);
                        exact(q, "multi-slice canary act", act_ref_w, act_slice_w, size_t(n_slice) * FF);
                    }
                }
            }
        }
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
        for (auto type : {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_Q2_K, GGML_Q3_K})
            exercise<37>(dev, type, 512, 512);
        exercise<5120>(dev, GGML_IQ1_M, 5120, 2304, true);
        exercise<5120>(dev, GGML_IQ2_S, 5120, 2304, true);
        exercise<5120>(dev, GGML_Q2_K, 5120, 1536, true);
        std::puts("ALL PASS: Card 5 routed hits, 0-ULP");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
